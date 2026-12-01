"""Smooth forward-swim novel view of a trained render scene, and a camera-pose figure.

    # 1. camera path (+ point-cloud preview, coverage checks)       laptop, seconds
    python -m reeftrack.render.novel_swim path data/render_exports/<scene>
    # 2. render it on JASMIN with the fish-POV script (same path format), copy the frames back
    # 3. camera-pose figure; with --frames also the animated video (3D view + render side by side)
    python -m reeftrack.render.novel_swim figure data/render_exports/<scene> [--frames <dir of rgb PNGs>]

Path: a stretch of the diver's own camera path where (a) the diver moved steadily forward and
(b) the reef there was filmed by the most training cameras (auto, or --frames-range). The
camera centres are fitted with a quadratic (smooth, no jitter), re-sampled at constant speed,
moved sideways by --offset metres so every frame is a viewpoint no training camera had, and
pointed along the fitted viewing direction with the horizon level (no roll). Staying close to
where the cameras were is what keeps the render free of holes and floaters; `path` prints how
far each novel frame is from its nearest training camera, and how many training cameras saw the
spot it looks at.

Coordinates: the export's world frame (reef-aligned: +z up, reef at z~0, metres), OpenCV
camera axes; the JASMIN script maps that into the trained model's frame.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from reeftrack.render.fish_pov import look_c2w, render_points

VIDEO_FPS = 30.0  # export image names carry 30 fps proxy frame numbers (_f01234)


# ---- scene --------------------------------------------------------------------------------------
def _qvec_to_rotmat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * w * z, 2 * z * x + 2 * w * y],
                     [2 * x * y + 2 * w * z, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * w * x],
                     [2 * z * x - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x * x - 2 * y * y]])


def load_scene(export: Path, max_points: int = 300_000):
    """Training cameras (sorted by video frame) and the coloured point cloud of a render export."""
    names, c2w = [], []
    for line in (export / "sparse" / "0" / "images.txt").read_text().splitlines():
        tok = line.split()
        if len(tok) == 10 and not line.startswith("#") and tok[9].lower().endswith((".jpg", ".png")):
            R = _qvec_to_rotmat([float(v) for v in tok[1:5]])
            t = np.array([float(v) for v in tok[5:8]])
            M = np.eye(4)
            M[:3, :3], M[:3, 3] = R.T, -R.T @ t
            names.append(tok[9])
            c2w.append(M)
    frame = np.array([int(re.search(r"_f(\d+)", n).group(1)) for n in names])
    order = np.argsort(frame)
    pts = np.loadtxt(export / "sparse" / "0" / "points3D.txt", comments="#", usecols=range(1, 7))
    if len(pts) > max_points:
        pts = pts[np.random.default_rng(0).choice(len(pts), max_points, replace=False)]
    meta = json.loads((export / "export.json").read_text())
    return {"names": [names[i] for i in order], "frame": frame[order], "c2w": np.stack(c2w)[order],
            "P": pts[:, :3], "C": pts[:, 3:6].astype(np.uint8), "K": np.array(meta["shared_intrinsics"]),
            "W": meta["width"], "H": meta["height"]}


def _looks_at(c2w: np.ndarray, reach: float = 6.0) -> np.ndarray:
    """Where each camera's optical axis meets the reef plane (z=0), capped at `reach` metres."""
    c, f = c2w[:, :3, 3], c2w[:, :3, 2]
    s = np.where(f[:, 2] < -0.05, -c[:, 2] / np.minimum(f[:, 2], -0.05), reach)
    return c + np.minimum(s, reach)[:, None] * f


def _n_seeing(points: np.ndarray, c2w: np.ndarray, K, W, H, margin: float = 0.05) -> np.ndarray:
    """For each point, how many cameras have it inside their image (not too close to the edge)."""
    R, c = c2w[:, :3, :3], c2w[:, :3, 3]
    X = np.einsum("nji,mnj->mni", R, points[:, None, :] - c[None])  # (points, cams, 3) camera coords
    z = X[..., 2]
    u = K[0, 0] * X[..., 0] / np.maximum(z, 1e-6) + K[0, 2]
    v = K[1, 1] * X[..., 1] / np.maximum(z, 1e-6) + K[1, 2]
    inside = (z > 0.1) & (u > margin * W) & (u < (1 - margin) * W) & (v > margin * H) & (v < (1 - margin) * H)
    return inside.sum(1)


def pick_stretch(sc, seconds: float) -> tuple[int, int, dict]:
    """The `seconds`-long stretch of the dive best suited to a forward swim (video frames)."""
    fr, M = sc["frame"], sc["c2w"]
    C, Fw = M[:, :3, 3], M[:, :3, 2]
    cov = _n_seeing(_looks_at(M), M, sc["K"], sc["W"], sc["H"])
    best, out = -1.0, None
    for i in range(len(fr)):
        j = int(np.searchsorted(fr, fr[i] + seconds * VIDEO_FPS))
        if j >= len(fr):
            break
        seg = C[i:j + 1]
        net = np.linalg.norm(seg[-1] - seg[0])
        straight = net / max(np.linalg.norm(np.diff(seg, axis=0), axis=1).sum(), 1e-9)
        f = Fw[i:j + 1]
        mean_f = f.mean(0) / np.linalg.norm(f.mean(0))
        head_dev = np.degrees(np.arccos(np.clip(f @ mean_f, -1, 1))).max()
        move = (seg[-1] - seg[0])[:2] / (np.linalg.norm((seg[-1] - seg[0])[:2]) + 1e-9)
        look = mean_f[:2] / (np.linalg.norm(mean_f[:2]) + 1e-9)
        off_axis = np.degrees(np.arccos(np.clip(move @ look, -1, 1)))
        moving = net / seconds > 0.05 and off_axis < 40  # actually swimming forward, not drifting
        score = moving * straight * cov[i:j + 1].mean() / (1 + head_dev / 20)
        if score > best:
            best, out = score, (int(fr[i]), int(fr[j]), {
                "speed_m_s": round(float(net / seconds), 3), "straightness": round(float(straight), 3),
                "max_heading_change_deg": round(float(head_dev), 1), "move_vs_look_deg": round(float(off_axis), 1),
                "training_views_of_looked_at_reef": round(float(cov[i:j + 1].mean()), 1)})
    if out is None:
        raise ValueError(f"no {seconds:g} s stretch of forward movement in this scene")
    return out


# ---- path ---------------------------------------------------------------------------------------
def _poly_fit(t: np.ndarray, Y: np.ndarray, tq: np.ndarray, deg: int) -> np.ndarray:
    return np.stack([np.polyval(np.polyfit(t, Y[:, k], deg), tq) for k in range(Y.shape[1])], 1)


def build_path(sc, f0: int, f1: int, n: int, offset: float, rise: float, side: int, deg: int = 2):
    """n camera-to-world poses: smooth, constant speed, `offset` m sideways of the diver's path."""
    fr, M = sc["frame"], sc["c2w"]
    pad = 0.25 * (f1 - f0)  # fit a little beyond the stretch: steady ends
    sel = (fr >= f0 - pad) & (fr <= f1 + pad)
    t, C, Fw = fr[sel].astype(float), M[sel, :3, 3], M[sel, :3, 2]
    dense = np.linspace(f0, f1, 2000)
    pos = _poly_fit(t, C, dense, deg)
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pos, axis=0), axis=1))]
    tq = np.interp(np.linspace(0, arc[-1], n), arc, dense)  # constant speed along the curve
    pos = _poly_fit(t, C, tq, deg)
    fwd = _poly_fit(t, Fw, tq, deg)
    fwd /= np.linalg.norm(fwd, axis=1, keepdims=True)
    move = pos[-1] - pos[0]
    lateral = np.cross(move / np.linalg.norm(move), [0.0, 0.0, 1.0])
    lateral /= np.linalg.norm(lateral)
    pos = pos + side * offset * lateral + [0.0, 0.0, rise]
    return tq, np.stack([look_c2w(p, f) for p, f in zip(pos, fwd)])


def support(sc, poses: np.ndarray) -> dict:
    """How well the training cameras cover each novel frame."""
    M = sc["c2w"]
    d = np.linalg.norm(poses[:, None, :3, 3] - M[None, :, :3, 3], axis=2)
    ang = np.degrees(np.arccos(np.clip(np.einsum("ik,jk->ij", poses[:, :3, 2], M[:, :3, 2]), -1, 1)))
    near = d.argmin(1)
    close_views = ((d < 0.5) & (ang < 25)).sum(1)  # training cameras nearby, looking the same way
    seen = _n_seeing(_looks_at(poses), M, sc["K"], sc["W"], sc["H"])
    return {"nearest_cam_m": d.min(1), "nearest_cam_angle_deg": ang[np.arange(len(poses)), near],
            "close_views": close_views, "views_of_looked_at_reef": seen, "nearest_name": [sc["names"][i] for i in near]}


def _encode(frames, fps: float, out: Path) -> None:
    """Frames (RGB uint8) -> H.264 mp4. Encoded to a local temp file first: writing straight into a
    OneDrive folder can time out while the sync client holds the file."""
    frames = iter(frames)
    first = next(frames)
    h, w = first.shape[:2]
    tmp = Path(tempfile.mkdtemp()) / out.name
    ff = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                           "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-crf", "16",
                           "-pix_fmt", "yuv420p", str(tmp)], stdin=subprocess.PIPE)
    for f in (first, *frames):
        ff.stdin.write(np.ascontiguousarray(f).tobytes())
    ff.stdin.close()
    if ff.wait() != 0:
        raise RuntimeError("ffmpeg failed")
    shutil.move(str(tmp), out)


def cmd_path(a) -> None:
    sc = load_scene(a.export)
    if a.frames_range:
        f0, f1 = a.frames_range
        info = {}
    else:
        f0, f1, info = pick_stretch(sc, a.stretch_seconds)
    n = int(round(a.seconds * a.fps))
    sides = [a.side] if a.side else [-1, 1]
    best = None
    for side in sides:  # auto: the side the training cameras cover better
        tq, poses = build_path(sc, f0, f1, n, a.offset, a.rise, side)
        sup = support(sc, poses)
        key = (sup["close_views"].min(), sup["views_of_looked_at_reef"].mean())
        if best is None or key > best[0]:
            best = (key, side, tq, poses, sup)
    _, side, tq, poses, sup = best

    out = a.export / "novel_swim"
    out.mkdir(exist_ok=True)
    length = float(np.linalg.norm(np.diff(poses[:, :3, 3], axis=0), axis=1).sum())
    (out / "novel_swim_path.json").write_text(json.dumps({
        "export": str(a.export), "convention": "camera-to-world, OpenCV axes (x right, y down, z forward), metres",
        "width": sc["W"], "height": sc["H"], "K": sc["K"].tolist(), "fps": a.fps,
        "video_frames": [f0, f1], "speed_vs_real_time": round((f1 - f0) / VIDEO_FPS / a.seconds, 3),
        "offset_m": a.offset, "side": side, "rise_m": a.rise, "path_length_m": round(length, 3), "stretch": info,
        "frames": [{"video_frame": round(float(t), 2), "c2w": M.round(6).tolist()} for t, M in zip(tq, poses)],
    }, indent=1))

    # preview: the reef point cloud seen from the novel path (half resolution)
    K2 = sc["K"].copy()
    K2[:2] /= 2
    _encode((render_points(sc["P"], sc["C"], M, K2, sc["W"] // 2, sc["H"] // 2)[0] for M in poses), a.fps,
            out / "preview_points.mp4")

    print(f"stretch: video frames {f0}-{f1} ({(f1 - f0) / VIDEO_FPS:.1f} s) {info}")
    print(f"path: {n} frames ({a.seconds:g} s at {a.fps:g} fps, {(f1 - f0) / VIDEO_FPS / a.seconds:.2f}x real time), "
          f"{length:.2f} m, {a.offset:g} m to the {'left' if side > 0 else 'right'} of the diver")
    print(f"nearest training camera: {sup['nearest_cam_m'].min():.2f}-{sup['nearest_cam_m'].max():.2f} m away, "
          f"view differs by {sup['nearest_cam_angle_deg'].max():.0f} deg at most")
    print(f"training cameras within 0.5 m looking the same way (+-25 deg): min {sup['close_views'].min()}, "
          f"median {np.median(sup['close_views']):.0f}")
    print(f"training cameras that saw the reef each novel frame looks at: min {sup['views_of_looked_at_reef'].min()}, "
          f"median {np.median(sup['views_of_looked_at_reef']):.0f} (of {len(sc['names'])})")
    print(f"-> {out}/novel_swim_path.json, preview_points.mp4")


# ---- camera-pose figure -------------------------------------------------------------------------
PHOTO_BAND = 200  # px at the top of the pose figure for the photos, kept clear of the scene


def _overview_camera(sc, poses, back: float, up: float, W: int, H: int, turn_deg: float, band: int = 0):
    """A virtual camera behind and above the whole dive, looking along the novel swim's direction
    (turned by `turn_deg`), framing every training camera."""
    C = sc["c2w"][:, :3, 3]
    target = np.r_[0.5 * (C[:, :2].min(0) + C[:, :2].max(0)), 0.0]
    d = poses[-1, :3, 3] - poses[0, :3, 3]
    a = np.arctan2(d[1], d[0]) + np.radians(turn_deg)
    d = np.array([np.cos(a), np.sin(a), 0.0])
    eye = target - back * d + [0.0, 0.0, up]
    M = look_c2w(eye, target - eye)
    # focal length: just fit all training cameras (and the reef under them) in the image
    Xc = (np.r_[C, C * [1, 1, 0]] - eye) @ M[:3, :3]
    Hs = H - band  # the scene goes below the photo band (if any)
    half = np.max(np.abs(Xc[:, :2] / Xc[:, 2:3]) / [W / 2, Hs / 2], axis=0).max()
    f = 0.92 / half
    K = np.array([[f, 0, W / 2], [0, f, band + Hs / 2], [0, 0, 1]])
    return M, K


def _extent(sc) -> float:
    """Size of the dive: the larger side of the box around the camera positions (metres)."""
    return float(np.ptp(sc["c2w"][:, :2, 3], axis=0).max())


def _project(M, K, X):
    Xc = (np.atleast_2d(X) - M[:3, 3]) @ M[:3, :3]
    return np.c_[K[0, 0] * Xc[:, 0] / Xc[:, 2] + K[0, 2], K[1, 1] * Xc[:, 1] / Xc[:, 2] + K[1, 2]], Xc[:, 2]


def _frustum(c2w, K, W, H, size: float):
    """Apex + 4 image corners at depth `size` (world), for drawing a camera as a pyramid."""
    corners = np.array([[0, 0], [W, 0], [W, H], [0, H]], float)
    rays = np.c_[(corners[:, 0] - K[0, 2]) / K[0, 0], (corners[:, 1] - K[1, 2]) / K[1, 1], np.ones(4)]
    pts = c2w[:3, 3] + size * rays @ c2w[:3, :3].T
    return c2w[:3, 3], pts


def _splat(sc, M, K, W, H, dilate: int = 2):
    img, zb = render_points(sc["P"], sc["C"], M, K, W, H)
    if dilate:  # fill the gaps between points so the reef reads as a surface
        import cv2

        hole = ~np.isfinite(zb)
        grown = cv2.dilate(img, np.ones((2 * dilate + 1,) * 2, np.uint8))
        img[hole] = grown[hole]
    img = img.copy()
    img[np.all(img == 30, axis=2)] = (14, 22, 28)  # background: deep water
    return img


def _draw(ax, sc, poses, M, K, W, H, show_photos: int, upto: int | None = None, thumbs_cache=None):
    """Draw cameras over the overview image on `ax` (pixel coords)."""
    from matplotlib.offsetbox import AnnotationBbox, OffsetImage
    from PIL import Image

    Kt, Wt, Ht = sc["K"], sc["W"], sc["H"]
    tr = sc["c2w"]
    size_k = _extent(sc) / 35 / 0.13  # pyramid size: in proportion to the dive (1 for a ~4.5 m dive)
    # training cameras that saw the reef the novel swim looks at (the views the render is built from)
    spot = _looks_at(poses)[len(poses) // 2]
    R, c = tr[:, :3, :3], tr[:, :3, 3]
    X = np.einsum("nji,nj->ni", R, spot[None] - c)
    u = Kt[0, 0] * X[:, 0] / np.maximum(X[:, 2], 1e-6) + Kt[0, 2]
    v = Kt[1, 1] * X[:, 1] / np.maximum(X[:, 2], 1e-6) + Kt[1, 2]
    sees = (X[:, 2] > 0.1) & (u > 0.05 * Wt) & (u < 0.95 * Wt) & (v > 0.05 * Ht) & (v < 0.95 * Ht)

    def pyramid(c2w, colour, size, lw, alpha=1.0, z=3):
        apex, pts = _frustum(c2w, Kt, Wt, Ht, size)
        a2, za = _project(M, K, apex)
        p2, zp = _project(M, K, pts)
        if za[0] <= 0.05 or (zp <= 0.05).any():
            return None
        for q in p2:
            ax.plot([a2[0, 0], q[0]], [a2[0, 1], q[1]], color=colour, lw=lw, alpha=alpha, zorder=z)
        ax.fill(p2[:, 0], p2[:, 1], color=colour, alpha=0.25 * alpha, zorder=z, lw=0)
        ax.plot(*np.r_[p2, p2[:1]].T, color=colour, lw=lw, alpha=alpha, zorder=z)
        return p2.mean(0)

    # diver path, then the training cameras: the ones that saw the swim's reef bright, the rest faint
    c2, zc = _project(M, K, tr[:, :3, 3])
    ok = zc > 0.05
    ax.plot(c2[ok, 0], c2[ok, 1], color="#0e161c", lw=3.2, alpha=0.8, zorder=2)
    ax.plot(c2[ok, 0], c2[ok, 1], color="#e8eef2", lw=1.4, zorder=2, ls=(0, (3, 2)))
    for i in range(len(tr)):
        pyramid(tr[i], "#ffffff" if sees[i] else "#b9c8d0", 0.13 * size_k, 0.9 if sees[i] else 0.8,
                0.95 if sees[i] else 0.75, z=3)
    # the spot the novel camera looks at
    s2, _ = _project(M, K, spot)
    ax.scatter(*s2[0], s=170, marker="X", color="#ff3b30", edgecolor="white", linewidth=1.2, zorder=9)
    # novel path
    n = len(poses) if upto is None else upto + 1
    p2, zp = _project(M, K, poses[:n, :3, 3])
    ax.plot(p2[:, 0], p2[:, 1], color="#ff3b30", lw=2.4, zorder=5)
    if upto is None:
        for k in np.linspace(0, len(poses) - 1, 5).astype(int):
            pyramid(poses[k], "#ff3b30", 0.13 * size_k, 1.6, z=6)
    else:
        pyramid(poses[upto], "#ff3b30", 0.16 * size_k, 2.0, z=6)

    # photos of a few training cameras that saw that spot, as different from each other as possible
    if show_photos:
        cand = np.flatnonzero(sees)
        idx = [cand[np.argmin(np.linalg.norm(c[cand] - spot, axis=1))]]  # the closest, then farthest-apart
        while len(idx) < min(show_photos, len(cand)):
            dmin = np.min(np.linalg.norm(c[cand][:, None] - c[idx][None], axis=2), axis=1)
            idx.append(cand[np.argmax(dmin)])
        idx = np.array(idx)
        idx = idx[np.argsort(_project(M, K, tr[idx, :3, 3])[0][:, 0])]  # left to right
        slots = np.linspace(0.14 * W, 0.86 * W, len(idx))
        for s, i in zip(slots, idx):
            centre = pyramid(tr[i], "#ffd400", 0.15 * size_k, 1.6, z=7)
            if centre is None:
                continue
            key = sc["names"][i]
            if thumbs_cache is not None and key in thumbs_cache:
                im = thumbs_cache[key]
            else:
                im = np.asarray(Image.open(Path(sc["export"]) / "images" / key).convert("RGB").resize((240, 135)))
                if thumbs_cache is not None:
                    thumbs_cache[key] = im
            ab = AnnotationBbox(OffsetImage(im, zoom=W / 1600 * 0.72), centre, xybox=(s, PHOTO_BAND / 2 + 6), xycoords="data",
                                boxcoords="data", frameon=True, pad=0.15,
                                bboxprops={"edgecolor": "#ffd400", "lw": 1.6, "facecolor": "#ffd400"},
                                arrowprops={"arrowstyle": "-", "color": "#ffd400", "lw": 1.2}, zorder=8)
            ax.add_artist(ab)


def cmd_figure(a) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    sc = load_scene(a.export)
    sc["export"] = str(a.export)
    a.back = _extent(sc) * 1.0 if a.back is None else a.back  # overview camera distance scales with the dive
    a.up = _extent(sc) * 1.1 if a.up is None else a.up
    path = json.loads((a.export / "novel_swim" / "novel_swim_path.json").read_text())
    poses = np.array([f["c2w"] for f in path["frames"]])
    out = a.export / "novel_swim"
    W, H = 1600, 1100
    M, K = _overview_camera(sc, poses, a.back, a.up, W, H, a.turn, band=PHOTO_BAND)
    base = _splat(sc, M, K, W, H)

    legend = [Line2D([], [], color="#e8eef2", lw=1.4, ls=(0, (3, 2)), label="diver's camera path"),
              Patch(facecolor="#b9c8d0", alpha=0.75, label=f"training cameras ({len(sc['names'])} photos)"),
              Patch(facecolor="#ffffff", label="...that saw the spot marked X"),
              Patch(facecolor="#ffd400", label="...a few of them, with their photo"),
              Line2D([], [], color="#ff3b30", lw=2.4, label="novel-view swim path (rendered)")]

    def frame_fig(M, K, W, H, base, upto=None, photos=4, thumbs=None, handles=legend, fontsize=13, title=None):
        dpi = 100
        fig = plt.figure(figsize=(W / dpi, H / dpi), dpi=dpi)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.imshow(base)
        ax.set_xlim(0, W)
        ax.set_ylim(H, 0)
        ax.axis("off")
        _draw(ax, sc, poses, M, K, W, H, photos, upto, thumbs)
        ax.legend(handles=handles, loc="lower left", fontsize=fontsize, facecolor="#0e161c", edgecolor="#2c4352",
                  labelcolor="#e8eef2", framealpha=0.9)
        if title:
            ax.text(24, 40, title, color="#e8eef2", fontsize=20, fontweight="bold", va="center")
        return fig

    fig = frame_fig(M, K, W, H, base)
    fig.savefig(out / "camera_poses.png", dpi=100)
    plt.close(fig)
    print(f"-> {out / 'camera_poses.png'}")

    if a.frames:  # animated: 3D view with the moving novel camera | the render from that camera
        import cv2
        from PIL import Image

        files = sorted(Path(a.frames).glob("*.png"))
        if len(files) != len(poses):
            raise SystemExit(f"{len(files)} rendered frames but {len(poses)} poses in the path")
        Wp, Hp = 1280, 720  # two 16:9 panels side by side
        M2, K2 = _overview_camera(sc, poses, a.back, a.up, Wp, Hp, a.turn, band=70)
        base2 = _splat(sc, M2, K2, Wp, Hp)
        handles = [legend[0], Patch(facecolor="#b9c8d0", alpha=0.75, label="training cameras"),
                   Patch(facecolor="#ffffff", label="...that saw the spot marked X"),
                   Line2D([], [], color="#ff3b30", lw=2.4, label="novel camera (right)")]

        def label(img, text):
            cv2.putText(img, text, (24, 48), cv2.FONT_HERSHEY_DUPLEX, 1.0, (14, 22, 28), 6, cv2.LINE_AA)
            cv2.putText(img, text, (24, 48), cv2.FONT_HERSHEY_DUPLEX, 1.0, (232, 238, 242), 2, cv2.LINE_AA)
            return img

        def frames():
            for k, f in enumerate(files):
                fig = frame_fig(M2, K2, Wp, Hp, base2, k, photos=0, handles=handles, fontsize=11,
                                title="Camera poses in the 3D reconstruction")
                fig.canvas.draw()
                left = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
                plt.close(fig)
                r = np.asarray(Image.open(f).convert("RGB").resize((Wp, Hp), Image.LANCZOS)).copy()
                r = label(r, "Novel view rendered by WaterSplatting")
                gap = np.full((Hp, 8, 3), (14, 22, 28), np.uint8)
                yield np.concatenate([left, gap, r], axis=1)

        _encode(frames(), path["fps"], out / "camera_poses_animated.mp4")
        print(f"-> {out / 'camera_poses_animated.mp4'}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("path", help="camera path + preview + coverage checks")
    p.add_argument("export", type=Path)
    p.add_argument("--seconds", type=float, default=5.0, help="length of the output video")
    p.add_argument("--fps", type=float, default=30.0)
    p.add_argument("--stretch-seconds", type=float, default=5.0, help="how much of the dive the swim covers")
    p.add_argument("--frames-range", type=int, nargs=2, metavar=("FIRST", "LAST"), help="video frames (default: auto)")
    p.add_argument("--offset", type=float, default=0.12, help="metres sideways of the diver's path")
    p.add_argument("--rise", type=float, default=0.0, help="metres above the diver's path")
    p.add_argument("--side", type=int, choices=(-1, 1), default=None, help="1 left, -1 right (default: better covered)")
    p.set_defaults(fn=cmd_path)
    f = sub.add_parser("figure", help="camera-pose figure (+ animated video with --frames)")
    f.add_argument("export", type=Path)
    f.add_argument("--frames", type=Path, help="folder of the rendered PNGs (one per path frame)")
    f.add_argument("--back", type=float, default=None, help="overview camera: metres back from the dive's centre "
                   "(default: the dive's size)")
    f.add_argument("--up", type=float, default=None, help="overview camera: metres above the reef (default: 1.1x the dive's size)")
    f.add_argument("--turn", type=float, default=0.0, help="overview camera: degrees to turn around the scene")
    f.set_defaults(fn=cmd_figure)
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
