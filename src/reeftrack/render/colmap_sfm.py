"""Classical structure-from-motion (COLMAP) poses for an exported render scene: the "measured"
alternative to Wat3R's learned feed-forward poses, so render quality can be compared by pose method.

    # 1. SfM on the scene's own keyframes, Left + Right (laptop, CPU; ~20-60 min)
    python -m reeftrack.render.colmap_sfm sfm data/render_exports/<scene>
    # 2. the same scene, re-posed by COLMAP, in the same export format (train it like any scene)
    python -m reeftrack.render.colmap_sfm export data/render_exports/<scene>
       -> data/render_exports/<scene>_colmap/

What is (and is not) shared with the Wat3R scene, so the comparison isolates the poses:
* Same images: the very keyframes Wat3R used (proxy frames listed in export.json), both cameras.
* Nothing learned: SIFT features, exhaustive matching, incremental mapping, bundle adjustment.
  COLMAP estimates its own lens (OPENCV model: focal, principal point, 2 radial + 2 tangential
  distortion terms, one per camera), with no input from Wat3R.
* The rig, measured: a first, unconstrained reconstruction gives the Left->Right transform; the
  second reconstruction holds every Left/Right pair to that ONE transform (refined by bundle
  adjustment). Scale: the known 7 cm baseline (COLMAP alone has no scale), so both scenes are metric.
* Training images: COLMAP's lens model undistorts each Left frame straight into the Wat3R scene's
  shared pinhole camera (same size, same K). Both scenes then train on pixel-identical image
  geometry and differ only in camera poses and in the lens model used to straighten the frames.
* World frame: the COLMAP map is moved (rotation + translation, its own metric scale kept) onto the
  Wat3R scene's reef-aligned world (a best fit of the Left camera centres), so camera paths made for
  the Wat3R scene (fish POV, forward swim) render the same place in both.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REPO = Path(__file__).resolve().parents[3]
SENSORS = ("left", "right")


def _work(export: Path) -> Path:
    return export.parent / f"{export.name}_colmap" / "sfm"


def _keyframes(export: Path):
    meta = json.loads((export / "export.json").read_text())
    return meta, [(im["name"], int(im["proxy_frame"])) for im in meta["images"]]


# ---- 1. frames --------------------------------------------------------------------------------
def extract_frames(export: Path, work: Path) -> None:
    """The scene's keyframes from both proxies, at the export's size, untouched otherwise (raw lens)."""
    import cv2

    from reeftrack.io.video import FrameReader

    meta, kfs = _keyframes(export)
    run = REPO / meta["run"]
    size = (int(meta["width"]), int(meta["height"]))
    for sensor, video in zip(SENSORS, ("proxy.mp4", "proxy_right.mp4")):
        d = work / "images" / sensor
        d.mkdir(parents=True, exist_ok=True)
        with FrameReader(run / video) as r:
            for name, f in kfs:
                if not (d / name).exists():
                    img = cv2.resize(r[f], size, interpolation=cv2.INTER_AREA)
                    cv2.imwrite(str(d / name), cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
    print(f"[sfm] {len(kfs)} keyframes x {len(SENSORS)} cameras at {size[0]}x{size[1]} -> {work / 'images'}")


# ---- 2. COLMAP --------------------------------------------------------------------------------
def _largest(recs: dict):
    if not recs:
        raise RuntimeError("COLMAP could not reconstruct anything (no initial pair)")
    return max(recs.values(), key=lambda r: r.num_reg_images())


def _summary(tag: str, rec, n_total: int) -> dict:
    s = {"registered": rec.num_reg_images(), "of": n_total, "points": rec.num_points3D(),
         "mean_reproj_px": round(rec.compute_mean_reprojection_error(), 3),
         "mean_track_length": round(rec.compute_mean_track_length(), 2)}
    print(f"[sfm] {tag}: {s}")
    return s


def run_sfm(export: Path, threads: int = -1) -> None:
    import pycolmap

    work = _work(export)
    extract_frames(export, work)
    images, db = work / "images", work / "database.db"
    n_total = sum(1 for _ in images.glob("*/*.jpg"))
    t0 = time.time()
    log = {}

    if not db.exists():
        ext = pycolmap.FeatureExtractionOptions()
        ext.sift.max_num_features = 8192
        ext.num_threads = threads
        reader = pycolmap.ImageReaderOptions()
        reader.camera_model = "OPENCV"
        pycolmap.extract_features(db, images, camera_mode=pycolmap.CameraMode.PER_FOLDER,
                                  reader_options=reader, extraction_options=ext, device=pycolmap.Device.cpu)
        print(f"[sfm] features: {(time.time() - t0) / 60:.1f} min")
        m = pycolmap.FeatureMatchingOptions()
        m.num_threads = threads
        m.guided_matching = True
        pycolmap.match_exhaustive(db, matching_options=m, device=pycolmap.Device.cpu)
        print(f"[sfm] exhaustive matching: {(time.time() - t0) / 60:.1f} min")

    opts = pycolmap.IncrementalPipelineOptions()
    opts.num_threads = threads
    opts.multiple_models = False
    opts.random_seed = 0

    # stage 1: every image on its own (no rig): measures the Left->Right transform
    out1 = work / "sparse_free"
    if not (out1 / "0" / "images.bin").exists():
        shutil.rmtree(out1, ignore_errors=True)
        out1.mkdir(parents=True)
        _largest(pycolmap.incremental_mapping(db, images, out1, opts))
    rec1 = pycolmap.Reconstruction(out1 / "0")
    log["free"] = _summary("unconstrained", rec1, n_total)
    print(f"[sfm] stage 1 done: {(time.time() - t0) / 60:.1f} min")

    # stage 2: Left/Right pairs as one rig (one shared transform, refined in bundle adjustment)
    out2 = work / "sparse_rig"
    if not (out2 / "0" / "images.bin").exists():
        shutil.rmtree(out2, ignore_errors=True)
        out2.mkdir(parents=True)
        cfg = pycolmap.RigConfig(cameras=[pycolmap.RigConfigCamera(ref_sensor=True, image_prefix="left/"),
                                          pycolmap.RigConfigCamera(image_prefix="right/")])
        with pycolmap.Database.open(db) as d:
            pycolmap.apply_rig_config([cfg], d, rec1)
        opts.ba_refine_sensor_from_rig = True
        _largest(pycolmap.incremental_mapping(db, images, out2, opts))
    rec2 = pycolmap.Reconstruction(out2 / "0")
    log["rig"] = _summary("rig", rec2, n_total)
    log["minutes"] = round((time.time() - t0) / 60, 1)
    (work / "sfm_log.json").write_text(json.dumps(log, indent=1))
    print(f"[sfm] done in {log['minutes']} min -> {out2 / '0'}")


# ---- 3. scene export --------------------------------------------------------------------------
def export_c2w(export: Path) -> dict[str, np.ndarray]:
    """{image name: 4x4 camera-to-world} of an export (its world frame, OpenCV axes)."""
    from reeftrack.render.novel_swim import _qvec_to_rotmat

    out = {}
    for line in (export / "sparse" / "0" / "images.txt").read_text().splitlines():
        tok = line.split()
        if len(tok) == 10 and not line.startswith("#") and tok[9].lower().endswith((".jpg", ".png")):
            R = _qvec_to_rotmat([float(v) for v in tok[1:5]])
            M = np.eye(4)
            M[:3, :3], M[:3, 3] = R.T, -R.T @ np.array([float(v) for v in tok[5:8]])
            out[tok[9]] = M
    return out


def umeyama(src: np.ndarray, dst: np.ndarray, with_scale: bool = True):
    """Least-squares similarity dst ~ s R src + t (Umeyama 1991)."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    S, D = src - mu_s, dst - mu_d
    U, sig, Vt = np.linalg.svd(D.T @ S / len(src))
    d = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        d[2, 2] = -1
    R = U @ d @ Vt
    s = float(np.trace(np.diag(sig) @ d) / S.var(0).sum()) if with_scale else 1.0
    return s, R, mu_d - s * R @ mu_s


def load_colmap(export: Path, baseline_m: float):
    """The rig reconstruction in metres: ({'left'|'right': {name: 4x4 c2w}}, camera per sensor,
    points (N, 3), colours (N, 3) uint8, point errors, rig info)."""
    import pycolmap

    rec = pycolmap.Reconstruction(_work(export) / "sparse_rig" / "0")
    rigs = list(rec.rigs.values())
    rig = max(rigs, key=lambda r: len(r.non_ref_sensors))
    (sensor, T), = rig.non_ref_sensors.items()
    b = float(np.linalg.norm(T.translation))
    s = baseline_m / b  # COLMAP's arbitrary unit -> metres
    rig_info = {"baseline_colmap_units": b, "scale_to_metres": s,
                "left_to_right_rotation_deg": float(np.degrees(np.arccos(np.clip((np.trace(T.rotation.matrix()) - 1) / 2, -1, 1)))),
                "baseline_dir_left_cam": (T.translation / b).round(4).tolist()}
    c2w = {k: {} for k in SENSORS}
    cams = {}
    for im in rec.images.values():
        if not im.has_pose:
            continue
        sensor_name, name = im.name.split("/", 1)
        E = np.eye(4)
        E[:3] = im.cam_from_world().matrix()
        M = np.linalg.inv(E)
        M[:3, 3] *= s
        c2w[sensor_name][name] = M
        cam = rec.cameras[im.camera_id]
        cams[sensor_name] = SimpleNamespace(params=np.array(cam.params, float), width=int(cam.width),
                                            height=int(cam.height))
    P = np.array([p.xyz for p in rec.points3D.values()]) * s
    C = np.array([p.color for p in rec.points3D.values()], np.uint8)
    err = np.array([p.error for p in rec.points3D.values()])
    return c2w, cams, P, C, err, rig_info


def _cv_K(cam) -> np.ndarray:
    """COLMAP camera -> OpenCV K (COLMAP puts pixel centres at +0.5, OpenCV at 0)."""
    fx, fy, cx, cy = cam.params[:4]
    return np.array([[fx, 0, cx - 0.5], [0, fy, cy - 0.5], [0, 0, 1.0]])


def export_scene(export: Path, baseline_m: float | None = None, jpeg_quality: int = 95) -> Path:
    import cv2

    from reeftrack.render.colmap_export import ColmapImage, write_colmap

    meta, kfs = _keyframes(export)
    run_yaml = REPO / meta["run"] / "run.yaml"
    if baseline_m is None:
        import yaml

        baseline_m = float(yaml.safe_load(run_yaml.read_text())["stereo"]["baseline_m"])
    work = _work(export)
    out = work.parent
    c2w, cams, P, C, err, rig_info = load_colmap(export, baseline_m)
    ours = export_c2w(export)
    left = c2w["left"]
    missing = [n for n, _ in kfs if n not in left]
    common = [n for n, _ in kfs if n in left]
    print(f"[export] COLMAP registered {len(common)}/{len(kfs)} left keyframes"
          + (f" (missing: {missing[:8]}{' ...' if len(missing) > 8 else ''})" if missing else ""))

    # COLMAP world -> Wat3R scene world: rotation + translation only (COLMAP's own metres kept)
    src = np.stack([left[n][:3, 3] for n in common])
    dst = np.stack([ours[n][:3, 3] for n in common])
    _, R, t = umeyama(src, dst, with_scale=False)
    s_sim, R_s, t_s = umeyama(src, dst)
    A = np.eye(4)
    A[:3, :3], A[:3, 3] = R, t
    aligned = {k: {n: A @ M for n, M in v.items()} for k, v in c2w.items()}  # COLMAP's own metres
    # the training scene itself is put on the Wat3R world with the similarity (scale too): renders do
    # not depend on scale, and camera paths drawn in the Wat3R world then pass the same reef spots
    sim = np.eye(4)
    sim[:3, :3], sim[:3, 3] = s_sim * R_s, t_s

    def to_scene(M):
        N = sim @ M
        N[:3, :3] /= s_sim
        return N
    rms = float(np.sqrt(np.mean(np.sum((np.stack([aligned["left"][n][:3, 3] for n in common]) - dst) ** 2, 1))))
    print(f"[export] baseline {rig_info['baseline_colmap_units']:.4f} COLMAP units = {baseline_m * 100:.1f} cm; "
          f"Wat3R/COLMAP scale {s_sim:.3f}; rigid fit RMS {rms * 100:.1f} cm")

    # images: COLMAP's lens model undistorts each left frame straight into the shared pinhole camera
    W, H = int(meta["width"]), int(meta["height"])
    K = np.array(meta["shared_intrinsics"], float)
    K_new = K.copy()
    K_new[:2, 2] -= 0.5
    cam = cams["left"]
    dist = np.array(cam.params[4:8], float)  # OPENCV: k1 k2 p1 p2
    mx, my = cv2.initUndistortRectifyMap(_cv_K(cam), dist, None, K_new, (W, H), cv2.CV_32FC1)
    w0, h0 = cam.width, cam.height
    blank = float(np.mean((mx < 0) | (my < 0) | (mx > w0 - 1) | (my > h0 - 1)))
    print(f"[export] COLMAP left camera: f {cam.params[0]:.1f}/{cam.params[1]:.1f} px, c ({cam.params[2]:.1f}, "
          f"{cam.params[3]:.1f}), k1 {dist[0]:+.4f} k2 {dist[1]:+.4f}; undistorted into the shared K "
          f"(f {K[0, 0]:.1f}): {blank * 100:.2f}% of pixels outside the frame")

    split = "interval" if not missing else "filename"
    test_names = {im["name"] for im in meta["images"] if im["test"]}
    img_dir = out / "images"
    shutil.rmtree(img_dir, ignore_errors=True)
    img_dir.mkdir(parents=True)
    images, names_out, test_out = [], {}, []
    for n in common:
        name = n if split == "interval" else f"{'eval' if n in test_names else 'train'}_{n}"
        img = cv2.imread(str(work / "images" / "left" / n))
        img = cv2.remap(img, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        cv2.imwrite(str(img_dir / name), img, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
        E = np.linalg.inv(to_scene(c2w["left"][n]))
        images.append(ColmapImage(0, name, E[:3, :3], E[:3, 3]))
        names_out[n] = name
        if n in test_names:
            test_out.append(name)
    images.sort(key=lambda im: im.name)
    for k, im in enumerate(images, start=1):
        im.image_id = k
    P_w = s_sim * P @ R_s.T + t_s
    write_colmap(out / "sparse" / "0", W, H, K, images, P_w, C)
    (out / "test_images.txt").write_text("\n".join(sorted(test_out)) + "\n")

    new_meta = {k: v for k, v in meta.items() if k not in ("images", "i2nerf")}
    new_meta.update({
        "recon": "colmap (SIFT + exhaustive matching + incremental SfM, Left+Right rig, metric from baseline)",
        "pose_source_export": str(export), "eval_mode": split, "n_images": len(images), "n_test": len(test_out),
        "n_points": int(len(P_w)), "colmap": {
            "left_camera": {"model": "OPENCV", "params": [round(float(v), 6) for v in cam.params]},
            "right_camera": {"model": "OPENCV", "params": [round(float(v), 6) for v in cams["right"].params]},
            "rig": rig_info, "baseline_m": baseline_m, "registered_left": len(common), "missing_left": missing,
            "registered_right": len(c2w["right"]), "undistort_blank_fraction": round(blank, 5),
            "to_wat3r_world": {"note": "scene = similarity (s R x + t) of COLMAP metres onto the Wat3R world",
                               "s": round(s_sim, 6), "R": R_s.round(8).tolist(), "t": t_s.round(6).tolist(),
                               "rigid_fit_rms_m": round(rms, 4), "wat3r_over_colmap_scale": round(s_sim, 4)},
            "points_mean_reproj_px": round(float(err.mean()), 3)},
        "images": [{**im, "name": names_out[im["name"]]} for im in meta["images"] if im["name"] in names_out],
    })
    (out / "export.json").write_text(json.dumps(new_meta, indent=1))
    # every COLMAP pose (both cameras) in the Wat3R world, for the pose comparison
    np.savez(work / "poses_in_wat3r_world.npz",
             **{f"{k}/{n}": M for k, v in aligned.items() for n, M in v.items()})
    for p in ("fish_pov", "novel_swim"):  # camera paths drawn in the Wat3R world render unchanged here
        if (export / p / f"{p}_path.json").exists():
            (out / p).mkdir(exist_ok=True)
            shutil.copy2(export / p / f"{p}_path.json", out / p / f"{p}_path.json")
    print(f"[export] {len(images)} images ({len(test_out)} held out, split '{split}'), "
          f"{len(P_w)} COLMAP points -> {out}")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("sfm")
    a.add_argument("export", type=Path)
    a.add_argument("--threads", type=int, default=-1)
    e = sub.add_parser("export")
    e.add_argument("export", type=Path)
    e.add_argument("--baseline-m", type=float, default=None, help="rig baseline (default: the run's run.yaml)")
    args = ap.parse_args(argv)
    if args.cmd == "sfm":
        run_sfm(args.export, args.threads)
    else:
        export_scene(args.export, args.baseline_m)


if __name__ == "__main__":
    main()
