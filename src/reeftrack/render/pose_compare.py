"""Camera-pose quality: Wat3R (learned, feed-forward) vs COLMAP (measured, SfM) on the same keyframes.

    python -m reeftrack.render.pose_compare data/render_exports/<scene>   # needs <scene>_colmap/ (colmap_sfm)
    -> data/render_exports/<scene>_colmap/pose_compare/{metrics.json, *.png}

There is no ground truth underwater, so the comparison has two kinds of measures, each borrowed from
how the field evaluates poses:

1. Agreement (how differently do the two methods place the cameras?), COLMAP as the reference, as
   in the feed-forward papers that use COLMAP as pseudo-ground truth (DUSt3R, VGGT, MASt3R-SfM):
   * ATE: absolute trajectory error, RMS camera-centre distance after the best similarity
     alignment (Umeyama), the standard SLAM metric (TUM RGB-D benchmark, DROID-SLAM). Reported for a
     rigid fit too: both maps claim to be in metres, so their scale ratio is itself a finding.
   * RPE: relative pose error between consecutive keyframes (drift per step; TUM benchmark).
   * RRA / RTA @ 5/15/30 deg and AUC@30 over all keyframe pairs: relative rotation error and angle
     between relative translation directions (the VGGT / PoseDiffusion / RelPose protocol).

2. Self-consistency (which poses fit the images better?), measured against data neither method was
   tuned on, so it is not biased towards COLMAP:
   * Epipolar (Sampson) error of raw SIFT matches: for a pair of images, the poses + intrinsics
     predict where a point in one image can appear in the other (its epipolar line). The Sampson
     distance (Hartley & Zisserman) of every ratio-test match, before any geometric filtering,
     shows how well each pose set explains the images; outliers hit both methods equally, so the
     inlier fraction at 1 / 2 / 4 px is the comparison (like the epipolar-precision curves in
     matching papers, e.g. SuperGlue / LoFTR evaluations). Each method uses its own camera model:
     Wat3R its per-frame pinhole intrinsics, COLMAP its intrinsics + lens distortion.
   * Rig consistency: the two GoPros are bolted together, so the true Left->Right transform is the
     same in every frame (7 cm baseline). Wat3R predicts both cameras independently in each frame
     (its baseline spread and Left/Right rotation jitter are pure pose noise, in physical units);
     COLMAP enforces one rig, refined by bundle adjustment.
   * Jitter: high-frequency wobble of the camera path (residual after smoothing over ~1 s). A diver
     moves smoothly; frame-to-frame wobble is mostly estimation noise.

3. Novel-view synthesis on held-out frames (PSNR / SSIM / LPIPS of a scene trained on each pose set),
   the pose-free protocol of ACE0 (Brachmann et al., ECCV 2024) and CF-3DGS (CVPR 2024): comes from
   the trained models (`compare`), not from this module.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from reeftrack.render.colmap_sfm import SENSORS, _keyframes, _work, umeyama

REPO = Path(__file__).resolve().parents[3]
BLUE, ORANGE = "#2a78c2", "#e0751f"   # Wat3R, COLMAP (colour-blind-safe pair)
LABELS = {"wat3r": "Wat3R (learned)", "colmap": "COLMAP (measured)"}


# ---- geometry ---------------------------------------------------------------------------------
def rot_angle_deg(R) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def fundamental(K1, M1, K2, M2):
    """F with x2^T F x1 = 0, from camera-to-world poses M (OpenCV axes)."""
    E1, E2 = np.linalg.inv(M1), np.linalg.inv(M2)
    R = E2[:3, :3] @ E1[:3, :3].T
    t = E2[:3, 3] - R @ E1[:3, 3]
    return np.linalg.inv(K2).T @ skew(t) @ R @ np.linalg.inv(K1)


def sampson(F, x1, x2):
    """Sampson distance (pixels) of correspondences x1 <-> x2 (N, 2)."""
    h1 = np.c_[x1, np.ones(len(x1))]
    h2 = np.c_[x2, np.ones(len(x2))]
    Fx1, Ftx2 = h1 @ F.T, h2 @ F
    num = np.sum(h2 * Fx1, 1) ** 2
    den = Fx1[:, 0] ** 2 + Fx1[:, 1] ** 2 + Ftx2[:, 0] ** 2 + Ftx2[:, 1] ** 2
    return np.sqrt(num / np.maximum(den, 1e-12))


# ---- inputs -----------------------------------------------------------------------------------
def load_wat3r(export: Path):
    """Wat3R poses + per-frame pinhole K (export pixels, before the shared-camera warp), both cameras."""
    from reeftrack.render.colmap_export import full_res_intrinsics

    meta, kfs = _keyframes(export)
    run = REPO / meta["run"]
    W, H = int(meta["width"]), int(meta["height"])
    out = {}
    for sensor, f in zip(SENSORS, ("cameras.npz", "cameras_right.npz")):
        cams = np.load(run / meta["recon"] / f)
        frames = cams["frames"].astype(int)
        assert [p for _, p in kfs] == frames.tolist(), "export and recon keyframes differ"
        H0, W0 = 1080, 1920
        S = np.diag([W / W0, H / H0, 1.0])
        d = {}
        for (name, _), K, E in zip(kfs, cams["intrinsic"], cams["extrinsic"]):
            M = np.eye(4)
            M[:3] = E
            d[name] = (S @ full_res_intrinsics(K, cams["image_hw"], (H0, W0)), np.linalg.inv(M))
        out[sensor] = d
    return out


def load_colmap_aligned(export: Path):
    """COLMAP poses in the Wat3R world (metres) + its cameras {sensor: (K, dist)}."""
    meta = json.loads((_work(export).parent / "export.json").read_text())
    z = np.load(_work(export) / "poses_in_wat3r_world.npz")
    poses = {s: {} for s in SENSORS}
    for k in z.files:
        s, n = k.split("/", 1)
        poses[s][n] = z[k]
    cams = {}
    for s in SENSORS:
        p = meta["colmap"][f"{s}_camera"]["params"]
        cams[s] = (np.array([[p[0], 0, p[2]], [0, p[1], p[3]], [0, 0, 1.0]]), np.array(p[4:8]))
    return poses, cams, meta


def undistort_px(x, K, dist):
    """Distorted COLMAP pixels -> ideal pinhole pixels of the same K (COLMAP +0.5 convention kept)."""
    import cv2

    Kc = K.copy()
    Kc[:2, 2] -= 0.5
    u = cv2.undistortPoints(x.reshape(-1, 1, 2).astype(np.float64) - 0.5, Kc, dist, P=Kc).reshape(-1, 2)
    return u + 0.5


# ---- 1. agreement -----------------------------------------------------------------------------
def agreement(wat, col, names):
    Cw = np.stack([wat[n][:3, 3] for n in names])
    Cc = np.stack([col[n][:3, 3] for n in names])
    s, R, t = umeyama(Cc, Cw)            # COLMAP -> Wat3R, similarity
    _, R1, t1 = umeyama(Cc, Cw, with_scale=False)
    Cc_s = s * Cc @ R.T + t
    ate = np.linalg.norm(Cc_s - Cw, axis=1)
    ate_rigid = np.linalg.norm(Cc @ R1.T + t1 - Cw, axis=1)
    rot_abs = [rot_angle_deg((R @ col[n][:3, :3]).T @ wat[n][:3, :3]) for n in names]
    # RPE between consecutive keyframes (translation after the similarity scale)
    rpe_t, rpe_r = [], []
    for a, b in zip(names[:-1], names[1:]):
        Dw = np.linalg.inv(wat[a]) @ wat[b]
        Dc = np.linalg.inv(col[a]) @ col[b]
        Dc[:3, 3] *= s
        E = np.linalg.inv(Dc) @ Dw
        rpe_t.append(np.linalg.norm(E[:3, 3]))
        rpe_r.append(rot_angle_deg(E[:3, :3]))
    # all pairs: relative rotation error, relative translation direction error (VGGT protocol)
    rra, rta = [], []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            Dw = np.linalg.inv(wat[names[i]]) @ wat[names[j]]
            Dc = np.linalg.inv(col[names[i]]) @ col[names[j]]
            rra.append(rot_angle_deg(Dc[:3, :3].T @ Dw[:3, :3]))
            a, b = Dw[:3, 3], Dc[:3, 3]
            rta.append(np.degrees(np.arccos(np.clip(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12), -1, 1))))
    rra, rta = np.array(rra), np.array(rta)
    err = np.maximum(rra, rta)
    th = np.arange(1, 31)
    auc = lambda e, T: float(np.mean([np.mean(e < x) for x in range(1, T + 1)]))  # noqa: E731
    path_len = float(np.sum(np.linalg.norm(np.diff(Cw, axis=0), axis=1)))
    return {
        "n_keyframes": len(names), "path_length_m": round(path_len, 3),
        "sim3_scale_wat3r_over_colmap": round(s, 4),
        "ate_rmse_cm": round(float(np.sqrt(np.mean(ate ** 2))) * 100, 2),
        "ate_max_cm": round(float(ate.max()) * 100, 2),
        "ate_rigid_rmse_cm": round(float(np.sqrt(np.mean(ate_rigid ** 2))) * 100, 2),
        "abs_rotation_median_deg": round(float(np.median(rot_abs)), 3),
        "abs_rotation_max_deg": round(float(np.max(rot_abs)), 3),
        "rpe_trans_median_cm": round(float(np.median(rpe_t)) * 100, 3),
        "rpe_rot_median_deg": round(float(np.median(rpe_r)), 3),
        **{f"RRA@{x}": round(float(np.mean(rra < x)) * 100, 1) for x in (5, 15, 30)},
        **{f"RTA@{x}": round(float(np.mean(rta < x)) * 100, 1) for x in (5, 15, 30)},
        **{f"AUC@{x}": round(auc(err, x) * 100, 1) for x in (5, 10, 30)},
    }, {"ate": ate, "rot_abs": np.array(rot_abs), "rpe_t": np.array(rpe_t), "rpe_r": np.array(rpe_r),
        "rra": rra, "rta": rta, "curve_th": th, "Cw": Cw, "Cc_s": Cc_s, "sim3": (s, R, t)}


# ---- 2a. epipolar error -----------------------------------------------------------------------
def epipolar(export: Path, wat, colp, colcams, max_gap: int = 12, min_matches: int = 30):
    """Sampson error of every raw (ratio-test) SIFT match, under each pose set."""
    import pycolmap

    db = pycolmap.Database.open(_work(export) / "database.db")
    imgs = {im.image_id: im.name for im in db.read_all_images()}
    kp = {i: db.read_keypoints(i)[:, :2] for i in imgs}
    order = {n: k for k, (n, _) in enumerate(_keyframes(export)[1])}
    res = {"wat3r": [], "colmap": []}
    per_pair = []
    for (i, j) in [(a, b) for a in imgs for b in imgs if a < b]:
        si, ni = imgs[i].split("/", 1)
        sj, nj = imgs[j].split("/", 1)
        if abs(order[ni] - order[nj]) > max_gap:
            continue
        if ni not in colp[si] or nj not in colp[sj]:
            continue
        m = db.read_matches(i, j)
        if len(m) < min_matches:
            continue
        x1, x2 = kp[i][m[:, 0]], kp[j][m[:, 1]]
        Kw1, Mw1 = wat[si][ni]
        Kw2, Mw2 = wat[sj][nj]
        ew = sampson(fundamental(Kw1, Mw1, Kw2, Mw2), x1, x2)
        Kc1, d1 = colcams[si]
        Kc2, d2 = colcams[sj]
        ec = sampson(fundamental(Kc1, colp[si][ni], Kc2, colp[sj][nj]),
                     undistort_px(x1, Kc1, d1), undistort_px(x2, Kc2, d2))
        res["wat3r"].append(ew)
        res["colmap"].append(ec)
        per_pair.append((imgs[i], imgs[j], len(m), float(np.mean(ew < 2)), float(np.mean(ec < 2))))
    db.close()
    out = {}
    for k in res:
        e = np.concatenate(res[k])
        res[k] = e
        out[k] = {"pairs": len(per_pair), "matches": int(len(e)), "median_px": round(float(np.median(e)), 3),
                  **{f"inliers<{t}px_%": round(float(np.mean(e < t)) * 100, 1) for t in (1, 2, 4)}}
    return out, res, per_pair


# ---- 2b. rig, 2c. jitter ----------------------------------------------------------------------
def rig_consistency(poses_by_sensor, names):
    b, rot, direction = [], [], []
    for n in names:
        L, R = poses_by_sensor["left"].get(n), poses_by_sensor["right"].get(n)
        if L is None or R is None:
            continue
        D = np.linalg.inv(L) @ R  # right camera in the left camera's frame
        b.append(np.linalg.norm(D[:3, 3]))
        rot.append(rot_angle_deg(D[:3, :3]))
        direction.append(D[:3, 3] / np.linalg.norm(D[:3, 3]))
    b, rot, direction = np.array(b), np.array(rot), np.array(direction)
    mean_dir = direction.mean(0) / np.linalg.norm(direction.mean(0))
    dir_dev = np.degrees(np.arccos(np.clip(direction @ mean_dir, -1, 1)))
    return {"pairs": len(b), "baseline_median_cm": round(float(np.median(b)) * 100, 2),
            "baseline_std_cm": round(float(np.std(b)) * 100, 2),
            "baseline_p5_p95_cm": [round(float(np.percentile(b, q)) * 100, 2) for q in (5, 95)],
            "lr_rotation_median_deg": round(float(np.median(rot)), 3),
            "lr_rotation_std_deg": round(float(np.std(rot)), 3),
            "baseline_direction_dev_median_deg": round(float(np.median(dir_dev)), 2)}, {"b": b, "rot": rot}


def jitter(poses, names, times, sigma_s: float = 0.5):
    """RMS residual of camera centres / viewing directions after Gaussian smoothing over time."""
    t = np.asarray(times)
    C = np.stack([poses[n][:3, 3] for n in names])
    Z = np.stack([poses[n][:3, 2] for n in names])
    w = np.exp(-0.5 * ((t[:, None] - t[None]) / sigma_s) ** 2)
    w /= w.sum(1, keepdims=True)
    rc = np.linalg.norm(C - w @ C, axis=1)
    Zs = w @ Z
    Zs /= np.linalg.norm(Zs, axis=1, keepdims=True)
    rz = np.degrees(np.arccos(np.clip(np.sum(Z * Zs, 1), -1, 1)))
    return {"position_rms_cm": round(float(np.sqrt(np.mean(rc ** 2))) * 100, 2),
            "view_direction_rms_deg": round(float(np.sqrt(np.mean(rz ** 2))), 3)}, {"rc": rc, "rz": rz}


# ---- point clouds -----------------------------------------------------------------------------
def cloud_agreement(export: Path, taus=(0.02, 0.05, 0.10)):
    """COLMAP's triangulated points vs Wat3R's dense reef surface, both in the Wat3R world.

    Tanks-and-Temples style distances at thresholds tau: "precision" = share of COLMAP points within
    tau of the Wat3R cloud; "coverage" = share of Wat3R points within tau of a COLMAP point (low by
    nature: COLMAP's cloud is sparse). Neither is ground truth: this is where the two disagree."""
    import open3d as o3d
    from scipy.spatial import cKDTree

    meta = json.loads((export / "export.json").read_text())
    pw = np.asarray(o3d.io.read_point_cloud(str(REPO / meta["run"] / meta["recon"] / "reef.ply")).points)
    pc, cc = [], []
    for line in (_work(export).parent / "sparse" / "0" / "points3D.txt").read_text().splitlines()[1:]:
        tok = line.split()
        pc.append([float(v) for v in tok[1:4]])
        cc.append([int(v) for v in tok[4:7]])
    pc, cc = np.array(pc), np.array(cc, np.uint8)
    d_cw = cKDTree(pw).query(pc)[0]
    d_wc = cKDTree(pc).query(pw)[0]
    res = {"wat3r_points": len(pw), "colmap_points": len(pc),
           "colmap_to_wat3r_median_cm": round(float(np.median(d_cw)) * 100, 2),
           **{f"colmap_within_{int(t * 100)}cm_%": round(float(np.mean(d_cw < t)) * 100, 1) for t in taus},
           **{f"wat3r_within_{int(t * 100)}cm_of_colmap_%": round(float(np.mean(d_wc < t)) * 100, 1) for t in taus}}
    return res, {"pw": pw, "pc": pc, "cc": cc, "d_cw": d_cw}


# ---- figures ----------------------------------------------------------------------------------
def figures(export: Path, metrics: dict, A: dict, clouds: dict | None = None) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = _work(export).parent / "pose_compare"
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.6})
    files = []
    Cw, Cc = A["Cw"], A["Cc_s"]
    t = A["times"] - A["times"][0]

    # 1. trajectories (evo-style): top-down and side view, aligned, with error connectors
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1.25, 1]})
    if clouds is not None:
        pw = clouds["pw"][np.random.default_rng(0).choice(len(clouds["pw"]), min(60000, len(clouds["pw"])), replace=False)]
        ax[0].scatter(pw[:, 0], pw[:, 1], s=0.2, c="#bbbbbb", alpha=0.35, lw=0, rasterized=True)
    for i in range(0, len(Cw), 3):
        ax[0].plot([Cw[i, 0], Cc[i, 0]], [Cw[i, 1], Cc[i, 1]], color="#d62728", lw=0.7, alpha=0.6)
    ax[0].plot(Cw[:, 0], Cw[:, 1], color=BLUE, lw=2, label=LABELS["wat3r"])
    ax[0].plot(Cc[:, 0], Cc[:, 1], color=ORANGE, lw=2, label=LABELS["colmap"])
    ax[0].scatter(*Cw[0, :2], s=40, c="k", zorder=5, label="start")
    ax[0].set_aspect("equal")
    ax[0].set_xlabel("x (m)")
    ax[0].set_ylabel("y (m)")
    ax[0].set_title("Camera path from above (red: same keyframe in both)")
    ax[0].legend(loc="best", frameon=False)
    ax[1].plot(t, Cw[:, 2], color=BLUE, lw=2, label=LABELS["wat3r"])
    ax[1].plot(t, Cc[:, 2], color=ORANGE, lw=2, label=LABELS["colmap"])
    ax[1].set_xlabel("time (s)")
    ax[1].set_ylabel("camera height above reef (m)")
    ax[1].set_title("Camera height over time")
    fig.tight_layout()
    files.append(out / "1_trajectories.png")
    fig.savefig(files[-1], dpi=150)
    plt.close(fig)

    # 2. per-keyframe differences over time
    ag = metrics["agreement_colmap_as_reference"]
    fig, ax = plt.subplots(3, 1, figsize=(11, 7.5), sharex=True)
    ax[0].plot(t, A["ate"] * 100, color="#444444", lw=1.4)
    ax[0].set_ylabel("position gap (cm)")
    ax[0].set_title(f"Where the two pose sets disagree: ATE RMSE {ag['ate_rmse_cm']} cm over a "
                    f"{ag['path_length_m']:.1f} m path, rotation median {ag['abs_rotation_median_deg']} deg")
    ax[1].plot(t, A["rot_abs"], color="#444444", lw=1.4)
    ax[1].set_ylabel("orientation gap (deg)")
    tm = 0.5 * (t[1:] + t[:-1])
    ax[2].plot(tm, A["rpe_t"] * 100, color="#444444", lw=1.2)
    ax[2].set_ylabel("step-to-step\nmotion gap (cm)")
    ax[2].set_xlabel("time (s)")
    fig.tight_layout()
    files.append(out / "2_disagreement_over_time.png")
    fig.savefig(files[-1], dpi=150)
    plt.close(fig)

    # 3. self-consistency: epipolar CDF, rig, jitter
    epi = metrics["epipolar_sampson_raw_matches"]
    rig = metrics["rig_consistency"]
    jit = metrics["jitter"]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
    x = np.linspace(0, 8, 200)
    for k, c, e in (("wat3r", BLUE, A["epi_w"]), ("colmap", ORANGE, A["epi_c"])):
        ax[0].plot(x, [np.mean(e < v) * 100 for v in x], color=c, lw=2,
                   label=f"{LABELS[k]}: {epi[k]['inliers<2px_%']}% < 2 px")
    ax[0].set_xlabel("epipolar (Sampson) error threshold (px)")
    ax[0].set_ylabel("% of raw SIFT matches within")
    ax[0].set_title(f"Do the poses explain the images?\n({epi['wat3r']['matches']:,} matches, "
                    f"{epi['wat3r']['pairs']:,} image pairs)")
    ax[0].legend(frameon=False, loc="lower right")
    ax[1].plot(t, A["rig_b_w"] * 100, color=BLUE, lw=1.4, label=f"{LABELS['wat3r']} (per frame)")
    ax[1].plot(t[: len(A["rig_b_c"])], A["rig_b_c"] * 100, color=ORANGE, lw=2, label=f"{LABELS['colmap']} (one rig)")
    ax[1].axhline(rig["truth"]["baseline_cm"], color="k", ls="--", lw=1, label="true baseline")
    ax[1].set_xlabel("time (s)")
    ax[1].set_ylabel("Left-Right camera distance (cm)")
    ax[1].set_title(f"Rig check: Wat3R baseline {rig['wat3r']['baseline_median_cm']} "
                    f"± {rig['wat3r']['baseline_std_cm']} cm,\nL-R rotation jitter "
                    f"{rig['wat3r']['lr_rotation_std_deg']} deg (a rigid rig: 0)")
    ax[1].legend(frameon=False, fontsize=8)
    names = [LABELS["wat3r"], LABELS["colmap"]]
    vals = [jit["wat3r"]["position_rms_cm"], jit["colmap"]["position_rms_cm"]]
    vals2 = [jit["wat3r"]["view_direction_rms_deg"], jit["colmap"]["view_direction_rms_deg"]]
    xb = np.arange(2)
    b1 = ax[2].bar(xb - 0.18, vals, 0.34, color=[BLUE, ORANGE])
    ax2 = ax[2].twinx()
    b2 = ax2.bar(xb + 0.18, vals2, 0.34, color=[BLUE, ORANGE], alpha=0.45, hatch="//")
    ax[2].bar_label(b1, fmt="%.2f cm", fontsize=8)
    ax2.bar_label(b2, fmt="%.2f°", fontsize=8)
    ax[2].set_xticks(xb, names)
    ax[2].set_ylabel("position wobble (cm, solid)")
    ax2.set_ylabel("view-direction wobble (deg, hatched)")
    ax2.spines["top"].set_visible(False)
    ax[2].set_title("Path jitter (residual after 0.5 s smoothing)")
    fig.tight_layout()
    files.append(out / "3_self_consistency.png")
    fig.savefig(files[-1], dpi=150)
    plt.close(fig)

    # 4. pairwise relative-pose agreement curves (VGGT / PoseDiffusion style)
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    th = np.linspace(0, 30, 121)
    ax.plot(th, [np.mean(A["rra"] < v) * 100 for v in th], color="#444444", lw=2, label="relative rotation (RRA)")
    ax.plot(th, [np.mean(A["rta"] < v) * 100 for v in th], color="#444444", lw=2, ls="--",
            label="relative translation direction (RTA)")
    ax.set_xlabel("angular threshold (deg)")
    ax.set_ylabel("% of keyframe pairs where Wat3R\nagrees with COLMAP within")
    ax.set_title(f"Pairwise agreement: AUC@30 = {ag['AUC@30']}%")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    files.append(out / "4_pair_agreement.png")
    fig.savefig(files[-1], dpi=150)
    plt.close(fig)

    # 5. point clouds
    if clouds is not None:
        ca = metrics["cloud_agreement"]
        fig, ax = plt.subplots(1, 3, figsize=(16, 5), gridspec_kw={"width_ratios": [1, 1, 0.7]})
        rng = np.random.default_rng(0)
        pw = clouds["pw"][rng.choice(len(clouds["pw"]), min(150000, len(clouds["pw"])), replace=False)]
        ax[0].scatter(pw[:, 0], pw[:, 1], s=0.15, c="#555555", alpha=0.5, lw=0, rasterized=True)
        ax[0].set_title(f"Wat3R dense depth cloud ({ca['wat3r_points']:,} pts)")
        pc, d = clouds["pc"], clouds["d_cw"]
        sc = ax[1].scatter(pc[:, 0], pc[:, 1], s=0.6, c=np.clip(d * 100, 0, 20), cmap="viridis", lw=0, rasterized=True)
        ax[1].set_title(f"COLMAP points ({ca['colmap_points']:,}), colour = distance to Wat3R surface")
        fig.colorbar(sc, ax=ax[1], label="cm (clipped at 20)", shrink=0.8)
        for a in ax[:2]:
            a.set_aspect("equal")
            a.set_xlabel("x (m)")
            a.set_ylabel("y (m)")
            a.set_xlim(pw[:, 0].min(), pw[:, 0].max())
            a.set_ylim(pw[:, 1].min(), pw[:, 1].max())
        ax[2].hist(np.clip(d * 100, 0, 30), bins=60, color=ORANGE)
        ax[2].set_xlabel("COLMAP point -> nearest Wat3R point (cm)")
        ax[2].set_ylabel("points")
        ax[2].set_title(f"median {ca['colmap_to_wat3r_median_cm']} cm; "
                        f"{ca['colmap_within_5cm_%']}% within 5 cm")
        fig.tight_layout()
        files.append(out / "5_point_clouds.png")
        fig.savefig(files[-1], dpi=150)
        plt.close(fig)
    return files


# ---- 3. trained models: held-out views, fish POV, learned 3D ----------------------------------
def _gaussians_world(path: Path, min_opacity: float = 0.5):
    """Gaussian centres of a trained model, back in the export's world frame (metres)."""
    z = np.load(path)
    keep = z["opacity"] >= min_opacity
    T, s = z["transform"], float(z["scale"])
    P = (z["means"][keep] / s - T[:3, 3]) @ T[:3, :3]  # x_ns = s (R x + t)  ->  x = R^T (x_ns / s - t)
    return P, z["rgb"][keep].astype(np.float32)


def _height_map(P, lo, hi, cell):
    nx, ny = np.ceil((hi - lo) / cell).astype(int)
    ij = np.floor((P[:, :2] - lo) / cell).astype(int)
    ok = (ij >= 0).all(1) & (ij[:, 0] < nx) & (ij[:, 1] < ny)
    grid = np.full((ny, nx), np.nan)
    import pandas as pd

    df = pd.DataFrame({"i": ij[ok, 0], "j": ij[ok, 1], "z": P[ok, 2]}).groupby(["j", "i"]).z.median()
    grid[df.index.get_level_values(0), df.index.get_level_values(1)] = df.values
    return grid


def trained(export: Path, wat_dir: Path, col_dir: Path) -> dict:
    """Held-out view metrics + side-by-sides, fish-POV side-by-side video, learned-geometry comparison."""
    import cv2
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.spatial import cKDTree

    from reeftrack.render.compare import _labelled, psnr, ssim

    cexp = _work(export).parent
    out = cexp / "pose_compare"
    (out / "heldout").mkdir(parents=True, exist_ok=True)
    meta_c = json.loads((cexp / "export.json").read_text())
    tests = [im for im in meta_c["images"] if im["test"]]
    rows, tiles = [], []
    for im in tests:
        nc = im["name"]
        nw = nc.removeprefix("eval_").removeprefix("train_")  # COLMAP export names = Wat3R names (+ split prefix)
        rw = wat_dir / "renders" / "test" / "rgb" / (Path(nw).stem + ".png")
        rc = col_dir / "renders" / "test" / "rgb" / (Path(nc).stem + ".png")
        if not (rw.exists() and rc.exists()):
            continue
        rd = lambda p: cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)  # noqa: E731
        gw, gc = rd(export / "images" / nw), rd(cexp / "images" / nc)
        aw, ac = rd(rw), rd(rc)
        r = {"image": nw, "time_s": im["time_s"], "psnr_wat3r": psnr(aw, gw), "psnr_colmap": psnr(ac, gc),
             "ssim_wat3r": ssim(aw, gw), "ssim_colmap": ssim(ac, gc)}
        rows.append(r)
        err = lambda a, g: cv2.applyColorMap(np.clip(np.abs(a.astype(int) - g).mean(2) * 4, 0, 255).astype(np.uint8),  # noqa: E731
                                             cv2.COLORMAP_INFERNO)[..., ::-1]
        top = np.hstack([_labelled(gw, "real frame"), _labelled(aw, f"Wat3R poses  {r['psnr_wat3r']:.2f} dB"),
                         _labelled(ac, f"COLMAP poses  {r['psnr_colmap']:.2f} dB")])
        bot = np.hstack([_labelled(gc, "real (COLMAP lens model)"), _labelled(err(aw, gw), "Wat3R |error| x4"),
                         _labelled(err(ac, gc), "COLMAP |error| x4")])
        tile = np.vstack([top, bot])
        cv2.imwrite(str(out / "heldout" / f"{Path(nw).stem}.jpg"), tile[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
        tiles.append(tile)
    res = {"heldout_frames": len(rows)}
    if rows:
        for k in ("psnr", "ssim"):
            for m in ("wat3r", "colmap"):
                res[f"{k}_{m}_mean"] = round(float(np.mean([r[f"{k}_{m}"] for r in rows])), 4)
        d = np.array([r["psnr_colmap"] - r["psnr_wat3r"] for r in rows])
        res["psnr_colmap_minus_wat3r"] = {"mean": round(float(d.mean()), 3), "frames_colmap_better": int((d > 0).sum())}
        for m, dd in (("wat3r", wat_dir), ("colmap", col_dir)):
            if (dd / "metrics.json").exists():
                res[f"ns_eval_{m}"] = {k: round(v, 4) for k, v in json.loads((dd / "metrics.json").read_text())["results"].items()
                                       if k in ("psnr", "ssim", "lpips")}
        (out / "heldout_metrics.json").write_text(json.dumps(rows, indent=1))
        pick = np.linspace(0, len(tiles) - 1, min(4, len(tiles))).round().astype(int)
        sheet = np.vstack([tiles[i] for i in pick])
        sheet = cv2.resize(sheet, (sheet.shape[1] // 2, sheet.shape[0] // 2), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(out / "6_heldout_sheet.jpg"), sheet[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])
        fig, ax = plt.subplots(figsize=(10, 3.6))
        t = [r["time_s"] - rows[0]["time_s"] for r in rows]
        ax.plot(t, [r["psnr_wat3r"] for r in rows], "o-", color=BLUE, lw=1.6, ms=5, label=LABELS["wat3r"])
        ax.plot(t, [r["psnr_colmap"] for r in rows], "s-", color=ORANGE, lw=1.6, ms=5, label=LABELS["colmap"])
        ax.set_xlabel("time of held-out frame (s)")
        ax.set_ylabel("PSNR vs real frame (dB)")
        ax.set_title(f"Held-out frames: mean {res['psnr_wat3r_mean']:.2f} dB (Wat3R) vs "
                     f"{res['psnr_colmap_mean']:.2f} dB (COLMAP); COLMAP better on "
                     f"{res['psnr_colmap_minus_wat3r']['frames_colmap_better']}/{len(rows)}")
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(out / "7_heldout_psnr.png", dpi=150)
        plt.close(fig)

    # fish-POV: side by side video
    def _pov_frames(d: Path):
        """The fish-POV render as RGB frames: the PNG folder if it came back, else the mp4."""
        pngs = sorted((d / "fish_pov" / "rgb").glob("*.png"))
        if pngs:
            return (cv2.imread(str(f))[..., ::-1] for f in pngs)
        v = next((q for q in (d / "fish_pov" / "fish_pov_rgb.mp4", d / "fish_pov_rgb.mp4") if q.exists()), None)
        if v is None:
            return None

        def gen():
            cap = cv2.VideoCapture(str(v))
            while True:
                ok, f = cap.read()
                if not ok:
                    return
                yield f[..., ::-1]
        return gen()

    fw, fc = _pov_frames(wat_dir), _pov_frames(col_dir)
    frames = []
    if fw is not None and fc is not None:
        frames = [np.hstack([_labelled(a, "Wat3R poses (learned)"), _labelled(b, "COLMAP poses (measured)")])
                  for a, b in zip(fw, fc)]
    if frames:
        import subprocess

        h, w = frames[0].shape[:2]
        p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                              "-s", f"{w}x{h}", "-r", "30", "-i", "-", "-c:v", "libx264", "-crf", "20",
                              "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out / "8_fish_pov_side_by_side.mp4")],
                             stdin=subprocess.PIPE)
        for f in frames:
            p.stdin.write(np.ascontiguousarray(f).tobytes())
        p.stdin.close()
        p.wait()
        pick = np.linspace(0, len(frames) - 1, 5).round().astype(int)
        sheet = np.vstack([frames[i] for i in pick])
        sheet = cv2.resize(sheet, (sheet.shape[1] // 2, sheet.shape[0] // 2), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(out / "8_fish_pov_sheet.jpg"), sheet[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])
        res["fish_pov_frames"] = len(frames)

    # learned geometry: the Gaussians each model ended up with
    gw, gc = wat_dir / "gaussians.npz", col_dir / "gaussians.npz"
    if gw.exists() and gc.exists():
        Pw, _ = _gaussians_world(gw)
        Pc, _ = _gaussians_world(gc)
        dwc, dcw = cKDTree(Pc).query(Pw)[0], cKDTree(Pw).query(Pc)[0]
        g = {"wat3r_gaussians": len(Pw), "colmap_gaussians": len(Pc),
             "chamfer_cm": round(float(dwc.mean() + dcw.mean()) / 2 * 100, 2)}
        for tau in (0.02, 0.05):
            p, r = np.mean(dcw < tau), np.mean(dwc < tau)
            g[f"agreement_F@{int(tau * 100)}cm_%"] = round(float(2 * p * r / max(p + r, 1e-9)) * 100, 1)
        res["learned_geometry"] = g
        lo = np.percentile(np.r_[Pw[:, :2], Pc[:, :2]], 1, axis=0)
        hi = np.percentile(np.r_[Pw[:, :2], Pc[:, :2]], 99, axis=0)
        hw, hc = _height_map(Pw, lo, hi, 0.05), _height_map(Pc, lo, hi, 0.05)
        fig, ax = plt.subplots(1, 3, figsize=(17, 5))
        vmin, vmax = np.nanpercentile(np.r_[hw.ravel(), hc.ravel()], [2, 98])
        ext = [lo[0], hi[0], lo[1], hi[1]]
        for a, h, k in ((ax[0], hw, "wat3r"), (ax[1], hc, "colmap")):
            im = a.imshow(h, origin="lower", extent=ext, cmap="viridis", vmin=vmin, vmax=vmax)
            a.set_title(f"Reef height learned with {LABELS[k]} poses")
            fig.colorbar(im, ax=a, label="height (m)", shrink=0.8)
        dh = (hc - hw) * 100
        lim = np.nanpercentile(np.abs(dh), 95)
        im = ax[2].imshow(dh, origin="lower", extent=ext, cmap="RdBu_r", vmin=-lim, vmax=lim)
        ax[2].set_title(f"Difference COLMAP - Wat3R (cm); F@5cm {g['agreement_F@5cm_%']}%")
        fig.colorbar(im, ax=ax[2], label="cm", shrink=0.8)
        for a in ax:
            a.set_xlabel("x (m)")
            a.set_ylabel("y (m)")
            a.grid(False)
        fig.tight_layout()
        fig.savefig(out / "9_learned_geometry.png", dpi=150)
        plt.close(fig)
    m = json.loads((out / "metrics.json").read_text()) if (out / "metrics.json").exists() else {}
    m["trained_models"] = res
    (out / "metrics.json").write_text(json.dumps(m, indent=1))
    print(json.dumps(res, indent=1))
    return res


# ---- main -------------------------------------------------------------------------------------
def compare(export: Path) -> dict:
    meta, kfs = _keyframes(export)
    times = {im["name"]: im["time_s"] for im in meta["images"]}
    wat = load_wat3r(export)
    colp, colcams, cmeta = load_colmap_aligned(export)
    wat_pose = {s: {n: v[1] for n, v in wat[s].items()} for s in SENSORS}
    names = [n for n, _ in kfs if n in colp["left"]]
    out_dir = _work(export).parent / "pose_compare"
    out_dir.mkdir(exist_ok=True)

    agree, A = agreement(wat_pose["left"], colp["left"], names)
    epi, E, per_pair = epipolar(export, wat, colp, colcams)
    rig_w, Rw = rig_consistency(wat_pose, names)
    rig_c, Rc = rig_consistency(colp, names)
    jit = {k: jitter(p, names, [times[n] for n in names])
           for k, p in (("wat3r", wat_pose["left"]), ("colmap", colp["left"]))}
    metrics = {
        "scene": export.name, "keyframes": len(kfs), "colmap_registered_left": len(names),
        "colmap_registered_right": len(colp["right"]),
        "colmap_sfm": json.loads((_work(export) / "sfm_log.json").read_text()) if (_work(export) / "sfm_log.json").exists() else {},
        "colmap_rig": cmeta["colmap"]["rig"],
        "agreement_colmap_as_reference": agree,
        "epipolar_sampson_raw_matches": epi,
        "rig_consistency": {"wat3r": rig_w, "colmap": rig_c, "truth": {"baseline_cm": cmeta["colmap"]["baseline_m"] * 100}},
        "jitter": {k: v[0] for k, v in jit.items()},
    }
    cloud_m, clouds = cloud_agreement(export)
    metrics["cloud_agreement"] = cloud_m
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=1))
    arrays = dict(ate=A["ate"], rot_abs=A["rot_abs"], rpe_t=A["rpe_t"], rpe_r=A["rpe_r"],
                  rra=A["rra"], rta=A["rta"], Cw=A["Cw"], Cc_s=A["Cc_s"], epi_w=E["wat3r"], epi_c=E["colmap"],
                  rig_b_w=Rw["b"], rig_rot_w=Rw["rot"], rig_b_c=Rc["b"], rig_rot_c=Rc["rot"],
                  jit_rc_w=jit["wat3r"][1]["rc"], jit_rc_c=jit["colmap"][1]["rc"],
                  times=np.array([times[n] for n in names]))
    np.savez(out_dir / "arrays.npz", **arrays)
    (out_dir / "epipolar_pairs.json").write_text(json.dumps(per_pair))
    files = figures(export, metrics, arrays, clouds)
    print(json.dumps(metrics, indent=1))
    print("figures:", *files, sep="\n  ")
    return metrics


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("export", type=Path)
    ap.add_argument("--trained", nargs=2, type=Path, metavar=("WAT3R_MODEL_DIR", "COLMAP_MODEL_DIR"),
                    help="also compare the trained WaterSplatting models (data/render_results/watersplatting/<model>)")
    a = ap.parse_args(argv)
    compare(a.export)
    if a.trained:
        trained(a.export, *a.trained)


if __name__ == "__main__":
    main()
