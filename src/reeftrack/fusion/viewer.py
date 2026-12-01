"""3D outputs for humans: a self-contained HTML viewer and a combined PLY.

* fusion/scene.html  open in any browser (works offline, shareable): reef points in true
                     colour, fish path as a line coloured by time (colour-blind-safe blue ->
                     yellow), camera (diver) path in grey.
* fusion/scene.ply   reef + fish path as bright points, for MeshLab / CloudCompare.
"""

from __future__ import annotations

import webbrowser

import numpy as np

from reeftrack.recon.geometry import camera_center

MAX_HTML_POINTS = 150_000

# Fish path colour over time: light blue -> pale blue -> yellow. Blue-yellow is the contrast that
# survives red-green colour blindness, and lightness rises steadily under normal vision and simulated
# deuteranopia, protanopia and tritanopia, so the time order reads for colour-blind viewers too.
# (Plasma, the previous scale, went near-black at the start and its orange/pink matched the reef
# for deuteranopes.) Together with REEF_DIM the line stands out from every reef we have (OKLab
# dE >= 24 for 90% of reef points; 17 under tritanopia), and by dE >= 44 from the background.
TIME_COLOURS = [[0.0, "#4a85ff"], [0.25, "#7fa8ff"], [0.5, "#b9cbff"], [0.75, "#f5df7a"], [1.0, "#fff36b"]]
REEF_DIM = 0.5  # with a fish path: reef colours pulled halfway to the background, so the path pops
BACKGROUND = (8, 30, 40)


def _with_breaks(rows, values):
    """x, y, z and per-vertex values with None between rows that aren't consecutive frames of one
    segment, so a line drawn through them never bridges a gap in the tracking."""
    x, y, z, v = [], [], [], []
    for i, r in enumerate(rows):
        if i and (r["proxy_frame"] != rows[i - 1]["proxy_frame"] + 1 or r["segment_id"] != rows[i - 1]["segment_id"]):
            x.append(None), y.append(None), z.append(None), v.append(v[-1])  # value: plotly needs one
        x.append(r["x"]), y.append(r["y"]), z.append(r["z"]), v.append(values[i])
    return x, y, z, v


def _load_reef(run):
    import open3d as o3d

    pcd = o3d.io.read_point_cloud(str(run.recon_dir / "reef.ply"))
    return np.asarray(pcd.points), np.asarray(pcd.colors)


def write_scene(run, rows: list[dict], html_path=None, write_ply: bool = True) -> None:
    import open3d as o3d
    import plotly.graph_objects as go

    P, C = _load_reef(run)
    cams = np.load(run.recon_dir / "cameras.npz")
    centres = np.stack([camera_center(E) for E in cams["extrinsic"]])
    fmap = run.frame_map()

    sel = np.random.default_rng(0).choice(len(P), min(len(P), MAX_HTML_POINTS), replace=False)
    shown = C[sel] * 255
    if rows:  # context only: dim the reef so the fish path stands out (true colours stay in the PLY)
        bg = np.array(BACKGROUND, float)
        shown = bg + REEF_DIM * (shown - bg)
    rgb = [f"rgb({r},{g},{b})" for r, g, b in shown.astype(int)]
    traces = [
        go.Scatter3d(x=P[sel, 0], y=P[sel, 1], z=P[sel, 2], mode="markers", name="reef",
                     marker=dict(size=1.5, color=rgb), hoverinfo="skip"),
        go.Scatter3d(x=centres[:, 0], y=centres[:, 1], z=centres[:, 2], mode="lines", name="camera (diver)",
                     line=dict(color="grey", width=3)),
    ]
    rows = sorted(rows, key=lambda r: r["proxy_frame"])
    tracked = [r for r in rows if r["kind"] != "gap_interp"]
    if tracked:
        T = np.array([[r["x"], r["y"], r["z"]] for r in tracked])
        t = fmap.time_s(np.array([r["proxy_frame"] for r in tracked]))
        x, y, z, c = _with_breaks(tracked, t.tolist())
        text = _with_breaks(tracked, [f"{tt:.1f} s | frame {fmap.to_source(r['proxy_frame'])} | seg {r['segment_id']} | "
                                      f"{r['kind']}" for tt, r in zip(t, tracked)])[3]
        traces.append(go.Scatter3d(
            x=x, y=y, z=z, mode="lines", name="fish", text=text, hoverinfo="text",
            line=dict(color=c, colorscale=TIME_COLOURS, cmin=float(t.min()), cmax=float(t.max()), width=10,
                      colorbar=dict(title="video time (s)", thickness=14))))
    gaps = [r for r in rows if r["kind"] == "gap_interp"]
    if gaps:  # short gaps filled by interpolation: thin dashed line, so they read as guessed
        x, y, z, _ = _with_breaks(gaps, [0] * len(gaps))
        traces.append(go.Scatter3d(x=x, y=y, z=z, mode="lines", name="fish (gap, interpolated)", hoverinfo="skip",
                                   line=dict(color="rgba(255,255,255,0.75)", width=3, dash="dash")))
    fig = go.Figure(traces)
    fig.update_layout(scene=dict(aspectmode="data", bgcolor="rgb({},{},{})".format(*BACKGROUND), xaxis_title="x", yaxis_title="y",
                                 zaxis_title="z (up)"),
                      paper_bgcolor="rgb(8,30,40)", font_color="white", margin=dict(l=0, r=0, t=30, b=0),
                      title=f"{run.root.name}: reef" + (" + focal fish trajectory" if rows else ""))
    fig.write_html(html_path or run.fusion_dir / "scene.html", include_plotlyjs=True)
    if not write_ply:
        return

    # combined PLY: reef + fish path in red (time-ordered)
    pcd = o3d.geometry.PointCloud()
    if tracked:
        pts = np.vstack([P, T])
        cols = np.vstack([C, np.tile([1.0, 0.1, 0.1], (len(T), 1))])
    else:
        pts, cols = P, C
    pcd.points = o3d.utility.Vector3dVector(pts)
    pcd.colors = o3d.utility.Vector3dVector(cols)
    o3d.io.write_point_cloud(str(run.fusion_dir / "scene.ply"), pcd)


def rebuild_scene(run) -> None:
    """Re-draw fusion/scene.html (and scene.ply) from the saved trajectory.csv: no fusion re-run."""
    import csv

    traj = run.fusion_dir / "trajectory.csv"
    if not traj.exists():
        raise SystemExit(f"no {traj.relative_to(run.root)} yet (run `reeftrack fuse` first)")
    with open(traj) as fh:
        rows = [{"proxy_frame": int(r["proxy_frame"]), "segment_id": int(r["segment_id"]), "kind": r["kind"],
                 "x": float(r["x"]), "y": float(r["y"]), "z": float(r["z"])} for r in csv.DictReader(fh)]
    write_scene(run, rows)


def _open_in_browser(html) -> None:
    """Open a page in the default browser, in front. Python's webbrowser on macOS can hand the page to
    a browser window in the background (looks like nothing happened), so use macOS `open` there."""
    import subprocess
    import sys

    print(f"opening {html.resolve()}")
    if sys.platform == "darwin" and subprocess.run(["open", str(html.resolve())]).returncode == 0:
        return
    if not webbrowser.open(html.resolve().as_uri()):
        print("could not open a browser: open the file above yourself")


def open_scene(run, native: bool = False) -> None:
    if not native:
        html = run.fusion_dir / "scene.html"
        if not html.exists():  # no fusion yet: show the reef-only preview
            html = run.recon_dir / "reef.html"
        if not html.exists():
            other = [d.name for d in sorted(run.root.glob("recon*")) if (d / "reef.html").exists()]
            raise SystemExit(f"nothing to show in {run.recon_dir.name}/ yet"
                             + (f"; try --recon {other[0]}" if other else " (run `reeftrack reconstruct` first)"))
        _open_in_browser(html)
        return
    import csv

    import open3d as o3d

    geoms = [o3d.io.read_point_cloud(str(run.recon_dir / "reef.ply"))]
    traj = run.fusion_dir / "trajectory.csv"
    with open(traj) if traj.exists() else open("/dev/null") as fh:
        T = np.array([[float(r["x"]), float(r["y"]), float(r["z"])] for r in csv.DictReader(fh)
                      if r["kind"] != "gap_interp"])
    if len(T) > 1:
        ls = o3d.geometry.LineSet(o3d.utility.Vector3dVector(T),
                                  o3d.utility.Vector2iVector(np.c_[np.arange(len(T) - 1), np.arange(1, len(T))]))
        ls.paint_uniform_color([1, 0.1, 0.1])
        geoms.append(ls)
    o3d.visualization.draw_geometries(geoms, window_name=run.root.name)


def equal_density(clouds, max_points: int = 120_000) -> tuple[list, float]:
    """Downsample several clouds on the *same* metric voxel grid, so displays are comparable.

    A fixed point budget per cloud would show a denser cloud more sparsely (grainier),
    which made the stereo cloud look worse than it is.
    """
    v = 0.004
    while True:
        out = [c.voxel_down_sample(v) for c in clouds]
        if max(len(o.points) for o in out) <= max_points:
            return out, v
        v *= 1.25


def _scene_traces(pcd, cams, traj, name, colour):
    import plotly.graph_objects as go

    P, C = np.asarray(pcd.points), np.asarray(pcd.colors)
    rgb = [f"rgb({r},{g},{b})" for r, g, b in (C * 255).astype(int)]
    tr = [go.Scatter3d(x=P[:, 0], y=P[:, 1], z=P[:, 2], mode="markers", marker=dict(size=1.6, color=rgb),
                       name=f"{name} reef", hoverinfo="skip", showlegend=False),
          go.Scatter3d(x=cams[:, 0], y=cams[:, 1], z=cams[:, 2], mode="lines", line=dict(color="grey", width=3),
                       name=f"{name} camera")]
    if traj is not None:
        tr.append(go.Scatter3d(x=traj[:, 0], y=traj[:, 1], z=traj[:, 2], mode="lines", line=dict(color=colour, width=5),
                               name=f"{name} fish"))
    return tr


def write_compare_html(path, title, pm, ps, cams_m, cams_s, t_centres, ratios, traj, report) -> None:
    """Side-by-side mono (aligned, metres) vs stereo 3D scenes + mono scale-drift curve."""
    import json as _json

    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    fig = make_subplots(rows=2, cols=2, specs=[[{"type": "scene"}, {"type": "scene"}], [{"type": "xy", "colspan": 2}, None]],
                        row_heights=[0.72, 0.28], vertical_spacing=0.06,
                        subplot_titles=("Mono (Wat3R, Left only) - aligned & scaled to metres",
                                        "Stereo (Wat3R, Left+Right, 7 cm baseline) - metres",
                                        "Mono scale drift: local / global scale (1.0 = no drift)"))
    (pm, ps), voxel = equal_density([pm, ps])
    report = {**report, "display_voxel_cm": round(100 * voxel, 2)}
    for t in _scene_traces(pm, cams_m, traj.get("mono"), "mono", "#3b82f6"):
        fig.add_trace(t, row=1, col=1)
    for t in _scene_traces(ps, cams_s, traj.get("stereo"), "stereo", "#f97316"):
        fig.add_trace(t, row=1, col=2)
    fig.add_trace(go.Scatter(x=t_centres, y=ratios, mode="lines+markers", line=dict(color="#3b82f6"), name="mono scale ratio"),
                  row=2, col=1)
    if len(t_centres):  # reference line (add_hline is unsupported next to 3D subplots)
        fig.add_trace(go.Scatter(x=[t_centres[0], t_centres[-1]], y=[1.0, 1.0], mode="lines",
                                 line=dict(color="#f97316", dash="dash"), name="no drift"), row=2, col=1)
    fig.update_xaxes(title_text="time in source video (s)", row=2, col=1)
    scene = dict(aspectmode="data", bgcolor="rgb(8,30,40)", xaxis_title="x (m)", yaxis_title="y (m)", zaxis_title="z up (m)")
    cam = dict(eye=dict(x=1.3, y=-1.3, z=0.9))  # same initial viewpoint for both panels
    fig.update_layout(scene={**scene, "camera": cam}, scene2={**scene, "camera": cam}, paper_bgcolor="rgb(8,30,40)", plot_bgcolor="rgb(15,40,52)",
                      font_color="white", height=1000, title=f"{title}: mono vs stereo",
                      margin=dict(l=10, r=10, t=70, b=10))
    html = fig.to_html(include_plotlyjs=True, full_html=True)
    summary = _json.dumps(report, indent=1).replace("<", "&lt;")
    html = html.replace("</body>", f"<pre style='color:#dde6ea;background:#0f1a21;padding:16px;font-size:13px'>{summary}</pre></body>")
    path.write_text(html)
