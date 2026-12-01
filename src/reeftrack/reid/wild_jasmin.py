"""Re-ID crops of the wild fish, in the same layout as the aquarium datasets on JASMIN.

    reeftrack reid-wild-jasmin <annotations tracker.xlsx> --out data/reid_datasets/<name>

Per individual (tracker rows annotated for occlusions):

1. Unobstructed stretches: footage with no "Out of view" / "Sheltering" annotation (latest
   behaviour CSVs), consecutive GoPro chapters joined; taken **longest first**.
2. RT-DETR triggerfish detector on every `stride`-th frame of the compressed video (scores cached).
   A frame is a candidate when it has **exactly one** detection: with two or more, the box may be
   another fish, so those frames are never used.
3. The most confident candidates, at least `min_gap_s` apart. If the longest stretch gives fewer
   than `n_per_fish`, the next-longest is added, and so on.
4. Fish that still have fewer than `min_per_fish` images are left out (not everyone cut down).
5. Each chosen frame is read from the **original 4K video** (frame = compressed frame x 4) and a square
   crop around the box (long side + `pad`), as for the aquarium crops, is saved as
   `images/fish_<fish_num>/fish_<fish_num>_<video>_<original frame>_bbox.jpg`.

`fish_num` = `id_offset` + tracker fish ID (5001-5018): integers like the other datasets, clear of
the aquarium (1-66) and iNaturalist (up to 4084) IDs.

Output (like data/reid_datasets/background_experiment):
    images/fish_<id>/...        the crops
    labels.csv                  filepath (JASMIN), fish_num
    fish_id_data.csv            the pipeline's format (filepath, fish_num, file_exists, img_hash), JASMIN paths
    fish_id_data_rfs.csv        same, paths in this folder
    metadata.csv                per image: fish, video, frames, time, box, crop, confidence, stretch
    summary.csv                 per fish: stretches used, candidates, images, included or why not
    README.md
"""

from __future__ import annotations

import csv
import hashlib
import shutil
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath

import numpy as np
import yaml

from reeftrack.config import REPO_ROOT
from reeftrack.library import Library
from reeftrack.reid.aquarium import JASMIN_ROOT, square_crop
from reeftrack.reid.export import (
    Detector,
    Individual,
    behaviour_events,
    find_rel,
    read_tracker,
    score_segment,
)
from reeftrack.reid.intervals import OCCLUDED, Segment, clear_runs, consecutive_chapters, occlusion_mask
from reeftrack.reid.select import pick_spaced

ORIGINALS = Path("/Volumes/RFS/Triggerfish Navigation/originaldata")
META_COLUMNS = ["filepath", "fish_num", "fish_num_orig", "source", "video_id", "frame_number",
                "compressed_frame_number", "timestamp_sec", "video_path", "compressed_video_path", "stretch_rank",
                "det_confidence", "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2", "crop_x", "crop_y", "crop_size",
                "image_width", "image_height", "md5", "site", "date", "observer", "annotator"]
SUMMARY_COLUMNS = ["fish_num", "fish_num_orig", "included", "images", "candidates", "stretches_used",
                   "seconds_scored", "longest_stretch_s", "note"]


@dataclass
class WildJasminSettings:
    weights: Path = REPO_ROOT / "models" / "RTDETR_aq_and_wild.pt"
    n_per_fish: int = 100
    min_per_fish: int = 90      # fewer than this after every stretch: the fish is left out
    min_gap_s: float = 1.0
    min_stretch_s: float = 3.0  # shorter unobstructed stretches are not worth scoring
    stride: int = 3
    conf: float = 0.25
    imgsz: int = 1024
    batch: int = 8
    device: str = "auto"
    pad: float = 0.1
    jpeg_quality: int = 95
    id_offset: int = 5000
    source: str = "wild_unobstructed"
    originals: Path = ORIGINALS
    jasmin_root: str = JASMIN_ROOT
    rfs_dir: str | None = None


# ---- selection ----------------------------------------------------------------------------------
def video_annotators(tracker: str | Path) -> dict[tuple[int, str], str]:
    """(fish ID, video) -> who annotated that video. A fish's chapters can have different annotators."""
    import pandas as pd

    path = Path(tracker)
    t = pd.read_csv(path) if path.suffix.lower() == ".csv" else pd.read_excel(path)
    t = t.dropna(subset=["Fish ID", "Video MP4 name"])
    return {(int(r["Fish ID"]), str(r["Video MP4 name"]).strip()): str(r["Assigned to"]).strip().lower()
            for _, r in t.iterrows()}


def stretches(lib: Library, ind: Individual, annotators: dict | None = None
              ) -> tuple[dict, dict, list[tuple[float, list[Segment]]]]:
    """(rels, run.yaml per video, [(timeline offset of its chapter group, stretch)] longest first)."""
    rels = {v: find_rel(lib, ind, v) for v in ind.videos}
    rels = {v: r for v, r in rels.items() if r is not None}
    meta = {v: yaml.safe_load((lib.annotation_dir(r) / "run.yaml").read_text()) for v, r in rels.items()}
    out = []
    for g, group in enumerate(consecutive_chapters(list(meta))):
        who = annotators or {}
        masks = [(v, occlusion_mask(int(meta[v]["frames"]["n_proxy"]),
                                    behaviour_events(lib, rels[v], who.get((ind.fish_id, v), ind.annotator)),
                                    OCCLUDED)) for v in group]
        out += [(g, run) for run in clear_runs(masks)]
    out.sort(key=lambda x: -sum(s.n_frames for s in x[1]))
    return rels, meta, out


def _timeline(meta: dict, group_videos: list[str]) -> dict[str, float]:
    """Seconds from the start of the chapter group to the start of each of its videos."""
    t, off = 0.0, {}
    for v in group_videos:
        off[v] = t
        fr = meta[v]["frames"]
        t += int(fr["n_proxy"]) / float(fr["proxy_fps"])
    return off


def score_stretch(lib, rels, meta, run: list[Segment], detect: Callable, s: WildJasminSettings, cache: Path,
                  label: str) -> list[dict]:
    """Detector scores for every stride-th frame of a stretch (cached per stretch)."""
    from tqdm import tqdm

    stamp = f"{run[0].video}:{run[0].start}-{run[-1].video}:{run[-1].end}/{s.stride}"
    path = cache / label / (stamp.replace(":", "_").replace("/", "_s") + ".csv")

    def load(p):
        return [{"video": r["video"], "frame": int(r["frame"]), "conf": float(r["conf"]), "n": int(r["n"]),
                 "box": tuple(float(r[c]) for c in ("x1", "y1", "x2", "y2"))} for r in _read_csv(p)]

    if path.exists():
        return load(path)
    # frames already scored for this fish (any earlier stretch, e.g. before the annotations changed):
    # reuse them, and only run the detector where they leave a gap wider than the stride
    known: dict[tuple[str, int], dict] = {}
    for p in (cache / label).glob("*.csv") if (cache / label).exists() else []:
        for r in load(p):
            known[(r["video"], r["frame"])] = r
    todo, rows = [], []
    for seg in run:
        have = sorted(f for (v, f) in known if v == seg.video and seg.start <= f <= seg.end)
        rows += [known[(seg.video, f)] for f in have]
        edges = [seg.start - s.stride] + have + [seg.end + s.stride]
        for a, b in zip(edges[:-1], edges[1:]):
            if b - a > s.stride:
                todo.append(Segment(seg.video, a + s.stride if a >= seg.start else seg.start,
                                    b - 1 if b <= seg.end else seg.end))
    todo = [t for t in todo if t.end >= t.start]
    with tqdm(total=sum(t.n_frames for t in todo) // s.stride, desc=f"{label} detect", unit="frame", leave=False) as bar:
        for seg in todo:
            local = lib.ensure_local(rels[seg.video])
            for frame, conf, box, n in score_segment(local, seg, detect, s.stride, s.batch, bar.update):
                rows.append({"video": seg.video, "frame": frame, "conf": conf, "n": n, "box": box})
    rows.sort(key=lambda r: (r["video"], r["frame"]))
    path.parent.mkdir(parents=True, exist_ok=True)
    _write_csv(path, [{"video": r["video"], "frame": r["frame"], "conf": round(r["conf"], 5), "n": r["n"],
                       **dict(zip(("x1", "y1", "x2", "y2"), r["box"]))} for r in rows],
               ["video", "frame", "conf", "n", "x1", "y1", "x2", "y2"])
    return rows


def seed_cache_from_export(old_dir: Path, cache: Path, s: WildJasminSettings) -> int:
    """Reuse the 4 Nov export's saved scores (.parts/wild_NN.scores.csv) where the stretch is unchanged."""
    n = 0
    for f in sorted((old_dir / ".parts").glob("wild_*.scores.csv")):
        rows = _read_csv(f)
        if not rows or not rows[0]["stamp"].endswith(f"/{s.stride}"):
            continue
        stamp = rows[0]["stamp"]
        label = f"fish_{s.id_offset + int(f.name.split('_')[1].split('.')[0])}"
        dst = cache / label / (stamp.replace(":", "_").replace("/", "_s") + ".csv")
        if dst.exists():
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        _write_csv(dst, [{"video": r["video"], "frame": r["frame"], "conf": r["conf"], "n": r["n"], "x1": r["x1"],
                          "y1": r["y1"], "x2": r["x2"], "y2": r["y2"]} for r in rows],
                   ["video", "frame", "conf", "n", "x1", "y1", "x2", "y2"])
        n += 1
    return n


def select_individual(lib, ind: Individual, s: WildJasminSettings, detect: Callable, cache: Path,
                      log=print, annotators: dict | None = None) -> tuple[list[dict], dict]:
    """Chosen frames (compressed-video frame numbers) + a summary row for one fish."""
    fish_num = s.id_offset + ind.fish_id
    label = f"fish_{fish_num}"
    rels, meta, runs = stretches(lib, ind, annotators)
    groups = consecutive_chapters(list(meta))
    offsets = {}
    for g, group in enumerate(groups):
        for v, t in _timeline(meta, group).items():
            offsets[v] = g * 1e6 + t  # different recordings never count as "close in time"
    pool, used, seconds = [], 0, 0.0
    chosen: list[int] = []
    for _, run in runs:
        dur = sum(x.n_frames for x in run) / float(meta[run[0].video]["frames"]["proxy_fps"])
        if dur < s.min_stretch_s:
            break
        used += 1
        seconds += dur
        for r in score_stretch(lib, rels, meta, run, detect, s, cache, label):
            if r["n"] == 1 and r["conf"] > 0:  # exactly one triggerfish: the box is the focal fish
                fps = float(meta[r["video"]]["frames"]["proxy_fps"])
                pool.append({**r, "t": offsets[r["video"]] + r["frame"] / fps, "rank": used})
        chosen = pick_spaced([p["t"] for p in pool], [p["conf"] for p in pool], s.n_per_fish, s.min_gap_s)
        if len(chosen) >= s.n_per_fish:
            break
    picked = [pool[i] for i in chosen]
    longest = (sum(x.n_frames for x in runs[0][1]) / float(meta[runs[0][1][0].video]["frames"]["proxy_fps"])
               if runs else 0.0)
    ok = len(picked) >= s.min_per_fish
    note = "" if ok else f"only {len(picked)} usable frames in all {used} unobstructed stretches"
    log(f"  {label} (tracker fish {ind.fish_id}): {len(picked)} frames from {used} stretch(es), "
        f"{seconds / 60:.1f} min scored" + ("" if ok else "  -> LEFT OUT"))
    summary = {"fish_num": fish_num, "fish_num_orig": ind.fish_id, "included": ok, "images": len(picked) if ok else 0,
               "candidates": len(pool), "stretches_used": used, "seconds_scored": round(seconds, 1),
               "longest_stretch_s": round(longest, 1), "note": note}
    for p in picked:
        p.update(rel=rels[p["video"]], frames=meta[p["video"]]["frames"])
    return (picked if ok else []), summary


# ---- crops from the originals ---------------------------------------------------------------------
def read_original(path: Path, frame: int) -> np.ndarray:
    import cv2

    cap = cv2.VideoCapture(str(path))
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
        ok, bgr = cap.read()
    finally:
        cap.release()
    if not ok:
        raise OSError(f"failed to decode frame {frame} of {path}")
    return bgr


def frames_match(big_bgr: np.ndarray, small_bgr: np.ndarray) -> float:
    """Correlation between an original frame (downscaled) and the compressed frame: ~1 = same frame."""
    import cv2

    a = cv2.cvtColor(cv2.resize(big_bgr, small_bgr.shape[1::-1], interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    b = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2GRAY)
    a, b = a.astype(float).ravel(), b.astype(float).ravel()
    return float(np.corrcoef(a, b)[0, 1])


def export(tracker: str | Path, out: str | Path, s: WildJasminSettings, cache: str | Path | None = None,
           old_export: str | Path | None = None, lib: Library | None = None, detect: Callable | None = None,
           fish: list[int] | None = None, log: Callable[[str], None] = print) -> dict:
    import cv2
    from tqdm import tqdm

    from reeftrack.reid.export import read_frame

    lib = lib or Library()
    out = Path(out)
    cache = Path(cache) if cache else out.parent / f".{out.name}_cache"
    cache.mkdir(parents=True, exist_ok=True)
    if old_export and Path(old_export).exists():
        log(f"reused saved detector scores for {seed_cache_from_export(Path(old_export), cache, s)} stretches")
    detect = detect or Detector(s)
    picks, summary = {}, []
    annotators = video_annotators(tracker)
    for ind in read_tracker(tracker):
        if fish and ind.fish_id not in fish:
            continue
        rows, summ = select_individual(lib, ind, s, detect, cache, log, annotators)
        summary.append(summ)
        if rows:
            picks[ind.fish_id] = (ind, rows)

    img_dir = out / "images"
    if img_dir.exists():
        shutil.rmtree(img_dir)
    img_dir.mkdir(parents=True)
    meta_rows, pipe_j, pipe_r = [], [], []
    rfs = Path(s.rfs_dir) if s.rfs_dir else out.resolve()
    checks = []
    for ind, rows in picks.values():
        fish_num = s.id_offset + ind.fish_id
        by_video: dict[str, list[dict]] = {}
        for r in rows:
            by_video.setdefault(r["video"], []).append(r)
        for v, vrows in by_video.items():
            rel: PurePosixPath = vrows[0]["rel"]
            fr = vrows[0]["frames"]
            original = s.originals.joinpath(*rel.parts)
            vrows.sort(key=lambda r: r["frame"])
            check_at = {vrows[0]["frame"], vrows[len(vrows) // 2]["frame"], vrows[-1]["frame"]}
            # boxes are in compressed-frame pixels; its width is 1920, or 1080 for a camera mounted on its side
            small_w = read_frame(lib.ensure_local(rel), vrows[0]["frame"]).shape[1]
            for r in tqdm(vrows, desc=f"fish_{fish_num} {v} crops", unit="img", leave=False):
                src_frame = int(fr["source_start"]) + r["frame"] * int(fr["stride"])
                big = read_original(original, src_frame)
                h, w = big.shape[:2]
                if r["frame"] in check_at:  # the original frame must be the compressed frame we scored
                    checks.append((fish_num, v, r["frame"], frames_match(big, read_frame(lib.ensure_local(rel), r["frame"]))))
                k = w / small_w
                box = tuple(c * k for c in r["box"])
                x0, y0, side = square_crop(box, w, h, s.pad)
                name = f"fish_{fish_num}_{v}_{src_frame:06d}_bbox.jpg"
                relimg = f"fish_{fish_num}/{name}"
                (img_dir / f"fish_{fish_num}").mkdir(exist_ok=True)
                crop = big[y0:y0 + side, x0:x0 + side]
                if h > w:  # GoPro tagged the video as rotated (sideways); turn back so the fish is upright
                    crop = cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE)
                ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, s.jpeg_quality])
                if not ok:
                    raise OSError(f"could not encode {name}")
                data = buf.tobytes()
                (img_dir / relimg).write_bytes(data)
                md5 = hashlib.md5(data).hexdigest()
                meta_rows.append({
                    "filepath": f"images/{relimg}", "fish_num": fish_num, "fish_num_orig": ind.fish_id,
                    "source": s.source, "video_id": v, "frame_number": src_frame, "compressed_frame_number": r["frame"],
                    "timestamp_sec": round(src_frame / float(fr["source_fps"]), 3),
                    "video_path": str(PurePosixPath("originaldata", *rel.parts)),
                    "compressed_video_path": str(PurePosixPath(lib.compressed_root.name, *rel.parent.parts, rel.stem + ".mp4")),
                    "stretch_rank": r["rank"], "det_confidence": round(r["conf"], 4),
                    **{f"bbox_{c}": round(x, 1) for c, x in zip(("x1", "y1", "x2", "y2"), box)},
                    "crop_x": x0, "crop_y": y0, "crop_size": side, "image_width": w, "image_height": h, "md5": md5,
                    "site": ind.site, "date": ind.date.replace("_", "-"), "observer": ind.observer,
                    "annotator": annotators.get((ind.fish_id, v), ind.annotator)})
                pipe_j.append({"filepath": f"{s.jasmin_root.rstrip('/')}/{out.name}/images/{relimg}",
                               "fish_num": fish_num, "file_exists": True, "img_hash": md5})
                pipe_r.append({"filepath": str(rfs / "images" / relimg), "fish_num": fish_num, "file_exists": True,
                               "img_hash": md5})
    bad = [c for c in checks if c[3] < 0.9]
    for fish_num, v, f, c in bad:
        log(f"  WARNING fish_{fish_num} {v} frame {f}: original and compressed frames differ (corr {c:.2f})")
    meta_rows.sort(key=lambda r: (r["fish_num"], r["video_id"], r["frame_number"]))
    order = {r["filepath"]: i for i, r in enumerate(meta_rows)}
    key = lambda r: order["images/" + r["filepath"].split("/images/", 1)[1]]  # noqa: E731
    pipe_j.sort(key=key)
    pipe_r.sort(key=key)
    _write_csv(out / "metadata.csv", meta_rows, META_COLUMNS)
    _write_csv(out / "labels.csv", pipe_j, ["filepath", "fish_num"])
    _write_csv(out / "fish_id_data.csv", pipe_j, ["filepath", "fish_num", "file_exists", "img_hash"])
    _write_csv(out / "fish_id_data_rfs.csv", pipe_r, ["filepath", "fish_num", "file_exists", "img_hash"])
    _write_csv(out / "summary.csv", summary, SUMMARY_COLUMNS)
    (out / "README.md").write_text(_readme(s, out.name, meta_rows, summary, checks))
    n_fish = sum(x["included"] for x in summary)
    log(f"{len(meta_rows)} images of {n_fish} fish -> {out}  (frame checks: {len(checks) - len(bad)}/{len(checks)} matched)")
    return {"n_images": len(meta_rows), "n_fish": n_fish, "checks": checks}


def _write_csv(path: Path, rows: list[dict], cols: list[str]) -> None:
    tmp = path.with_name(path.name + ".partial")
    with open(tmp, "w", newline="") as fh:
        w = csv.DictWriter(fh, cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def _read_csv(path: Path) -> list[dict]:
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def _readme(s: WildJasminSettings, name: str, rows: list[dict], summary: list[dict], checks: list) -> str:
    inc = [x for x in summary if x["included"]]
    out = [x for x in summary if not x["included"]]
    per = {}
    for r in rows:
        per[r["fish_num"]] = per.get(r["fish_num"], 0) + 1
    left = "".join(f"\n* fish {x['fish_num']} (tracker fish {x['fish_num_orig']}): {x['note']}" for x in out)
    return f"""# Wild Picasso triggerfish re-ID crops

{len(rows)} images of **{len(inc)} wild individuals** (about {s.n_per_fish} each: {min(per.values()) if per else 0}-{max(per.values()) if per else 0}),
made by `reeftrack reid-wild-jasmin` (reef-track repo, `src/reeftrack/reid/wild_jasmin.py`). Same
layout and file formats as the aquarium `background_experiment` dataset.

## Identities
`fish_num` = {s.id_offset} + the fish ID in the annotations tracker ({s.id_offset + 1}-{s.id_offset + 18}), so these
never clash with the aquarium (1-66) or iNaturalist (up to 4084) IDs. `fish_num_orig` keeps the tracker ID.

## How images were chosen
1. Unobstructed stretches of each fish's recording: no "Out of view" or "Sheltering" annotation
   (latest behaviour CSVs), consecutive GoPro chapters joined; longest first.
2. RT-DETR triggerfish detector (`{Path(s.weights).name}`, input {s.imgsz}, confidence >= {s.conf}) on every
   {s.stride}rd frame of the 1080p compressed video. Only frames with **exactly one** detection were used
   (with two or more, the box might be another fish).
3. The most confident frames at least {s.min_gap_s:g} s apart, up to {s.n_per_fish} per fish. When the longest
   stretch gave too few, the next-longest was added (`stretch_rank` in metadata.csv: 1 = longest).
4. Fish with fewer than {s.min_per_fish} usable frames in all their unobstructed footage were left out:{left or " none."}
5. Each frame was read from the **original 4K video** (frame number = 4 x the compressed frame, checked
   against the compressed frame for {len(checks)} samples) and cropped: a square around the detected box
   (long side + {int(s.pad * 100)}%), full resolution. A few videos are tagged by the GoPro as rotated
   (they decode as portrait); their crops are turned 90 degrees clockwise so every fish is upright. Their
   bbox/crop columns stay in the portrait frame's pixels.

## Files
* `images/fish_<fish_num>/fish_<fish_num>_<video>_<frame>_bbox.jpg` - the crops (frame = frame in the original video).
* `labels.csv` - `filepath, fish_num`: absolute JASMIN paths under `{s.jasmin_root}/{name}/`.
* `fish_id_data.csv` - pipeline format (`filepath, fish_num, file_exists, img_hash`), JASMIN paths;
  `fish_id_data_rfs.csv` - the same with this folder's paths.
* `metadata.csv` - per image: video, original and compressed frame, time, box, crop, confidence, stretch,
  site, date, observer, annotator. `video_path` is relative to the RFS project folder.
* `summary.csv` - per fish: included or not, images, candidates, stretches used, seconds scored.

## Using it for re-ID evaluation
Images of one fish come from the same dive and are seconds to minutes apart: split train/test by
fish (or by stretch), not by random image, for an honest test.

Settings: `{ {k: str(v) for k, v in asdict(s).items()} }`
"""
