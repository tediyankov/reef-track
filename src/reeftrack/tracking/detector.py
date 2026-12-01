"""Box tracking with the RT-DETR triggerfish detector: a fast alternative to SAM masks.

The detector finds every triggerfish in a frame; tracking = following *one* of them:

* **Click** (prompt): the detection under the click (the most confident one, if boxes overlap
  there), else the nearest one whose centre is within about a box-length of the click. A click
  may pick a weaker detection than tracking accepts (`click_conf`): you confirmed it is the fish.
* **Next frame**: the detection that overlaps the box predicted from the last two (constant
  velocity) the most, or, for a fast fish that moved off its old box, the nearest one of similar
  size within ~a box-length.
  A low-confidence box (down to `weak_conf`) is accepted only right where the fish is heading
  (overlap >= `weak_iou`): the detector doubts itself when a fish turns head-on.
* **Not sure -> stop**: no matching detection, or two different fish that match almost equally
  well (`ambiguity`), counts as a miss. The segment ends after `detector.patience` misses in a
  row, so you re-click; shorter misses are filled in by interpolating the boxes either side.

It plugs into `TrackingSession` like a SAM backend: its "mask" is the filled box, so tracklet
files, CSV export (centroid = box centre), timeline, trimming and undo work unchanged. A
hand-corrected box comes in through `start(mask=...)` (the box around the mask).

Weights (`find_weights`): `tracking.detector.weights` if set, else a copy in ~/.reeftrack/models/,
the repo's models/ folder, or `<library>/models/` next to the shared annotations folder on RFS
(copied to ~/.reeftrack/models/ the first time, so every annotator gets it without setup).
"""

from __future__ import annotations

import logging
import os
import shutil
from collections.abc import Callable
from pathlib import Path

import numpy as np

from reeftrack.tracking.backends import StepResult

log = logging.getLogger(__name__)

WEIGHTS_NAME = "RTDETR_aq_and_wild.pt"
# frame (RGB uint8) -> (boxes (N, 4) x0 y0 x1 y1 in pixels, confidences (N,)), all detections >= min conf
DetectFn = Callable[[np.ndarray, float], tuple[np.ndarray, np.ndarray]]


# ---- weights ---------------------------------------------------------------------------------
def _home() -> Path:
    return Path(os.environ.get("REEFTRACK_HOME", Path.home() / ".reeftrack"))


def shared_weights() -> list[Path]:
    """`<library>/models/` next to the shared annotations / compressed folders (RFS), if configured."""
    try:
        from reeftrack.library import LibrarySettings

        s = LibrarySettings.load()
    except Exception as e:  # no library settings on this computer: fine
        log.debug("library settings not read: %s", e)
        return []
    # .../fish_in_the_wild/{annotations, compressed_videos} -> .../fish_in_the_wild/models/
    return [Path(r).parent / "models" / WEIGHTS_NAME for r in (s.annotations_root, s.compressed_root) if r]


def find_weights(dc) -> Path:
    """The detector weights on this computer. A shared (RFS) copy is copied to ~/.reeftrack/models/
    the first time, so later loads are quick and work without the network."""
    from reeftrack.config import REPO_ROOT

    if getattr(dc, "weights", None):
        p = Path(dc.weights).expanduser()
        if not p.exists():
            raise FileNotFoundError(f"tracking.detector.weights = {dc.weights} does not exist")
        return p
    local = _home() / "models" / WEIGHTS_NAME
    for p in (local, REPO_ROOT / "models" / WEIGHTS_NAME):
        if p.exists():
            return p
    shared = shared_weights()
    for p in shared:
        if p.exists():
            try:
                local.parent.mkdir(parents=True, exist_ok=True)
                tmp = local.with_suffix(".partial")
                shutil.copyfile(p, tmp)
                tmp.replace(local)
                log.info("copied detector weights %s -> %s", p, local)
                return local
            except OSError as e:
                log.warning("could not copy %s locally (%s); loading it from there", p, e)
                return p
    looked = [local, REPO_ROOT / "models" / WEIGHTS_NAME, *shared]
    raise FileNotFoundError(
        f"RT-DETR weights ({WEIGHTS_NAME}) not found. Looked in:\n  " + "\n  ".join(map(str, looked))
        + "\nCheck that RFS is connected and File → Library folders points at it "
          "(the model is in Triggerfish Navigation/fish_in_the_wild/models/), or set tracking.detector.weights.")


def rtdetr_detect(weights: Path, device: str, imgsz: int) -> DetectFn:
    """The real detector as a DetectFn (ultralytics RT-DETR)."""
    from ultralytics import RTDETR

    model = RTDETR(str(weights))

    def detect(frame_rgb: np.ndarray, min_conf: float):
        res = model.predict(np.ascontiguousarray(frame_rgb[..., ::-1]), conf=min_conf, imgsz=imgsz, device=device,
                            verbose=False)[0]  # ultralytics expects BGR arrays
        return res.boxes.xyxy.cpu().numpy().astype(float).reshape(-1, 4), res.boxes.conf.cpu().numpy().astype(float)

    return detect


# ---- geometry --------------------------------------------------------------------------------
def box_iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def box_mask(box, shape) -> np.ndarray:
    """Filled box as a (H, W) bool mask, clipped to the frame."""
    h, w = shape[:2]
    m = np.zeros((h, w), bool)
    x0, y0 = int(np.clip(np.floor(box[0]), 0, w)), int(np.clip(np.floor(box[1]), 0, h))
    x1, y1 = int(np.clip(np.ceil(box[2]), 0, w)), int(np.clip(np.ceil(box[3]), 0, h))
    m[y0:y1, x0:x1] = True
    return m


def mask_box(mask: np.ndarray) -> np.ndarray | None:
    """The box around a mask, [x0, y0, x1, y1) (exclusive end, as box_mask takes it)."""
    from reeftrack.tracking.masks import bbox

    b = bbox(mask)
    return None if b is None else np.array([b[0], b[1], b[2] + 1, b[3] + 1], float)


def _centre(b):
    return np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])


def _diag(b) -> float:
    return float(np.hypot(b[2] - b[0], b[3] - b[1]))


def _logit_above(conf: float, thr: float) -> float:
    """Presence 'logit': 0 at the tracking threshold, positive above it (SAM convention: > 0 = visible)."""
    c = float(np.clip(conf, 1e-4, 1 - 1e-4))
    t = float(np.clip(thr, 1e-4, 1 - 1e-4))
    return float(np.log(c / (1 - c)) - np.log(t / (1 - t)))


# ---- the tracker -----------------------------------------------------------------------------
class BoxTracker:
    """RT-DETR boxes behind the TrackingSession backend interface (see module docstring)."""

    name = "rtdetr"
    fills_gaps = True        # the session interpolates short misses (boxes don't have SAM's memory)
    full_frame_only = True   # the detector always sees the whole frame (zoom stays display-only)
    MISS = -5.0              # presence logit of a frame with no (unambiguous) match

    def __init__(self, detect: DetectFn, dc):
        self.detect = detect
        self.dc = dc
        self._box = None      # last accepted box
        self._prev = None     # the one before (for the velocity)
        self._undo = None     # state before the last step (forget_last)
        self.last_info = ""   # why the last frame matched / missed (debugging, GUI status)

    # ---- helpers ---------------------------------------------------------------------------
    def _result(self, frame, box, conf) -> StepResult:
        if box is None:
            return StepResult(mask=np.zeros(frame.shape[:2], bool), presence_logit=self.MISS)
        # the tracker already decided this box is the fish (a weak box only when right on track, a click
        # because you chose it): never let a low confidence alone count as "not visible"
        return StepResult(mask=box_mask(box, frame.shape), presence_logit=max(_logit_above(conf, self.dc.conf), 0.1))

    def pick_click(self, frame, xy) -> tuple[np.ndarray | None, float]:
        boxes, confs = self.detect(frame, min(self.dc.click_conf, self.dc.conf))
        if not len(boxes):
            return None, 0.0
        x, y = xy
        inside = [i for i, b in enumerate(boxes) if b[0] <= x <= b[2] and b[1] <= y <= b[3]]
        if inside:
            k = max(inside, key=lambda i: confs[i])
        else:
            d = [np.hypot(*(_centre(b) - (x, y))) / max(_diag(b), 1.0) for b in boxes]
            k = int(np.argmin(d))
            if d[k] > 1.0:  # nothing near the click
                return None, 0.0
        return boxes[k].astype(float), float(confs[k])

    def _match(self, frame):
        pred = self._box
        if self._prev is not None:
            pred = self._box + np.tile(_centre(self._box) - _centre(self._prev), 2)
        boxes, confs = self.detect(frame, min(self.dc.weak_conf, self.dc.conf))
        scored = []
        for b, c in zip(boxes, confs):
            ov = box_iou(pred, b)
            if c < self.dc.conf:  # weak: only right where the fish is heading (e.g. turning head-on)
                if ov < self.dc.weak_iou:
                    continue
                score = ov * 0.5  # never beats a confident match of similar overlap
            elif ov >= self.dc.min_iou:
                score = ov
            else:  # fast fish: off its predicted box but close by and about the same size
                dist = np.hypot(*(_centre(b) - _centre(pred))) / max(_diag(pred), 1.0)
                size = (_diag(b) + 1) / (_diag(pred) + 1)
                if dist > 0.75 or not 0.5 <= size <= 2.0:
                    continue
                score = self.dc.min_iou * (1 - dist / 0.75)
            scored.append((score, b.astype(float), float(c)))
        if not scored:
            self.last_info = "no detection near the fish"
            return None, 0.0
        scored.sort(key=lambda t: -t[0])
        best = scored[0]
        for other in scored[1:]:  # a *different* fish (not a duplicate box of the same one) almost as good
            if box_iou(best[1], other[1]) < 0.3 and other[0] >= self.dc.ambiguity * best[0]:
                self.last_info = "two fish match about equally"
                return None, 0.0
        self.last_info = f"match {best[0]:.2f}, conf {best[2]:.2f}"
        return best[1], best[2]

    # ---- backend interface -------------------------------------------------------------------
    def preview(self, frame, points, labels=None) -> StepResult:
        box, conf = self.pick_click(frame, points[0])
        return self._result(frame, box, conf)

    def start(self, frame, points, labels=None, mask=None) -> StepResult:
        self._prev = self._undo = None
        if mask is not None:  # a hand-drawn / corrected box: taken as given
            self._box = mask_box(np.asarray(mask, bool))
            return self._result(frame, self._box, 1.0)
        self._box, conf = self.pick_click(frame, points[0])
        return self._result(frame, self._box, conf)

    def step(self, frame) -> StepResult:
        if self._box is None:
            return self._result(frame, None, 0.0)
        box, conf = self._match(frame)
        self._undo = (self._box, self._prev)
        if box is not None:
            self._prev, self._box = self._box, box
        return self._result(frame, box, conf)

    def forget_last(self) -> None:
        """The session rejected the last frame (e.g. a sudden size jump): don't follow that box."""
        if self._undo is not None:
            self._box, self._prev = self._undo
            self._undo = None


def load_box_tracker(tc, device: str) -> BoxTracker:
    weights = find_weights(tc.detector)
    log.info("loading RT-DETR detector %s on %s", weights, device)
    return BoxTracker(rtdetr_detect(weights, device, tc.detector.imgsz), tc.detector)
