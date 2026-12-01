"""Box tracking (RT-DETR mode) with a fake detector: click picking, following, stopping, gap filling."""

import numpy as np
import pytest

from reeftrack.config import load_config
from reeftrack.tracking.detector import BoxTracker, box_iou, box_mask, find_weights, mask_box
from reeftrack.tracking.session import TrackingSession

FISH = np.array((255, 0, 0))


def colour_detector(colours=((255, 0, 0),), conf=0.9, miss_frames=(), frames=None):
    """Fake RT-DETR: one box per colour blob found in the frame."""
    calls = {"n": 0}

    def detect(frame, min_conf):
        if frames is not None and any(frame is frames[i] for i in miss_frames):
            return np.zeros((0, 4)), np.zeros(0)
        calls["n"] += 1
        boxes = []
        for c in colours:
            m = np.all(np.abs(frame.astype(int) - np.array(c)) <= 30, axis=-1)
            b = mask_box(m)
            if b is not None:
                boxes.append(b)
        return np.array(boxes, float).reshape(-1, 4), np.full(len(boxes), conf)

    detect.calls = calls
    return detect


def test_box_helpers():
    m = box_mask((2.2, 3.0, 6.0, 5.5), (10, 10))
    assert m.sum() == 4 * 3 and m[3, 2] and not m[6, 6]
    assert tuple(mask_box(m)) == (2, 3, 6, 6)
    assert box_iou((0, 0, 2, 2), (1, 1, 3, 3)) == pytest.approx(1 / 7)


def test_click_follow_and_stop_at_occlusion(occlusion_video):
    cfg = load_config()
    tracker = BoxTracker(colour_detector(), cfg.tracking.detector)
    sess = TrackingSession(occlusion_video, cfg.tracking, backend=tracker, mode="box")
    seg = sess.add_click(5, (20 + 2.5 * 5, 60))
    assert seg.tracker == "rtdetr"
    assert seg.start == 0 and seg.end == 19 and seg.end_reason == "lost"  # hidden from frame 20
    ob = sess.tracklet.obs[10]
    assert ob.centroid[0] == pytest.approx(20 + 2.5 * 10, abs=1.0) and ob.centroid[1] == pytest.approx(60, abs=1.0)
    m = sess.tracklet.mask(10)
    x0, y0, x1, y1 = mask_box(m)
    assert m.sum() == (x1 - x0) * (y1 - y0)  # stored as a filled box
    seg2 = sess.add_click(35, (20 + 2.5 * 35, 60))  # re-acquire: tracks back to where it re-appeared
    assert seg2.start == 30 and seg2.end == 49


def test_click_off_the_fish_finds_nothing(occlusion_video):
    cfg = load_config()
    sess = TrackingSession(occlusion_video, cfg.tracking, backend=BoxTracker(colour_detector(), cfg.tracking.detector),
                           mode="box")
    assert not sess.preview(5, (150, 10)).any()
    with pytest.raises(ValueError):
        sess.add_click(5, (150, 10))
    assert not sess.tracklet.segments  # nothing half-made is left behind


def test_two_equally_good_fish_stop_the_segment():
    frames = []
    for i in range(20):
        f = np.zeros((120, 160, 3), np.uint8)
        f[50:60, 40 + 2 * i:52 + 2 * i] = (255, 0, 0)
        if i >= 8:  # a second fish appears right on top of where the first is heading
            f[50:60, 60:72] = (0, 255, 0)
        frames.append(f)
    cfg = load_config()
    det = colour_detector(colours=((255, 0, 0), (0, 255, 0)))
    tracker = BoxTracker(det, cfg.tracking.detector)
    sess = TrackingSession(frames, cfg.tracking, backend=tracker, mode="box")
    seg = sess.add_click(0, (45, 55))
    assert seg.end < 19 and seg.end_reason == "lost"


def test_short_misses_are_filled_in(occlusion_video):
    cfg = load_config()
    det = colour_detector(miss_frames=(12,), frames=occlusion_video)
    sess = TrackingSession(occlusion_video, cfg.tracking, backend=BoxTracker(det, cfg.tracking.detector), mode="box")
    seg = sess.add_click(5, (20 + 2.5 * 5, 60))
    assert seg.end == 19 and 12 in sess.tracklet.obs  # the missed frame got an interpolated box
    assert sess.tracklet.obs[12].centroid[0] == pytest.approx(20 + 2.5 * 12, abs=1.5)


def test_corrected_box_retracks(occlusion_video):
    cfg = load_config()
    sess = TrackingSession(occlusion_video, cfg.tracking, backend=BoxTracker(colour_detector(), cfg.tracking.detector),
                           mode="box")
    sess.add_click(5, (32.5, 60))
    x = 20 + 2.5 * 15
    seg = sess.add_mask(15, [[x - 8, 52], [x + 8, 52], [x + 8, 68], [x - 8, 68]])  # a hand-fixed box
    assert seg.prompt_polygon and seg.tracker == "rtdetr"
    assert sess.tracklet.owner(15) == seg.segment_id and sess.tracklet.owner(17) == seg.segment_id


def test_find_weights_copies_the_shared_copy(tmp_path, monkeypatch):
    home, shared = tmp_path / "home", tmp_path / "rfs" / "fish_in_the_wild"
    (shared / "models").mkdir(parents=True)
    (shared / "models" / "RTDETR_aq_and_wild.pt").write_bytes(b"weights")
    home.mkdir()
    (home / "library.yaml").write_text(f"annotations_root: {shared / 'annotations'}\n")
    monkeypatch.setenv("REEFTRACK_HOME", str(home))
    import reeftrack.config as config_mod

    monkeypatch.setattr(config_mod, "REPO_ROOT", tmp_path / "repo")  # no repo copy
    got = find_weights(load_config().tracking.detector)
    assert got == home / "models" / "RTDETR_aq_and_wild.pt" and got.read_bytes() == b"weights"
    (shared / "models" / "RTDETR_aq_and_wild.pt").unlink()  # RFS gone: the local copy is used
    assert find_weights(load_config().tracking.detector) == got
