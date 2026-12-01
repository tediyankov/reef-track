"""Overlay rendering + an offscreen smoke test of the GUI workflow (fake tracker, synthetic run)."""

import os
import shutil

import numpy as np
import pytest

from reeftrack.gui.overlay import PALETTE, draw_marker, draw_mask, rotate, segment_colour, unrotate_xy


def test_draw_mask_tints_only_inside():
    f = np.zeros((40, 40, 3), np.uint8)
    m = np.zeros((40, 40), bool)
    m[10:20, 10:20] = True
    out = draw_mask(f, m, (255, 0, 0), alpha=0.5, outline=0)
    assert out[15, 15, 0] == 127 and out[30, 30].sum() == 0
    assert f.sum() == 0  # input untouched
    assert draw_mask(f, np.zeros_like(m), (1, 1, 1)).sum() == 0
    assert draw_mask(f, m, (0, 255, 0), outline=2, dashed=True).sum() > 0
    assert draw_marker(f.copy(), (20, 20), (255, 255, 255)).sum() > 0


@pytest.mark.parametrize("deg", [0, 90, 180, 270, -90])
def test_rotate_and_unrotate_click(deg):
    img = np.zeros((40, 60, 3), np.uint8)
    img[10, 50] = 255  # one bright pixel at (x=50, y=10)
    r = rotate(img, deg)
    assert r.shape == ((40, 60, 3) if deg % 180 == 0 else (60, 40, 3))
    ry, rx = np.argwhere(r[..., 0])[0]
    x, y = unrotate_xy(rx + 0.5, ry + 0.5, deg, img.shape)  # click the centre of that pixel on screen
    assert (int(x), int(y)) == (50, 10)


def test_segment_colours_cycle():
    assert segment_colour(0) != segment_colour(1)
    assert segment_colour(len(PALETTE)) == segment_colour(0)


@pytest.mark.gui
@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg needed")
def test_gui_click_track_undo(tmp_path, occlusion_video, monkeypatch):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    import cv2
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication

    from reeftrack.config import load_config
    from reeftrack.gui import app as gui_app
    from reeftrack.io.run import prepare_run
    from reeftrack.tracking import session as session_mod
    from reeftrack.tracking.backends import FakeBackend

    src = tmp_path / "clip.mp4"
    vw = cv2.VideoWriter(str(src), cv2.VideoWriter_fourcc(*"mp4v"), 30, (160, 120))
    for fr in occlusion_video:
        vw.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
    vw.release()
    cfg = load_config({"paths": {"data_root": str(tmp_path / "runs")}, "video": {"proxy_height": 120, "crf": 0}})
    run = prepare_run(src, cfg=cfg, name="t", log=lambda *_: None)
    monkeypatch.setattr(session_mod, "load_backend", lambda tc, device: FakeBackend(tol=60))

    qapp = QApplication.instance() or QApplication([])
    win = gui_app.MainWindow()
    from PySide6.QtCore import QSettings

    win.settings = QSettings(str(tmp_path / "gui.ini"), QSettings.Format.IniFormat)  # not the real user settings
    win.settings.setValue("tracker_mode", "sam")  # this test is about SAM masks (the box tracker: below)
    win.open_run(run.root)
    win.worker.wait(5000)
    qapp.processEvents()
    assert win.session.mode == "sam" and win.fast.isVisibleTo(win)

    win.goto(5)
    win._on_click(20 + 2.5 * 5, 60, Qt.MouseButton.LeftButton)
    win.worker.wait(5000)
    qapp.processEvents()
    assert win.pending is not None
    win.commit_click()
    win.worker.wait(10000)
    qapp.processEvents()
    tr = win.session.tracklet
    assert len(tr.segments) == 1 and tr.segments[0].end_reason == "lost"
    assert (run.tracking_dir / "tracklet.json").exists()  # autosaved
    assert win.timeline.breaks  # break marked on the timeline
    win.jump_break(+1)
    assert win.cur == tr.segments[0].end + 1
    win.fast.setChecked(True)  # "Fast" checkbox -> SAM on every 2nd frame for the next Track
    assert win.session.tc.frame_step == 2
    win.fast.setChecked(False)
    assert win.session.tc.frame_step == 1
    win.goto(15)
    assert win.btn_cut_after.isEnabled()
    win.trim("before")  # X: cut the segment from frame 15 on
    assert tr.segments[0].end == 14 and tr.segments[0].end_reason == "trimmed"
    win.goto(25)
    assert not win.btn_cut_after.isEnabled()  # untracked frame
    win.undo()  # the trim
    assert win.session.tracklet.segments[0].end == 19
    win.undo()  # the tracking
    assert not win.session.tracklet.segments
    assert '"segments": []' in (run.tracking_dir / "tracklet.json").read_text()  # the empty state is saved
    win.close()


def _synthetic_run(tmp_path, occlusion_video):
    import cv2

    from reeftrack.config import load_config
    from reeftrack.io.run import prepare_run

    src = tmp_path / "clip.mp4"
    vw = cv2.VideoWriter(str(src), cv2.VideoWriter_fourcc(*"mp4v"), 30, (160, 120))
    for fr in occlusion_video:
        vw.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
    vw.release()
    cfg = load_config({"paths": {"data_root": str(tmp_path / "runs")}, "video": {"proxy_height": 120, "crf": 0}})
    return prepare_run(src, cfg=cfg, name="t", log=lambda *_: None)


@pytest.mark.gui
@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg needed")
def test_gui_behaviour_annotation(tmp_path, occlusion_video, monkeypatch):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    import csv

    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication

    from reeftrack.gui import app as gui_app
    from reeftrack.gui.behaviour_panel import BehaviourDialog

    run = _synthetic_run(tmp_path, occlusion_video)
    qapp = QApplication.instance() or QApplication([])

    # the dialog itself: OK only once a behaviour is chosen; shows the ethogram definition
    d = BehaviourDialog(["Calm swimming", "Foraging"], 3, 9, 50, 30.0,
                        definitions={"Foraging": "Fish approaches the substrate head-first."})
    ok = d.buttons.button(d.buttons.StandardButton.Ok)
    assert not ok.isEnabled()
    d.list.setCurrentRow(1)
    d.comment.setPlainText("nibbling algae")
    assert ok.isEnabled() and d.values() == ("Foraging", 3, 9, "nibbling algae")
    assert "head-first" in d.definition.text()

    # simulate the user picking a behaviour in the modal dialog
    choice = {"row": 0, "comment": "near bommie, 2nd fish visible"}  # row 0 = Foraging

    def fake_exec(self):
        self.list.setCurrentRow(choice["row"])
        self.comment.setPlainText(choice["comment"])
        return BehaviourDialog.DialogCode.Accepted

    monkeypatch.setattr(BehaviourDialog, "exec", fake_exec)
    win = gui_app.MainWindow(behaviour_only=True)
    win.annotator_name = "tester"
    win.open_run(run.root)
    qapp.processEvents()
    assert win.worker is None  # behaviour-only: SAM never loaded
    win._on_click(50, 60, Qt.MouseButton.LeftButton)
    assert win.pending is None  # clicks don't start mask tracking

    win.goto(5)
    win.mark_in()
    win.goto(15)
    win.mark_out()  # opens the dialog -> event saved
    path = run.root / "annotations" / "behaviours.csv"
    rows = list(csv.DictReader(open(path)))
    assert len(rows) == 1
    r = rows[0]
    assert (r["behaviour"], r["start_frame"], r["end_frame"]) == ("Foraging", "5", "15")
    assert r["comment"] == "near bommie, 2nd fish visible" and r["annotator"] == "tester"
    assert r["source_video"].endswith("clip.mp4") and win.marks == [None, None]

    # overlapping second event, marked backwards (end before start)
    choice.update(row=11, comment="")  # row 11 = Calm swimming
    win.goto(20)
    win.mark_in()
    win.goto(10)
    win.mark_out()
    assert [e.behaviour for e in win.blog.active_at(12)] == ["Foraging", "Calm swimming"]
    assert len(win.timeline.behaviours) == 2 and win.bpanel.table.rowCount() == 2

    # edit + delete through the table
    win.bpanel.table.selectRow(0)
    choice.update(row=0, comment="edited")
    win.edit_behaviour()
    win.bpanel.table.selectRow(1)
    win.delete_behaviour(confirm=False)
    rows = list(csv.DictReader(open(path)))
    assert len(rows) == 1 and rows[0]["comment"] == "edited"
    win.close()


@pytest.mark.gui
@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg needed")
def test_gui_loop_annotation(tmp_path, occlusion_video, monkeypatch):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    import csv

    from PySide6.QtWidgets import QApplication

    from reeftrack.gui import app as gui_app
    from reeftrack.gui.behaviour_panel import LoopDialog

    run = _synthetic_run(tmp_path, occlusion_video)
    # a stereo trajectory: fish goes out 1 m along x and comes back to 0.1 m from the start
    (run.root / "fusion_stereo").mkdir()
    lines = ["proxy_frame,x,y,z,kind"]
    for f in range(0, 50):
        x = f / 20 if f <= 20 else max(0.1, 1 - (f - 20) / 20)
        lines.append(f"{f},{x},0,0,measured")
    (run.root / "fusion_stereo" / "trajectory.csv").write_text("\n".join(lines) + "\n")

    qapp = QApplication.instance() or QApplication([])
    seen = {}

    def fake_exec(self):
        seen["thumbs"] = self.findChildren(type(self.duration))  # labels incl. the two thumbnails
        self.confidence.setCurrentText(seen.get("conf", "probable"))
        self.landmark.setText("big bommie")
        self.comment.setPlainText("came back from the left")
        return LoopDialog.DialogCode.Accepted

    monkeypatch.setattr(LoopDialog, "exec", fake_exec)
    win = gui_app.MainWindow(behaviour_only=True)
    win.annotator_name = "tester"
    win.open_run(run.root)
    win.tabs.setCurrentWidget(win.lpanel)
    qapp.processEvents()

    win.goto(2)
    win._dispatch("in")  # I on the Loops tab -> loop start
    assert win.loop_marks == [2, None] and win.marks == [None, None]  # behaviour marks untouched
    win.goto(40)
    win.render()  # draws the picture-in-picture of the start frame without error
    win._dispatch("out")  # O -> dialog -> saved
    rows = list(csv.DictReader(open(run.root / "annotations" / "loops.csv")))
    assert len(rows) == 1
    r = rows[0]
    assert (r["start_frame"], r["end_frame"], r["confidence"], r["landmark"]) == ("2", "40", "probable", "big bommie")
    assert r["units"] == "m" and float(r["return_distance"]) == pytest.approx(0.0, abs=1e-6)  # back at x=0.1
    assert float(r["max_excursion"]) == pytest.approx(0.9, abs=0.01)  # from x=0.1 at frame 2 out to x=1
    assert len(win.timeline.loops) == 1 and win.lpanel.table.rowCount() == 1
    assert "Loop 1" in win.lpanel.active.text() or "loop 1" in win.lpanel.active.text()

    # too short a loop is rejected (dialog OK disabled) -> nothing saved; edit + delete
    d = LoopDialog(5, 5, 50, 30.0)
    assert not d.buttons.button(d.buttons.StandardButton.Ok).isEnabled()
    win.lpanel.table.selectRow(0)
    seen["conf"] = "possible"
    win.edit_loop()
    assert win.loops.events[0].confidence == "possible"
    win.lpanel.table.selectRow(0)
    win.delete_loop(confirm=False)
    assert list(csv.DictReader(open(run.root / "annotations" / "loops.csv"))) == []
    win.close()


@pytest.mark.gui
@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg needed")
def test_gui_library_annotation(tmp_path, monkeypatch):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    import csv

    from PySide6.QtWidgets import QApplication

    from reeftrack.annotation import events
    from reeftrack.gui import app as gui_app
    from reeftrack.gui.behaviour_panel import BehaviourDialog
    from reeftrack.library import Library, LibrarySettings
    from tests.test_library import REL, _write_video

    monkeypatch.setenv("REEFTRACK_HOME", str(tmp_path / "home"))
    drive, rfs = tmp_path / "drive" / "originaldata", tmp_path / "RFS"
    for d in (drive, rfs / "compressed_videos", rfs / "annotations"):
        d.mkdir(parents=True)
    LibrarySettings(video_root=str(drive), compressed_root=str(rfs / "compressed_videos"),
                    annotations_root=str(rfs / "annotations"), cache_dir=str(tmp_path / "cache"),
                    height=240, bitrate="2M").save()
    video = drive / REL
    _write_video(video)

    monkeypatch.setattr(BehaviourDialog, "exec", lambda self: (self.list.setCurrentRow(1),
                                                               BehaviourDialog.DialogCode.Accepted)[1])
    monkeypatch.setattr("reeftrack.devices.tracking_available", lambda: False)  # the light annotator install
    qapp = QApplication.instance() or QApplication([])
    win = gui_app.MainWindow(library=True)
    win.annotator_name = "Anna"
    win.open_video(video, choice="compress")  # compress -> copy to cache -> open, in the background
    win.worker.wait(60000)
    qapp.processEvents()
    lib = Library()
    rel = lib.rel(video)
    assert win.run is not None and win.run.root == lib.annotation_dir(rel) and not win.run.video_is_raw
    assert lib.compressed_info(rel) is not None
    assert win.tabs.currentWidget() is win.bpanel and not win.tabs.isTabEnabled(0)

    win.goto(2)
    win.mark_in()
    win.goto(8)
    win.mark_out()
    shared = win.run.root / "behaviours_anna.csv"
    assert len(list(csv.DictReader(open(shared)))) == 1 and not win.save_banner.isVisible()

    real = events.IntervalLog._atomic_write
    monkeypatch.setattr(events.IntervalLog, "_atomic_write",
                        staticmethod(lambda p, t: (_ for _ in ()).throw(OSError("Host is down")) if p == shared
                                     else real(p, t)))
    win.goto(12)
    win.mark_in()
    win.goto(14)
    win.mark_out()
    assert not win.save_banner.isHidden()  # red warning while RFS is unreachable
    monkeypatch.setattr(events.IntervalLog, "_atomic_write", staticmethod(real))
    win.save()  # Ctrl+S once RFS is back
    assert win.save_banner.isHidden() and len(list(csv.DictReader(open(shared)))) == 2
    win.close()


@pytest.mark.gui
@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg needed")
def test_gui_gap_filling_and_timeline_selection(tmp_path, occlusion_video, monkeypatch):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    from reeftrack.gui import app as gui_app
    from reeftrack.gui.behaviour_panel import BehaviourDialog

    run = _synthetic_run(tmp_path, occlusion_video)  # 50 frames
    pick = {"row": 11}  # Calm swimming
    seen = {}

    def fake_exec(self):
        seen["range"] = (self.start.value(), self.end.value())
        self.list.setCurrentRow(pick["row"])
        return BehaviourDialog.DialogCode.Accepted

    monkeypatch.setattr(BehaviourDialog, "exec", fake_exec)
    qapp = QApplication.instance() or QApplication([])
    win = gui_app.MainWindow(behaviour_only=True)
    win.annotator_name = "t"
    win.open_run(run.root)
    win.resize(1200, 800)
    win.show()
    qapp.processEvents()

    # interval annotation first
    win.goto(10)
    win.mark_in()
    win.goto(20)
    win.mark_out()
    assert win.blog.gaps() == [(0, 9), (21, 49)] and "2 gaps" in win.bpanel.coverage.text()

    # G from frame 0 selects the gap we're in; B opens the dialog pre-filled with the whole gap
    win.goto(0)
    win.jump_gap(+1)
    assert win.marks == [0, 9]
    win._dispatch("add")
    assert seen["range"] == (0, 9) and win.blog.gaps() == [(21, 49)]

    # gap-fill mode off (default): clicking a gap only navigates, it never replaces an open start mark
    win.goto(25)
    win.mark_in()
    win._on_lane_clicked("behaviour", 30, None, False)
    assert win.marks == [25, None]
    win.bpanel.gap_mode.setChecked(True)
    win._on_lane_clicked("behaviour", 30, None, False)
    assert win.marks == [25, None]  # still protected while the range is open
    win.clear_marks()

    # gap-fill mode on: clicking the remaining gap selects it; double-clicking opens the dialog for it
    pick["row"] = 13  # Out of view
    win._on_lane_clicked("behaviour", 30, None, False)
    assert win.marks == [21, 49]
    win._on_lane_clicked("behaviour", 30, None, True)
    assert seen["range"] == (21, 49) and win.blog.gaps() == []
    assert "Every frame" in win.bpanel.coverage.text()

    # a real mouse click on a coloured chunk highlights its row in the table (and the chunk)
    qapp.processEvents()
    win.timeline.repaint()
    ltop, lh, rows, _ = win.timeline._layout["behaviour"]
    first = next(r for r in rows if r[1] == 10)  # the original 10-20 event
    QTest.mouseClick(win.timeline, Qt.MouseButton.LeftButton, pos=QPoint(int(win.timeline._x(15)), int(ltop + 2)))
    qapp.processEvents()
    assert win.bpanel.selected_event_id() == first[4]
    assert win.timeline.highlight.get("behaviour") == first[4]
    win.close()


@pytest.mark.gui
@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg needed")
def test_gui_offline_compressed_video(tmp_path, monkeypatch):
    """No hard drive, no RFS: open the compressed copy, annotations saved to a local folder."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    import csv

    from PySide6.QtWidgets import QApplication

    from reeftrack.gui import app as gui_app
    from reeftrack.gui.behaviour_panel import BehaviourDialog
    from reeftrack.library import Library, LibrarySettings
    from tests.test_library import REL, _write_video

    monkeypatch.setenv("REEFTRACK_HOME", str(tmp_path / "home"))
    drive, rfs = tmp_path / "drive" / "originaldata", tmp_path / "RFS"
    for d in (drive, rfs / "compressed_videos", rfs / "annotations"):
        d.mkdir(parents=True)
    server = Library(LibrarySettings(video_root=str(drive), compressed_root=str(rfs / "compressed_videos"),
                                     annotations_root=str(rfs / "annotations"), cache_dir=str(tmp_path / "c"),
                                     height=240, bitrate="2M"))
    _write_video(drive / REL)
    out = server.compress(drive / REL)
    got = tmp_path / "Downloads"
    got.mkdir()
    shutil.copy(out, got / out.name)
    shutil.copy(server.sidecar_path(server.rel(drive / REL)), got)

    local = tmp_path / "laptop_annotations"
    local.mkdir()
    LibrarySettings(video_root="", compressed_root="", annotations_root=str(local)).save()  # her settings
    monkeypatch.setattr(BehaviourDialog, "exec", lambda self: (self.list.setCurrentRow(0),
                                                               BehaviourDialog.DialogCode.Accepted)[1])
    qapp = QApplication.instance() or QApplication([])
    win = gui_app.MainWindow(library=True)
    win.annotator_name = "Anna"
    win.open_compressed(got / out.name)
    qapp.processEvents()
    assert win.run.root == local / "Maldives/2024_02_14/AM/Cait/Left/GX010703" and win.n == 30
    win.goto(3)
    win.mark_in()
    win.goto(6)
    win.mark_out()
    rows = list(csv.DictReader(open(win.run.root / "behaviours_anna.csv")))
    assert rows[0]["behaviour"] == "Foraging" and rows[0]["source_video"] == REL
    win.close()


@pytest.mark.gui
@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg needed")
def test_gui_library_mask_tracking_saved_per_annotator(tmp_path, monkeypatch):
    """Full environment + library video: masks are saved in the video's annotation folder as
    tracking_<name>/ (local first), then `sync_annotations` carries them to the shared folder."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication

    from reeftrack.gui import app as gui_app
    from reeftrack.library import Library, LibrarySettings, sync_annotations
    from reeftrack.tracking import session as session_mod
    from reeftrack.tracking.backends import FakeBackend
    from tests.test_library import REL, _write_video

    monkeypatch.setenv("REEFTRACK_HOME", str(tmp_path / "home"))
    drive, rfs = tmp_path / "drive" / "originaldata", tmp_path / "RFS"
    for d in (drive, rfs / "compressed_videos", rfs / "annotations"):
        d.mkdir(parents=True)
    server = Library(LibrarySettings(video_root=str(drive), compressed_root=str(rfs / "compressed_videos"),
                                     annotations_root=str(rfs / "annotations"), cache_dir=str(tmp_path / "c"),
                                     height=240, bitrate="2M"))
    _write_video(drive / REL)
    out = server.compress(drive / REL)
    got = tmp_path / "Downloads"
    got.mkdir()
    shutil.copy(out, got / out.name)
    shutil.copy(server.sidecar_path(server.rel(drive / REL)), got)
    local = tmp_path / "laptop_annotations"
    local.mkdir()
    LibrarySettings(video_root="", compressed_root="", annotations_root=str(local)).save()

    monkeypatch.setattr("reeftrack.devices.tracking_available", lambda: True)
    # the synthetic clip is plain grey: 'track' the whole frame (the default box tracker: a whole-frame box)
    monkeypatch.setattr(session_mod, "load_backend", lambda tc, device: FakeBackend((128, 128, 128), tol=255))
    from reeftrack.tracking.detector import BoxTracker

    whole = lambda f, c: (np.array([[0.0, 0.0, f.shape[1], f.shape[0]]]), np.array([0.9]))  # noqa: E731
    monkeypatch.setattr(session_mod, "load_box_tracker", lambda tc, device: BoxTracker(whole, tc.detector))
    qapp = QApplication.instance() or QApplication([])
    win = gui_app.MainWindow(library=True)
    from PySide6.QtCore import QSettings

    win.settings = QSettings(str(tmp_path / "gui.ini"), QSettings.Format.IniFormat)  # not the real user settings
    assert not win.behaviour_only  # tracking is offered on library videos
    win.annotator_name = "Rosie"
    win.open_compressed(got / out.name)
    win.worker.wait(5000)
    qapp.processEvents()
    assert win.tabs.isTabEnabled(0) and win.run.annotator == "Rosie"
    win.goto(2)
    win._on_click(160, 120, Qt.MouseButton.LeftButton)
    win.worker.wait(5000)
    qapp.processEvents()
    win.commit_click()
    win.worker.wait(10000)
    qapp.processEvents()
    folder = win.run.root / "tracking_rosie"
    assert win.session.tracklet.segments and (folder / "tracklet.json").exists()
    assert win.session.tracklet.segments[0].tracker == "rtdetr"
    assert (folder / "masks.npz").exists() and (folder / "tracklet.csv").exists()
    assert not (win.run.root / "tracking").exists()
    assert win.n == 30 and tuple(win.session.tracklet.shape) == (240, 320)  # compressed copy's size

    # someone else's labels on this video show read-only: picker, timeline strip, J jumps to 'Out of view'
    from reeftrack.annotation.behaviour import BehaviourLog
    from reeftrack.config import DEFAULT_BEHAVIOURS

    assert not win.others_box.isEnabled() and "others" not in win.timeline.lanes
    cait = BehaviourLog.for_run(win.run, DEFAULT_BEHAVIOURS, "Cait")
    cait.add("Out of view", 12, 16, annotator="Cait")
    win._refresh_others()
    assert win.others_box.isEnabled() and win.others_box.currentData() == "all"
    assert [e.label for e in win.ref_events] == ["Out of view"] and win.timeline.lanes["others"][0]
    win.goto(0)
    win.jump_out_of_view(+1)
    assert win.cur == 12
    win.others_box.setCurrentIndex(0)  # Off
    assert not win.ref_events and "others" not in win.timeline.lanes
    assert win.blog.path.name == "behaviours_rosie.csv" and not win.blog.events  # hers stay separate
    win.close()

    # reopening as someone else starts from their own (empty) tracking; reopening as Rosie restores hers
    from reeftrack.io.run import Run

    run = Run.open(local / "Maldives/2024_02_14/AM/Cait/Left/GX010703")
    assert run.tracking_dir == folder  # the only annotator's tracking is picked without asking
    run.annotator = "Ben"
    assert run.tracking_dir.name == "tracking_ben"

    # later: bulk transfer to the shared annotations folder
    shared = rfs / "annotations"
    counts = sync_annotations(local, shared, log=lambda *_: None)
    dst = shared / "Maldives/2024_02_14/AM/Cait/Left/GX010703/tracking_rosie"
    assert counts["copied"] >= 1 and (dst / "tracklet.json").exists() and (dst / "masks.npz").exists()
    assert (dst / "tracklet.json").read_bytes() == (folder / "tracklet.json").read_bytes()
    assert not list(shared.rglob("*.partial"))
    assert sync_annotations(local, shared, log=lambda *_: None)["copied"] == 0  # idempotent


@pytest.mark.gui
@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg needed")
def test_gui_rotate_view(tmp_path, occlusion_video):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication

    from reeftrack.gui import app as gui_app

    run = _synthetic_run(tmp_path, occlusion_video)
    qapp = QApplication.instance() or QApplication([])
    win = gui_app.MainWindow(behaviour_only=True)
    win.annotator_name = "tester"
    win.open_run(run.root)
    h, w = win.reader[0].shape[:2]
    pm = win.view._item.pixmap()
    assert (pm.width(), pm.height()) == (w, h)
    win.rotate_view(90)
    pm = win.view._item.pixmap()
    assert (pm.width(), pm.height()) == (h, w)  # portrait on screen
    assert run.meta()["view"]["rotation"] == 90  # remembered for this video
    seen = []
    win._on_click = lambda x, y, b: seen.append((x, y))
    win._on_view_click(h - 20, 30, Qt.MouseButton.LeftButton)  # screen point -> video pixel
    assert seen == [(30, 20)]
    win.rotate_view(-90)
    assert win.rotation == 0
    win.rotate_view(-90)
    win.close()

    again = gui_app.MainWindow(behaviour_only=True)
    again.annotator_name = "tester"
    again.open_run(run.root)
    assert again.rotation == 270
    again.close()
    qapp.processEvents()


def test_worker_threads_get_a_large_stack():
    """Qt's default macOS thread stack (512 KB) is overflowed by numpy 1.x's OpenBLAS inside
    np.linalg.solve (the tracker's motion gate) -> 'bus error' the moment tracking starts."""
    import numpy as np
    from PySide6.QtWidgets import QApplication

    from reeftrack.gui.app import Worker

    qapp = QApplication.instance() or QApplication([])
    w = Worker(lambda emit, stop: float(np.linalg.solve(np.array([[4.0, 1.0], [1.0, 3.0]]), np.ones(2)).sum()))
    assert w.stackSize() >= 16 * 1024 * 1024
    got = []
    w.done.connect(got.append)
    w.start()
    assert w.wait(10_000)
    qapp.processEvents()
    assert got and np.isfinite(got[0])  # ran to completion


@pytest.mark.gui
@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg needed")
def test_gui_box_tracking_and_box_editing(tmp_path, occlusion_video, monkeypatch):
    """Default tracker = RT-DETR boxes: click -> box preview -> track; V edits the box (or draws one)."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    import cv2
    from PySide6.QtCore import QSettings, Qt
    from PySide6.QtWidgets import QApplication

    from reeftrack.config import load_config
    from reeftrack.gui import app as gui_app
    from reeftrack.io.run import prepare_run
    from reeftrack.tracking import session as session_mod
    from reeftrack.tracking.detector import BoxTracker
    from tests.test_detector import colour_detector

    src = tmp_path / "clip.mp4"
    vw = cv2.VideoWriter(str(src), cv2.VideoWriter_fourcc(*"mp4v"), 30, (160, 120))
    for fr in occlusion_video:
        vw.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
    vw.release()
    cfg = load_config({"paths": {"data_root": str(tmp_path / "runs")}, "video": {"proxy_height": 120, "crf": 0}})
    run = prepare_run(src, cfg=cfg, name="t", log=lambda *_: None)
    det = colour_detector(colours=((255, 0, 0),))
    monkeypatch.setattr(session_mod, "load_box_tracker", lambda tc, device: BoxTracker(det, tc.detector))
    from reeftrack.tracking.backends import FakeBackend

    monkeypatch.setattr(session_mod, "load_backend", lambda tc, device: FakeBackend(tol=60))

    qapp = QApplication.instance() or QApplication([])
    win = gui_app.MainWindow()
    win.settings = QSettings(str(tmp_path / "gui.ini"), QSettings.Format.IniFormat)
    win.open_run(run.root)
    win.worker.wait(5000)
    qapp.processEvents()
    assert win.session.mode == "box" and win.mode_box.currentData() == "box"
    assert not win.fast.isVisibleTo(win)  # SAM-only option hidden
    assert "Edit box" in win.btn_edit.text()

    win.goto(5)
    win._on_click(20 + 2.5 * 5, 60, Qt.MouseButton.LeftButton)
    win.worker.wait(5000)
    qapp.processEvents()
    assert win.pending is not None
    win.commit_click()
    win.worker.wait(10000)
    qapp.processEvents()
    tr = win.session.tracklet
    assert len(tr.segments) == 1 and tr.segments[0].tracker == "rtdetr" and tr.segments[0].end == 19

    win.goto(10)  # V: the box becomes editable; a dragged corner keeps it a box; Enter re-tracks from it
    win.toggle_edit()
    assert win.edit["box"] and len(win.edit["poly"]) == 4
    x = 20 + 2.5 * 10
    win._on_polygon_edited([list(win._to_display(*q)) for q in ([x - 10, 50], [x + 10, 50], [x + 10, 70], [x - 9, 71])])
    xs = sorted({round(q[0], 1) for q in win.edit["poly"]})
    assert len(win.edit["poly"]) == 4 and xs == [round(x - 10, 1), round(x + 10, 1)]
    win.commit_click()
    win.worker.wait(10000)
    qapp.processEvents()
    seg = win.session.tracklet.segments[-1]
    assert seg.prompt_frame == 10 and seg.prompt_polygon and win.session.tracklet.owner(12) == seg.segment_id

    win.goto(35)  # untracked frame: V, then drag a box around the fish by hand
    win.toggle_edit()
    assert win.edit["box"] and win.edit["poly"] == []
    x = 20 + 2.5 * 35
    (a, b), (c, d) = win._to_display(x - 9, 51), win._to_display(x + 9, 69)
    win._on_box(a, b, c, d)
    assert win.zoom is None and len(win.edit["poly"]) == 4  # the drag drew the box, it did not zoom
    win.commit_click()
    win.worker.wait(10000)
    qapp.processEvents()
    assert win.session.tracklet.owner(35) is not None and win.session.tracklet.owner(30) is not None

    win.mode_box.setCurrentIndex(win.mode_box.findData("sam"))  # the picker switches trackers (remembered)
    win.worker.wait(5000)
    assert win.session.mode == "sam" and win.settings.value("tracker_mode") == "sam"
    win.close()
