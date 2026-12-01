"""reef-track GUI: play the clip, click the focal fish, patch breaks.

Workflow
  1. Play / scrub to a frame where the fish is clearly visible, left-click it.
     -> a white dashed preview mask appears (SAM, single frame).
  2. Enter (or "Track") commits: the tracker runs forward (and back-fills) live.
     The view follows the tracker; Stop interrupts.
  3. When the fish is lost the segment ends (red tick on the timeline). Press N to jump to
     the next break, scrub until the fish is back, click it again -> new segment that also
     tracks *backwards* to close the gap from the other side.
  4. Clicking a frame that is already tracked corrects it from that frame on.
  5. SAM went wrong near the end of a segment? Go to the first bad frame and press X: that frame
     and everything after it in the segment is deleted (Shift+X: it and everything before).
     Ctrl+Z undoes the last change (tracking, trim or delete), several steps back.
  Tracklets autosave to <run>/tracking/ after every change (library videos: tracking_<annotator>/).

Behaviour annotation (Behaviour tab; can run alongside tracking, or alone with --behaviour-only)
  I at the first frame of a behaviour, O at the last frame -> a dialog asks for the
  behaviour (required; click or press its number key) and an optional comment -> one row in
  <run>/annotations/behaviours.csv (saved immediately). Events may overlap.

Loops (Loops tab): the fish returns to a place it has already been. I at the loop's start,
  O when it is back at that spot (a picture-in-picture of the start frame helps you compare)
  -> confidence, landmark, comment -> one row in <run>/annotations/loops.csv, with 3D return
  distance / path length / max excursion filled in from the fish trajectory when available.
  I / O / B act on whichever annotation tab is open.

Keys: Space play/pause · ←/→ ±1 frame · Shift+←/→ ±1 s · N/P next/prev break · Enter track
      Esc cancel · X / Shift+X cut segment from / up to here · Ctrl+Z undo · M toggle masks · Ctrl+S save
      I / O mark behaviour start / end · B add behaviour for the marked range
"""

from __future__ import annotations

import logging
import sys
import time
import traceback
from pathlib import Path

import numpy as np
from PySide6.QtCore import QSettings, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QAction, QColor, QKeySequence, QPalette, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSlider,
    QSpinBox,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from reeftrack import enhance
from reeftrack.gui.behaviour_panel import LOOP_COLOUR, BehaviourDialog, BehaviourPanel, LoopDialog, LoopPanel
from reeftrack.gui.overlay import (
    PREVIEW,
    behaviour_colour,
    draw_labels,
    draw_marker,
    draw_mask,
    draw_pip,
    rotate,
    rotate_xy,
    segment_colour,
    unrotate_xy,
)
from reeftrack.gui.widgets import Timeline, VideoView
from reeftrack.tracking.polygon import insert_vertex, mask_to_polygon
from reeftrack.tracking.roi import FishFollower, crop, fit_box

log = logging.getLogger("reeftrack.gui")

ZOOM_W = 1280  # zoomed crops are upscaled to this width before overlays are drawn (crisp outlines)
ZOOM_COLOUR = (0, 229, 255)
ENHANCE_W = 960  # full view with enhancement on: work at about the panel's size, so even MobileIE keeps 30 fps

STYLE = """
QMainWindow, QWidget { background: #0f1a21; color: #dde6ea; font-size: 13px; }
QGroupBox { border: 1px solid #24343f; border-radius: 6px; margin-top: 14px; padding: 8px; }
QGroupBox::title { subcontrol-origin: margin; left: 8px; color: #7fd6e8; font-weight: 600; }
QPushButton { background: #1d2d38; border: 1px solid #2c4352; border-radius: 5px; padding: 6px 10px; }
QPushButton:hover { background: #26404f; }
QPushButton:disabled { color: #5d6f79; border-color: #1f2c35; }
QPushButton#primary { background: #0f7c8c; border-color: #13a3b8; font-weight: 600; }
QPushButton#primary:hover { background: #1395a8; }
QPushButton#danger { background: #7c1f2a; border-color: #a83240; }
QListWidget { background: #13222b; border: 1px solid #24343f; border-radius: 5px; }
QListWidget::item:selected { background: #26404f; }
QProgressBar { border: 1px solid #24343f; border-radius: 4px; text-align: center; height: 14px; }
QProgressBar::chunk { background: #13a3b8; }
QTableWidget { background: #13222b; border: 1px solid #24343f; gridline-color: #24343f; }
QHeaderView::section { background: #1d2d38; color: #9fb3bd; border: none; padding: 4px; }
QTabWidget::pane { border: 1px solid #24343f; border-radius: 6px; }
QTabBar::tab { background: #1d2d38; padding: 6px 14px; border-top-left-radius: 5px; border-top-right-radius: 5px; }
QTabBar::tab:selected { background: #0f7c8c; }
QLabel#hint { color: #ffd479; font-size: 13px; padding: 6px; background: #1a2730; border-radius: 5px; }
QSlider::groove:horizontal { height: 4px; background: #2c4352; }
QSlider::handle:horizontal { width: 12px; margin: -5px 0; border-radius: 6px; background: #13a3b8; }
"""


class Worker(QThread):
    """Run `fn(emit, stop)` off the GUI thread; `emit(obj)` -> progress signal."""

    progress = Signal(object)
    done = Signal(object)
    failed = Signal(str)

    # Qt gives threads only 512 KB of stack on macOS. Some maths libraries need far more (numpy
    # 1.x's OpenBLAS overflows it in np.linalg.solve -> "bus error" when tracking starts), so use
    # what Python gives its own threads and more.
    STACK_BYTES = 32 * 1024 * 1024

    def __init__(self, fn, parent=None):
        super().__init__(parent)
        self._fn = fn
        self._stop = False
        self.setStackSize(self.STACK_BYTES)

    def stop(self) -> None:
        self._stop = True

    def run(self) -> None:
        try:
            self.done.emit(self._fn(self.progress.emit, lambda: self._stop))
        except Exception as e:  # surfaced in a dialog, full trace in the terminal
            traceback.print_exc()
            self.failed.emit(f"{type(e).__name__}: {e}")


class MainWindow(QMainWindow):
    def __init__(self, config_path: Path | None = None, behaviour_only: bool = False, library: bool = False):
        super().__init__()
        self.config_path = config_path
        self.library = library  # annotate videos from the shared library (hard drive + RFS)
        # library videos can be mask-tracked too when the full environment (PyTorch) is installed;
        # the lightweight annotator install gets behaviour/loop annotation only
        if library and not behaviour_only:
            from reeftrack.devices import tracking_available

            behaviour_only = not tracking_available()
        self.behaviour_only = behaviour_only
        self.blog = None  # BehaviourLog of the open run
        self.marks: list[int | None] = [None, None]  # behaviour start / end being marked
        self.loops = None  # LoopLog of the open run
        self.loop_marks: list[int | None] = [None, None]
        self.settings = QSettings("reeftrack", "reeftrack-gui")
        self.annotator_name = str(self.settings.value("annotator", "") or "")
        self.run = None
        self.cfg = None
        self.session = None
        self.reader = None
        self.fmap = None
        self.cur = 0
        self._frame_shape: tuple[int, ...] | None = None  # unrotated shape of the frame on screen
        self.rotation = 0  # display rotation (degrees clockwise); clicks are mapped back to the video's pixels
        # (frame, click xy, preview mask, SAM window or None, enhancement SAM saw or None)
        self.pending: tuple[int, tuple[float, float], np.ndarray, tuple | None, str | None] | None = None
        # Zoom view: drag a box around a small fish -> the box fills the view and follows the fish.
        # Display only; while zoomed, SAM is also given only that window (see tracking.roi).
        self.zoom: FishFollower | None = None
        self.zoom_on = False
        self._shown_rect: tuple | None = None  # window on screen for the current frame (zoomed)
        self._xform = (0.0, 0.0, 1.0)  # displayed image -> video pixels: x = x0 + u / scale
        # Mask editing: {"frame": f, "poly": [[x, y], ...] in video pixels}; Enter re-tracks from it
        self.edit: dict | None = None
        self.worker: Worker | None = None
        self._track_t0 = 0.0
        self._track_n = 0

        self.setWindowTitle("reef-track")
        self.resize(1500, 900)
        self._build_ui()
        self._build_shortcuts()
        self.play_timer = QTimer(self)
        self.play_timer.timeout.connect(self._tick)
        self._set_enabled(False)

    # ------------------------------------------------------------------ UI
    def _build_ui(self) -> None:
        self.view = VideoView()
        self.view.clicked.connect(self._on_view_click)
        self.view.box_drawn.connect(self._on_box)
        self.view.polygon_edited.connect(self._on_polygon_edited)
        self.timeline = Timeline()
        self.timeline.seek.connect(self.goto)
        self.timeline.lane_clicked.connect(self._on_lane_clicked)

        self.btn_prev10 = QPushButton("⏪")
        self.btn_prev = QPushButton("◀")
        self.btn_play = QPushButton("▶  Play")
        self.btn_next = QPushButton("▶")
        self.btn_next10 = QPushButton("⏩")
        for b, d in [(self.btn_prev10, -30), (self.btn_prev, -1), (self.btn_next, 1), (self.btn_next10, 30)]:
            b.clicked.connect(lambda _=False, d=d: self.goto(self.cur + d))
            b.setFixedWidth(44)
        self.btn_play.clicked.connect(self.toggle_play)
        self.btn_play.setFixedWidth(90)
        self.speed = QComboBox()
        self.speed.addItems(["0.25×", "0.5×", "1×", "2×", "4×"])
        self.speed.setCurrentIndex(2)
        self.speed.currentIndexChanged.connect(self._update_timer)
        self.frame_box = QSpinBox()
        self.frame_box.setKeyboardTracking(False)
        self.frame_box.valueChanged.connect(self.goto)
        self.time_label = QLabel("–")
        self.time_label.setStyleSheet("color:#9fb3bd")

        transport = QHBoxLayout()
        for w in (self.btn_prev10, self.btn_prev, self.btn_play, self.btn_next, self.btn_next10):
            transport.addWidget(w)
        transport.addSpacing(12)
        transport.addWidget(QLabel("speed"))
        transport.addWidget(self.speed)
        transport.addSpacing(12)
        transport.addWidget(QLabel("frame"))
        transport.addWidget(self.frame_box)
        transport.addWidget(self.time_label, 1)

        left = QWidget()
        lv = QVBoxLayout(left)
        lv.setContentsMargins(6, 6, 6, 6)
        lv.addWidget(self.view, 1)
        lv.addWidget(self.timeline)
        lv.addLayout(transport)

        # --- right panel
        self.hint = QLabel()
        self.hint.setObjectName("hint")
        self.hint.setWordWrap(True)

        self.btn_track = QPushButton("Track  ⏎")
        self.btn_track.setObjectName("primary")
        self.btn_track.clicked.connect(self.commit_click)
        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.clicked.connect(self.cancel_click)
        self.btn_stop = QPushButton("Stop tracking")
        self.btn_stop.setObjectName("danger")
        self.btn_stop.clicked.connect(self.stop_worker)
        self.progress = QProgressBar()
        self.progress.setVisible(False)
        self.track_status = QLabel("")
        self.track_status.setStyleSheet("color:#9fb3bd")
        act = QGroupBox("Tracking")
        av = QVBoxLayout(act)
        self.mode_box = QComboBox()  # which tracker the next click uses
        self.mode_box.addItem("Boxes: RT-DETR fish detector (fast)", "box")
        self.mode_box.addItem("Masks: SAM (slow, only if you need the outline)", "sam")
        self.mode_box.setToolTip("Boxes: the triggerfish detector draws a box around the fish on every frame; the track "
                                 "is the box centre. Several times faster than SAM. Masks: SAM traces the fish's outline "
                                 "(slow). Each segment keeps the tracker that made it; you can mix them in one video.")
        self.mode_box.currentIndexChanged.connect(lambda _: self._on_mode_changed())
        mrow = QHBoxLayout()
        mrow.addWidget(QLabel("Tracker"))
        mrow.addWidget(self.mode_box, 1)
        av.addLayout(mrow)
        row = QHBoxLayout()
        row.addWidget(self.btn_track, 2)
        row.addWidget(self.btn_cancel, 1)
        av.addLayout(row)
        self.btn_edit = QPushButton("Edit box by hand  V")
        self.btn_edit.setCheckable(True)
        self.btn_edit.setToolTip("Boxes: drag the box's corners / edges (or inside it to move it); with no box, drag one "
                                 "around the fish. Masks: drag the outline's points; with no mask, click around the fish. "
                                 "Enter re-tracks from your box / mask.")
        self.btn_edit.clicked.connect(lambda _=False: self.toggle_edit())
        av.addWidget(self.btn_edit)
        av.addWidget(self.btn_stop)
        av.addWidget(self.progress)
        av.addWidget(self.track_status)
        self.follow = QCheckBox("Follow tracker live")
        self.follow.setChecked(True)
        av.addWidget(self.follow)
        self.fast = QCheckBox("Fast: SAM on every 2nd frame")
        self.fast.setToolTip("About 2x faster tracking. SAM looks at every 2nd frame; the frames in between get its "
                             "mask moved along the fish's motion. Slightly less exact for small, fast fish. "
                             "Applies to the next Track.")
        self.fast.toggled.connect(self._on_fast_toggled)
        av.addWidget(self.fast)

        self.seg_list = QListWidget()
        self.seg_list.itemDoubleClicked.connect(lambda it: self.goto(it.data(Qt.ItemDataRole.UserRole)))
        self.btn_undo = QPushButton("Undo  Ctrl+Z")
        self.btn_undo.setToolTip("Undo the last change: tracking, trim or delete (several steps back)")
        self.btn_undo.clicked.connect(self.undo)
        self.btn_cut_after = QPushButton("✂ Cut from here →  X")
        self.btn_cut_after.setToolTip("Delete this frame and the rest of its segment (SAM went wrong from here on)")
        self.btn_cut_after.clicked.connect(lambda: self.trim("before"))
        self.btn_cut_before = QPushButton("✂ ← Cut up to here  ⇧X")
        self.btn_cut_before.setToolTip("Delete this frame and the start of its segment, up to here")
        self.btn_cut_before.clicked.connect(lambda: self.trim("after"))
        self.btn_del_seg = QPushButton("Delete this segment")
        self.btn_del_seg.setToolTip("Delete the whole segment shown on this frame")
        self.btn_del_seg.clicked.connect(self.delete_segment)
        self.btn_nextbreak = QPushButton("Next break  N")
        self.btn_nextbreak.clicked.connect(lambda: self.jump_break(+1))
        self.btn_prevbreak = QPushButton("Prev break  P")
        self.btn_prevbreak.clicked.connect(lambda: self.jump_break(-1))
        segs = QGroupBox("Tracklet")
        sv = QVBoxLayout(segs)
        self.coverage = QLabel("")
        sv.addWidget(self.coverage)
        sv.addWidget(self.seg_list, 1)
        r2 = QHBoxLayout()
        r2.addWidget(self.btn_prevbreak)
        r2.addWidget(self.btn_nextbreak)
        sv.addLayout(r2)
        r3 = QHBoxLayout()
        r3.addWidget(self.btn_cut_before)
        r3.addWidget(self.btn_cut_after)
        sv.addLayout(r3)
        r4 = QHBoxLayout()
        r4.addWidget(self.btn_del_seg)
        r4.addWidget(self.btn_undo)
        sv.addLayout(r4)

        disp = QGroupBox("Display")
        dv = QFormLayout(disp)
        self.show_masks = QCheckBox()
        self.show_masks.setChecked(True)
        self.show_masks.toggled.connect(lambda _: self.render())
        self.opacity = QSlider(Qt.Orientation.Horizontal)
        self.opacity.setRange(0, 90)
        self.opacity.setValue(45)
        self.opacity.valueChanged.connect(lambda _: self.render())
        dv.addRow("Masks (M)", self.show_masks)
        dv.addRow("Opacity", self.opacity)

        self.show_labels = QCheckBox()
        self.show_labels.setChecked(True)
        self.show_labels.toggled.connect(lambda _: self.render())
        dv.addRow("Labels", self.show_labels)
        self.others_box = QComboBox()  # other annotators' labels on this video, read-only
        self.others_box.setToolTip("Show other people's behaviour and loop labels on this video (read-only: their "
                                   "files are never changed). Extra strip on the timeline + labels on the video. "
                                   "J / Shift+J: next / previous stretch they marked 'Out of view'.")
        self.others_box.currentIndexChanged.connect(self._on_others_changed)
        self.ref_events: list = []
        dv.addRow("Others' labels", self.others_box)
        self.btn_zoom = QPushButton("Drag a box around the fish to zoom")
        self.btn_zoom.setCheckable(True)
        self.btn_zoom.setEnabled(False)
        self.btn_zoom.clicked.connect(lambda _=False: self.toggle_zoom())
        dv.addRow("Zoom (Z)", self.btn_zoom)
        self.enhance_box = QComboBox()
        self.enhance_box.addItem("Off", None)
        for name in enhance.METHODS:
            self.enhance_box.addItem(enhance.LABELS[name], name)
            if not enhance.available(name):
                i = self.enhance_box.count() - 1
                self.enhance_box.model().item(i).setEnabled(False)
                self.enhance_box.setItemData(i, "needs PyTorch (full reef-track environment)", Qt.ItemDataRole.ToolTipRole)
        self.enhance_box.setToolTip("Display only (the video is not changed). CLAHE: local contrast. Retinex: removes the "
                                    "water veil and colour cast. MobileIE: tiny CNN trained on underwater images (ICCV'25).")
        saved = self.settings.value("enhance", None)
        i = self.enhance_box.findData(saved) if saved else 0
        if i > 0 and enhance.available(saved):
            self.enhance_box.setCurrentIndex(i)
        self.enhance_box.currentIndexChanged.connect(self._on_enhance_changed)
        dv.addRow("Enhance (E)", self.enhance_box)
        self.enhance_sam = QCheckBox("SAM sees the enhanced image too")
        self.enhance_sam.setChecked(True)
        self.enhance_sam.setVisible(not self.behaviour_only)
        if not self.behaviour_only:
            dv.addRow("", self.enhance_sam)

        self.bpanel = BehaviourPanel()
        self.bpanel.seek.connect(self.goto)
        self.bpanel.btn_in.clicked.connect(self.mark_in)
        self.bpanel.btn_out.clicked.connect(self.mark_out)
        self.bpanel.btn_clear.clicked.connect(self.clear_marks)
        self.bpanel.btn_add.clicked.connect(self.add_behaviour)
        self.bpanel.btn_edit.clicked.connect(self.edit_behaviour)
        self.bpanel.btn_delete.clicked.connect(self.delete_behaviour)
        self.bpanel.btn_annotator.clicked.connect(lambda: self._ensure_annotator(force=True))
        self.bpanel.table.cellDoubleClicked.connect(lambda *_: self.edit_behaviour())
        self.bpanel.selected.connect(lambda eid: self.timeline.set_highlight("behaviour", eid))
        self.bpanel.btn_next_gap.clicked.connect(lambda: self.jump_gap(+1))
        self.bpanel.btn_prev_gap.clicked.connect(lambda: self.jump_gap(-1))

        self.lpanel = LoopPanel()
        self.lpanel.seek.connect(self.goto)
        self.lpanel.btn_in.clicked.connect(self.loop_in)
        self.lpanel.btn_out.clicked.connect(self.loop_out)
        self.lpanel.btn_clear.clicked.connect(self.clear_loop_marks)
        self.lpanel.btn_add.clicked.connect(self.add_loop)
        self.lpanel.btn_edit.clicked.connect(self.edit_loop)
        self.lpanel.btn_delete.clicked.connect(self.delete_loop)
        self.lpanel.btn_annotator.clicked.connect(lambda: self._ensure_annotator(force=True))
        self.lpanel.table.cellDoubleClicked.connect(lambda *_: self.edit_loop())
        self.lpanel.selected.connect(lambda eid: self.timeline.set_highlight("loops", eid))

        track_tab = QWidget()
        tv = QVBoxLayout(track_tab)
        tv.setContentsMargins(0, 0, 0, 0)
        tv.addWidget(act)
        tv.addWidget(segs, 1)
        self.tabs = QTabWidget()
        self.tabs.addTab(track_tab, "Tracking")
        self.tabs.addTab(self.bpanel, "Behaviour")
        self.tabs.addTab(self.lpanel, "Loops")
        self.tabs.currentChanged.connect(lambda _: self.render() if self.session else None)

        self.info = QLabel("No run loaded")
        self.info.setWordWrap(True)
        self.info.setStyleSheet("color:#9fb3bd")
        right = QWidget()
        rv = QVBoxLayout(right)
        rv.addWidget(self.info)
        rv.addWidget(self.hint)
        self.save_banner = QLabel()
        self.save_banner.setWordWrap(True)
        self.save_banner.setStyleSheet("background:#7c1f2a; color:white; padding:6px; border-radius:5px;")
        self.save_banner.setVisible(False)
        rv.addWidget(self.save_banner)
        rv.addWidget(self.tabs, 1)
        rv.addWidget(disp)
        right.setMinimumWidth(380)
        right.setMaximumWidth(540)

        split = QSplitter()
        split.addWidget(left)
        split.addWidget(right)
        split.setStretchFactor(0, 1)
        split.setSizes([1040, 460])  # room for the behaviour table's comment column
        self.setCentralWidget(split)

        m = self.menuBar().addMenu("&File")
        items = [("Open video from hard drive…", self.open_video_dialog, "Ctrl+O"),
                 ("Open compressed video…", self.open_compressed_dialog, "Ctrl+Shift+C"),
                 ("Library folders…", self.library_settings, "Ctrl+,"), ("Save", self.save, "Ctrl+S")]
        if not self.library:
            items = [("New run from video…", self.new_run, "Ctrl+N"), ("Open run…", self.open_run_dialog, "Ctrl+Shift+O"),
                     *items]
        for text, slot, key in items:
            a = QAction(text, self)
            a.setShortcut(QKeySequence(key))
            a.triggered.connect(slot)
            m.addAction(a)
        vm = self.menuBar().addMenu("&View")
        for text, step, key in [("Rotate clockwise", 90, "R"), ("Rotate anticlockwise", -90, "Shift+R")]:
            a = QAction(text, self)
            a.setShortcut(QKeySequence(key))
            a.triggered.connect(lambda _=False, step=step: self.rotate_view(step))
            vm.addAction(a)
        self.statusBar().showMessage("File → Open video from hard drive…" if self.library else
                                     "File → Open run…, New run from video… or Open video from hard drive…")

    def _build_shortcuts(self) -> None:
        keys = {
            "Space": self.toggle_play, "Left": lambda: self.goto(self.cur - 1), "Right": lambda: self.goto(self.cur + 1),
            "Shift+Left": lambda: self.goto(self.cur - self._fps_i()), "Shift+Right": lambda: self.goto(self.cur + self._fps_i()),
            "N": lambda: self.jump_break(+1), "P": lambda: self.jump_break(-1), "Return": self.commit_click,
            "Enter": self.commit_click, "Escape": self._escape, "Z": self.toggle_zoom, "E": self.cycle_enhance, "V": self.toggle_edit, "Ctrl+Z": self.undo,
            "X": lambda: self.trim("before"), "Shift+X": lambda: self.trim("after"),
            "M": lambda: self.show_masks.toggle(), "Home": lambda: self.goto(0),
            "End": lambda: self.goto(self.n - 1),
            "I": lambda: self._dispatch("in"), "O": lambda: self._dispatch("out"),
            "[": lambda: self._dispatch("in"), "]": lambda: self._dispatch("out"), "B": lambda: self._dispatch("add"),
            "G": lambda: self.jump_gap(+1), "Shift+G": lambda: self.jump_gap(-1),
            "J": lambda: self.jump_out_of_view(+1), "Shift+J": lambda: self.jump_out_of_view(-1),
        }
        for k, fn in keys.items():
            QShortcut(QKeySequence(k), self, activated=fn)

    def _set_enabled(self, loaded: bool) -> None:
        busy = self.worker is not None and self.worker.isRunning()
        for w in (self.btn_prev10, self.btn_prev, self.btn_play, self.btn_next, self.btn_next10, self.frame_box,
                  self.btn_nextbreak, self.btn_prevbreak):
            w.setEnabled(loaded)
        self.btn_undo.setEnabled(loaded and not busy)
        self._sync_cut_buttons()
        for pnl in (self.bpanel, self.lpanel):
            for w in (pnl.btn_in, pnl.btn_out, pnl.btn_clear, pnl.btn_add, pnl.btn_edit, pnl.btn_delete):
                w.setEnabled(loaded)
        editing = self.edit is not None
        self.btn_track.setEnabled(loaded and not busy and (self.pending is not None or (editing and len(self.edit["poly"]) >= 3)))
        self.btn_cancel.setEnabled((self.pending is not None or editing) and not busy)
        what = "box" if self._box_mode() else "mask"
        self.btn_track.setText(f"Track from my {what}  ⏎" if editing else "Track  ⏎")
        self.btn_edit.setText(f"Edit {what} by hand  V")
        self.mode_box.setEnabled(not busy and not editing and not self.behaviour_only)
        self.fast.setVisible(not self._box_mode())
        self.enhance_sam.setVisible(not self.behaviour_only and not self._box_mode())
        self.btn_edit.setEnabled(loaded and not busy and not self.behaviour_only)
        self.btn_edit.setChecked(editing)
        self.btn_stop.setVisible(busy)

    # ------------------------------------------------------------------ run handling
    @property
    def n(self) -> int:
        return len(self.reader) if self.reader else 1

    def _fps_i(self) -> int:
        return int(round(self.fmap.proxy_fps)) if self.fmap else 30

    def open_run_dialog(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Open run directory", "data/runs")
        if d:
            self.open_run(Path(d))

    def new_run(self) -> None:
        from reeftrack.config import load_config
        from reeftrack.io.run import prepare_run
        from reeftrack.io.video import probe

        path, _ = QFileDialog.getOpenFileName(self, "Choose a video", "", "Video (*.mp4 *.MP4 *.mov *.MOV *.avi)")
        if not path:
            return
        try:
            info = probe(path)
        except Exception as e:
            QMessageBox.critical(self, "Cannot read video", str(e))
            return
        start, ok = QInputDialog.getInt(self, "Start frame", f"First source frame (0–{info.n_frames - 1}):", 0, 0,
                                        info.n_frames - 1)
        if not ok:
            return
        end, ok = QInputDialog.getInt(self, "End frame", "Last source frame:", info.n_frames - 1, start, info.n_frames - 1)
        if not ok:
            return
        name, ok = QInputDialog.getText(self, "Run name", "Run name:", text=f"{Path(path).stem}_{start}-{end}")
        if not ok:
            return
        cfg = load_config(self.config_path)
        self.statusBar().showMessage("Building proxy (decoding the source once; a few minutes for 4K)…")
        self.progress.setVisible(True)
        self.progress.setRange(0, 0)
        self._start_worker(lambda emit, stop: prepare_run(Path(path), start, end, name, cfg),
                           done=lambda run: (self.progress.setVisible(False), self.open_run(run.root)))

    def open_run(self, root) -> None:
        """Open a run folder (Path) or a prepared Run (library videos)."""
        from reeftrack.io.run import Run
        from reeftrack.io.video import FrameReader, RawFrameReader
        from reeftrack.tracking.session import TrackingSession

        try:
            self.run = root if isinstance(root, Run) else Run.open(root)
        except FileNotFoundError as e:
            QMessageBox.critical(self, "Not a run", str(e))
            return
        root = self.run.root
        self.cfg = self.run.config(self.config_path)
        self.fmap = self.run.frame_map()
        if not self.annotator_name and self.cfg.annotation.annotator:
            self.annotator_name = self.cfg.annotation.annotator
        if self.run.is_library:
            if not self._ensure_annotator():
                QMessageBox.warning(self, "Name needed", "Annotations are saved per annotator, so a name is needed.")
                return
            self.run.annotator = self.annotator_name  # masks go to tracking_<name>/, like behaviours_<name>.csv
        if self.reader:
            self.reader.close()
        self.reader = (RawFrameReader(self.run.proxy, self.fmap.stride) if self.run.video_is_raw
                       else FrameReader(self.run.proxy))
        if self.behaviour_only:  # no tracking model: don't import torch/transformers at all
            self.session = TrackingSession(self.reader, self.cfg.tracking, self._load_tracklet(), run=self.run)
        else:
            saved = self._load_tracklet()
            self.session = TrackingSession.from_run(self.run, self.cfg, frames=self.reader, fresh=True)
            if saved is not None:  # keep the saved masks, with this session's config/device noted
                saved.meta.update(self.session.tracklet.meta)
                self.session.tracklet = saved
            mode = str(self.settings.value("tracker_mode", "") or self.cfg.tracking.mode)  # this computer's last choice
            self.mode_box.blockSignals(True)
            self.mode_box.setCurrentIndex(max(0, self.mode_box.findData(mode)))
            self.mode_box.blockSignals(False)
            self.session.mode = self.mode_box.currentData()
            fast = self.settings.value("fast_tracking", None)  # this computer's last choice, else the config
            self.fast.setChecked(self.cfg.tracking.frame_step > 1 if fast is None else str(fast).lower() == "true")
            self._on_fast_toggled(self.fast.isChecked(), remember=False)
        self._load_logs()
        self._refresh_others()
        self.zoom, self.zoom_on = None, False
        self._sync_zoom_button()
        self.timeline.set_length(self.n)
        kf_path = self.run.recon_dir / "keyframes.json"
        if kf_path.exists():
            import json

            self.timeline.keyframes = np.asarray(json.loads(kf_path.read_text())["keyframes"])
        self.frame_box.setRange(0, self.n - 1)
        meta = self.run.meta()
        self.rotation = int(meta.get("view", {}).get("rotation", 0)) % 360
        if self.run.is_library:
            src = "original video (slower)" if self.run.video_is_raw else "compressed copy"
            track = "" if self.behaviour_only else f"<br>tracks: {self.run.tracking_dir.name}/ · tracker: {self._tracker_label()}"
            self.info.setText(f"<b>{meta['source']['rel']}</b><br>{self.n} frames @ {self.fmap.proxy_fps:.2f} fps · "
                              f"playing the {src}<br>saving to: {self.run.root}{track}")
            self.setWindowTitle(f"reef-track — {meta['source']['rel']}")
        else:
            self.info.setText(f"<b>{self.run.root.name}</b><br>{Path(meta['source']['path']).name} · source frames "
                              f"{meta['frames']['source_start']}–{meta['frames']['source_end']}<br>{self.n} frames @ "
                              f"{self.fmap.proxy_fps:.2f} fps · tracker: {self._tracker_label()}")
            self.setWindowTitle(f"reef-track — {self.run.root.name}")
        self._set_enabled(True)
        self.refresh_tracklet()
        self.refresh_behaviours()
        self.refresh_loops()
        self.goto(0, force=True)
        self.statusBar().showMessage(f"Opened {root}")
        if self.behaviour_only:
            self.tabs.setCurrentWidget(self.bpanel)
            self.tabs.setTabEnabled(0, False)
            if not self.run.is_library:
                self.info.setText(self.info.text().rsplit("· tracker:", 1)[0] + "· behaviour annotation only")
        else:
            self._warmup()

    def _box_mode(self) -> bool:
        return self.mode_box.currentData() == "box"

    def _tracker_label(self) -> str:
        return "RT-DETR boxes" if self._box_mode() else self.cfg.tracking.backend if self.cfg else "SAM"

    def _on_mode_changed(self, remember: bool = True) -> None:
        """Tracker picker: boxes (RT-DETR) or masks (SAM), for the next click; remembered on this computer."""
        mode = self.mode_box.currentData()
        if remember:
            self.settings.setValue("tracker_mode", mode)
        if self.session is None:
            self._set_enabled(False)
            return
        self.session.mode = mode
        self.pending = None
        self.edit = None
        self._set_enabled(True)
        if self.info.text().count("tracker:"):
            self.info.setText(self.info.text().rsplit("tracker:", 1)[0] + f"tracker: {self._tracker_label()}")
        if not self.behaviour_only:
            self._warmup()
        self.render()

    def _warmup(self) -> None:
        """Load the tracker's weights in the background so the first click is snappy."""
        sess = self.session
        self.warming = True
        self.statusBar().showMessage(f"Loading the {self._tracker_label()} tracker… {self._loading_note()}")
        self.progress.setVisible(True)
        self.progress.setRange(0, 0)  # busy indicator: a download gives no progress here

        def load(emit, stop):
            return sess.backend.name

        def ok(name):
            self.progress.setVisible(False)
            if name == "rtdetr":
                self.statusBar().showMessage("Tracker ready: RT-DETR boxes. Click the fish to start.")
                return
            note = "" if name == self.cfg.tracking.backend else f"  (fell back from {self.cfg.tracking.backend}: no access)"
            self.statusBar().showMessage(f"Tracker ready: {name}{note}. Click the fish to start.")
            self.info.setText(self.info.text().rsplit("tracker:", 1)[0] + f"tracker: {name}")

        self._start_worker(load, done=ok)
        self.worker.finished.connect(lambda: setattr(self, "warming", False))

    def _loading_note(self) -> str:
        """Tell people when the model has to be downloaded first (minutes), not just loaded (seconds)."""
        tc = self.cfg.tracking
        if self._box_mode():
            from reeftrack.tracking.detector import WEIGHTS_NAME, _home

            if (_home() / "models" / WEIGHTS_NAME).exists():
                return "(a few seconds)"
            return "First time on this computer: copying the detector (66 MB) from RFS."
        try:
            from huggingface_hub import try_to_load_from_cache

            cached = isinstance(try_to_load_from_cache(tc.model_ids[tc.backend], "model.safetensors"), str)
        except Exception:
            cached = True
        if cached:
            return "(a few seconds)"
        size = {"sam3": "~3.4 GB", "sam2": "~0.2 GB"}.get(tc.backend, "")
        return (f"First time on this computer: downloading the model ({size}), which can take several minutes. "
                "Clicks on the fish work once this says 'Tracker ready'.")

    # ------------------------------------------------------------------ playback
    def goto(self, f: int, force: bool = False) -> None:
        if not self.reader:
            return
        f = int(np.clip(f, 0, self.n - 1))
        if f == self.cur and not force:
            return
        if self.edit is not None and f != self.edit["frame"]:
            self.edit = None
            self._set_enabled(True)
            self.statusBar().showMessage("Mask edit discarded (moved to another frame).")
        self.cur = f
        self.frame_box.blockSignals(True)
        self.frame_box.setValue(f)
        self.frame_box.blockSignals(False)
        self.timeline.set_pos(f)
        self._sync_cut_buttons()
        self.render()

    def toggle_play(self) -> None:
        if not self.reader:
            return
        if self.play_timer.isActive():
            self.play_timer.stop()
            self.btn_play.setText("▶  Play")
        else:
            self._update_timer()
            self.play_timer.start()
            self.btn_play.setText("⏸  Pause")

    def _update_timer(self) -> None:
        mult = [0.25, 0.5, 1, 2, 4][self.speed.currentIndex()]
        fps = (self.fmap.proxy_fps if self.fmap else 30) * mult
        self.play_timer.setInterval(int(1000 / fps))

    def _tick(self) -> None:
        if self.cur >= self.n - 1:
            self.toggle_play()
            return
        self.goto(self.cur + 1)

    # ------------------------------------------------------------------ rendering
    def render(self) -> None:
        if not self.reader:
            return
        import cv2

        frame = self.reader[self.cur]
        tr = self.session.tracklet
        a = self.opacity.value() / 100
        ob = tr.obs.get(self.cur)
        rect = None
        if self.zoom_on and self.zoom is not None:
            rect = self.zoom.update(self.cur, frame, ob.centroid if ob is not None else None)
        self._shown_rect = rect
        enh = self._enhancer()
        vr = rect  # region of the video drawn on screen
        if vr is None and enh is not None and frame.shape[1] > ENHANCE_W:
            vr = (0, 0, frame.shape[1], frame.shape[0])  # enhance at screen resolution: keeps it real-time
        if vr is None:
            self._xform = (0.0, 0.0, 1.0)
            view_mask, view_xy = (lambda m: m), (lambda xy: xy)
            if enh is not None:
                frame = enh(frame)
        else:  # crop and rescale first, so outlines and markers are drawn at screen resolution
            out_w = ZOOM_W if rect is not None else ENHANCE_W
            sc = out_w / vr[2]
            size = (out_w, int(round(vr[3] * sc)))
            self._xform = (float(vr[0]), float(vr[1]), sc)
            img = crop(frame, vr)
            if rect is not None and enh is not None:
                img = enh(img)  # zoomed: enhance the native-resolution crop, exactly what SAM is given
            frame = cv2.resize(img, size, interpolation=cv2.INTER_CUBIC if sc > 1 else cv2.INTER_AREA)
            if rect is None and enh is not None:
                frame = enh(frame)

            def view_mask(m):
                return cv2.resize(crop(m.astype(np.uint8), vr), size, interpolation=cv2.INTER_NEAREST).astype(bool)

            def view_xy(xy):
                return (xy[0] - vr[0]) * sc, (xy[1] - vr[1]) * sc
        editing_here = self.edit is not None and self.edit["frame"] == self.cur
        if self.show_masks.isChecked() and not editing_here:  # while editing, the outline is the mask
            if ob is not None:
                m = tr.mask(self.cur)
                if m is not None:
                    is_box = getattr(tr.segment(ob.segment_id), "tracker", None) == "rtdetr"
                    frame = draw_mask(frame, view_mask(m), segment_colour(ob.segment_id), a * (0.3 if is_box else 1),
                                      outline=3)
            if self.pending and self.pending[0] == self.cur:
                frame = draw_mask(frame, view_mask(self.pending[2]), PREVIEW, a * 0.6, outline=3, dashed=True)
                frame = draw_marker(frame.copy(), view_xy(self.pending[1]), PREVIEW)
        for s in tr.segments:
            if s.prompt_frame == self.cur:
                frame = draw_marker(frame.copy(), view_xy(s.prompt_xy), segment_colour(s.segment_id))
        if rect is not None:  # cyan frame: you are looking at a zoomed, fish-following window
            cv2.rectangle(frame, (0, 0), (frame.shape[1] - 1, frame.shape[0] - 1), ZOOM_COLOUR, 6)
        self._frame_shape = frame.shape
        frame = rotate(frame, self.rotation)  # labels and inset are drawn upright on the rotated view
        if self.blog and self.show_labels.isChecked():
            cats = self.blog.categories
            labels = [(e.behaviour, behaviour_colour(e.behaviour, cats)) for e in self.blog.active_at(self.cur)]
            for lp in (self.loops.active_at(self.cur) if self.loops else []):
                where = "start" if self.cur == lp.start_frame else "return" if self.cur == lp.end_frame else "in"
                labels.append((f"Loop {lp.event_id} ({where})", LOOP_COLOUR))
            for ev in self.ref_events:  # other annotators' labels (read-only)
                if ev.contains(self.cur):
                    colour = behaviour_colour(ev.label, cats) if ev.kind == "behaviours" else LOOP_COLOUR
                    labels.append((f"{ev.who}: {ev.label}", colour))
            if enh is not None:
                labels.append((f"Enhanced: {self.enhance_box.currentText()}  (E)", ZOOM_COLOUR))
            if rect is not None:
                labels.append((f"Zoom x{self.session.shape[1] / rect[2]:.1f}  (Z: full view)", ZOOM_COLOUR))
            frame = draw_labels(frame, labels)
        if self.loop_marks[0] is not None and self.tabs.currentWidget() is self.lpanel:
            frame = draw_pip(frame, rotate(self.reader[self.loop_marks[0]], self.rotation), f"loop start - frame {self.loop_marks[0]}")
        self.view.set_frame(frame)
        self.view.set_polygon([self._to_display(*v) for v in self.edit["poly"]] if editing_here else None,
                              box=bool(editing_here and self.edit.get("box")))
        self._update_active_label()
        t = self.fmap.time_s(self.cur)
        self.time_label.setText(f"source frame {self.fmap.to_source(self.cur)}  ·  {int(t // 60):02d}:{t % 60:05.2f}")
        self._update_hint()

    def _update_hint(self) -> None:
        tr = self.session.tracklet
        busy = self.worker is not None and self.worker.isRunning()
        if self.tabs.currentWidget() is self.lpanel:
            s, e = self.loop_marks
            if s is None:
                text = "Loops: at the frame where a loop <b>starts</b> (a place you'll recognise), press <b>I</b>."
            elif e is None:
                text = (f"Loop start at frame {s} (shown top-right). When the fish is <b>back at that spot</b>, "
                        "press <b>O</b>.")
            else:
                text = f"Loop {min(s, e)}–{max(s, e)} marked. Press <b>B</b> to save it."
        elif self.tabs.currentWidget() is self.bpanel:
            s, e = self.marks
            gap = self.blog.gap_at(self.cur) if self.blog else None
            if s is None and gap:
                how = "<b>Click the gap</b> on the timeline or press <b>G</b>" if self.bpanel.gap_mode.isChecked() \
                    else "Press <b>G</b> to select it"
                text = (f"No behaviour here yet (gap {gap[0]}–{gap[1]}). {how}, then <b>B</b> to fill it, or mark a new "
                        "behaviour with <b>I</b>/<b>O</b>.")
            elif s is None:
                text = "Behaviour: go to the <b>first</b> frame of a behaviour and press <b>I</b>."
            elif e is None:
                text = (f"Start marked at frame {s}. Go to the <b>last</b> frame of the behaviour and press <b>O</b> "
                        "(then pick the behaviour and add a comment).")
            else:
                text = f"Range {min(s, e)}–{max(s, e)} marked. Press <b>B</b> to assign a behaviour."
        elif self.edit is not None and self.edit.get("box"):
            text = ("<b>Editing the box.</b> " + ("Drag its corners or edges onto the fish, or drag inside it to move it"
                    if self.edit["poly"] else "Drag a box around the fish") + ". <b>Enter</b>: track from this box "
                    "(forwards and back). <b>Esc</b>: cancel.")
        elif self.edit is not None:
            text = ("<b>Editing the mask.</b> Drag the points onto the fish's outline; click near an edge to add a point, "
                    "right-click a point to delete it" + (" (click around the fish to draw one)" if len(self.edit["poly"]) < 3 else "")
                    + ". <b>Enter</b>: track from this mask (forwards and back). <b>Esc</b>: cancel. "
                    "Tip: zoom in first (drag a box) for small fish.")
        elif busy and self.pending is None:
            text = "Tracking… the view follows the tracker. Press Stop to interrupt."
        elif self.pending:
            text = "Preview shown (white). Press <b>Enter</b> to track from here, or click again / Esc to cancel."
        elif not tr.segments:
            text = "Find a frame where the focal fish is clearly visible and <b>left-click it</b>."
        elif self.cur in tr.obs:
            text = (f"Tracked · segment {tr.obs[self.cur].segment_id}. If the {'box' if self._box_mode() else 'mask'} "
                    "is wrong here, press <b>V</b> to fix it by hand, or click the fish to "
                    "<b>correct</b> from this frame, or press <b>X</b> to cut the segment from here on "
                    "(<b>Shift+X</b>: up to here).")
        else:
            text = ("Fish not tracked here. When it is back in view, <b>click it to re-acquire</b>; the tracker "
                    "also runs backwards to close the gap.")
        if self.zoom_on:
            text += "<br><span style='color:#00e5ff'>Zoomed: the view follows the fish" + (
                "; SAM only sees this window" if not self.behaviour_only and not self._box_mode() else "") + ". <b>Z</b>/<b>Esc</b>: full view.</span>"
        elif self.reader is not None and self.zoom is None:
            text += "<br><span style='color:#9fb3bd'>Small fish? Drag a box around it to zoom in.</span>"
        self.hint.setText(text)

    def refresh_tracklet(self) -> None:
        tr = self.session.tracklet
        owner = np.full(self.n, -1, np.int32)
        for f, o in tr.obs.items():
            if 0 <= f < self.n:
                owner[f] = o.segment_id
        cut = ("lost", "trimmed")
        breaks = sorted({s.end + 1 for s in tr.segments if s.end_reason in cut and s.end + 1 < self.n}
                        | {s.start - 1 for s in tr.segments if s.start_reason in cut and s.start > 0})
        self.timeline.set_state(owner, [(s.prompt_frame, s.segment_id) for s in tr.segments], breaks)
        self.seg_list.clear()
        for s in sorted(tr.segments, key=lambda s: s.start):
            n_obs = sum(1 for o in tr.obs.values() if o.segment_id == s.segment_id)
            it = QListWidgetItem(f"● seg {s.segment_id}:  {s.start}–{s.end}   ({n_obs} fr)   "
                                 f"{s.start_reason} → {s.end_reason}")
            it.setForeground(QColor(*segment_colour(s.segment_id)))
            it.setData(Qt.ItemDataRole.UserRole, s.prompt_frame)
            self.seg_list.addItem(it)
        cov = len(tr.obs) / self.n
        gaps = tr.gaps(self.n)
        self.coverage.setText(f"coverage {100 * cov:.1f}% · {len(tr.segments)} segments · {len(gaps)} gaps")

    def jump_break(self, direction: int) -> None:
        if not self.session:
            return
        gaps = self.session.tracklet.gaps(self.n)
        starts = [g[0] for g in gaps]
        cands = [f for f in starts if (f > self.cur if direction > 0 else f < self.cur)]
        if cands:
            self.goto(min(cands) if direction > 0 else max(cands))

    # ------------------------------------------------------------------ clicking & tracking
    def rotate_view(self, step: int) -> None:
        """Turn the display by `step` degrees (portrait videos); remembered for this video in run.yaml."""
        self.rotation = (self.rotation + step) % 360
        if self.run:
            try:
                self.run.update_meta(view={"rotation": self.rotation})
            except OSError:  # shared folder unreachable: still rotate, just not remembered
                pass
        self.statusBar().showMessage(f"View rotated {self.rotation}° (R / Shift+R; display only, annotations unaffected)")
        self.render()

    def _to_video(self, x: float, y: float) -> tuple[float, float]:
        """A point on the displayed image (rotated, maybe zoomed) -> video pixel coordinates."""
        if self._frame_shape:
            x, y = unrotate_xy(x, y, self.rotation, self._frame_shape)
        x0, y0, sc = self._xform
        return x0 + x / sc, y0 + y / sc

    def _on_view_click(self, x: float, y: float, button) -> None:
        self._on_click(*self._to_video(x, y), button)

    # ------------------------------------------------------------------ zoom view
    def _on_box(self, x0: float, y0: float, x1: float, y1: float) -> None:
        """A box dragged on the view: zoom into it (from the full view, or further in when zoomed).
        While editing a box with none drawn yet, it is the fish's box instead."""
        if not self.reader:
            return
        if self.edit is not None and self.edit.get("box") and self.cur == self.edit["frame"]:
            (ax, ay), (bx, by) = self._to_video(x0, y0), self._to_video(x1, y1)
            self.edit["poly"] = _box_corners(min(ax, bx), min(ay, by), max(ax, bx), max(ay, by))
            self._set_enabled(True)
            self.render()
            return
        (ax, ay), (bx, by) = self._to_video(x0, y0), self._to_video(x1, y1)
        vw, vh = max(1, self.view.width()), max(1, self.view.height())
        aspect = vh / vw if self.rotation in (90, 270) else vw / vh  # fill the view (in video orientation)
        frame = self.reader[self.cur]
        rect = fit_box(ax, ay, bx, by, aspect, frame.shape)
        self.zoom = FishFollower(rect, frame, self.cur)
        self.zoom_on = True
        if self.pending:  # its SAM window was the old one
            self.pending = None
            self._set_enabled(True)
        self._sync_zoom_button()
        self.statusBar().showMessage(f"Zoomed on a {rect[2]}x{rect[3]} px window that follows the fish. "
                                     "Z or Esc: back to the full view." + ("" if self._box_mode() else
                                     " Clicks now segment inside this window only."))
        self.render()

    def toggle_zoom(self) -> None:
        if not self.reader:
            return
        if self.zoom is None:
            self.statusBar().showMessage("Drag a box around the fish on the video to zoom in.")
            self._sync_zoom_button()
            return
        self.zoom_on = not self.zoom_on
        if self.pending:
            self.pending = None
            self._set_enabled(True)
        self._sync_zoom_button()
        self.render()

    def _sync_zoom_button(self) -> None:
        self.btn_zoom.setEnabled(self.zoom is not None)
        self.btn_zoom.setChecked(self.zoom_on)
        self.btn_zoom.setText("Zoomed in · click for full view" if self.zoom_on else
                              "Zoom back in" if self.zoom is not None else "Drag a box around the fish to zoom")

    # ------------------------------------------------------------------ enhancement
    def _enhancer(self):
        name = self.enhance_box.currentData()
        if not name:
            return None
        try:
            return enhance.get(name)
        except Exception as e:  # e.g. GPU trouble: fall back to the plain view
            self.statusBar().showMessage(f"{self.enhance_box.currentText()} unavailable: {e}")
            self.enhance_box.setCurrentIndex(0)
            return None

    def _sam_enhance(self) -> str | None:
        return self.enhance_box.currentData() if self.enhance_sam.isChecked() else None

    def _on_enhance_changed(self, _=None) -> None:
        self.settings.setValue("enhance", self.enhance_box.currentData() or "")
        if self.pending:  # SAM's preview was made on the other image
            self.pending = None
            self._set_enabled(self.reader is not None)
        if self.reader:
            self.render()

    def cycle_enhance(self) -> None:
        n = self.enhance_box.count()
        i = self.enhance_box.currentIndex()
        for k in range(1, n + 1):
            j = (i + k) % n
            if self.enhance_box.model().item(j).isEnabled():
                self.enhance_box.setCurrentIndex(j)
                return

    # ------------------------------------------------------------------ hand-corrected masks
    def _to_display(self, x: float, y: float) -> tuple[float, float]:
        """Video pixel -> point on the displayed image (inverse of `_to_video`)."""
        x0, y0, sc = self._xform
        return rotate_xy((x - x0) * sc, (y - y0) * sc, self.rotation, self._frame_shape)

    def toggle_edit(self) -> None:
        if self.edit is not None:
            self.cancel_edit()
            return
        if not self.session or self.behaviour_only or (self.worker and self.worker.isRunning()):
            return
        if self.play_timer.isActive():
            self.toggle_play()
        f = self.cur
        if self.pending and self.pending[0] == f:
            mask = self.pending[2]
        else:
            mask = self.session.tracklet.mask(f)
        self.pending = None
        if self._box_mode():  # the box around this frame's box / mask, or none yet (drag one)
            from reeftrack.tracking.detector import mask_box

            b = mask_box(mask) if mask is not None else None
            self.edit = {"frame": f, "poly": _box_corners(*b) if b is not None else [], "box": True}
            self.statusBar().showMessage(f"Editing the box on frame {f}." if b is not None
                                         else f"No box on frame {f}: drag a box around the fish.")
        else:
            self.edit = {"frame": f, "poly": mask_to_polygon(mask)}
            self.statusBar().showMessage(f"Editing the mask on frame {f}: {len(self.edit['poly'])} points."
                                         if self.edit["poly"] else f"No mask on frame {f}: click around the fish to draw its outline.")
        self._set_enabled(True)
        self.render()

    def cancel_edit(self) -> None:
        self.edit = None
        self._set_enabled(self.reader is not None)
        self.render()

    def _on_polygon_edited(self, pts) -> None:
        if self.edit is not None:
            self.edit["poly"] = [list(self._to_video(x, y)) for x, y in pts]
            if self.edit.get("box") and self.edit["poly"]:  # keep it an axis-aligned box in video pixels
                xs, ys = [q[0] for q in self.edit["poly"]], [q[1] for q in self.edit["poly"]]
                self.edit["poly"] = _box_corners(min(xs), min(ys), max(xs), max(ys))
            self._set_enabled(True)
            self._update_hint()

    def commit_edit(self) -> None:
        if self.edit is None or len(self.edit["poly"]) < 3 or (self.worker and self.worker.isRunning()):
            return
        f, poly = self.edit["frame"], self.edit["poly"]
        roi, enh, sess = self._shown_rect, self._sam_enhance(), self.session
        self.edit = None
        self._start_tracking(lambda emit, stop: sess.add_mask(
            f, poly, callback=lambda fr, m, v: emit((fr, m is not None, v.flags)), should_stop=stop, roi=roi, enhance=enh))

    def _escape(self) -> None:
        if self.edit is not None:
            self.cancel_edit()
        elif self.pending is None and self.zoom_on:
            self.toggle_zoom()
        else:
            self.cancel_click()

    def _on_click(self, x: float, y: float, button) -> None:
        if not self.session:
            return
        if self.worker and self.worker.isRunning():  # say why nothing happens instead of ignoring the click
            if getattr(self, "warming", False):
                self.statusBar().showMessage(f"Tracker still loading… {self._loading_note()}")
            elif not self.behaviour_only:
                self.statusBar().showMessage("Busy – wait for the current job to finish (or press Stop).")
            return
        if self.behaviour_only:
            self.statusBar().showMessage("Mask tracking is disabled in behaviour-only mode.")
            return
        if self.edit is not None and self.edit.get("box"):  # box editing: handles and drags only
            if not self.edit["poly"]:
                self.statusBar().showMessage("Drag a box around the fish (press, move, release).")
            return
        if self.edit is not None:  # editing: a click adds a point (right-clicks on points are handled by the view)
            if button == Qt.MouseButton.LeftButton and self.cur == self.edit["frame"]:
                self.edit["poly"], _ = insert_vertex(self.edit["poly"], (x, y))
                self._set_enabled(True)
                self.render()
            return
        if button == Qt.MouseButton.RightButton:
            self.cancel_click()
            return
        if self.play_timer.isActive():
            self.toggle_play()
        f, sess, roi, enh = self.cur, self.session, self._shown_rect, self._sam_enhance()
        boxes = self._box_mode()
        where = " inside the zoom window" if roi and not boxes else ""
        self.statusBar().showMessage(f"{'Detecting the fish' if boxes else 'Segmenting'} at ({x:.0f}, {y:.0f}) on "
                                     f"frame {f}{where}…")

        def done(mask):
            if not mask.any():
                self.statusBar().showMessage(
                    "No fish detected there. Click on the fish itself, or press V and drag a box around it by hand."
                    if boxes else "Nothing segmented there – click closer to the fish's centre.")
                return
            self.pending = (f, (x, y), mask, roi, enh)
            self._set_enabled(True)
            self.statusBar().showMessage("Preview box shown. Enter to track, V to adjust it first." if boxes
                                         else f"Preview: {int(mask.sum())} px. Enter to track.")
            self.render()

        self._start_worker(lambda emit, stop: sess.preview(f, (x, y), roi, enh), done=done)

    def cancel_click(self) -> None:
        if self.edit is not None:
            self.cancel_edit()
            return
        self.pending = None
        self._set_enabled(self.reader is not None)
        self.render()

    def commit_click(self) -> None:
        if self.edit is not None:
            self.commit_edit()
            return
        if not self.pending or (self.worker and self.worker.isRunning()):
            return
        f, xy, shown, roi, enh = self.pending
        self.pending = None
        sess = self.session
        self._start_tracking(lambda emit, stop: sess.add_click(
            f, xy, callback=lambda fr, m, v: emit((fr, m is not None, v.flags)), should_stop=stop, roi=roi, enhance=enh,
            preview_mask=shown))

    def _start_tracking(self, fn) -> None:
        self.progress.setVisible(True)
        self.progress.setRange(0, self.n)
        self.progress.setValue(0)
        self._track_t0, self._track_n = time.time(), 0
        self._start_worker(fn, progress=self._on_track_progress, done=self._on_track_done)
        self.render()

    def _on_track_progress(self, payload) -> None:
        fr, ok, flags = payload
        self._track_n += 1
        if ok:
            self.timeline.mark(fr, self.session.tracklet.owner(fr) if self.session.tracklet.owner(fr) is not None else -1)
        rate = self._track_n / max(1e-6, time.time() - self._track_t0)
        self.progress.setValue(min(self.n, self._track_n))
        self.track_status.setText(f"frame {fr} · {rate:.1f} fr/s · {'ok' if ok else ', '.join(flags)}")
        if self.follow.isChecked() and (self._track_n % 2 == 0 or not ok):
            self.goto(fr)
        else:
            self.timeline.update()

    def _on_track_done(self, seg) -> None:
        self.progress.setVisible(False)
        self.refresh_tracklet()
        self.save()
        msg = {"lost": "fish lost", "met_segment": "joined an existing segment", "video_end": "reached end of clip",
               "user": "stopped", "video_start": "reached start of clip"}
        self.track_status.setText(f"segment {seg.segment_id}: {seg.start}–{seg.end} · start: "
                                  f"{msg.get(seg.start_reason, seg.start_reason)} · end: {msg.get(seg.end_reason, seg.end_reason)}")
        if seg.end_reason == "lost":
            self.goto(seg.end + 1)
            self.statusBar().showMessage("Fish lost. Scrub forward until it is back and click it to re-acquire.")
        self.render()

    # ------------------------------------------------------------------ behaviour annotation
    # ------------------------------------------------------------------ other annotators (read-only)
    def _refresh_others(self) -> None:
        """Fill the 'Others' labels' picker for the open video and reload their labels."""
        from reeftrack.annotation.reference import other_annotators

        names = other_annotators(self.run, self.annotator_name) if self.run is not None else {}
        # the current choice, unless the picker was empty (no one else on the last video): then the saved one
        want = ((self.others_box.currentData() if self.others_box.isEnabled() else None)
                or str(self.settings.value("others_labels", "all") or "all"))
        self.others_box.blockSignals(True)
        self.others_box.clear()
        self.others_box.addItem("Off", "off")
        if names:
            self.others_box.addItem(f"Everyone else ({len(names)})", "all")
            for slug, name in names.items():
                self.others_box.addItem(name, slug)
        i = self.others_box.findData(want)
        self.others_box.setCurrentIndex(i if i >= 0 else (1 if names and want != "off" else 0))
        self.others_box.setEnabled(bool(names))
        if not names:
            self.others_box.setItemText(0, "none on this video")
        self.others_box.blockSignals(False)
        self._on_others_changed(save=False)

    def _on_others_changed(self, _=None, save: bool = True) -> None:
        from reeftrack.annotation.reference import load_reference

        choice = self.others_box.currentData() or "off"
        if save and self.others_box.isEnabled():
            self.settings.setValue("others_labels", choice)  # remembered between sessions
        if self.run is None or choice == "off":
            self.ref_events = []
        else:
            slugs = [self.others_box.itemData(i) for i in range(2, self.others_box.count())] if choice == "all" else [choice]
            self.ref_events = load_reference(self.run, slugs, self.n)
        if self.ref_events:
            cats = self.cfg.annotation.behaviours if self.cfg else []
            self.timeline.set_lane("others", [
                (ev.start, ev.end, (*(behaviour_colour(ev.label, cats) if ev.kind == "behaviours" else LOOP_COLOUR), 150))
                for ev in self.ref_events])
        else:
            self.timeline.remove_lane("others")
        if self.reader:
            self.render()

    def jump_out_of_view(self, direction: int) -> None:
        from reeftrack.annotation.reference import next_out_of_view

        if not self.ref_events:
            self.statusBar().showMessage("No other annotators' labels shown (Display → Others' labels).", 4000)
            return
        f = next_out_of_view(self.ref_events, self.cur, direction)
        if f is None:
            self.statusBar().showMessage(f"No {'later' if direction > 0 else 'earlier'} 'Out of view' in others' labels.", 4000)
            return
        self.goto(f)
        self.statusBar().showMessage(f"Frame {f}: start of an 'Out of view' stretch (others' labels).", 4000)

    def _load_tracklet(self):
        """The open run's saved tracklet (library runs: this annotator's; the laptop's copy if it
        is newer than the shared one), or None."""
        from reeftrack.tracking.tracklet import load_for_run

        tr, restored = load_for_run(self.run)
        if restored:
            self.statusBar().showMessage("Masks that hadn't reached the shared folder last time were recovered "
                                         "from this laptop's copy.", 8000)
        return tr

    def _ensure_annotator(self, force: bool = False) -> bool:
        if self.annotator_name and not force:
            return True
        name, ok = QInputDialog.getText(self, "Annotator", "Your name or initials (saved with every event):",
                                        text=self.annotator_name)
        if ok and name.strip():
            changed = name.strip() != self.annotator_name
            self.annotator_name = name.strip()
            self.settings.setValue("annotator", self.annotator_name)
            if changed and self.run is not None and self.run.is_library and self.blog is not None:
                self._load_logs()  # files are per annotator: switch to this person's files
                self._refresh_others()
                self.refresh_behaviours()
                self.refresh_loops()
                if self.session is not None and not (self.worker and self.worker.isRunning()):
                    from reeftrack.tracking.tracklet import Tracklet

                    self.run.annotator = self.annotator_name  # ... and to this person's masks
                    self.session.tracklet = self._load_tracklet() or Tracklet(shape=self.session.shape)
                    self.refresh_tracklet()
                self.render()
        self._update_active_label()
        return bool(self.annotator_name)

    def mark_in(self) -> None:
        if not self.blog:
            return
        self.marks = [self.cur, None]
        self.tabs.setCurrentWidget(self.bpanel)
        self.statusBar().showMessage(f"Behaviour start marked at frame {self.cur}. Press O at its last frame.")
        self.refresh_behaviours()

    def mark_out(self) -> None:
        if not self.blog:
            return
        if self.marks[0] is None:
            self.statusBar().showMessage("Press I at the first frame of the behaviour first.")
            return
        if self.play_timer.isActive():
            self.toggle_play()
        self.marks[1] = self.cur
        self.refresh_behaviours()
        self.add_behaviour()

    def clear_marks(self) -> None:
        self.marks = [None, None]
        self.refresh_behaviours()

    def _dialog(self, start, end, behaviour=None, comment="", title="New behaviour event"):
        return BehaviourDialog(self.blog.categories, start, end, self.n, self.fmap.proxy_fps, behaviour, comment,
                               title, self, definitions=self.cfg.annotation.definitions)

    def add_behaviour(self) -> None:
        if not self.blog:
            return
        s, e = self.marks
        if s is None:
            self.statusBar().showMessage("Mark the behaviour first: I at its first frame, O at its last frame.")
            return
        e = self.cur if e is None else e
        if not self._ensure_annotator():
            return
        dlg = self._dialog(min(s, e), max(s, e))
        if dlg.exec() == BehaviourDialog.DialogCode.Accepted:
            self.save_behaviour(*dlg.values())

    def save_behaviour(self, behaviour: str, start: int, end: int, comment: str = "",
                       event_id: int | None = None) -> None:
        """Validate + write one event (new or edited) to the CSV."""
        try:
            if event_id is None:
                ev = self.blog.add(behaviour, start, end, comment, self.annotator_name)
                self.marks = [None, None]
            else:
                ev = self.blog.update(event_id, behaviour=behaviour, start_frame=start, end_frame=end,
                                      comment=comment, annotator=self.annotator_name)
        except ValueError as err:
            QMessageBox.warning(self, "Behaviour not saved", str(err))
            return
        self._check_saved()
        self.refresh_behaviours()
        self.render()
        self.statusBar().showMessage(f"Saved event {ev.event_id}: {ev.behaviour} {ev.start_frame}–{ev.end_frame} "
                                     f"→ {self.blog.path}", 5000)

    def edit_behaviour(self) -> None:
        eid = self.bpanel.selected_event_id()
        if eid is None or not self.blog:
            return
        ev = self.blog.get(eid)
        dlg = self._dialog(ev.start_frame, ev.end_frame, ev.behaviour, ev.comment, f"Edit event {eid}")
        if dlg.exec() == BehaviourDialog.DialogCode.Accepted:
            self.save_behaviour(*dlg.values(), event_id=eid)

    def delete_behaviour(self, confirm: bool = True) -> None:
        eid = self.bpanel.selected_event_id()
        if eid is None or not self.blog:
            return
        ev = self.blog.get(eid)
        if confirm and QMessageBox.question(self, "Delete event",
                                            f"Delete event {eid} ({ev.behaviour}, {ev.start_frame}–{ev.end_frame})?") \
                != QMessageBox.StandardButton.Yes:
            return
        self.blog.delete(eid)
        self._check_saved()
        self.refresh_behaviours()
        self.render()

    # ------------------------------------------------------------------ loops
    def _dispatch(self, action: str) -> None:
        """I / O / B act on the open annotation tab (Behaviour by default)."""
        if self.tabs.currentWidget() is self.lpanel:
            {"in": self.loop_in, "out": self.loop_out, "add": self.add_loop}[action]()
        else:
            {"in": self.mark_in, "out": self.mark_out, "add": self.add_behaviour}[action]()

    def loop_in(self) -> None:
        if not self.loops:
            return
        self.loop_marks = [self.cur, None]
        self.tabs.setCurrentWidget(self.lpanel)
        self.statusBar().showMessage(f"Loop start at frame {self.cur}. Press O when the fish is back at this spot.")
        self.refresh_loops()
        self.render()

    def loop_out(self) -> None:
        if not self.loops:
            return
        if self.loop_marks[0] is None:
            self.statusBar().showMessage("Press I at the start of the loop first.")
            return
        if self.play_timer.isActive():
            self.toggle_play()
        self.loop_marks[1] = self.cur
        self.refresh_loops()
        self.add_loop()

    def clear_loop_marks(self) -> None:
        self.loop_marks = [None, None]
        self.refresh_loops()
        self.render()

    def _thumb(self, f: int, width: int = 260):
        import cv2

        img = self.reader[int(f)]
        return cv2.resize(img, (width, int(img.shape[0] * width / img.shape[1])), interpolation=cv2.INTER_AREA)

    def _loop_dialog(self, start, end, title="New loop", **kw):
        return LoopDialog(start, end, self.n, self.fmap.proxy_fps, (self._thumb(start), self._thumb(end)),
                          title=title, parent=self, **kw)

    def add_loop(self) -> None:
        if not self.loops:
            return
        s, e = self.loop_marks
        if s is None:
            self.statusBar().showMessage("Mark the loop first: I at its start, O when the fish is back.")
            return
        e = self.cur if e is None else e
        if not self._ensure_annotator():
            return
        dlg = self._loop_dialog(min(s, e), max(s, e))
        if dlg.exec() == LoopDialog.DialogCode.Accepted:
            self.save_loop(**dlg.values())

    def save_loop(self, start: int, end: int, confidence: str = "certain", landmark: str = "", comment: str = "",
                  loop_id: int | None = None) -> None:
        try:
            if loop_id is None:
                lp = self.loops.add(start, end, comment, self.annotator_name, confidence=confidence, landmark=landmark)
                self.loop_marks = [None, None]
            else:
                lp = self.loops.update(loop_id, start_frame=start, end_frame=end, confidence=confidence,
                                       landmark=landmark, comment=comment, annotator=self.annotator_name)
        except ValueError as err:
            QMessageBox.warning(self, "Loop not saved", str(err))
            return
        self._check_saved()
        self.refresh_loops()
        self.render()
        row = self.loops.row(lp)
        extra = f", returned within {float(row['return_distance']):.2f} {row['units']}" if row["return_distance"] else ""
        self.statusBar().showMessage(f"Saved loop {lp.event_id}: {lp.start_frame}–{lp.end_frame}{extra} "
                                     f"→ {self.loops.path}", 6000)

    def edit_loop(self) -> None:
        lid = self.lpanel.selected_event_id()
        if lid is None or not self.loops:
            return
        lp = self.loops.get(lid)
        dlg = self._loop_dialog(lp.start_frame, lp.end_frame, f"Edit loop {lid}", confidence=lp.confidence,
                                landmark=lp.landmark, comment=lp.comment)
        if dlg.exec() == LoopDialog.DialogCode.Accepted:
            self.save_loop(**dlg.values(), loop_id=lid)

    def delete_loop(self, confirm: bool = True) -> None:
        lid = self.lpanel.selected_event_id()
        if lid is None or not self.loops:
            return
        lp = self.loops.get(lid)
        if confirm and QMessageBox.question(self, "Delete loop", f"Delete loop {lid} ({lp.start_frame}–{lp.end_frame})?") \
                != QMessageBox.StandardButton.Yes:
            return
        self.loops.delete(lid)
        self._check_saved()
        self.refresh_loops()
        self.render()

    def refresh_loops(self) -> None:
        if not self.loops:
            return
        self.timeline.set_loops([(lp.start_frame, lp.end_frame, LOOP_COLOUR, lp.event_id) for lp in self.loops.events],
                                tuple(self.loop_marks))
        self.lpanel.set_loops([self.loops.row(lp) for lp in self.loops.sorted()],
                              str(self.loops.path.relative_to(self.run.root)))
        s, e = self.loop_marks
        self.lpanel.range_label.setText("No loop marked" if s is None else
                                        f"Start {s}" + ("" if e is None else f"  ·  Return {e}  ({abs(e - s) + 1} frames)"))
        traj = self.loops.trajectory
        note = f" · 3D from {traj.source} ({traj.units})" if traj else " · no 3D trajectory yet (run `fuse`)"
        self.lpanel.count.setText(self.lpanel.count.text() + note)
        self._update_active_label()
        self._update_hint()

    def _load_logs(self) -> None:
        from reeftrack.annotation.behaviour import BehaviourLog
        from reeftrack.annotation.loops import LoopLog

        who = self.annotator_name if self.run.is_library else None
        self.blog = BehaviourLog.for_run(self.run, self.cfg.annotation.behaviours, who)
        self.loops = LoopLog.for_run(self.run, who)
        self.marks = [None, None]
        self.loop_marks = [None, None]
        restored = [lg.path.name for lg in (self.blog, self.loops) if lg.restored_from_backup]
        if restored:
            QMessageBox.information(self, "Recovered", "Changes that hadn't reached RFS last time were recovered "
                                    f"from this laptop's backup and saved: {', '.join(restored)}")
        self._check_saved()

    def _check_saved(self) -> None:
        """Show a red banner while annotations can't be written to the shared folder."""
        errs = [lg for lg in (self.blog, self.loops) if lg is not None and lg.last_save_error]
        if errs:
            self.save_banner.setText(
                "⚠ Could not save to the shared folder (is RFS connected?). Your work is safe in a backup on "
                f"this laptop ({errs[0].backup.parent}) and will be saved to RFS on your next change or Ctrl+S.")
        elif getattr(self, "tracking_save_error", None):
            self.save_banner.setText(
                "⚠ Could not save the masks to the shared folder (is RFS connected?). They are safe in a copy on this "
                "laptop and will be saved to RFS on your next change or Ctrl+S (or next time you open this video).")
        self.save_banner.setVisible(bool(errs) or bool(getattr(self, "tracking_save_error", None)))

    # ------------------------------------------------------------------ shared video library
    def library_settings(self) -> bool:
        from reeftrack.gui.library_ui import LibraryDialog
        from reeftrack.library import LibrarySettings

        dlg = LibraryDialog(LibrarySettings.load(), self)
        return dlg.exec() == LibraryDialog.DialogCode.Accepted

    def open_video_dialog(self) -> None:
        from reeftrack.library import LibrarySettings

        s = LibrarySettings.load()
        if s.problems(required=("annotations_root",)) and not self.library_settings():
            return
        s = LibrarySettings.load()
        if s.problems(required=("video_root",)):  # no hard drive here: annotate from a compressed copy
            self.statusBar().showMessage("Original-videos folder not available; opening a compressed video instead.")
            self.open_compressed_dialog()
            return
        path, _ = QFileDialog.getOpenFileName(self, "Choose a video to annotate", s.video_root,
                                              "Videos (*.mp4 *.MP4 *.mov *.MOV)")
        if path:
            self.open_video(Path(path))

    def open_compressed_dialog(self) -> None:
        from reeftrack.library import LibrarySettings

        s = LibrarySettings.load()
        if s.problems(required=("annotations_root",)) and not self.library_settings():
            return
        s = LibrarySettings.load()
        start = s.compressed_root if s.compressed_root and Path(s.compressed_root).is_dir() else str(Path.home())
        path, _ = QFileDialog.getOpenFileName(self, "Choose a compressed video (.mp4 with its .reeftrack.json)",
                                              start, "Compressed videos (*.mp4)")
        if path:
            self.open_compressed(Path(path))

    def open_compressed(self, mp4: Path) -> None:
        """Annotate from a compressed copy alone (no hard drive / shared storage needed)."""
        from reeftrack.config import load_config
        from reeftrack.library import Library, LibrarySettings

        s = LibrarySettings.load()
        probs = s.problems(required=("annotations_root",))
        if probs:
            QMessageBox.warning(self, "Library folders", "\n".join(probs) + "\n\nFile → Library folders… to fix.")
            return
        if not self.annotator_name and not self._ensure_annotator():
            return
        try:
            run = Library(s).open_compressed(mp4, load_config(self.config_path))
        except (OSError, ValueError, RuntimeError, KeyError) as e:
            QMessageBox.critical(self, "Can't open this video", str(e))
            return
        self.open_run(run)

    def open_video(self, video: Path, choice: str | None = None) -> None:
        """Open an original video from the library: use (or make) its compressed copy."""
        from reeftrack.library import CompressionBusy, Library, LibrarySettings

        s = LibrarySettings.load()
        probs = s.problems()
        if probs:
            QMessageBox.warning(self, "Library folders", "\n".join(probs) + "\n\nFile → Library folders… to fix.")
            return
        lib = Library(s)
        try:
            rel = lib.rel(video)
            fmap = lib.frame_map_for(video)
        except (ValueError, FileNotFoundError) as e:
            QMessageBox.critical(self, "Can't use this video", str(e))
            return
        if not self.annotator_name and not self._ensure_annotator():
            return
        from reeftrack.config import load_config

        cfg = load_config(self.config_path)
        if lib.adopt_compressed(video):  # also recognises a copy whose .reeftrack.json went missing
            choice = "compressed"
        elif choice is None:
            from reeftrack.gui.library_ui import ask_no_compressed_copy

            choice = ask_no_compressed_copy(self, str(rel), fmap.n_proxy / fmap.proxy_fps / 60 * 1.1,
                                            lib.compressed_status(rel))
        if choice == "cancel":
            return
        self.progress.setVisible(True)
        self.progress.setRange(0, 100)
        self.progress.setValue(0)

        def report(what):
            return lambda done, total: emit_box[0](f"{what}|{int(100 * done / max(total, 1))}")

        emit_box = [lambda _x: None]

        def job(emit, stop):
            emit_box[0] = emit
            if choice == "compress":
                lib.compress(video, progress=report("Compressing (once, then shared on RFS)"), should_stop=stop)
            return lib.open_run(video, cfg, use_original=(choice == "original"),
                                progress=report("Copying compressed video to this laptop"))

        def on_progress(msg):
            what, pct = msg.rsplit("|", 1)
            self.progress.setValue(int(pct))
            self.statusBar().showMessage(f"{what}… {pct}%")

        def done(run):
            self.progress.setVisible(False)
            self.open_run(run)

        def fail_hint(msg):
            if "already being compressed" in msg:
                self.statusBar().showMessage("Someone else is compressing this video; open the original meanwhile.")

        if self.worker and self.worker.isRunning():
            self.statusBar().showMessage("Busy – wait for the current job or press Stop.")
            return
        self.statusBar().showMessage(f"Preparing {rel}…")
        self._start_worker(job, done=done, progress=on_progress)
        self.worker.failed.connect(fail_hint)
        _ = CompressionBusy  # imported for clarity: raised by lib.compress

    # ------------------------------------------------------------------ gaps & timeline clicks
    def select_gap(self, gap: tuple[int, int]) -> None:
        """Mark a whole unlabelled gap as the range to annotate (then B assigns a behaviour)."""
        self.tabs.setCurrentWidget(self.bpanel)
        self.marks = [gap[0], gap[1]]
        self.refresh_behaviours()
        self.render()
        n = gap[1] - gap[0] + 1
        self.statusBar().showMessage(f"Gap {gap[0]}–{gap[1]} selected ({n} frames, {n / self.fmap.proxy_fps:.1f} s). "
                                     "Press B to assign a behaviour (you can adjust start/end in the window).")

    def jump_gap(self, direction: int) -> None:
        """G / Shift+G: go to the next / previous unlabelled gap and select it."""
        if not self.blog:
            return
        gaps = self.blog.gaps()
        if not gaps:
            self.statusBar().showMessage("No gaps: every frame has a behaviour.", 5000)
            return
        here = self.blog.gap_at(self.cur)
        if direction > 0:
            if here and tuple(self.marks) != here:
                target = here  # first G inside a gap selects that gap
            else:
                target = next((g for g in gaps if g[0] > self.cur), None)
        else:
            target = next((g for g in reversed(gaps) if g[1] < (here[0] if here else self.cur)), None)
        if target is None:
            self.statusBar().showMessage("No more gaps in that direction.", 4000)
            return
        self.goto(target[0])
        self.select_gap(target)

    def _on_lane_clicked(self, lane: str, frame: int, event_id, double: bool) -> None:
        if lane == "behaviour" and self.blog:
            self.tabs.setCurrentWidget(self.bpanel)
            if event_id is not None:
                self.bpanel.select_event(event_id)
                if double:
                    self.edit_behaviour()
            elif self.bpanel.gap_mode.isChecked():
                gap = self.blog.gap_at(frame)
                if gap and self.marks[0] is not None and self.marks[1] is None:
                    self.statusBar().showMessage("A behaviour start is marked (I): press O to end it, or Clear, "
                                                 "before selecting a gap.", 6000)
                elif gap:
                    self.select_gap(gap)
                    if double:
                        self.add_behaviour()
        elif lane == "loops" and self.loops:
            self.tabs.setCurrentWidget(self.lpanel)
            if event_id is not None:
                self.lpanel.select_event(event_id)
                if double:
                    self.edit_loop()

    def refresh_behaviours(self) -> None:
        if not self.blog:
            return
        cats = self.blog.categories
        self.timeline.set_behaviours([(e.start_frame, e.end_frame, behaviour_colour(e.behaviour, cats), e.event_id)
                                      for e in self.blog.events], tuple(self.marks), gaps=self.blog.gaps())
        self.bpanel.set_events([self.blog.row(e) for e in self.blog.sorted()], cats,
                               str(self.blog.path.relative_to(self.run.root)))
        self.bpanel.set_coverage(self.blog.coverage_summary())
        s, e = self.marks
        self.bpanel.range_label.setText("No range marked" if s is None else
                                        f"Start {s}" + ("" if e is None else f"  ·  End {e}  ({abs(e - s) + 1} frames)"))
        self._update_active_label()
        self._update_hint()

    def _update_active_label(self) -> None:
        self.bpanel.annotator.setText(f"Annotator: <b>{self.annotator_name or '–'}</b>")
        self.lpanel.annotator.setText(f"Annotator: <b>{self.annotator_name or '–'}</b>")
        if self.loops:
            act = self.loops.active_at(self.cur)
            self.lpanel.active.setText("At this frame: " + (", ".join(f"loop {lp.event_id}" for lp in act) if act else "–"))
        if self.blog:
            act = self.blog.active_at(self.cur)
            self.bpanel.active.setText("At this frame: " + (", ".join(e.behaviour for e in act) if act else "–"))

    def stop_worker(self) -> None:
        if self.worker:
            self.worker.stop()

    def _on_fast_toggled(self, on: bool, remember: bool = True) -> None:
        if self.session is not None:
            self.session.tc.frame_step = 2 if on else 1
        if remember:
            self.settings.setValue("fast_tracking", bool(on))

    def _sync_cut_buttons(self) -> None:
        """Cut / delete act on the segment under the current frame: only enabled on a tracked frame."""
        on = (self._can_edit_tracklet() and self.reader is not None and self.cur in self.session.tracklet.obs)
        for w in (self.btn_cut_after, self.btn_cut_before, self.btn_del_seg):
            w.setEnabled(on)

    def _tracklet_edited(self, msg: str) -> None:
        self.statusBar().showMessage(msg, 8000)
        self.refresh_tracklet()
        self.save()
        self.render()
        self._set_enabled(self.reader is not None)

    def _can_edit_tracklet(self) -> bool:
        return (self.session is not None and not self.behaviour_only and self.edit is None
                and not (self.worker and self.worker.isRunning()))

    def undo(self) -> None:
        if self._can_edit_tracklet():
            what = self.session.undo()
            if what:
                self._tracklet_edited(f"Undid {what}")

    def trim(self, keep: str) -> None:
        """X: delete this frame and the rest of its segment; Shift+X: this frame and the part before."""
        if not self._can_edit_tracklet():
            return
        cut = self.session.trim(self.cur, keep)
        if cut is None:
            self.statusBar().showMessage("This frame isn't tracked: go to a frame with a mask to cut there.", 5000)
            return
        self._tracklet_edited(f"Deleted frames {cut[0]}–{cut[1]} ({cut[1] - cut[0] + 1} fr). Ctrl+Z to undo.")

    def delete_segment(self) -> None:
        if not self._can_edit_tracklet() or self.cur not in self.session.tracklet.obs:
            return
        seg = self.session.delete_segment(self.session.tracklet.obs[self.cur].segment_id)
        if seg:
            self._tracklet_edited(f"Deleted segment {seg.segment_id} (frames {seg.start}–{seg.end}). Ctrl+Z to undo.")

    def save(self) -> None:
        if not self.run:
            return
        self.tracking_save_error = None
        if self.session and (self.session.tracklet.segments or self.session.edited):  # edited: may now be empty
            try:
                self.session.save()
            except OSError as e:  # shared folder unreachable: keep the masks in memory, retry next save
                self.tracking_save_error = str(e)
        for lg in (self.blog, self.loops):
            if lg is not None and lg.events:
                lg.save()
        self._check_saved()
        if not self.save_banner.isVisible():
            self.statusBar().showMessage(f"Saved → {self.run.root}", 4000)

    def _start_worker(self, fn, done=None, progress=None) -> None:
        if self.worker and self.worker.isRunning():
            self.statusBar().showMessage("Busy – wait for the current job or press Stop.")
            return
        self.worker = Worker(fn, self)
        if progress:
            self.worker.progress.connect(progress)
        if done:
            self.worker.done.connect(done)
        self.worker.failed.connect(self._on_fail)
        self.worker.finished.connect(lambda: (self._set_enabled(self.reader is not None), self._update_hint()))
        self.worker.start()
        self._set_enabled(self.reader is not None)

    def _on_fail(self, msg: str) -> None:
        self.progress.setVisible(False)
        self.refresh_tracklet() if self.session else None
        QMessageBox.warning(self, "reef-track", msg)
        self.statusBar().showMessage(msg)

    def closeEvent(self, e):  # noqa: N802
        if self.worker and self.worker.isRunning():
            self.worker.stop()
            self.worker.wait(5000)
        if self.session and self.session.tracklet.segments:
            self.save()
        super().closeEvent(e)


def _dark_palette(app: QApplication) -> None:
    app.setStyle("Fusion")
    pal = QPalette()
    for role, c in [(QPalette.ColorRole.Window, "#0f1a21"), (QPalette.ColorRole.WindowText, "#dde6ea"),
                    (QPalette.ColorRole.Base, "#13222b"), (QPalette.ColorRole.Text, "#dde6ea"),
                    (QPalette.ColorRole.Button, "#1d2d38"), (QPalette.ColorRole.ButtonText, "#dde6ea"),
                    (QPalette.ColorRole.Highlight, "#13a3b8")]:
        pal.setColor(role, QColor(c))
    app.setPalette(pal)
    app.setStyleSheet(STYLE)


def main(run_dir: Path | None = None, config: Path | None = None, behaviour_only: bool = False,
         library: bool = False, video: Path | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s", datefmt="%H:%M:%S")
    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName("reef-track")
    _dark_palette(app)
    win = MainWindow(config, behaviour_only=behaviour_only, library=library)
    win.show()
    if run_dir:
        QTimer.singleShot(0, lambda: win.open_run(Path(run_dir)))
    elif video:
        from reeftrack.library import Library

        opener = win.open_compressed if Library.sidecar_for(video).exists() else win.open_video
        QTimer.singleShot(0, lambda: opener(Path(video)))
    elif library:
        QTimer.singleShot(0, win.open_video_dialog)
    sys.exit(app.exec())


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else None)


def _box_corners(x0: float, y0: float, x1: float, y1: float) -> list[list[float]]:
    """A box (video pixels) as the 4-corner outline the editor and `add_mask` use."""
    return [[float(x0), float(y0)], [float(x1), float(y0)], [float(x1), float(y1)], [float(x0), float(y1)]]
