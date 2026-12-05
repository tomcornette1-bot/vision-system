"""Main window."""
import json
import math
import os
import sys
import time
from collections import deque

from PySide6.QtCore import Qt, QTimer, QSize, QPointF, Signal
import numpy as np
from PySide6.QtGui import QColor, QImage, QKeySequence, QShortcut, QAction
from PySide6.QtWidgets import (QApplication, QComboBox, QFileDialog, QFrame, QHBoxLayout, QLabel, QMainWindow,
                               QMenu, QMessageBox, QSplitter, QToolButton, QVBoxLayout, QWidget)

from . import icons, pipeline, sources
from .dialogs import CameraDialog, ConfigDialog, HelpDialog, IODialog
from .tools import REGISTRY, depends_on, tool_point
from .widgets import (ImageView, PropsPanel, ResultsPanel, ThumbStrip, ToolPalette, ToolTable, GREEN, RED)

QSS = """
* { font-family: 'Segoe UI','Inter','DejaVu Sans',sans-serif; font-size: 13px; color:#d7e3f4; }
QMainWindow, QDialog { background:#0d1726; }
QWidget#root { background:#0d1726; }
QFrame#panel, ToolPalette, ToolTable, ResultsPanel, ThumbStrip, PropsPanel { background:#111e32; border:1px solid #233650; border-radius:4px; }
QLabel { background:transparent; }
QLabel#panelTitle { font-size:16px; font-weight:600; padding:2px 2px 6px 2px; color:#eef4ff; }
QLabel#readout { background:#0b1424; border:1px solid #233650; padding:5px 8px; border-radius:3px; }
QToolButton { background:#14233a; border:1px solid #233650; border-radius:4px; padding:5px 8px; }
QToolButton:hover { background:#1b3150; }
QToolButton:checked, QToolButton#liveOn { background:#1f6fe0; border-color:#3a86f5; }
QToolButton:disabled { color:#5d6f88; }
QToolButton[flat="true"], QToolButton:flat { border:none; background:transparent; }
QPushButton { background:#16294a; border:1px solid #2b4468; padding:6px 12px; border-radius:3px; }
QPushButton:hover { background:#1d3763; }
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox { background:#0b1424; border:1px solid #2a3f5e; border-radius:3px; padding:5px 7px; selection-background-color:#1f6fe0; }
QComboBox QAbstractItemView { background:#0b1424; selection-background-color:#1f6fe0; }
QTreeWidget, QTableWidget { alternate-background-color:#0f1b2e; outline:0; }
QTreeWidget::item { padding:5px 2px; }
QTreeWidget::item:selected, QTableWidget::item:selected { background:#0b63c7; color:white; }
QTreeWidget::item:hover { background:#19304f; }
QHeaderView::section { background:#16243a; border:none; border-bottom:1px solid #233650; padding:6px; font-weight:600; }
QTableWidget { gridline-color:#1c2e47; }
QTabWidget::pane { border:none; border-top:1px solid #233650; }
QTabBar::tab { background:#14233a; padding:7px 16px; margin-right:3px; border:1px solid #233650; border-radius:3px; }
QTabBar::tab:selected { background:#1f6fe0; color:white; border-color:#3a86f5; }
QSlider::groove:horizontal { height:4px; background:#2a3f5e; border-radius:2px; }
QSlider::sub-page:horizontal { background:#2f7bff; border-radius:2px; }
QSlider::handle:horizontal { background:#3b8cff; width:14px; height:14px; margin:-6px 0; border-radius:7px; }
QCheckBox::indicator { width:16px; height:16px; }
QCheckBox::indicator:checked { background:#2f7bff; border:1px solid #6aa5ff; border-radius:3px; }
QCheckBox::indicator:unchecked { background:#0b1424; border:1px solid #3a5077; border-radius:3px; }
QScrollArea, QScrollArea > QWidget > QWidget { background:transparent; }
QScrollBar:vertical { background:#0d1726; width:10px; } QScrollBar::handle:vertical { background:#2a3f5e; border-radius:4px; min-height:24px; }
QScrollBar:horizontal { background:#0d1726; height:10px; } QScrollBar::handle:horizontal { background:#2a3f5e; border-radius:4px; min-width:24px; }
QScrollBar::add-line, QScrollBar::sub-line { height:0; width:0; }
QFrame#thumb { border:2px solid transparent; border-radius:3px; background:#0f1b2e; }
QFrame#thumb[current="true"] { border-color:#2f7bff; }
QSplitter::handle:horizontal { background:#1a2b45; margin:6px 2px; border-radius:2px; } QSplitter::handle:horizontal:hover { background:#2f7bff; }
QMenu { background:#111e32; border:1px solid #2a3f5e; } QMenu::item:selected { background:#1f6fe0; }
QPlainTextEdit, QTextBrowser, QListWidget { background:#0b1424; color:#d7e3f4; border:1px solid #2a3f5e; border-radius:3px; selection-background-color:#1f6fe0; }
QListWidget::item:selected { background:#0b63c7; }
QRadioButton::indicator { width:14px; height:14px; }
QStatusBar { color:#8fa6c4; } QToolTip { background:#111e32; color:#eef4ff; border:1px solid #2f7bff; }
"""


def discrete(fn):
    """Mark an editing action as one undo step of its own (never merged with its neighbours)."""
    def wrapper(self, *a, **k):
        self._discrete = True
        return fn(self, *a, **k)
    wrapper.__name__ = fn.__name__
    wrapper.__doc__ = fn.__doc__
    return wrapper


class MainWindow(QMainWindow):
    def __init__(self, live=True):
        super().__init__()
        self.setWindowTitle("Cortech Vision")
        avail = QApplication.primaryScreen().availableGeometry()      # fit small / high-DPI laptop screens
        self.resize(min(1536, avail.width()), min(1024, avail.height()))
        self.tools, self.cfg = pipeline.default_recipe()
        self.source = sources.SynthSource(self.cfg["defect_rate"])
        self.frame = None
        self.last = None
        self.selected = "Edge Tool 1"
        self.history = deque(maxlen=5)
        self.counts = [0, 0]
        self.io_lines = {}
        self.recipe_path = None
        self._busy = False
        self._img_size = (1920, 1200)          # size the current recipe's regions were laid out for
        self._undo, self._redo, self._cur = [], [], None
        self._discrete, self._burst_until = False, 0.0
        self.acq_ms = 0.0
        self.setAcceptDrops(True)
        self._build()
        self.live_timer = QTimer(self)
        self.live_timer.timeout.connect(self._live_tick)
        self.refresh_timer = QTimer(self)
        self.refresh_timer.setSingleShot(True)
        self.refresh_timer.setInterval(25)
        self.refresh_timer.timeout.connect(lambda: self.run_once(False))
        QShortcut(QKeySequence.Delete, self, activated=self.delete_selected)
        QShortcut(QKeySequence("Ctrl+Z"), self, activated=self.undo)
        QShortcut(QKeySequence("Ctrl+Y"), self, activated=self.redo)
        QShortcut(QKeySequence("Ctrl+Shift+Z"), self, activated=self.redo)
        QShortcut(QKeySequence("Ctrl+I"), self, activated=self.open_images)
        QShortcut(QKeySequence.Paste, self, activated=self.paste_image)
        self.props.get_tools = lambda: self.tools
        self.props.get_results = lambda: self.last.results if self.last else {}
        self.acquire("good")
        self.run_once(False)
        self.props.set_tool(self.tool(self.selected), self.names(), self.view.img_size,
                            self.last.results.get(self.selected))
        if live:
            self.set_live(True)

    # ------------------------------------------------------------------ UI
    def _btn(self, text, icon, slot, checkable=False, w=70):
        b = QToolButton()
        b.setText(text)
        b.setIcon(icons.icon(icon, 26))
        b.setIconSize(QSize(26, 26))
        b.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
        b.setCheckable(checkable)
        b.setMinimumWidth(w)
        b.setFixedHeight(62)
        b.clicked.connect(slot)
        return b

    def _build(self):
        root = QWidget()
        root.setObjectName("root")
        self.setCentralWidget(root)
        V = QVBoxLayout(root)
        V.setContentsMargins(10, 8, 10, 10)
        V.setSpacing(8)
        # toolbar
        bar = QHBoxLayout()
        bar.setSpacing(6)
        self.b_new = self._btn("New", "new", self.new_recipe, w=56)
        self.b_open = self._btn("Open", "open", self.open_recipe, w=56)
        self.b_save = self._btn("Save", "save", self.save_recipe, w=56)
        self.b_undo = self._btn("Undo", "undo", self.undo, w=56)
        self.b_redo = self._btn("Redo", "redo", self.redo, w=56)
        self.b_undo.setToolTip("Undo (Ctrl+Z)")
        self.b_redo.setToolTip("Redo (Ctrl+Y or Ctrl+Shift+Z)")
        self.b_live = self._btn("Live", "live", lambda: self.set_live(True), w=100)
        self.b_snap = self._btn("Snap", "snap", self.snap, w=100)
        self.b_run = self._btn("Run", "run", self.run_clicked, w=100)
        self.b_stop = self._btn("Stop", "stop", lambda: self.set_live(False), w=100)
        self.b_cfg = self._btn("Configuration", "config", self.open_config, w=110)
        self.b_cam = self._btn("Camera", "camera", self.open_camera, w=90)
        self.b_img = self._btn("Image", "image", self.open_images, w=70)
        self.b_io = self._btn("I/O", "io", self.open_io, w=70)
        self.b_help = self._btn("Help", "help", lambda: HelpDialog(self).exec(), w=70)
        for w in (self.b_new, self.b_open, self.b_save, self.b_undo, self.b_redo):
            bar.addWidget(w)
        bar.addSpacing(14)
        for w in (self.b_live, self.b_snap, self.b_run, self.b_stop):
            bar.addWidget(w)
        bar.addSpacing(14)
        for w in (self.b_cfg, self.b_cam, self.b_img, self.b_io, self.b_help):
            bar.addWidget(w)
        bar.addStretch(1)
        self.badge = QLabel("PASS")
        self.badge.setAlignment(Qt.AlignCenter)
        self.badge.setFixedSize(190, 62)
        bar.addWidget(self.badge)
        V.addLayout(bar)
        # body
        split = QSplitter(Qt.Horizontal)
        split.setChildrenCollapsible(False)        # panels can be resized but never dragged out of existence
        split.setHandleWidth(7)
        self.split = split
        V.addWidget(split, 1)
        left = QFrame()
        left.setObjectName("panel")
        lv = QVBoxLayout(left)
        lv.setContentsMargins(6, 8, 6, 6)
        t = QLabel("Tools")
        t.setObjectName("panelTitle")
        lv.addWidget(t)
        self.palette = ToolPalette()
        self.palette.setFrameShape(QFrame.NoFrame)
        self.palette.toolActivated.connect(lambda ty: self.add_tool(ty))
        lv.addWidget(self.palette, 1)
        left.setMinimumWidth(200)
        split.addWidget(left)
        # center
        center = QWidget()
        cv = QVBoxLayout(center)
        cv.setContentsMargins(0, 0, 0, 0)
        cv.setSpacing(6)
        self.view = ImageView()
        self.view.toolClicked.connect(self.select_tool)
        self.view.roiEdited.connect(self.roi_edited)
        self.view.roiContext.connect(lambda n, pos: QTimer.singleShot(0, lambda: self.roi_menu(n, pos)))
        self.view.filesDropped.connect(self.open_paths)
        self.view.scanFlip.connect(lambda n: QTimer.singleShot(0, lambda: self.flip_scan(n)))
        self.view.endpointDropped.connect(lambda n, w_, x, y, info: QTimer.singleShot(0, lambda: self.endpoint_dropped(n, w_, x, y, info)))
        self.view.snap_provider = self.snap_candidates
        self.view.labelMoved.connect(lambda n, k, dx, dy: QTimer.singleShot(0, lambda: self.label_moved(n, k, dx, dy)))
        self.view.labelContext.connect(lambda n, k, pos: QTimer.singleShot(0, lambda: self.label_menu(n, k, pos)))
        self.view.bodyMoved.connect(lambda n, m, pts: QTimer.singleShot(0, lambda: self.body_moved(n, m, pts)))
        self.view.paramEdited.connect(lambda n, k, v: QTimer.singleShot(0, lambda: self.param_edited(n, k, v)))
        self.view.toolDropped.connect(lambda ty, pt: self.add_tool(ty, center=(pt.x(), pt.y())))
        cv.addWidget(self.view, 1)
        zb = QHBoxLayout()
        zb.setContentsMargins(6, 0, 6, 0)
        def zbtn(ic, slot, check=False):
            b = QToolButton(); b.setIcon(icons.icon(ic, 22)); b.setCheckable(check); b.clicked.connect(slot); return b
        zb.addWidget(zbtn("zoom_out", lambda: self.view.zoom_by(1 / 1.25)))
        zb.addWidget(zbtn("zoom_in", lambda: self.view.zoom_by(1.25)))
        zb.addWidget(zbtn("hand", self.view.set_hand, True))
        self.zoom = QComboBox()
        self.zoom.setEditable(True)
        self.zoom.addItems(["25%", "50%", "100%", "150%", "200%", "300%", "400%"])
        self.zoom.setFixedWidth(100)
        self.zoom.activated.connect(self._zoom_pick)
        zb.addWidget(self.zoom)
        fit = QToolButton(); fit.setText("Fit"); fit.clicked.connect(self.view.fit)
        zb.addWidget(fit)
        zb.addSpacing(14)
        self.snap_btn = zbtn("magnet", self.set_snap_points, True)
        self.snap_btn.setText(" Snap to points")
        self.snap_btn.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.snap_btn.setChecked(True)
        self.snap_btn.setToolTip("Dragged line / distance ends and text snap to tool midpoints, ends and centres.\n"
                                 "Hold Alt while dragging to do the opposite for that drag.")
        zb.addWidget(self.snap_btn)
        self.lab_btn = QToolButton()
        self.lab_btn.setText(" Labels")
        self.lab_btn.setIcon(icons.icon("text", 20))
        self.lab_btn.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.lab_btn.setPopupMode(QToolButton.InstantPopup)
        lm = QMenu(self)
        self._lab_actions = {}
        for key, text in (("show_names", "Tool names"), ("show_values", "Result values / text read"),
                          ("show_msgs", "Error messages"), ("show_text_tools", "Text Label tools")):
            a = lm.addAction(text)
            a.setCheckable(True)
            a.setChecked(True)
            a.toggled.connect(lambda on, k=key: self.set_label_vis(k, on))
            self._lab_actions[key] = a
        lm.addSeparator()
        lm.addAction("Show every label (all tools)", self.show_all_labels)
        lm.addAction("Reset all label positions", self.reset_label_positions)
        self.lab_btn.setMenu(lm)
        self.lab_btn.setToolTip("Show / hide the labels drawn on the image. Drag any label to move it; right-click it to hide it.")
        zb.addWidget(self.lab_btn)
        zb.addStretch(1)
        self.pix_lbl = QLabel("")
        zb.addWidget(self.pix_lbl)
        cv.addLayout(zb)
        self.view.pixelInfo.connect(lambda x, y, g: self.pix_lbl.setText(
            f"{self.view.img_size[0]} x {self.view.img_size[1]}   |   Pixel: ({x}, {y})  Gray: {g}"))
        self.view.zoomChanged.connect(lambda p: self.zoom.setEditText(f"{p:.0f}%"))
        bottom = QHBoxLayout()
        bottom.setSpacing(8)
        tl = QFrame(); tl.setObjectName("panel")
        tlv = QVBoxLayout(tl); tlv.setContentsMargins(8, 8, 8, 6)
        lab = QLabel("Tool List"); lab.setObjectName("panelTitle"); tlv.addWidget(lab)
        tb = QHBoxLayout(); tb.setSpacing(4)
        add = QToolButton(); add.setIcon(icons.icon("plus", 20)); add.setToolTip("Add tool")
        self.add_menu = QMenu(self)
        from .tools import PALETTE
        for g, cl in PALETTE.items():
            m = self.add_menu.addMenu(g)
            for c in cl:
                m.addAction(icons.icon(c.TYPE, 18, "#e6f0ff"), c.LABEL, lambda ty=c.TYPE: self.add_tool(ty))
        add.setMenu(self.add_menu); add.setPopupMode(QToolButton.InstantPopup)
        tb.addWidget(add)
        for ic, tip, slot in (("copy", "Duplicate", self.duplicate_selected), ("trash", "Delete", self.delete_selected),
                              ("up", "Move up", lambda: self.move_selected(-1)), ("down", "Move down", lambda: self.move_selected(1))):
            b = QToolButton(); b.setIcon(icons.icon(ic, 20)); b.setToolTip(tip); b.clicked.connect(slot); tb.addWidget(b)
        tb.addStretch(1)
        tlv.addLayout(tb)
        self.table = ToolTable()
        self.table.setFrameShape(QFrame.NoFrame)
        self.table.toolSelected.connect(self.select_tool)
        self.table.toolDropped.connect(lambda ty, row: QTimer.singleShot(0, lambda: self.add_tool(ty, row=row)))
        self.table.rowMoved.connect(lambda a, b: QTimer.singleShot(0, lambda: self.move_row(a, b)))
        self.table.setContextMenuPolicy(Qt.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self._table_menu)
        tlv.addWidget(self.table, 1)
        self.results = ResultsPanel()
        self.results.setObjectName("panel")
        bottom.addWidget(tl, 5)
        bottom.addWidget(self.results, 4)
        bw = QWidget(); bw.setLayout(bottom); bw.setFixedHeight(330)
        cv.addWidget(bw)
        split.addWidget(center)
        # right
        right = QWidget()
        rv = QVBoxLayout(right); rv.setContentsMargins(0, 0, 0, 0); rv.setSpacing(8)
        self.props = PropsPanel()
        self.props.changed.connect(lambda t: self.refresh_timer.start())
        self.props.renamed.connect(self.rename_tool)
        self.props.learn.connect(self.learn_template)
        self.props.clearTaught.connect(self.clear_taught)
        self.props.closed.connect(lambda: self.select_tool(None))
        rv.addWidget(self.props, 1)
        self.thumbs = ThumbStrip()
        self.thumbs.selected.connect(self.review_thumb)
        rv.addWidget(self.thumbs)
        right.setMinimumWidth(430)
        split.addWidget(right)
        split.setSizes([230, 760, 470])
        split.setStretchFactor(1, 1)
        self.set_badge(None)
        self._live_style(False)

    def warm_ocr(self):
        """Index the fonts installed on this computer for the built-in OCR (first start only; cached afterwards)."""
        from . import glyphlib
        was_live = self.live_timer.isActive()
        self.live_timer.stop()
        self.statusBar().showMessage("Indexing installed fonts for OCR - first start only, up to ~20 s ...")
        QApplication.processEvents()
        t0 = time.time()

        def prog(n, fam):
            self.statusBar().showMessage(f"Indexing installed fonts for OCR ... {n} fonts ({fam})")
            QApplication.processEvents()
        try:
            lib = glyphlib.full_library(progress=prog)
            self.statusBar().showMessage(f"OCR ready: {getattr(lib, 'n_system_fonts', 0)} installed fonts + built-in glyph library "
                                         f"({time.time() - t0:.1f} s).", 8000)
        except Exception as e:                                  # OCR still works with the shipped library
            self.statusBar().showMessage(f"OCR font indexing skipped: {e}", 8000)
        if was_live:
            self.live_timer.start(self.cfg["live_ms"])

    # ------------------------------------------------------------ helpers
    def names(self):
        return [t.name for t in self.tools]

    def tool(self, name):
        return next((t for t in self.tools if t.name == name), None)

    def _zoom_pick(self, i):
        self.view.set_zoom(float(self.zoom.itemText(i).strip("%")))

    def set_badge(self, ok, reason=""):
        txt, css = ("—", "#26384f") if ok is None else (("PASS", "#0f5a1a") if ok else ("FAIL", "#8f1d17"))
        col = "#31e64a" if ok else ("#ff6259" if ok is False else "#9fb3cc")
        self.badge.setText(txt)
        self.badge.setStyleSheet(f"background:{css}; color:{col}; font-size:32px; font-weight:bold; "
                                 f"border:2px solid {col}; border-radius:5px;")

    def _live_style(self, on):
        self.b_live.setStyleSheet("background:#1f6fe0; border-color:#3a86f5;" if on else "")
        self.b_stop.setEnabled(on)

    # ------------------------------------------------------------ acquisition
    def acquire(self, kind=None):
        t0 = time.perf_counter()
        try:
            img = self.source.grab(kind) if isinstance(self.source, sources.SynthSource) else self.source.grab()
        except TypeError:
            img = self.source.grab()
        if img is None:
            self.statusBar().showMessage("No frame received from the source", 4000)
            return False
        self.acq_ms = (time.perf_counter() - t0) * 1000.0
        self.frame = img
        self._sync_size(img.shape[1], img.shape[0])
        self.view.set_image(img)
        return True

    def _sync_size(self, w, h, rebase=True):
        """Different image size -> rescale every region so the recipe still lines up."""
        if (w, h) != tuple(self._img_size) and self.tools:
            sx, sy = w / self._img_size[0], h / self._img_size[1]
            pipeline.rescale_tools(self.tools, sx, sy)
            self.statusBar().showMessage(f"Image is {w} x {h}: tool regions rescaled by {sx:.2f} x {sy:.2f}. "
                                         f"Check calibration (mm per pixel) in Configuration.", 10000)
        self._img_size = (w, h)
        if self._cur is not None and rebase:
            self._rebase()                                     # an automatic rescale is not an undo step

    def set_live(self, on):
        if on:
            self.live_timer.start(self.cfg["live_ms"])
        else:
            self.live_timer.stop()
        self._live_style(on)

    def _live_tick(self):
        if self.view.dragging:          # don't redraw under the user's mouse
            return
        if self.acquire():
            self.run_once(True)

    def snap(self):
        self.set_live(False)
        if self.acquire():
            self.run_once(False)

    def run_clicked(self):
        if self.frame is None and not self.acquire():
            return
        self.run_once(True)

    # ------------------------------------------------------------ inspection
    def run_once(self, record):
        if self.frame is None or self._busy:
            return
        self._commit()                                         # whatever the user just changed becomes an undo step
        self._busy = True
        try:
            rr = pipeline.run_pipeline(self.frame, self.tools, self.cfg, side_effects=record)
        finally:
            self._busy = False
        self._rebase()                                         # runtime changes (auto-learned models) are not undo steps
        self.last = rr
        rows = list(rr.rows)
        k = next((i for i, r_ in enumerate(rows) if r_[0] == "Inspection Time"), len(rows))
        rows.insert(k, ("Acquisition Time", f"{self.acq_ms:.1f} ms", True))
        rows.append(("Total Cycle Time", f"{self.acq_ms + rr.cycle_ms:.1f} ms", True))
        self.view.mm_per_px = self.cfg.get("mm_per_px", 0.0093)
        self.view.show_results(self.tools, rr.results, self.selected)
        self.table.rebuild(self.tools, rr.results, self.selected)
        self.results.set_state(rr.ok, rows, rr.reason)
        self.set_badge(rr.ok, rr.reason)
        t = self.tool(self.selected)
        if t is not None:
            self.props.update_result(rr.results.get(t.name))
        if record:
            self.counts[0] += 1
            self.counts[1] += int(rr.ok)
            for line, on in rr.outputs:
                self.io_lines[line] = ("ON" if on else "OFF", "Digital Output")
            self.history.appendleft(dict(img=self.frame.copy(), ok=rr.ok, reason=rr.reason,
                                         time=time.strftime("%H:%M:%S")))
            self.thumbs.update_entries(list(self.history), 0)

    # ------------------------------------------------------------ undo / redo
    def _state(self):
        return json.dumps(dict(tools=[t.to_dict() for t in self.tools], cfg=self.cfg, img=list(self._img_size)),
                          sort_keys=True, default=str)

    def _rebase(self):
        self._cur = (self._state(), self.selected)

    def _commit(self):
        """Compare the recipe with the last snapshot; a difference becomes an undo step. Rapid property edits (a slider
        being dragged, text being typed) are merged into one step; structural edits are always their own step."""
        st = self._state()
        if self._cur is None:
            self._cur = (st, self.selected)
            return
        if st == self._cur[0]:
            self._discrete = False
            return
        now = time.monotonic()
        if self._discrete or now >= self._burst_until:
            self._undo.append(self._cur)
            del self._undo[:-100]
        self._burst_until = 0.0 if self._discrete else now + 0.8
        self._redo.clear()
        self._cur = (st, self.selected)
        self._discrete = False
        self._update_undo_buttons()

    def _update_undo_buttons(self):
        self.b_undo.setEnabled(bool(self._undo))
        self.b_redo.setEnabled(bool(self._redo))

    def _apply_state(self, entry):
        st, sel = entry
        d = json.loads(st)
        self.tools = [REGISTRY[td["type"]](td["name"]).load(td) for td in d["tools"] if td["type"] in REGISTRY]
        self.cfg.update(d["cfg"])
        self._img_size = tuple(d["img"])
        self.selected = sel if self.tool(sel) else (self.tools[0].name if self.tools else None)
        self._cur = (st, self.selected)
        self._burst_until = 0.0
        self.run_once(False)
        self.select_tool(self.selected)
        self._update_undo_buttons()

    def undo(self):
        self._commit()                                         # flush a pending edit first
        if not self._undo:
            self.statusBar().showMessage("Nothing to undo", 2500)
            return
        self._redo.append(self._cur)
        self._apply_state(self._undo.pop())
        self.statusBar().showMessage("Undo", 2500)

    def redo(self):
        self._commit()
        if not self._redo:
            self.statusBar().showMessage("Nothing to redo", 2500)
            return
        self._undo.append(self._cur)
        self._apply_state(self._redo.pop())
        self.statusBar().showMessage("Redo", 2500)

    def review_thumb(self, i):
        if i < len(self.history):
            self.set_live(False)
            e = self.history[i]
            self.frame = e["img"]
            self.view.set_image(self.frame)
            self.run_once(False)
            self.thumbs.update_entries(list(self.history), i)

    # ------------------------------------------------------------ tool editing
    def select_tool(self, name):
        self.selected = name
        t = self.tool(name) if name else None
        if self.last:
            self.view.show_results(self.tools, self.last.results, name)
            self.table.rebuild(self.tools, self.last.results, name)
        self.props.set_tool(t, self.names(), self.view.img_size, self.last.results.get(name) if self.last and t else None)

    @discrete
    def add_tool(self, type_key, center=None, row=None):
        t = pipeline.make_tool(type_key, self.tools, center=center)
        if type_key == "angle" and self.last:               # wire to the last two tools that actually produced a line
            lines = [x.name for x in self.tools if x.name in self.last.results and "line" in self.last.results[x.name].geom]
            if len(lines) >= 2:
                t.params["ref_a"], t.params["ref_b"] = lines[-2], lines[-1]
        if row is not None and 0 <= row < len(self.tools):
            self.tools.insert(row, t)
        else:
            self.tools.append(t)
        self.selected = t.name
        self.run_once(False)
        self.select_tool(t.name)

    @discrete
    def roi_edited(self, name, v):
        t = self.tool(name)
        if not t:
            return
        x, y, w, h, ang = v
        r = self.last.results.get(name) if self.last else None
        if t.anchor.get("ref") and r is not None and r.eff_roi:
            ex, ey, ew, eh, eang = r.eff_roi
            dx, dy = (x + w / 2) - (ex + ew / 2), (y + h / 2) - (ey + eh / 2)
            inherited = eang - t.angle
            if t.anchor.get("inherit"):
                c, s_ = math.cos(math.radians(inherited)), math.sin(math.radians(inherited))
                dx, dy = c * dx + s_ * dy, -s_ * dx + c * dy
            t.anchor["dx"] = float(t.anchor.get("dx", 0.0)) + dx
            t.anchor["dy"] = float(t.anchor.get("dy", 0.0)) + dy
            t.roi[2], t.roi[3] = w, h
            t.angle = ang - inherited
        else:
            t.roi, t.angle = [x, y, w, h], ang
        self.selected = name
        self.run_once(False)
        self.select_tool(name)

    # ---- right-click menu on a region: anchor / connect / rotate
    def _geo_candidates(self, name):
        by = {t.name: t for t in self.tools}
        res = self.last.results if self.last else {}
        out = []
        for t in self.tools:
            r = res.get(t.name)
            if t.name != name and t.enabled and r is not None and r.valid and not r.skipped \
                    and tool_point(r) is not None and not depends_on(by, t.name, name):
                out.append(t)
        return out

    def roi_menu(self, name, pos):
        m = self.build_roi_menu(name)
        if m is not None:
            m.exec(pos)

    def build_roi_menu(self, name):
        t = self.tool(name)
        if not t:
            return None
        self.select_tool(name)
        m = QMenu(self)
        cands = self._geo_candidates(name)
        res = self.last.results
        am = m.addMenu(icons.icon("connector", 18, "#e6f0ff"), "Anchor to…")
        for c in cands:
            sm = am.addMenu(c.name)
            pts = ["Midpoint"] + (["Start", "End"] if "line" in res[c.name].geom else []) + ["Center"]
            for pt in pts:
                sm.addAction(pt if pt != "Midpoint" else "Midpoint ◆", lambda c=c, pt=pt: self.anchor_to(name, c.name, pt))
        am.setEnabled(bool(cands))
        if t.anchor.get("ref"):
            m.addAction(f"Clear anchor ({t.anchor['ref']})", lambda: self.clear_anchor(name))
        cm = m.addMenu(icons.icon("connector", 18, "#e6f0ff"), "Connect line to midpoint of…")
        for c in cands:
            cm.addAction(c.name, lambda c=c: self.connect_to(name, c.name))
        cm.setEnabled(bool(cands) and tool_point(res[name]) is not None if name in res else False)
        m.addSeparator()
        m.addAction(icons.icon("rotate", 18, "#e6f0ff"), "Rotate +90°", lambda: self.rotate_tool(name, 90))
        m.addAction("Rotate −90°", lambda: self.rotate_tool(name, -90))
        m.addAction("Reset rotation", lambda: self.rotate_tool(name, None))
        m.addSeparator()
        m.addAction("Hide name label" if t.ui.get("show_name", True) else "Show name label",
                    lambda: self.set_tool_label(name, "name", not t.ui.get("show_name", True)))
        m.addAction("Hide result text" if t.ui.get("show_text", True) else "Show result text",
                    lambda: self.set_tool_label(name, "text", not t.ui.get("show_text", True)))
        m.addSeparator()
        m.addAction("Delete tool", self.delete_selected)
        return m

    @discrete
    def anchor_to(self, name, ref, point):
        t, res = self.tool(name), self.last.results
        px, py = tool_point(res[ref], point)
        ex, ey, ew, eh, eang = res[name].eff_roi or (*t.roi, t.angle)
        t.anchor.update(ref=ref, point=point, dx=(ex + ew / 2) - px, dy=(ey + eh / 2) - py, inherit=False)
        t.angle = eang
        self.run_once(False)
        self.select_tool(name)
        self.statusBar().showMessage(f"{name} is now anchored to the {point.lower()} of {ref} (dashed blue link).", 6000)

    @discrete
    def clear_anchor(self, name):
        t = self.tool(name)
        r = self.last.results.get(name)
        if r is not None and r.eff_roi:                        # stay where it is
            ex, ey, ew, eh, eang = r.eff_roi
            t.roi, t.angle = [int(round(ex)), int(round(ey)), int(round(ew)), int(round(eh))], eang
        t.anchor.update(ref="", dx=0.0, dy=0.0, inherit=False)
        self.run_once(False)
        self.select_tool(name)

    @discrete
    def connect_to(self, a, b):
        t = pipeline.make_tool("connector", self.tools)
        t.params.update(ref_a=a, point_a="Midpoint", ref_b=b, point_b="Midpoint")
        self.tools.append(t)
        self.selected = t.name
        self.run_once(False)
        self.select_tool(t.name)
        self.statusBar().showMessage(f"{t.name}: line joining the midpoints of {a} and {b}. Use it with Distance / Angle.", 6000)

    @discrete
    def rotate_tool(self, name, delta):
        t = self.tool(name)
        t.angle = 0.0 if delta is None else ((t.angle + delta + 180) % 360) - 180
        self.run_once(False)
        self.select_tool(name)

    @discrete
    def rename_tool(self, old, new):
        t = self.tool(old)
        t.name = new
        for o in self.tools:
            for p in o.PARAMS:
                if p.kind == "tool" and o.params.get(p.key) == old:
                    o.params[p.key] = new
            if o.params.get("ref") == old:
                o.params["ref"] = new
            if o.anchor.get("ref") == old:
                o.anchor["ref"] = new
        self.selected = new
        self.run_once(False)
        self.table.rebuild(self.tools, self.last.results, new)

    @discrete
    def delete_selected(self):
        t = self.tool(self.selected)
        if not t:
            return
        self.tools.remove(t)
        for o in self.tools:                       # drop links that pointed at the deleted tool
            if o.anchor.get("ref") == t.name:
                o.anchor["ref"] = ""
            for p in o.PARAMS:
                if p.kind == "tool" and o.params.get(p.key) == t.name:
                    o.params[p.key] = ""
            if o.params.get("ref") == t.name:
                o.params["ref"] = ""
        self.selected = self.tools[0].name if self.tools else None
        self.run_once(False)
        self.select_tool(self.selected)

    @discrete
    def duplicate_selected(self):
        t = self.tool(self.selected)
        if not t:
            return
        n = REGISTRY[t.TYPE](pipeline.unique_name(t.name.rsplit(" ", 1)[0] if t.name.split(" ")[-1].isdigit() else t.name, self.tools)).load(t.to_dict())
        n.name = pipeline.unique_name(t.name.rsplit(" ", 1)[0] if t.name.split(" ")[-1].isdigit() else t.name, self.tools)
        n.params = dict(t.params)
        n.outputs = [dict(o) for o in t.outputs]
        n.roi = [t.roi[0] + 30, t.roi[1] + 30, t.roi[2], t.roi[3]]
        n.angle, n.anchor = t.angle, dict(t.anchor)
        self.tools.insert(self.tools.index(t) + 1, n)
        self.selected = n.name
        self.run_once(False)
        self.select_tool(n.name)

    def move_selected(self, d):
        t = self.tool(self.selected)
        if t:
            i = self.tools.index(t)
            self.move_row(i, i + d)

    @discrete
    def move_row(self, a, b):
        if not (0 <= a < len(self.tools) and 0 <= b < len(self.tools)) or a == b:
            return
        t = self.tools.pop(a)
        self.tools.insert(b, t)
        self.run_once(False)

    def _table_menu(self, pos):
        r = self.table.rowAt(pos.y())
        if r < 0:
            return
        t = self.tools[r]
        self.select_tool(t.name)
        m = QMenu(self)
        m.addAction("Disable" if t.enabled else "Enable", lambda: (setattr(self, "_discrete", True), setattr(t, "enabled", not t.enabled), self.run_once(False), self.select_tool(t.name)))
        m.addAction("Duplicate", self.duplicate_selected)
        m.addAction("Delete", self.delete_selected)
        m.exec(self.table.viewport().mapToGlobal(pos))

    @discrete
    def learn_template(self, tool):
        if self.frame is None:
            return
        from .tools import Context
        try:
            tool.learn(Context(self.frame, self.tools, self.cfg["mm_per_px"]))
        except Exception as e:
            QMessageBox.warning(self, "Teach / Learn", str(e))
            return
        self.statusBar().showMessage(f"{tool.name}: learned from the current image.", 6000)
        self.run_once(False)
        self.select_tool(tool.name)

    @discrete
    def clear_taught(self, tool):
        tool.params["font"] = ""
        self.run_once(False)
        self.select_tool(tool.name)

    # ---- snap toggle, label visibility / position, movable tools
    def set_snap_points(self, on):
        self.view.snap_enabled = bool(on)
        self.cfg["snap_points"] = bool(on)
        self.snap_btn.setChecked(bool(on))
        self.statusBar().showMessage("Snapping to tool points is " + ("ON" if on else "OFF (hold Alt while dragging to snap anyway)"), 4000)

    def set_label_vis(self, key, on):
        setattr(self.view, key, bool(on))
        self.select_tool(self.selected)

    def _redraw(self):
        self.run_once(False)
        self.select_tool(self.selected)

    @discrete
    def show_all_labels(self):
        for t in self.tools:
            t.ui["show_name"] = t.ui["show_text"] = True
        for k, a in self._lab_actions.items():
            a.setChecked(True)
        self._redraw()

    @discrete
    def reset_label_positions(self):
        for t in self.tools:
            t.ui.update(name_dx=0.0, name_dy=0.0, text_dx=0.0, text_dy=0.0)
        self._redraw()

    @discrete
    def label_moved(self, name, kind, dx, dy):
        t = self.tool(name)
        if t and kind in ("name", "text"):
            t.ui[kind + "_dx"], t.ui[kind + "_dy"] = float(dx), float(dy)
            self._redraw()

    def label_menu(self, name, kind, pos):
        t = self.tool(name)
        if not t or kind not in ("name", "text"):
            return
        m = QMenu(self)
        what = "name label" if kind == "name" else "result text"
        m.addAction(f"Hide {what} of {name}", lambda: self.set_tool_label(name, kind, False))
        m.addAction("Reset position", lambda: self.label_moved(name, kind, 0.0, 0.0))
        m.addAction("Show every label", self.show_all_labels)
        m.exec(pos)

    @discrete
    def set_tool_label(self, name, kind, on):
        t = self.tool(name)
        if t:
            t.ui["show_" + kind] = bool(on)
            self._redraw()
            self.statusBar().showMessage(f"{name}: {'name label' if kind == 'name' else 'result text'} "
                                         f"{'shown' if on else 'hidden (right-click the region > Show labels, or Labels > Show every label)'}.", 6000)

    @discrete
    def body_moved(self, name, mode, pts):
        """A Distance / Line was dragged as a whole: free ends move, connected ends become free points."""
        t = self.tool(name)
        if not t:
            return
        ax, ay, bx, by = [float(v) for v in pts]
        t.params.update(ref_a="", ref_b="", xa=ax, ya=ay, xb=bx, yb=by)
        if t.TYPE in ("distance", "angle"):
            t.params["mode"] = "Point to Point"
        self.selected = name
        self._redraw()
        self.statusBar().showMessage(f"{name} moved (its ends are free points now - drag an end onto a tool's midpoint to attach it again).", 7000)

    @discrete
    def param_edited(self, name, key, value):
        t = self.tool(name)
        if t and key in t.params:
            t.params[key] = float(value)
            self.selected = name
            self._redraw()

    # ---- scan arrows / draggable endpoints / snapping
    @discrete
    def flip_scan(self, name):
        t = self.tool(name)
        if not t or "direction" not in t.params:
            return
        flip = {"Top to Bottom": "Bottom to Top", "Bottom to Top": "Top to Bottom", "Left to Right": "Right to Left",
                "Right to Left": "Left to Right", "Inside to Outside": "Outside to Inside", "Outside to Inside": "Inside to Outside"}
        t.params["direction"] = flip[t.params["direction"]]
        self.selected = name
        self.run_once(False)
        self.select_tool(name)
        self.statusBar().showMessage(f"{name}: scan direction is now {t.params['direction']}.", 5000)

    def snap_candidates(self, name):
        """Every point a draggable end can snap to: midpoints / starts / ends / centres of other tools."""
        by = {t.name: t for t in self.tools}
        res = self.last.results if self.last else {}
        out = []
        for t in self.tools:
            r = res.get(t.name)
            if t.name == name or not t.enabled or r is None or not r.valid or r.skipped or depends_on(by, t.name, name):
                continue
            kinds = []
            if "line" in r.geom:
                kinds = [("Midpoint", tool_point(r, "Midpoint")), ("Start", tool_point(r, "Start")), ("End", tool_point(r, "End"))]
            elif "circle" in r.geom or "point" in r.geom:
                kinds = [("Midpoint", tool_point(r, "Midpoint"))]
            if r.eff_roi:
                kinds.append(("Center", tool_point(r, "Center")))
            out += [(t.name, k, pt) for k, pt in kinds if pt is not None]
        return out

    @discrete
    def endpoint_dropped(self, name, which, x, y, info):
        t = self.tool(name)
        if not t:
            return
        res = self.last.results if self.last else {}
        if t.TYPE == "text":
            if info:
                t.params.update(ref=info[0], point=info[1], x=12, y=12)
                msg = f"{name} is attached to the {info[1].lower()} of {info[0]}."
            else:
                if t.params["ref"] and t.params["ref"] in res:
                    pt = tool_point(res[t.params["ref"]], t.params["point"])
                    if pt:
                        x, y = x - pt[0], y - pt[1]
                t.params.update(x=int(round(x)), y=int(round(y)))
                msg = f"{name} moved."
        else:
            sfx = which
            other = "b" if sfx == "a" else "a"
            if t.TYPE in ("distance", "angle") and t.params["mode"] in ("Auto", "Midpoint to Midpoint"):
                t.params[f"point_{other}"] = "Midpoint"      # keep the untouched end on its tool's midpoint
                t.params["mode"] = "Point to Point"
            if info:
                t.params[f"ref_{sfx}"], t.params[f"point_{sfx}"] = info
                msg = f"{name}: end {sfx.upper()} snapped to the {info[1].lower()} of {info[0]}."
            else:
                t.params[f"ref_{sfx}"] = ""
                t.params[f"x{sfx}"], t.params[f"y{sfx}"] = float(x), float(y)
                msg = f"{name}: end {sfx.upper()} placed freely (drop on a tool's midpoint to attach it)."
        self.selected = name
        self.run_once(False)
        self.select_tool(name)
        self.statusBar().showMessage(msg, 7000)

    # ------------------------------------------------------------ dialogs / files
    def open_config(self):
        d = ConfigDialog(self.cfg, self)
        if d.exec():
            self.cfg.update(d.values())
            if isinstance(self.source, sources.SynthSource):
                self.source.defect_rate = self.cfg["defect_rate"]
            if self.live_timer.isActive():
                self.live_timer.start(self.cfg["live_ms"])
            self.run_once(False)

    def _set_source(self, new):
        self.source.close()
        self.source = new
        self.statusBar().showMessage(f"Source: {new.label}", 8000)
        self.snap()

    def open_camera(self):
        d = CameraDialog(self)
        if not d.exec():
            return
        c = d.choice()
        try:
            if c["kind"] == 0:
                new = sources.SynthSource(self.cfg["defect_rate"])
            elif c["kind"] == 1:
                self.open_images()
                return
            elif c["kind"] == 2:
                f = QFileDialog.getExistingDirectory(self, "Select image folder")
                if not f:
                    return
                self.open_paths([f])
                return
            else:
                QApplication.setOverrideCursor(Qt.WaitCursor)
                try:
                    new = sources.CameraSource(c["index"], c["backend"], c["size"])
                finally:
                    QApplication.restoreOverrideCursor()
        except Exception as e:
            QMessageBox.warning(self, "Camera", str(e))
            return
        self._set_source(new)

    def open_images(self):
        f, _ = QFileDialog.getOpenFileNames(self, "Open image(s)", "", sources.FILE_FILTER)
        if f:
            self.open_paths(f)

    def open_paths(self, paths):
        paths = [p for p in paths if p]
        try:
            if len(paths) == 1 and os.path.isdir(paths[0]):
                new = sources.FileSource.from_folder(paths[0])
            else:
                new = sources.FileSource(paths)
            if not new.paths:
                raise RuntimeError("No image files found.")
            first = new.grab()
            if first is None:
                raise RuntimeError("Could not decode that image (unsupported format?).")
            new.i = 0
        except Exception as e:
            QMessageBox.warning(self, "Open image", str(e))
            return
        self.set_live(False)
        self._set_source(new)

    def paste_image(self):
        cb = QApplication.clipboard()
        md = cb.mimeData()
        if md.hasUrls() and any(u.isLocalFile() for u in md.urls()):
            self.open_paths([u.toLocalFile() for u in md.urls() if u.isLocalFile()])
            return
        qi = cb.image()
        if qi.isNull():
            self.statusBar().showMessage("Clipboard has no image", 4000)
            return
        qi = qi.convertToFormat(QImage.Format_RGB888)
        w, h, bpl = qi.width(), qi.height(), qi.bytesPerLine()
        arr = np.frombuffer(qi.constBits(), np.uint8, count=bpl * h).reshape(h, bpl)[:, :w * 3].reshape(h, w, 3)
        self.set_live(False)
        self._set_source(sources.StaticSource(arr[..., ::-1].copy(), "Clipboard image"))

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        if e.mimeData().hasUrls():
            self.open_paths([u.toLocalFile() for u in e.mimeData().urls() if u.isLocalFile()])
            e.acceptProposedAction()

    def open_io(self):
        IODialog(self.io_lines, tuple(self.counts), lambda: self.counts.__setitem__(slice(None), [0, 0]), self).exec()

    @discrete
    def new_recipe(self):
        m = QMessageBox(self)
        m.setWindowTitle("New recipe")
        m.setText("Start a new recipe?")
        e = m.addButton("Empty", QMessageBox.AcceptRole)
        s = m.addButton("Bottle-cap starter", QMessageBox.AcceptRole)
        m.addButton(QMessageBox.Cancel)
        m.exec()
        fw = (self.frame.shape[1], self.frame.shape[0]) if self.frame is not None else (1920, 1200)
        if m.clickedButton() is e:
            self.tools, self.selected = [], None
            self._img_size = fw
        elif m.clickedButton() is s:
            self.tools, _ = pipeline.default_recipe()
            self.selected = self.tools[0].name
            self._img_size = (1920, 1200)             # the starter regions are laid out for 1920 x 1200
            self._sync_size(*fw, rebase=False)
        else:
            return
        self.recipe_path = None
        self.run_once(False)
        self.select_tool(self.selected)

    @discrete
    def open_recipe(self):
        f, _ = QFileDialog.getOpenFileName(self, "Open recipe", "", "Cortech Vision recipe (*.json)")
        if not f:
            return
        try:
            self.tools, cfg = pipeline.load_recipe(f)
            self.cfg.update(cfg)
            self._img_size = tuple(cfg.get("img_size", self._img_size))
        except Exception as e:
            QMessageBox.warning(self, "Open", f"Could not load recipe:\n{e}")
            return
        self.recipe_path = f
        self.set_snap_points(self.cfg.get("snap_points", True))
        self.selected = self.tools[0].name if self.tools else None
        if self.frame is not None:
            self._sync_size(self.frame.shape[1], self.frame.shape[0], rebase=False)
        self.run_once(False)
        self.select_tool(self.selected)

    def save_recipe(self):
        f, _ = QFileDialog.getSaveFileName(self, "Save recipe", self.recipe_path or "recipe.json", "Cortech Vision recipe (*.json)")
        if f:
            pipeline.save_recipe(f, self.tools, dict(self.cfg, img_size=list(self._img_size)))
            self.recipe_path = f

    def closeEvent(self, e):
        self.live_timer.stop()
        self.source.close()
        super().closeEvent(e)


def _qt_msg(mode, ctx, msg):
    if "setPointSize" in msg:      # harmless stylesheet/pixel-font warning on some Windows DPI setups
        return
    sys.stderr.write(msg + "\n")


def main(argv=None):
    from PySide6.QtCore import qInstallMessageHandler
    qInstallMessageHandler(_qt_msg)
    argv = list(sys.argv if argv is None else argv)
    app = QApplication(argv)
    app.setApplicationName("Cortech Vision")
    app.setOrganizationName("Cortech")
    app.setStyleSheet(QSS)
    w = MainWindow(live="--no-live" not in argv)
    w.show()
    QTimer.singleShot(400, w.warm_ocr)
    if "--quit-after" in argv:                      # used for launch verification
        QTimer.singleShot(int(float(argv[argv.index("--quit-after") + 1]) * 1000), app.quit)
    return app.exec()
