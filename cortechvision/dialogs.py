from PySide6.QtCore import Qt
from . import sources
from PySide6.QtWidgets import (QApplication, QComboBox, QListWidget, QButtonGroup, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog, QFormLayout,
                               QHBoxLayout, QLabel, QLineEdit, QPushButton, QRadioButton, QSpinBox, QTableWidget,
                               QTableWidgetItem, QTextBrowser, QVBoxLayout, QHeaderView)


class ConfigDialog(QDialog):
    def __init__(self, cfg, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Configuration")
        f = QFormLayout(self)
        self.mm = QDoubleSpinBox()
        self.mm.setDecimals(5)
        self.mm.setRange(0.00001, 10)
        self.mm.setSingleStep(0.0005)
        self.mm.setValue(cfg["mm_per_px"])
        self.live = QSpinBox()
        self.live.setRange(50, 60000)
        self.live.setSuffix(" ms")
        self.live.setValue(cfg["live_ms"])
        self.defect = QSpinBox()
        self.defect.setRange(0, 100)
        self.defect.setSuffix(" %")
        self.defect.setValue(int(cfg["defect_rate"] * 100))
        f.addRow("Calibration (mm per pixel)", self.mm)
        f.addRow("Live trigger interval", self.live)
        f.addRow("Synthetic camera defect rate", self.defect)
        f.addRow(QLabel("Calibration converts pixel measurements to mm for every tool.\n"
                        "Defect rate only affects the built-in synthetic camera."))
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        f.addRow(bb)

    def values(self):
        return dict(mm_per_px=self.mm.value(), live_ms=self.live.value(), defect_rate=self.defect.value() / 100)


class CameraDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Camera / Image Source")
        self.setMinimumWidth(520)
        v = QVBoxLayout(self)
        self.group = QButtonGroup(self)
        self.r_syn = QRadioButton("Synthetic camera (built-in demo bottle-cap generator)")
        self.r_files = QRadioButton("Image file(s) from this PC…  (any size / format)")
        self.r_dir = QRadioButton("Image folder from this PC… (cycles through the images)")
        self.r_cam = QRadioButton("Webcam / integrated camera (e.g. ThinkPad)")
        for i, r in enumerate((self.r_syn, self.r_files, self.r_dir, self.r_cam)):
            self.group.addButton(r, i)
            v.addWidget(r)
        self.r_syn.setChecked(True)
        box = QFormLayout()
        box.setContentsMargins(24, 4, 0, 4)
        row = QHBoxLayout()
        self.scan_btn = QPushButton("Scan for cameras")
        self.scan_btn.clicked.connect(self.scan)
        row.addWidget(self.scan_btn)
        row.addStretch(1)
        box.addRow(row)
        self.list = QListWidget()
        self.list.setMaximumHeight(90)
        self.list.currentRowChanged.connect(self._pick)
        box.addRow("Cameras found", self.list)
        self.idx = QSpinBox()
        self.idx.setRange(0, 16)
        box.addRow("Camera index", self.idx)
        self.backend = QComboBox()
        self.backend.addItems(sources.BACKENDS)
        box.addRow("Backend", self.backend)
        self.res = QComboBox()
        self.res.addItems(["Camera default", "640 x 480", "1280 x 720", "1920 x 1080"])
        box.addRow("Resolution", self.res)
        v.addLayout(box)
        tip = QLabel("ThinkPad tip: index 0 is normally the colour webcam; index 1 is often the infrared (face-login) camera, "
                     "which shows grayscale. If the camera will not open, close Teams/Zoom/the Camera app and check "
                     "Windows Settings > Privacy & security > Camera. Auto backend tries DirectShow first.")
        tip.setWordWrap(True)
        tip.setStyleSheet("color:#8fa6c4;")
        v.addWidget(tip)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        v.addWidget(bb)
        self._found = []

    def scan(self):
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            self._found = sources.scan_cameras(5, self.backend.currentText())
        finally:
            QApplication.restoreOverrideCursor()
        self.list.clear()
        for i, (w, h), gray in [(f[0], f[1], f[2]) for f in self._found]:
            self.list.addItem(f"Camera {i} — {w} x {h}" + ("   (grayscale: probably the IR camera)" if gray else ""))
        if self._found:
            self.list.setCurrentRow(0)
            self.r_cam.setChecked(True)
        else:
            self.list.addItem("No camera delivered a frame — check privacy settings / other apps")

    def _pick(self, row):
        if 0 <= row < len(self._found):
            self.idx.setValue(self._found[row][0])
            self.r_cam.setChecked(True)

    def choice(self):
        res = self.res.currentIndex()
        size = [None, (640, 480), (1280, 720), (1920, 1080)][res]
        return dict(kind=self.group.checkedId(), index=self.idx.value(), backend=self.backend.currentText(), size=size)


class IODialog(QDialog):
    def __init__(self, lines, counts, reset_cb, parent=None):
        super().__init__(parent)
        self.setWindowTitle("I/O — simulated digital outputs and counters")
        v = QVBoxLayout(self)
        tb = QTableWidget(8, 3)
        tb.setHorizontalHeaderLabels(["Output", "State", "Assigned tool"])
        tb.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        tb.verticalHeader().hide()
        for i in range(8):
            st, tool = lines.get(i + 1, ("OFF", "—"))
            for c, t in enumerate((f"DO{i + 1}", st, tool)):
                it = QTableWidgetItem(t)
                it.setFlags(Qt.ItemIsEnabled)
                tb.setItem(i, c, it)
        v.addWidget(tb)
        tot, ok = counts
        v.addWidget(QLabel(f"Inspected: {tot}    PASS: {ok}    FAIL: {tot - ok}"
                           f"    Yield: {100 * ok / tot:.1f}%" if tot else "No parts inspected yet."))
        v.addWidget(QLabel("Add 'Digital Output' tools (Output group) to drive these lines.\n"
                           "Lines are simulated; wire them to real hardware by extending DigitalOutput in tools.py."))
        b = QPushButton("Reset counters")
        b.clicked.connect(lambda: (reset_cb(), self.accept()))
        v.addWidget(b)


class HelpDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Help — Cortech Vision")
        self.resize(640, 560)
        v = QVBoxLayout(self)
        t = QTextBrowser()
        t.setHtml("""
<h2>Cortech Vision</h2>
<h3>Building an inspection</h3>
<ul>
<li><b>Drag a tool</b> from the <i>Tools</i> palette onto the image (its region is centred where you drop) or onto the <i>Tool List</i>. Double-click also adds it.</li>
<li><b>Drag the region</b> on the image to move it; drag edges/corners to resize. The Region tab has exact values.</li>
<li>Tool List: drag rows to reorder, or use ▲ ▼. Right-click for enable / duplicate / delete. <b>Delete</b> key removes the selected tool.</li>
<li><b>Edge tools</b>: adjust <i>Threshold</i>, <i>Smoothing</i>, <i>Edge Width</i>, <i>Polarity</i> and <i>Measurement Mode</i>; the profile plot shows the gray-value profile, threshold and found edge live.</li>
<li><b>Output tab</b>: choose what appears in Inspection Results and set Min/Max tolerances. A value outside tolerance fails the tool.</li>
<li>Measurement tools (Distance, Angle, Midpoint, Intersection) reference other tools by name; results convert to mm using the calibration in Configuration.</li>
</ul>
<h3>Undo, snapping, labels, timing (new)</h3>
<ul>
<li><b>Undo / Redo</b>: Ctrl+Z, Ctrl+Y (or Ctrl+Shift+Z) or the toolbar buttons. Adding / deleting / moving tools, anchors, connections, label moves, learning and property edits are all undoable (a slider drag counts as one step).</li>
<li><b>Snap to points</b> (button under the image): when off, dragged ends and text do not snap. <b>Hold Alt</b> while dragging to do the opposite for that drag. While you drag an end a live line preview with its length is shown.</li>
<li><b>Labels</b>: drag any label on the image to move it, right-click it to hide it. The <i>Labels</i> menu hides tool names / results / messages / text labels globally; the Region tab has per-tool switches.</li>
<li><b>Move a Distance or Line</b>: drag its line. A free line moves as a whole; a connected Distance slides its dimension line away from the measured points (the measurement is untouched); a connected Line detaches. Drag an Angle's arc to change its radius.</li>
<li><b>Timing</b>: the Tool List has a <i>Time</i> column (each tool alone); Inspection Results shows Acquisition, Inspection and total cycle time.</li>
</ul>
<h3>Rotation, anchors and connectors</h3>
<ul>
<li><b>Rotate</b> a region with the round handle above it (Shift = 15° steps) or the <i>Rotation</i> field on the Region tab. The tool measures inside the rotated region; line angles are relative to it.</li>
<li><b>Midpoints</b>: every line tool shows a white diamond at its midpoint. <b>Right-click a region</b> → <i>Anchor to</i> a tool's midpoint/start/end/centre: the region then follows that point every cycle (dashed blue link). <i>Connect line to</i> adds a <i>Connector Line</i> tool joining the two midpoints; Distance can measure <i>Midpoint to Midpoint</i>.</li>
</ul>
<h3>Scan arrows, draggable endpoints, lines, angles</h3>
<ul>
<li><b>Scan arrows</b> on edge tools (Line Edge, Edge Pair, Caliper, Gap/Width, Circle Edge) show which way the tool scans. <b>Click an arrow head</b> to reverse it (or change <i>Scan Direction</i> in the properties).</li>
<li><b>Distance / Line endpoints</b> are round handles you can drag. While dragging, snap points (cyan rings) appear on every tool's midpoint, start, end and centre; release on one to attach the end to it (it then follows the part). Release in empty space for a free end. Dragging an end switches Distance from <i>Auto</i> to <i>Point to Point</i>.</li>
<li><b>Line (connect points)</b> tool: drop it on the image, then drag its ends onto tool midpoints.</li>
<li><b>Angle between lines</b>: Distance in <i>Angle</i> mode (or the <i>Angle</i> tool). Pick two tools that produce a line (Line Edge, Line Fit, Line...). Angle Type: acute, open (0-180) or signed. An arc is drawn at the intersection (the label sits between the lines when they meet far outside the image).</li>
</ul>
<h3>Text on screen, OCR and OCV</h3>
<ul>
<li><b>Text Label</b> (Output group): text drawn on the image. Placeholders: <code>{Distance 1.distance_mm:.2f}</code>, <code>{Edge Tool 1.angle}</code>, <code>{result}</code>, <code>{reason}</code>, <code>{time}</code>. Drag it; drop it on a midpoint to attach it.</li>
<li><b>OCR</b> reads the text in its region; <b>OCV</b> verifies it equals <i>Expected Text</i> and that each character is legible. Regions can be rotated/anchored like any tool.</li>
<li>The <b>Built-in</b> engine needs nothing installed: it matches against glyphs from dozens of real fonts plus every font installed on this computer (indexed once at first start, cached in your user folder), so ordinary printed text in common fonts reads without teaching. For any consistent font (lot codes, date codes) use OCV <b>Teach font</b>: set Expected Text, frame the text in the region, press <i>Teach font</i> (repeat on a few parts to improve it).</li>
<li>Optional engines (shown on the OCR/OCV panel): <b>Tesseract</b> and <b>RapidOCR</b>. Auto picks: taught font, then Tesseract, then RapidOCR, then Built-in.</li>
</ul>
<h3>Pattern / Template Match</h3>
<ul>
<li>The tool's region is the <b>search area</b>. The <b>model</b> is a smaller box inside it (cyan dashed; Model X/Y/W/H) learned from the current image - automatically on first run, or press <i>Learn model</i>. Pattern Match also finds rotated (Angle Range) and scaled (Scale Range) parts and reports angle and scale; other tools can anchor to its point and rotate with it.</li>
</ul>
<h3>Decision scripting</h3>
<p>Add a <b>Script</b> tool (Logic group). Example: <code>check(abs(tool("Edge Tool 1").angle) &lt; 1, "Tilted")</code>.
Read any tool: <code>.ok .msg .roi .rotation</code> and any measured value or parameter. Actions: <code>fail() check() publish() log()</code>, and <code>tool("X").set("threshold", 100)</code> (Live/Run only).
Use <i>Insert tool property…</i> to paste names. Restricted Python: no imports, functions, <code>while</code> or nested loops. Only run recipes you trust.</p>
<h3>Images and cameras</h3>
<ul>
<li><b>Image</b> button (Ctrl+I), or drag image files / a folder onto the window, or paste from the clipboard (Ctrl+V). Any size and format works; tool regions are rescaled when the image size changes — re-check calibration (mm/px).</li>
<li><b>Camera</b> → <i>Webcam</i>: scan, pick the camera, backend and resolution.</li>
</ul>
<h3>Running</h3>
<ul>
<li><b>Live</b>: continuous acquire + inspect. <b>Stop</b> halts it. <b>Snap</b>: grab one image. <b>Run</b>: inspect the current image (logged in thumbnails/counters).</li>
<li><b>Camera</b>: choose the synthetic demo camera, image files, a folder, or a USB camera.</li>
<li>Click a <b>thumbnail</b> to review that part. <b>Open / Save</b> store recipes (JSON).</li>
</ul>
<h3>Classification</h3>
<p><i>Classify (YOLO)</i> loads an ONNX classification model if a path is given (Advanced tab). With no model it falls back to an HSV colour classifier so the starter recipe works out of the box.</p>
""")
        v.addWidget(t)
        bb = QDialogButtonBox(QDialogButtonBox.Close)
        bb.rejected.connect(self.reject)
        bb.clicked.connect(self.accept)
        v.addWidget(bb)
