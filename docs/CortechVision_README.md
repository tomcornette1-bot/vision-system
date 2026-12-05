# Cortech Vision

A from-scratch Python desktop application (PySide6 + OpenCV) that implements the bottle-cap
inspection GUI: tool palette, image canvas with editable regions, tool list, live properties
with adjustable edge thresholds and edge-profile plot, inspection results, and live thumbnails.

## Run
```
pip install -r requirements.txt      # Python 3.9+
python run.py
```
Windows: double-click `run.bat`. macOS/Linux: `./run.sh`.
Headless check: `python run.py --selftest` (launches the window offscreen, simulates real drag-and-drop and mouse drags, and runs ~134 checks).

## Using it
* **Drag a tool** from the *Tools* palette onto the image (region is centred on the drop point) or onto the *Tool List*
  (inserted at the drop row). Double-click also adds. Tool-list rows can be dragged to reorder (or ▲ ▼); right-click for enable/duplicate/delete; `Delete` removes.
* **Regions**: drag on the image to move, drag edges/corners to resize; exact values on the *Region* tab.
* **Edge tools** (Line Edge, Edge Pair, Caliper, Gap/Width, Circle Edge): adjustable *Threshold* (slider + gradient bar),
  *Smoothing*, *Edge Width*, *Edge Polarity*, *Measurement Mode* (Single / Strongest / Last edge); *Advanced* tab has scan direction,
  line spacing, min points. The profile plot shows gray values, threshold and found edge live.
* **Output tab**: choose which values appear in *Inspection Results*, rename them, set units and Min/Max tolerances (out of range = tool fails).
* **Live / Snap / Run / Stop**, **Camera** (synthetic demo camera, image files, folder, USB camera), **Configuration**
  (mm-per-pixel calibration, trigger interval), **I/O** (simulated outputs + PASS/FAIL counters), **Open / Save** recipes (JSON).

## New in the Cortech Vision release
* **Undo / Redo** (Ctrl+Z, Ctrl+Y / Ctrl+Shift+Z, toolbar buttons) for every edit; a slider drag is one step.
* **Snap to points** toggle (zoom bar; hold **Alt** to invert for one drag) and a **live line preview** (with length) while you drag an end.
* **Movable Distance / Line / Angle**: drag the line (free = moves, connected Distance = slides its dimension line away, connected Line = detaches); drag an Angle's arc to resize it.
* **Labels**: drag any on-image label to move it, right-click to hide it; *Labels* menu hides names / results / messages / text tools; per-tool switches on the Region tab.
* **Timing**: Time column in the Tool List; Acquisition / Inspection / Total cycle time in the results.
* **OCR rebuilt**: matches against a library of 42 fonts shipped with the app plus every font installed on your computer (indexed once at first start, cached in `~/.cortechvision`), per-line baseline/size estimation, smart splitting/merging, O/0 and I/l/1 clean-up. See `FUNCTIONALITY.md` section 10.
* **Pattern / Template Match fixed**: auto-learned model, separate search area, rotation + scale search, anchor-able result.
* **`FUNCTIONALITY.md`** documents everything (architecture, every tool and parameter, conventions) for future development.

## Earlier features
* **Rotatable regions** – drag the round handle above a selected region (Shift = 15° steps), use the *Rotation* field (Region tab), or right-click ▸ Rotate ±90°. Tools measure inside the rotated region, so angles/positions are relative to it; the Edge Profile follows the rotated scan.
* **Midpoint connections** – every line tool shows a white ◆ at its midpoint.
  * *Anchor*: right-click a region ▸ **Anchor to…** a tool's Midpoint / Start / End / Center (or use the *Anchor* section of the Region tab, with X/Y offset and "rotate with the reference line"). The region then follows that point every cycle (dashed blue link) – it keeps tracking when the part moves. Dragging an anchored region edits its offset. Circular links are refused.
  * *Connector Line* tool (Geometry): right-click ▸ **Connect line to midpoint of…**, or drag the tool in. Distance / Angle accept the connector, and Distance has a *Midpoint to Midpoint* mode.
* **Any image, any camera** – **Image** button (Ctrl+I), drag image files/folders from Explorer onto the window, or paste (Ctrl+V). Any size or format (PNG, JPG, BMP, TIFF incl. 16-bit, WebP…; gray and alpha handled; non-ASCII/OneDrive paths OK). Tool regions are rescaled automatically when the image size changes – **re-check calibration (mm/px)**. **Camera ▸ Webcam** scans for cameras and lets you choose camera index, backend (DirectShow / Media Foundation) and resolution – built for the ThinkPad integrated webcam (index 0 = colour camera, index 1 is usually the IR camera).
* **Decision scripting** – *Script* tool (Logic group). Restricted Python that can read any tool's status, measured values, parameters, region and geometry:
```python
h = tool("Distance 1").distance_mm
t = tool("Edge Tool 1").angle
if h is None or t is None:
    fail("Measurement missing")
else:
    check(1.7 <= h <= 2.4, "Cap height out of range")
    check(abs(t) <= 1.0, "Cap tilted")
    publish("Cap Height (script)", h, "mm")        # appears in Inspection Results
```
  Reading: `.ok .msg .enabled .roi .rotation`, any value (`.distance_mm`), any parameter (`.threshold`), `.point .line .midpoint`, `.v("class")`, `.p("key")`. Actions: `fail() check() publish() log()`, `tool("X").set("threshold", 100)`, `.set_roi()`, `.enable()` (writes apply in Live/Run only, never while you are editing). Use *Insert tool property…* to paste names; the console shows `log()` output and errors with line numbers. Scripts are a **restricted language, not a hardened sandbox** (no imports / functions / `while` / nested loops / underscore names) – only run recipes you trust.

## New: text, scan arrows, snapping endpoints, lines, angles, OCR / OCV
* **Text Label** (Output group) puts live text on the image: `{result}  H {Distance 1.distance_mm:.2f} mm  {reason}  {time}` and any `{Tool Name.value}`. Drag it; drop it on a tool's midpoint and it stays attached.
* **Scan direction arrows** are drawn on every tool that scans (Line Edge, Edge Pair, Caliper, Gap/Width, Circle Edge). Click an arrow *head* to reverse the scan. (Scan Direction is also on the General tab.)
* **Draggable Distance ends that snap**: drag an end handle and cyan snap rings appear on every tool's midpoint / start / end / centre; drop on one to attach the end (it then follows the part), or in empty space for a free end. Cyan handles = attached, white = free.
* **Line (connect points)** tool (Edges & Features / Geometry): drop it on the image, drag its two ends onto tool midpoints. Other tools (Distance, Angle, anchors) can use it.
* **Angle between lines**: Distance in *Angle* mode, or the *Angle* tool, between any two tools that produce a line. Acute / Open (0-180) / Signed; arc + label drawn at the intersection.
* **OCR / OCV** (own palette group). OCR reads text; OCV verifies it against *Expected Text* with a per-character quality score, and fails the part with the text it actually read. Engines:
  * **Built-in** – no install; OpenCV only. Reliable on clean, printed, high-contrast text; **for anything else use Teach**: OCV *Teach font* learns your font from the current part (several parts = more robust). Characters that are genuinely identical in a font (I / l / 1 in some fonts) cannot be told apart.
  * **Tesseract** (optional) – `pip install pytesseract` + install the Tesseract program (UB Mannheim build on Windows; set its path on the Advanced tab if not found).
  * **RapidOCR** (optional) – `pip install rapidocr-onnxruntime` (deep-learning OCR for arbitrary fonts; needs onnxruntime wheels, so use Python 3.12/3.13 if 3.14 has none yet).
  * *Auto* = taught font → Tesseract → RapidOCR → Built-in. The demo bottle has "LOT 4821" printed on its neck: drop an OCR or OCV tool on it.

## Toolset (28 tools, all implemented)
| Group | Tools |
|---|---|
| Edges & Features | Line Edge, Rectangle Edge, Circle Edge, Edge Pair, Blob, Contour, Corner, Line Fit, Circle Fit, Line (connect points), Distance / Angle, Caliper, Gap / Width, Pattern Match, Template Match |
| Geometry | Midpoint, Line (connect points), Line Intersection |
| Measurement | Distance, Angle |
| Classification | Classify (YOLO), Color Classify |
| OCR / OCV | OCR, OCV |
| Logic | Decision, Script, Range Check |
| Output | Text Label, Digital Output (simulated), Log to CSV |

## Honest notes
* **No camera or YOLO model is bundled.** A built-in synthetic camera generates bottle-cap images (good, cap high, tilted, missing, wrong colour)
  so the app runs anywhere. *Classify (YOLO)* loads an **ONNX classification model** if you set a path on its Advanced tab; with no model it
  falls back to an HSV colour classifier (the result shows which engine ran). YOLO *detection* output formats are not parsed.
* **Webcam support is untested on real hardware** (the build environment has no camera); it uses standard OpenCV capture with DirectShow/MSMF on Windows. Image files, folders, clipboard and drag-in are tested.
* Pattern/Template Match learn their model automatically on the first run (the region is the search area, the cyan dashed box is the model); press **Learn model** on the Region tab to re-learn.
* Digital outputs are simulated (no hardware driver).
* Default calibration is 0.0093 mm/px, which the synthetic scene was built around; change it in Configuration for real images.
* Starter recipe: Edge Tool 1 (cap bottom edge, tilt ±1.0°) → Edge Tool 2 (neck ring) → Distance 1 (cap height 1.70–2.40 mm), Width 1, Cap Present, Cap Classify (expects Blue), Decision.
