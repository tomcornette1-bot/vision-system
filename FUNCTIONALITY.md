# Cortech Vision — Application Functionality & Developer Handover

> **Purpose of this file.** A complete, self-contained description of what the application does, how it is built, the
> conventions to follow when changing it, and the user's environment/history — so a new session can continue work
> **without reading the earlier conversation**. Section 12 (tool reference) is generated from the code. Everything here
> reflects the version in this ZIP (self-test: 134 checks pass on OpenCV 4.14 and OpenCV 5.0.0).

---

## 1. What it is

**Cortech Vision** (formerly "BottleVision / Bottle Cap Inspection – Vision Studio") is a from-scratch Python desktop
machine-vision studio in the style of Cognex In-Sight / Keyence / Teledyne inspection software:

* Python ≥ 3.9 (user runs 3.14.4), **PySide6** (Qt 6) GUI, **OpenCV** (4.x and 5.x both supported), **numpy**.
* A dark-themed window with a **tool palette**, a zoomable **image canvas** with editable regions, a **tool list**,
  **inspection results**, a tabbed **properties panel**, and a **live thumbnail strip**.
* An ordered list of **tools** (28 types) is run on every image; tools can depend on each other (lazy evaluation) and
  a final **Decision** (or Script) produces PASS/FAIL.
* Images come from a built-in **synthetic bottle-cap camera**, image files/folders, the clipboard, or any **webcam**
  (built for the ThinkPad integrated camera).
* Recipes (tool lists + config) save/load as JSON.

Run: `pip install -r requirements.txt` then `python run.py` (options `--no-live`, `--quit-after N`, `--selftest`,
`--selftest --shots DIR`). **Do not use `run.bat` from an internet-downloaded ZIP on the user's PC** — Windows *Smart App
Control* blocks it; `python run.py` works (or `Get-ChildItem -Recurse | Unblock-File` first).

## 2. User environment & preferences (important context)

* Windows, **PowerShell**, Python **3.14.4**, **OpenCV 5.0.0**, ThinkPad webcam, Smart App Control enabled.
* OpenCV 5 enforces `CV_8U` for `cv2.putText` (this crashed `synth.render`; fixed by drawing text on a uint8 mask).
* Optional OCR engines may be missing on 3.14 (onnxruntime wheels); the built-in OCR must therefore stand on its own.
* Deliver ZIPs the user can run with `python run.py`; **verify the launch headlessly** (`QT_QPA_PLATFORM=offscreen`).
* The user iterates by screenshots; UI bugs they reported before (keep these fixed): tools could not be moved
  (overlay rebuilt during a drag), the properties panel vanished (splitter collapsed), OCR misreads, Pattern/Template
  match "not working", Distance/Angle could not be moved after placing.

## 3. Repository layout

```
run.py                       launcher (+ --selftest)
requirements.txt             PySide6-Essentials, numpy, opencv-python
requirements-optional.txt    pytesseract, rapidocr-onnxruntime (optional OCR engines)
README.md                    quick start + feature summary
FUNCTIONALITY.md             this file
tools/build_glyph_library.py rebuilds cortechvision/data/glyph_lib.npz from fonts available on the machine
tools/ocr_benchmark.py       OCR accuracy benchmark on (held-out) fonts rendered with Qt
cortechvision/
  app.py        MainWindow: toolbar, signals, undo/redo, run loop, all editing actions, dialogs, recipes
  widgets.py    ImageView + canvas items, ToolPalette/ToolTable/ResultsPanel/ThumbStrip/PropsPanel/ProfileWidget
  tools.py      Tool base, Result, Context, geometry helpers, all 28 tools, PALETTE/REGISTRY
  pipeline.py   run_pipeline, default_recipe, make_tool, rescale_tools, save/load_recipe
  scripting.py  restricted-Python decision scripting (AST validated)
  ocr.py        OCR/OCV: segmentation, recognition, confusable cleanup, verify, teach, external engines
  glyphlib.py   multi-font glyph library (PCA + cosine kNN), system-font indexing, taught glyphs
  data/glyph_lib.npz   shipped glyph library (42 fonts, ~22.6k glyph images, PCA-128, ~6 MB)
  sources.py    SynthSource, FileSource, StaticSource, CameraSource, scan_cameras
  synth.py      synthetic bottle-cap camera (1920x1200)
  dialogs.py    ConfigDialog, CameraDialog, IODialog, HelpDialog
  icons.py      all icons drawn with QPainter (no image assets)
  selftest.py   headless test-suite (134 checks)
```

## 4. Core architecture (tools.py / pipeline.py)

* **`P`** (dataclass) describes a parameter: `key, label, kind, default, opts, adv`. `kind` ∈ combo | threshold | slider |
  int | float | bool | text | file | tool | script. `adv=True` puts it on the *Advanced* tab. The properties panel is
  generated from `PARAMS`; **adding a parameter needs no UI code**.
* **`Tool`** base: `TYPE, LABEL, PARAMS, OUTPUTS, NEEDS_ROI, DEFAULT_ROI, HAS_PROFILE, LEARNS, GEOM`; instance fields
  `name, enabled, roi [x,y,w,h], angle (deg, clockwise on screen), anchor {ref,point,dx,dy,inherit}, params, outputs, ui`.
  `to_dict()/load()` persist everything (including `ui`, see 8.4).
* **`Result`**: `ok, valid, values{}, geom{}, overlay[], msg, profile, thumb, skipped, rows[], log[], ms, eff_roi,
  anchor_line`. `ok` = passed tolerances; `valid` = a measurement exists (set by `Tool.execute`).
  `geom` keys other tools use: `line=((x,y),(x,y))`, `point=(x,y)`, `circle=(cx,cy,r)`, `line2`, `pose_angle` (match).
* **`Context`**: holds the BGR/gray image, mm-per-pixel, the tool dict and a result cache. `ctx.result(name)` evaluates a
  tool **lazily** (dependencies run first, cycle guard, per-tool timing `Result.ms` = own time excluding dependencies).
  `ctx.crop(roi)` clamps and returns `(x,y,w,h,gray_crop)`.
* **Region handling** `Tool._run_on_region`: computes `effective_roi` (anchor + rotation + inherit), and for rotated
  regions runs `run()` on a rotated sub-context (`_rot_ctx`) then maps the result back with `_map_result` (handles
  `line, line2, point, circle, poly, dpoly, points, dim, values x/y/cx/cy`). **Any new overlay kind that carries
  coordinates must be added to `_map_result`.**
* **Anchors**: a region can follow a point (Midpoint/Start/End/Center) of another tool (`tool_point(result, which)`);
  `inherit` rotates the offset and region with the reference line's angle (or a match's `pose_angle`). Circular links
  are refused (`depends_on`).
* **Pipeline** `run_pipeline(bgr, tools, cfg, side_effects)`: evaluates all non-output tools, derives PASS/FAIL (all
  decision tools, else all active tools), builds the results rows from each output with `show=True`, then output tools
  (Text, Digital Output, CSV) run, and a final row **Inspection Time**. The app adds **Acquisition Time** and
  **Total Cycle Time** rows. `side_effects` is True only for Live/Run (CSV logging, script writes, DO pulses).
* **Starter recipe** (`default_recipe`): Edge Tool 1 (cap bottom edge, tilt ±1.0°), Distance 1 (Cap Height 1.70–2.40 mm),
  Edge Tool 2 (neck ring), Width 1 (caliper, 8.4–9.6 mm), Cap Present (blob), Cap Classify (expects Blue), Decision.
* **Recipe JSON** (`version 2`): `{config:{mm_per_px, live_ms, defect_rate, snap_points, img_size}, tools:[{type,name,
  enabled,roi,angle,anchor,params,outputs,ui}]}`. Unknown tool types are skipped on load. When the image size differs
  from `img_size`, every region and anchor offset is rescaled (`rescale_tools`) — **re-check calibration**.

### Overlay kinds (Result.overlay) drawn by `ImageView.show_results`
`("line",a,b)` · `("poly",pts,closed)` · `("dpoly",pts,closed)` dashed cyan (match model box) · `("circle",cx,cy,r)` ·
`("points",[...])` · `("dim",a,b,text,offset,free_both)` dimension line (draggable `BodyLine`) · `("handles",a,b,bound_a,bound_b)`
draggable end handles with rubber band · `("text",pos,text,color,size,bg)` · `("arc",cx,cy,r,a0,span)` (draggable
`ArcHandle`) · `("dline",a,b)` dashed · `("label",x,y,text)` · `("label_roi",text)`.

## 5. The window (app.py / widgets.py)

**Toolbar**: New · Open · Save · **Undo · Redo** · Live · Snap (grab one frame) · Run · Stop · Configuration · Camera ·
Image · I/O · Help · big PASS/FAIL badge.
**Left**: collapsible *Tools* palette (groups: Edges & Features, Geometry, Measurement, Classification, OCR / OCV, Logic,
Output). **Centre**: image canvas, zoom bar (zoom in/out, hand, %, Fit, **Snap to points** toggle, **Labels** menu, pixel
readout), **Tool List** (columns # · Name · Type · **Time** · Status) and **Inspection Results**. **Right**: *Tool
Properties* (tabs **General / Advanced / Region / Output**, edge profile plot for scanning tools, script editor/console,
result line) and the **Live Thumbnails** strip (last 5 frames with PASS/FAIL + reason; click to review).
The splitter is non-collapsible (the properties panel once vanished); window is screen-sized.

**Adding tools**: drag from the palette onto the image (region centred on drop) or onto the tool list (insert at row);
double-click also adds. List rows reorder by drag or ▲▼; right-click = enable/disable, duplicate, delete; `Delete` key.
**Canvas editing**: drag a region to move, edges/corners to resize, the round handle above it to rotate (Shift = 15° steps);
right-click a region for *Anchor to…*, *Connect line to midpoint of…*, rotate ±90°/reset, hide/show labels, delete.
Dragging never rebuilds overlays mid-drag (`view.dragging` flag; Live ticks are skipped while dragging) — keep it that way.

**Scan-direction arrows** are drawn on tools with a `direction` param; click an arrow head to reverse the scan.
**Midpoint diamonds** (white ◆) mark every line tool's midpoint.

### 5.1 Distance / Line / Angle behaviour (all movable once placed)
* **Distance** modes: *Auto* (references' geometry), *Point to Point*, *Midpoint to Midpoint*, *Angle*. Ends are round
  handles (cyan = attached, white = free). Dragging an end shows **snap rings** on every tool's Midpoint/Start/End/Center,
  a **live rubber-band line with length (mm, px, angle)**, and drops onto a snap point (attach, follows the part) or empty
  space (free). Dragging an end switches Auto/Midpoint modes to *Point to Point*.
* **Move the whole tool**: drag its line. Free ends → both ends move. Connected Distance → the **dimension line slides
  away** from the measured points (param `dim_offset`, extension lines drawn; measurement unchanged). Connected Line
  (Points) → it detaches and moves (ends become free points; Ctrl+Z restores).
* **Angle** (Distance in Angle mode, or the Angle tool): angle between two line-producing tools (Acute/Open/Signed). The
  arc at the intersection is draggable (radius param `arc_radius`, 0 = auto); if the lines meet far off-image the label
  sits between them.
* **Snap toggle**: zoom-bar *Snap to points* (stored in `cfg["snap_points"]`/recipe). **Alt inverts it for one drag.**

### 5.2 Labels (move / hide)
Every chip on the image is a `LabelItem`: tool **name** chip, result **text** chip (OCR text read, distance value, angle
value…), and error **message** chip. Drag a chip to move it (offset remembered per tool in `tool.ui["name_dx/dy"]`,
`["text_dx/dy"]`); right-click for Hide / Reset / Show every label. Per-tool switches live on the Region tab
(*On-image labels*); the zoom-bar **Labels** menu hides tool names / result values / error messages / Text Label tools
globally and can show-all / reset-all. Text Label tools are draggable too (and attach to snap points).

### 5.3 Undo / redo
`Ctrl+Z`, `Ctrl+Y`, `Ctrl+Shift+Z` and toolbar buttons (100 steps). Mechanism (app.py): `_commit()` runs at the start of
every `run_once`, compares `json.dumps(tools+cfg+img_size)` with the last snapshot; a difference pushes the previous
snapshot. Property edits within 0.8 s merge into one step (slider drags/typing); structural actions are decorated
`@discrete` so they are always their own step. After a run `_rebase()` absorbs runtime changes (auto-learned models,
auto rescale) so they are not undo steps. **Any new editing action must (a) mutate `self.tools`/`params`, (b) call
`run_once(False)`, (c) be decorated `@discrete` if structural.** Selection is restored with each step. Text fields keep
their own Ctrl+Z when focused.

### 5.4 Timing
Per-tool execution time (`Result.ms`) in the Tool List *Time* column; **Acquisition Time**, **Inspection Time** and
**Total Cycle Time** rows in Inspection Results.

## 6. Images & cameras (sources.py, dialogs.py)

* **Synthetic camera**: `synth.generate(kind)` with kinds good / high (cap high) / tilt / nocap / color / badcode;
  1920×1200, ring at y=831, calibration 0.0093 mm/px, lot code "LOT 4821" printed on the neck. `badcode` prints
  "LOT 4827". Random jitter per frame: tests that compare frames must reuse one base image.
* **Image files**: Image button / Ctrl+I, drag files or a folder onto the window, paste (Ctrl+V; clipboard image or file
  list). Any size/format (PNG/JPG/BMP/TIFF incl. 16-bit/WebP; gray/alpha handled; Unicode/OneDrive paths via
  `np.fromfile`+`imdecode`). Folders step through images on each acquisition.
* **Webcam**: Camera ▸ Webcam scans indices, backend (DirectShow / Media Foundation / Auto) and resolution. ThinkPad:
  index 0 = colour camera, index 1 usually IR. **Untested on real hardware** (no camera in the build sandbox).

## 7. Edge-tool details

Edge scanning: parallel scan lines across the region (oriented by `direction`), Gaussian smoothing along the scan,
sub-pixel threshold crossing (`_cross`) with polarity (Dark→Light / Light→Dark / Any) and edge-width strength, mode
(Single / Strongest / Last), then a least-squares line (angle, position, RMS straightness). The profile plot shows the mean
gray profile, threshold and found edge live; the *Threshold* control is a slider+spin with a gradient bar. Output tab:
which values show in Inspection Results, label, unit, format, and **Min/Max tolerances (out of range ⇒ tool fails)**.

## 8. Pattern Match / Template Match (rewritten)

* The tool **region is the search area**; the **model** is a sub-rectangle (`model_w/h/dx/dy`, relative to the region's
  top-left; 0 = automatic 40 %, centred) learned from the current image. It is **learned automatically on the first
  run**, or via the Region-tab button *Learn model from current image* (refuses flat models with a clear message).
  The model box is drawn as a dashed cyan rectangle (`show_model`).
* *Template Match*: normalised cross-correlation (`TM_CCOEFF_NORMED`). *Pattern Match*: coarse-to-fine search over
  `angle_range` (±°) and `scale_range` (±%) (half-resolution coarse pass, full-resolution refinement).
  Outputs: `score` (%), `x`, `y` (model centre), `angle` (object rotation, clockwise-positive), `scale` (%). Geometry:
  `point` and `pose_angle` so other tools can **anchor to the match and rotate with it** (Anchor ▸ "rotate with the
  reference").
* Verified: follows a (37, −22) px shift exactly, finds 6° rotation / 105 % scale, fails on a part without the feature.

## 9. Scripting (scripting.py)

*Script* tool (Logic): restricted Python validated by AST — assignments, if/elif/else, one level of `for`, comprehensions,
arithmetic; **no** imports, functions, classes, while, nested loops, underscore names, attribute assignment. It is a
restricted language, **not a hardened sandbox** — only run trusted recipes. API: `tool("Name")` proxy with `.ok .msg .name
.type .enabled .roi .rotation`, any measured value (`.distance_mm`), any parameter (`.threshold`; values win over params),
`.point .line .midpoint`, `.v("key",default)`, `.p("key",default)`, writes `.set("param",v) .set_roi(x,y,w,h,angle)
.enable(bool)` (**only applied in Live/Run**); globals `tool_names() failed_tools() mm image_w image_h`; actions
`fail("reason") check(cond,"reason") publish("Label",value,"unit",ok=True) log(...)`; math functions `sqrt sin cos tan atan2
radians degrees hypot floor ceil pi`. Option *Use as final PASS/FAIL decision*. Editor has *Insert tool property…* and a
console with line-numbered errors.

## 10. OCR / OCV (ocr.py + glyphlib.py) — rebuilt this session

**Why it was rebuilt**: the first engine matched only OpenCV Hershey vector fonts with one global scale; real fonts
(Times, Roboto, mono) were misread ("0l23437X9", "00G, 80TTLE", "HDDDID").

**Built-in engine pipeline** (`ocr.analyse`):
1. *Binarize* (`Otsu` nudged 20 % toward the background so hairline strokes survive; `Manual`; `Adaptive`; text colour Auto /
   Dark on light / Light on dark). Images < 64 px high are up-scaled ×≤4.
2. *Components* → merge fragments (i/j dots, `: ; = % ! ?`, dot pairs get a looser vertical gap) → drop pieces cut off by the
   region edge / region frame lines.
3. *Lines*: big components cluster by vertical centre; small ones (. , - ') attach to the nearest line.
4. *Per-line geometry* (`_line_geometry`): **baseline** = largest cluster of equal bottoms; **cap height** hypotheses
   (tallest tier, ×0.94, ×1.4 for lower-case-only lines) — the hypothesis with the best mean match score wins. `char_height`
   (Advanced) overrides it.
5. *Canvas*: each glyph → 32×44 canvas with cap height 24 px and fixed baseline row 32 (descenders go below), so `o/O`,
   `c/C`, `, / '` differ by size/position.
6. *Match*: cosine similarity in a 128-dim PCA space against **the glyph library** = shipped `glyph_lib.npz` (42 fonts,
   regular+bold, three stroke weights, plus OpenCV Hershey styles) **+ every font installed on this computer** (Qt renders
   them once at first start — ~10–20 s, status bar "Indexing installed fonts for OCR…" — cached in
   `~/.cortechvision/system_fonts_*.npz`; broken/decorative fonts filtered by a self-consistency test;
   `CORTECH_NO_SYSTEM_FONTS=1` disables) **+ taught glyphs** (+0.05 bonus).
7. *Touching / broken glyphs*: wide or poorly matched components are split at the cut (every column for 2-way, valleys for
   3–4) only if the parts score clearly better (+0.10, each > 0.70); neighbours broken by thresholding (hairline `0` → `( )`)
   are merged when the whole scores > 0.90.
8. *Spacing*: per-line adaptive word-gap threshold (2.3 × median letter gap, ≥ 0.28 cap), adjusted for narrow glyphs
   (`1 I l i`) and overhangs (`T V Y 7`); closing punctuation hugs the previous word.
9. *Confusables* (option **Fix O/0, I/l/1** — `fix_confusables`, default on): a mostly-numeric word gets digits
   (`O→0, I/l→1, S→5, B→8, Z→2`), a letter word gets letters (`0→O, 1→l/I, 5→S, 8→B`), and capital `I` vs lower-case `l`
   is decided by the neighbouring letters' case.

**Benchmark** (`tools/ocr_benchmark.py`, text rendered with Qt, noise σ=6, 28 px and 44 px, 9 strings): on **fonts the
library never saw** (TeX Gyre Termes/Adventor, Lora, Loma, Utopia, Poppins — held out of a test build) **80 % exact string
matches** (86/108); on known fonts higher. The user's three screenshots read correctly for every visible, un-occluded glyph
(the yellow tool-name chip covering the first characters was the cause of the remaining misses → hence movable/hideable labels).
Remaining weak spots: glyphs that are identical in a font (I/l/1) rely on context rules; single-story geometric `a`
(Poppins) → `o`; heavy ligatures; very low resolution (< 12 px cap height).

**OCR tool** outputs `text, conf, count` + `engine`; options *Min Confidence*, *Must Match Pattern (regex)*, engine, allowed
characters (Alphanumeric+punctuation / Digits / Digits+uppercase / Uppercase / Letters / Custom), text colour, threshold mode.
**OCV tool**: *Expected Text*, match mode (Exact / Case-insensitive / Contains), *Min Character Score*; fails with
`OCV mismatch: read '…'` or a weak-character message; per-character scores. **Teach font from region** (Region tab) labels
the segmented glyphs with the Expected Text (count must match, spaces ignored) and stores canvases in the tool param `font`
(max 6 per character, base64 PNG, saved in the recipe); *Clear taught font* removes it. **Engines**: Built-in · Tesseract
(`pip install pytesseract` + Tesseract program; path on Advanced tab) · RapidOCR (`pip install rapidocr-onnxruntime`) · Auto
(taught → Tesseract → RapidOCR → Built-in). The demo bottle's "LOT 4821" is read exactly.

**Rebuilding the shipped library**: `QT_QPA_PLATFORM=offscreen python tools/build_glyph_library.py [--holdout --out X]`
(`CORTECH_GLYPH_LIB=X` makes the app use another file; bump `LIB_VERSION` in glyphlib.py if the canvas format changes).

## 11. Conventions for changing the code

* Keep `python run.py --selftest` green on **both** OpenCV 4 and 5 (venvs used: `/tmp/cv4`, `/tmp/cv5` with
  PySide6-Essentials+numpy; they are lost when the sandbox resets — recreate with `python -m venv` + pip).
  Set `QT_QPA_PLATFORM=offscreen`. Tests drive real Qt mouse events (`QTest`) and drop events; view scale affects pixel
  quantisation, so use generous tolerances/drag distances and avoid drop targets near snap candidates.
* OpenCV 5: `putText` needs uint8 images; `Hough`/`matchTemplate` fine. Avoid APIs removed in 5.
* New tool: subclass `Tool`, set `TYPE/LABEL/PARAMS/OUTPUTS`, add to `PALETTE`; the UI, recipe, undo, scripting and
  tool list pick it up automatically. Add an icon to `icons.DRAW`. Add overlay coordinates to `_map_result` if new kinds.
* Never block the UI thread in a tool for long; tools must not raise (execute() converts exceptions to `Error:` results).
* A file the person uploads is theirs: work on copies. Package as `CortechVision.zip` (project folder at ZIP root).

## 12. Tool reference (generated from the code)

Tabs: parameters marked *General* appear on the General tab, *Advanced* on the Advanced tab. "Outputs" are the values
shown in Inspection Results (Output tab) and readable from scripts / Range Check / Text Label placeholders.

#### Line Edge  (`line_edge`, group: Edges & Features)
Scans parallel lines across the region, finds the sub-pixel threshold crossing on each, and fits a straight line (angle, position, straightness). Scan arrows show the direction; shows a gray-value profile plot.

*Region:* yes · *Produces geometry:* yes

| Parameter | Key | Kind | Default | Options / range | Tab |
|---|---|---|---|---|---|
| Edge Polarity | `polarity` | combo | Dark to Light | Dark to Light, Light to Dark, Any | General |
| Threshold | `threshold` | threshold | 120 |  | General |
| Smoothing | `smoothing` | slider | 3 | 0, 20 | General |
| Edge Width (px) | `edge_width` | slider | 5 | 1, 30 | General |
| Measurement Mode | `mode` | combo | Single Edge | Single Edge, Strongest Edge, Last Edge | General |
| Scan Direction | `direction` | combo | Bottom to Top | Top to Bottom, Bottom to Top, Left to Right, Right to Left | General |
| Scan Line Spacing (px) | `scan_step` | int | 4 | 1, 200 | Advanced |
| Min Edge Points | `min_points` | int | 5 | 2, 1000 | Advanced |

Outputs (values other tools / scripts can read): `angle` (Edge Angle, °), `position` (Edge Position, px), `rms` (Edge Straightness, px)

#### Rectangle Edge  (`rect_edge`, group: Edges & Features)
Segments a bright/dark object in the region and fits its minimum-area rectangle (width, height, angle).

*Region:* yes · *Produces geometry:* yes

| Parameter | Key | Kind | Default | Options / range | Tab |
|---|---|---|---|---|---|
| Object | `polarity` | combo | Bright | Bright, Dark | General |
| Threshold | `threshold` | threshold | 120 |  | General |
| Min Area (px²) | `min_area` | int | 2000 | 1, 100000000 | Advanced |

Outputs (values other tools / scripts can read): `width` (Rect Width, px), `height` (Rect Height, px), `angle` (Rect Angle, °)

#### Circle Edge  (`circle_edge`, group: Edges & Features)
Casts radial scans from the region centre, finds edge crossings and fits a circle (centre, radius).

*Region:* yes · *Produces geometry:* yes

| Parameter | Key | Kind | Default | Options / range | Tab |
|---|---|---|---|---|---|
| Edge Polarity | `polarity` | combo | Dark to Light | Dark to Light, Light to Dark, Any | General |
| Threshold | `threshold` | threshold | 120 |  | General |
| Smoothing | `smoothing` | slider | 2 | 0, 20 | General |
| Scan Direction | `direction` | combo | Inside to Outside | Inside to Outside, Outside to Inside | General |
| Number of Rays | `rays` | int | 90 | 8, 720 | Advanced |

Outputs (values other tools / scripts can read): `radius` (Circle Radius, px), `rms` (Circle Roundness, px)

#### Edge Pair  (`edge_pair`, group: Edges & Features)
Finds a pair of edges along the scan direction: width (mm/px) and centre; shows a profile plot.

*Region:* yes · *Produces geometry:* yes

| Parameter | Key | Kind | Default | Options / range | Tab |
|---|---|---|---|---|---|
| First Edge | `polarity` | combo | Dark to Light | Dark to Light, Light to Dark | General |
| Threshold | `threshold` | threshold | 120 |  | General |
| Smoothing | `smoothing` | slider | 2 | 0, 20 | General |
| Edge Width (px) | `edge_width` | slider | 5 | 1, 30 | General |
| Scan Direction | `direction` | combo | Left to Right | Top to Bottom, Bottom to Top, Left to Right, Right to Left | General |

Outputs (values other tools / scripts can read): `width_mm` (Pair Width, mm), `width_px` (Pair Width, px), `center` (Pair Center, px)

#### Blob  (`blob`, group: Edges & Features)
Thresholds the region (manual or Otsu) and measures connected blobs within an area range (presence, count, area, centroid).

*Region:* yes · *Produces geometry:* yes

| Parameter | Key | Kind | Default | Options / range | Tab |
|---|---|---|---|---|---|
| Objects | `polarity` | combo | Bright | Bright, Dark | General |
| Threshold Mode | `thr_mode` | combo | Manual | Manual, Otsu | General |
| Threshold | `threshold` | threshold | 120 |  | General |
| Min Area (px²) | `min_area` | int | 20000 | 1, 100000000 | General |
| Max Area (px²) | `max_area` | int | 10000000 | 1, 1000000000 | General |
| Min Blob Count | `min_count` | int | 1 | 0, 1000 | General |

Outputs (values other tools / scripts can read): `present` (Present), `count` (Blob Count), `area` (Largest Blob Area, px²)

#### Contour  (`contour`, group: Edges & Features)
Canny edge contours in the region: count and longest contour length.

*Region:* yes · *Produces geometry:* no

| Parameter | Key | Kind | Default | Options / range | Tab |
|---|---|---|---|---|---|
| Canny Low | `lo` | slider | 50 | 1, 255 | General |
| Canny High | `hi` | slider | 150 | 1, 255 | General |
| Smoothing | `smoothing` | slider | 2 | 0, 10 | General |
| Min Contour Length (px) | `min_len` | int | 100 | 1, 1000000 | General |
| Min Contour Count | `min_count` | int | 1 | 0, 1000 | General |

Outputs (values other tools / scripts can read): `count` (Contour Count), `longest` (Longest Contour, px)

#### Corner  (`corner`, group: Edges & Features)
Harris/Shi-Tomasi style corner detection: count and position of the strongest corner.

*Region:* yes · *Produces geometry:* yes

| Parameter | Key | Kind | Default | Options / range | Tab |
|---|---|---|---|---|---|
| Max Corners | `max_corners` | int | 10 | 1, 500 | General |
| Quality | `quality` | float | 0.1 | 0.001, 1.0 | General |
| Min Distance (px) | `min_dist` | int | 20 | 1, 1000 | General |

Outputs (values other tools / scripts can read): `count` (Corner Count), `x` (Corner X, px), `y` (Corner Y, px)

#### Line Fit  (`line_fit`, group: Edges & Features)
Canny edge points in the region fitted with a line (angle, residual).

*Region:* yes · *Produces geometry:* yes

| Parameter | Key | Kind | Default | Options / range | Tab |
|---|---|---|---|---|---|
| Canny Low | `lo` | slider | 50 | 1, 255 | General |
| Canny High | `hi` | slider | 150 | 1, 255 | General |
| Smoothing | `smoothing` | slider | 2 | 0, 10 | General |
| Min Edge Points | `min_points` | int | 30 | 2, 100000 | Advanced |

Outputs (values other tools / scripts can read): `angle` (Fit Angle, °), `rms` (Fit Residual, px)

#### Circle Fit  (`circle_fit`, group: Edges & Features)
Hough circle search between Min/Max radius (centre, radius).

*Region:* yes · *Produces geometry:* yes

| Parameter | Key | Kind | Default | Options / range | Tab |
|---|---|---|---|---|---|
| Min Radius (px) | `min_r` | int | 40 | 1, 5000 | General |
| Max Radius (px) | `max_r` | int | 300 | 2, 5000 | General |
| Sensitivity | `sensitivity` | slider | 40 | 5, 200 | General |
| Smoothing | `smoothing` | slider | 2 | 0, 10 | General |

Outputs (values other tools / scripts can read): `radius` (Circle Radius, px), `cx` (Center X, px), `cy` (Center Y, px)

#### Line (Points)  (`connector`, group: Edges & Features)
A line between two points. Each end is free or attached to a tool's midpoint / start / end / centre. Its two end handles are draggable and snap; its body is draggable (free ends move together, attached ends detach).

*Region:* no · *Produces geometry:* yes

| Parameter | Key | Kind | Default | Options / range | Tab |
|---|---|---|---|---|---|
| Start - Tool | `ref_a` | tool | — |  | General |
| Start - Point | `point_a` | combo | Midpoint | Midpoint, Start, End, Center | General |
| End - Tool | `ref_b` | tool | — |  | General |
| End - Point | `point_b` | combo | Midpoint | Midpoint, Start, End, Center | General |
| Free Start - X | `xa` | float | 100.0 | -1000000.0, 1000000.0 | Advanced |
| Free Start - Y | `ya` | float | 100.0 | -1000000.0, 1000000.0 | Advanced |
| Free End - X | `xb` | float | 300.0 | -1000000.0, 1000000.0 | Advanced |
| Free End - Y | `yb` | float | 100.0 | -1000000.0, 1000000.0 | Advanced |

Outputs (values other tools / scripts can read): `length_mm` (Line Length, mm), `length_px` (Line Length, px), `angle` (Line Angle, °)

#### Distance  (`distance`, group: Edges & Features)
Distance between two points or lines (modes Auto, Point to Point, Midpoint to Midpoint) or the angle between two lines (mode Angle). Ends are draggable handles that snap; the dimension line can be dragged away from the measured points.

*Region:* no · *Produces geometry:* no

| Parameter | Key | Kind | Default | Options / range | Tab |
|---|---|---|---|---|---|
| Reference A | `ref_a` | tool | — |  | General |
| Point on A | `point_a` | combo | Midpoint | Midpoint, Start, End, Center | General |
| Reference B | `ref_b` | tool | — |  | General |
| Point on B | `point_b` | combo | Midpoint | Midpoint, Start, End, Center | General |
| Mode | `mode` | combo | Auto | Auto, Point to Point, Midpoint to Midpoint, Angle | General |
| Angle Type | `angle_type` | combo | Acute (0-90) | Acute (0-90), Open (0-180), Signed (-90..90) | General |
| Free Point A - X | `xa` | float | 0.0 | -1000000.0, 1000000.0 | Advanced |
| Free Point A - Y | `ya` | float | 0.0 | -1000000.0, 1000000.0 | Advanced |
| Free Point B - X | `xb` | float | 0.0 | -1000000.0, 1000000.0 | Advanced |
| Free Point B - Y | `yb` | float | 0.0 | -1000000.0, 1000000.0 | Advanced |
| Dimension Line Offset px (drag the line) | `dim_offset` | float | 0.0 | -100000.0, 100000.0 | Advanced |
| Angle Arc Radius px (0 = auto, drag the arc) | `arc_radius` | float | 0.0 | 0, 100000.0 | Advanced |

Outputs (values other tools / scripts can read): `distance_mm` (Distance, mm), `distance_px` (Distance, px), `angle` (Angle, °)

#### Caliper  (`caliper`, group: Edges & Features)
Several parallel scans each find the first/last edge pair; reports the width (and min/max) between them.

*Region:* yes · *Produces geometry:* yes

| Parameter | Key | Kind | Default | Options / range | Tab |
|---|---|---|---|---|---|
| First Edge | `polarity` | combo | Dark to Light | Dark to Light, Light to Dark | General |
| Threshold | `threshold` | threshold | 110 |  | General |
| Smoothing | `smoothing` | slider | 2 | 0, 20 | General |
| Edge Width (px) | `edge_width` | slider | 5 | 1, 30 | General |
| Scan Direction | `direction` | combo | Left to Right | Top to Bottom, Bottom to Top, Left to Right, Right to Left | General |
| Caliper Spacing (px) | `scan_step` | int | 6 | 1, 200 | Advanced |

Outputs (values other tools / scripts can read): `width_mm` (Cap Width, mm), `width_px` (Width, px), `min_mm` (Min Width, mm), `max_mm` (Max Width, mm)

#### Gap / Width  (`gap_width`, group: Edges & Features)
Caliper with inverted polarity logic: measures a gap (min/max/mean) between two features.

*Region:* yes · *Produces geometry:* yes

| Parameter | Key | Kind | Default | Options / range | Tab |
|---|---|---|---|---|---|
| First Edge | `polarity` | combo | Dark to Light | Dark to Light, Light to Dark | General |
| Threshold | `threshold` | threshold | 110 |  | General |
| Smoothing | `smoothing` | slider | 2 | 0, 20 | General |
| Edge Width (px) | `edge_width` | slider | 5 | 1, 30 | General |
| Scan Direction | `direction` | combo | Left to Right | Top to Bottom, Bottom to Top, Left to Right, Right to Left | General |
| Caliper Spacing (px) | `scan_step` | int | 6 | 1, 200 | Advanced |

Outputs (values other tools / scripts can read): `width_mm` (Gap, mm), `width_px` (Gap, px), `min_mm` (Min Gap, mm), `max_mm` (Max Gap, mm)

#### Pattern Match  (`pattern_match`, group: Edges & Features)
Search area = region; learned model box inside it. Finds the model with rotation (Angle Range) and scale (Scale Range) search, coarse-to-fine. Outputs score, x, y, angle, scale; geometry point + pose angle so other tools can anchor to it and rotate with it.

*Region:* yes · *Produces geometry:* yes

| Parameter | Key | Kind | Default | Options / range | Tab |
|---|---|---|---|---|---|
| Min Score (%) | `min_score` | slider | 70 | 1, 100 | General |
| Angle Range (±°) | `angle_range` | slider | 10 | 0, 45 | General |
| Scale Range (±%) | `scale_range` | slider | 10 | 0, 30 | General |
| Model Width px (0 = auto) | `model_w` | int | 0 | 0, 4000 | General |
| Model Height px (0 = auto) | `model_h` | int | 0 | 0, 4000 | General |
| Model X offset in region | `model_dx` | int | 0 | 0, 4000 | General |
| Model Y offset in region | `model_dy` | int | 0 | 0, 4000 | General |
| Show model box | `show_model` | bool | True |  | General |
| Template | `template_b64` | text | — |  | Advanced |

Outputs (values other tools / scripts can read): `score` (Match Score, %), `x` (Match X, px), `y` (Match Y, px), `angle` (Match Angle, °), `scale` (Match Scale, %)

#### Template Match  (`template_match`, group: Edges & Features)
Plain normalised cross-correlation of the learned model within the search area (no rotation/scale). Fast and exact for fixtures.

*Region:* yes · *Produces geometry:* yes

| Parameter | Key | Kind | Default | Options / range | Tab |
|---|---|---|---|---|---|
| Min Score (%) | `min_score` | slider | 80 | 1, 100 | General |
| Model Width px (0 = auto) | `model_w` | int | 0 | 0, 4000 | General |
| Model Height px (0 = auto) | `model_h` | int | 0 | 0, 4000 | General |
| Model X offset in region | `model_dx` | int | 0 | 0, 4000 | General |
| Model Y offset in region | `model_dy` | int | 0 | 0, 4000 | General |
| Show model box | `show_model` | bool | True |  | General |
| Template | `template_b64` | text | — |  | Advanced |

Outputs (values other tools / scripts can read): `score` (Match Score, %), `x` (Match X, px), `y` (Match Y, px), `angle` (Match Angle, °), `scale` (Match Scale, %)

#### Midpoint  (`midpoint`, group: Geometry)
Midpoint between the connection points of two tools (geometry output).

*Region:* no · *Produces geometry:* yes

| Parameter | Key | Kind | Default | Options / range | Tab |
|---|---|---|---|---|---|
| Point A | `ref_a` | tool | — |  | General |
| Point B | `ref_b` | tool | — |  | General |

Outputs (values other tools / scripts can read): `x` (Midpoint X, px), `y` (Midpoint Y, px)

#### Line Intersection  (`intersection`, group: Geometry)
Intersection point of two line-producing tools.

*Region:* no · *Produces geometry:* yes

| Parameter | Key | Kind | Default | Options / range | Tab |
|---|---|---|---|---|---|
| Line A | `ref_a` | tool | — |  | General |
| Line B | `ref_b` | tool | — |  | General |

Outputs (values other tools / scripts can read): `x` (Intersection X, px), `y` (Intersection Y, px)

#### Angle  (`angle`, group: Measurement)
Angle between two line-producing tools (acute / open / signed). Draws an arc at the intersection; drag the arc to change its radius; the value label is movable/hideable.

*Region:* no · *Produces geometry:* no

| Parameter | Key | Kind | Default | Options / range | Tab |
|---|---|---|---|---|---|
| Reference A | `ref_a` | tool | — |  | General |
| Point on A | `point_a` | combo | Midpoint | Midpoint, Start, End, Center | General |
| Reference B | `ref_b` | tool | — |  | General |
| Point on B | `point_b` | combo | Midpoint | Midpoint, Start, End, Center | General |
| Mode | `mode` | combo | Angle | Auto, Point to Point, Midpoint to Midpoint, Angle | General |
| Angle Type | `angle_type` | combo | Acute (0-90) | Acute (0-90), Open (0-180), Signed (-90..90) | General |
| Free Point A - X | `xa` | float | 0.0 | -1000000.0, 1000000.0 | Advanced |
| Free Point A - Y | `ya` | float | 0.0 | -1000000.0, 1000000.0 | Advanced |
| Free Point B - X | `xb` | float | 0.0 | -1000000.0, 1000000.0 | Advanced |
| Free Point B - Y | `yb` | float | 0.0 | -1000000.0, 1000000.0 | Advanced |
| Dimension Line Offset px (drag the line) | `dim_offset` | float | 0.0 | -100000.0, 100000.0 | Advanced |
| Angle Arc Radius px (0 = auto, drag the arc) | `arc_radius` | float | 0.0 | 0, 100000.0 | Advanced |

Outputs (values other tools / scripts can read): `angle` (Angle, °), `distance_mm` (Distance, mm)

#### Classify (YOLO)  (`classify_yolo`, group: Classification)
ONNX classification model if a path is set, otherwise HSV colour fallback (the result says which ran).

*Region:* yes · *Produces geometry:* no

| Parameter | Key | Kind | Default | Options / range | Tab |
|---|---|---|---|---|---|
| Expected Class (blank = any) | `expected` | text | Blue |  | General |
| ONNX Model (YOLO-cls) | `model_path` | file | — |  | Advanced |
| Class Names (comma separated) | `class_names` | text | Blue,White,Red,Green |  | Advanced |
| Model Input Size | `input_size` | int | 224 | 32, 2048 | Advanced |
| Min Confidence (%) | `min_conf` | slider | 40 | 0, 100 | Advanced |

Outputs (values other tools / scripts can read): `class` (Class), `conf` (Confidence, %)

#### Color Classify  (`color_classify`, group: Classification)
Classifies the dominant colour (Red/Yellow/Green/Blue/Purple/White/Empty) in the region.

*Region:* yes · *Produces geometry:* no

| Parameter | Key | Kind | Default | Options / range | Tab |
|---|---|---|---|---|---|
| Expected Class (blank = any) | `expected` | text | Blue |  | General |
| Min Confidence (%) | `min_conf` | slider | 40 | 0, 100 | Advanced |

Outputs (values other tools / scripts can read): `class` (Class), `conf` (Confidence, %)

#### OCR  (`ocr`, group: OCR / OCV)
Reads text in the region with the Built-in (glyph library), Tesseract or RapidOCR engine.

*Region:* yes · *Produces geometry:* yes

| Parameter | Key | Kind | Default | Options / range | Tab |
|---|---|---|---|---|---|
| Min Confidence (%) | `min_conf` | slider | 40 | 0, 100 | General |
| Must Match Pattern (regex, optional) | `pattern` | text | — |  | General |
| Engine | `engine` | combo | Auto | Auto, Built-in, Tesseract, RapidOCR | General |
| Allowed Characters | `charset` | combo | Alphanumeric + punctuation | Alphanumeric + punctuation, Digits, Digits + uppercase, Uppercase, Letters, Custom | General |
| Text Color | `text_color` | combo | Auto | Auto, Dark on light, Light on dark | General |
| Threshold Mode | `thr_mode` | combo | Otsu | Otsu, Manual, Adaptive | General |
| Threshold | `threshold` | threshold | 128 |  | General |
| Custom Characters | `custom_chars` | text | — |  | Advanced |
| Character Height px (0 = auto) | `char_height` | int | 0 | 0, 5000 | Advanced |
| Tesseract Program (optional) | `tesseract_path` | file | — |  | Advanced |
| Taught Font | `font` | text | — |  | Advanced |

Outputs (values other tools / scripts can read): `text` (Text Read), `conf` (Read Confidence, %), `count` (Characters)

#### OCV  (`ocv`, group: OCR / OCV)
Verifies printed text against Expected Text with a per-character score; fails with what was actually read. Can teach a font from the region.

*Region:* yes · *Produces geometry:* yes

| Parameter | Key | Kind | Default | Options / range | Tab |
|---|---|---|---|---|---|
| Expected Text | `expected` | text | LOT 4821 |  | General |
| Match Mode | `match` | combo | Exact | Exact, Case-insensitive, Contains | General |
| Min Character Score (%) | `min_score` | slider | 60 | 0, 100 | General |
| Engine | `engine` | combo | Auto | Auto, Built-in, Tesseract, RapidOCR | General |
| Allowed Characters | `charset` | combo | Alphanumeric + punctuation | Alphanumeric + punctuation, Digits, Digits + uppercase, Uppercase, Letters, Custom | General |
| Text Color | `text_color` | combo | Auto | Auto, Dark on light, Light on dark | General |
| Threshold Mode | `thr_mode` | combo | Otsu | Otsu, Manual, Adaptive | General |
| Threshold | `threshold` | threshold | 128 |  | General |
| Custom Characters | `custom_chars` | text | — |  | Advanced |
| Character Height px (0 = auto) | `char_height` | int | 0 | 0, 5000 | Advanced |
| Tesseract Program (optional) | `tesseract_path` | file | — |  | Advanced |
| Taught Font | `font` | text | — |  | Advanced |

Outputs (values other tools / scripts can read): `matched` (Text Verified), `score` (Verify Score, %), `text` (Text Read)

#### Decision  (`decision`, group: Logic)
Final PASS/FAIL: all tools must pass (or any).

*Region:* no · *Produces geometry:* no

| Parameter | Key | Kind | Default | Options / range | Tab |
|---|---|---|---|---|---|
| Pass When | `mode` | combo | All tools pass | All tools pass, Any tool passes | General |

Outputs (values other tools / scripts can read): `decision` (Decision)

#### Script  (`script`, group: Logic)
Restricted-Python decision/logic script that reads any tool's values/params/geometry (see section 9).

*Region:* no · *Produces geometry:* no

| Parameter | Key | Kind | Default | Options / range | Tab |
|---|---|---|---|---|---|
| Use as final PASS/FAIL decision | `is_decision` | bool | True |  | General |
| Script | `script` | script | — |  | General |

Outputs (values other tools / scripts can read): `decision` (Script Decision)

#### Range Check  (`range_check`, group: Logic)
Checks that a numeric output of another tool lies within [min, max].

*Region:* no · *Produces geometry:* no

| Parameter | Key | Kind | Default | Options / range | Tab |
|---|---|---|---|---|---|
| Source Tool | `ref` | tool | — |  | General |
| Value Key | `key` | text | distance_mm |  | General |
| Minimum | `lo` | float | 0.0 | -1000000000.0, 1000000000.0 | General |
| Maximum | `hi` | float | 1.0 | -1000000000.0, 1000000000.0 | General |

Outputs (values other tools / scripts can read): `value` (Checked Value)

#### Text Label  (`text`, group: Output)
Live text on the image with placeholders {Tool.value:.2f}, {result}, {reason}, {time}, {date}. Draggable; attaches to tool points.

*Region:* no · *Produces geometry:* no

| Parameter | Key | Kind | Default | Options / range | Tab |
|---|---|---|---|---|---|
| Text  ({Tool.value} {result} {reason}) | `text` | text | {result}   Height {Distance 1.distanc... |  | General |
| Font Size | `size` | slider | 20 | 8, 96 | General |
| Color | `color` | combo | Auto (PASS/FAIL) | Auto (PASS/FAIL), White, Green, Red, Yellow, Cyan | General |
| Background Box | `background` | bool | True |  | General |
| Attach To Tool | `ref` | tool | — |  | General |
| Attach To Point | `point` | combo | Midpoint | Midpoint, Start, End, Center | General |
| X  (offset if attached) | `x` | int | 60 | -50000, 50000 | General |
| Y  (offset if attached) | `y` | int | 60 | -50000, 50000 | General |

Outputs (values other tools / scripts can read): `text` (Text)

#### Digital Output  (`digital_output`, group: Output)
Simulated digital output line driven by result (shown in the I/O dialog).

*Region:* no · *Produces geometry:* no

| Parameter | Key | Kind | Default | Options / range | Tab |
|---|---|---|---|---|---|
| Output Line (1-8) | `line` | int | 1 | 1, 8 | General |
| Energize When | `when` | combo | Result is PASS | Result is PASS, Result is FAIL | General |
| Pulse (ms, 0 = hold) | `pulse_ms` | int | 0 | 0, 10000 | General |

Outputs (values other tools / scripts can read): `state` (Output State)

#### Log to CSV  (`csv_log`, group: Output)
Appends one row per recorded run to a CSV file.

*Region:* no · *Produces geometry:* no

| Parameter | Key | Kind | Default | Options / range | Tab |
|---|---|---|---|---|---|
| CSV File | `path` | file | /root/cortechvision_log.csv |  | General |

Outputs (values other tools / scripts can read): `rows` (Rows Logged)


## 13. Known limitations / ideas not done

* Webcam path untested on hardware; YOLO *detection* outputs are not parsed (classification ONNX only; HSV fallback).
* Digital outputs are simulated; CSV logging only in Live/Run.
* Built-in OCR: no deskew of rotated text (rotate the region instead), no multi-column layout analysis, accuracy drops
  under ~12 px cap height or heavy blur; first start indexes system fonts (10–20 s).
* Pattern Match is correlation-based (not edge-geometric): strong perspective/occlusion will lower the score.
* Undo covers the recipe (tools + config); it does not undo image-source changes or Run counters.
* Per-tool label offsets are in image pixels, so they scale with zoom (labels themselves keep a constant screen size).

## 14. Request history (condensed)

1. Build the bottle-cap vision GUI from scratch (PySide6 + OpenCV), full drag-and-drop toolset, adjustable thresholds.
2. Fix: tools could not be moved. 3. Rotatable tools, lines that connect to midpoints, any image from PC or webcam,
decision scripting. 4. Fix: properties panel vanished. 5. Text-on-screen tool, scan arrows, draggable snapping Distance
ends, line tool, angle between lines, OCR/OCV. 6. Fix OpenCV 5.0.0 crash. 7. **Current**: Ctrl-Z, show line end while
moving an endpoint, snap toggle, tool text move/hide, tool + inspection execution time, movable Angle/Distance, rename to
**Cortech Vision**, OCR reading correctly, Pattern/Template match working, this document.
