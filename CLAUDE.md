# Cortech Vision – project guide for Claude Code

Python desktop machine-vision app (PySide6 + OpenCV 4.x/5.x + numpy). Windows is the primary target
(Python 3.14, OpenCV 5.0.0, ThinkPad webcam). Owner: Tom (manufacturing / lab context).

## Read first
`FUNCTIONALITY.md` documents architecture, every tool, UI behaviour, OCR design, conventions, limitations
and request history. Read it before changing anything; keep it up to date when behaviour changes.

## Run / test
- Launch: `python run.py`
- Self-test (must pass before you finish any change): `python run.py --selftest`
  - Headless: set `QT_QPA_PLATFORM=offscreen` (PowerShell: `$env:QT_QPA_PLATFORM="offscreen"`).
  - Currently 134 checks. Add checks for every new tool/feature.
- Must work on both OpenCV 4.14 and 5.0 (OpenCV 5: putText needs CV_8U images).
- Deps: `requirements.txt` (required), `requirements-optional.txt` (Tesseract/RapidOCR etc.).

## Layout
- `cortechvision/tools.py` – Tool/Result/Context engine, 28 tools, PALETTE/REGISTRY, recipe JSON v2
- `cortechvision/app.py` – main window, undo/redo (JSON state diffs), toolbar, results table
- `cortechvision/widgets.py` – QGraphicsView canvas, movable labels/handles, properties panel
- `cortechvision/ocr.py`, `glyphlib.py` – built-in OCR (glyph-library kNN); data in `cortechvision/data/glyph_lib.npz`
- `cortechvision/pipeline.py`, `scripting.py`, `sources.py`, `synth.py`, `dialogs.py`, `icons.py`, `selftest.py`

## Conventions
- New tool: subclass Tool, declare params/outputs, register in PALETTE/REGISTRY, add icon, self-test, and a FUNCTIONALITY.md entry.
- Structural edits in app.py use `@discrete` so undo works; param edits are burst-coalesced (0.8 s).
- Overlays that users can drag (labels, endpoints, arcs) emit signals and must keep snap toggle / Alt-invert behaviour.
- Don't modify the user's older BottleVision project; this app is separate.
- Windows quirks: Smart App Control blocks downloaded .bat/.exe (use `python run.py`; `Unblock-File` if needed).

## Known gaps / ideas (not yet requested)
Barcode/2D decode + grading (zxing-cpp), ONNX anomaly/YOLO tools, headless runtime split, PyInstaller packaging.
Webcam and digital I/O are untested on hardware (I/O is simulated).
