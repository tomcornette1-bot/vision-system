# Vision System

Machine-vision work for Cortech. The main application here is **Cortech Vision**, a Python desktop
inspection app (PySide6 + OpenCV + numpy) with a drag-and-drop tool palette, editable regions on the
image, edge/caliper/geometry/pattern/OCR tools, pass/fail tolerances, undo/redo and JSON recipes.

## Quick start

```
pip install -r requirements.txt      # Python 3.9+ (tested on 3.14, OpenCV 4.x and 5.0)
python run.py
python run.py --selftest             # ~134 headless checks; set QT_QPA_PLATFORM=offscreen
```

On Windows you can double-click `run.bat`, or use the installer scripts below.

## What's in the repo

| Path | What it is |
|---|---|
| `cortechvision/` | The application package (`app.py` main window, `tools.py` tool engine, `widgets.py` canvas, `ocr.py`/`glyphlib.py` built-in OCR, `selftest.py`) |
| `cortechvision/data/glyph_lib.npz` | Font glyph library used by the built-in OCR (about 6 MB) |
| `tools/` | Developer scripts: rebuild the glyph library, OCR benchmark |
| `requirements.txt`, `requirements-optional.txt` | Required packages, and optional OCR engines (Tesseract, RapidOCR) |
| `run.py`, `run.bat`, `run.sh` | Launchers |
| `Install_Cortech_Vision.bat` | Simple in-place installer (uses the system Python) |
| `installer/INSTALL.bat` | Full installer used in `CortechVision_Installer.zip`: copies the app to `%USERPROFILE%\CortechVision`, creates a private `.venv`, adds shortcuts, runs the self-test. Expects the app files in an `app\` folder next to it. |
| `installer/README_FIRST.txt` | End-user install steps for the zip |
| `installer/Cortech_Vision.bat` | Launcher for an installed copy |
| `FUNCTIONALITY.md` | Full design doc: architecture, every tool and parameter, OCR design, conventions, limitations |
| `CLAUDE.md` | Project guide for Claude Code sessions |
| `docs/CortechVision_README.md` | The app's original user README (features and how to use it) |

## Building the installer zip

Put `installer\INSTALL.bat` and `installer\README_FIRST.txt` next to an `app\` folder containing
everything else in this repo (minus `.git`, `installer\`), then zip that folder.

## Notes

* Webcam and digital I/O are untested on real hardware (I/O is simulated).
* Windows Smart App Control can block downloaded `.bat` files; run `Get-ChildItem -Recurse | Unblock-File` or use `python run.py`.
* At first start the app indexes installed fonts into `~/.cortechvision` (cache, not part of the repo).
