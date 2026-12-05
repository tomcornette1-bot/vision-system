"""Image sources: synthetic camera, any image file / folder / clipboard, system webcam."""
import os
import random
import sys

import cv2
import numpy as np

from . import synth

IMG_EXT = (".png", ".jpg", ".jpeg", ".jpe", ".bmp", ".dib", ".tif", ".tiff", ".webp", ".jp2", ".ppm", ".pgm", ".pbm",
           ".pnm", ".exr", ".hdr", ".sr", ".ras")
FILE_FILTER = "Images (" + " ".join("*" + e for e in IMG_EXT) + ");;All files (*)"


def ensure_bgr(img):
    """Any decoded image (gray, 16-bit, float, BGRA ...) -> 8-bit BGR."""
    if img is None:
        return None
    if img.dtype != np.uint8:
        if img.dtype == np.uint16:
            img = (img / 257.0).astype(np.uint8)
        else:
            f = img.astype(np.float32)
            lo, hi = float(np.nanmin(f)), float(np.nanmax(f))
            if 0.0 <= lo and hi <= 1.0:
                img = (np.nan_to_num(f) * 255).astype(np.uint8)
            else:
                img = np.nan_to_num((f - lo) / max(hi - lo, 1e-9) * 255).astype(np.uint8)
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        a = img[..., 3:4].astype(np.float32) / 255.0
        return (img[..., :3] * a).astype(np.uint8)          # composite over black
    if img.shape[2] == 1:
        return cv2.cvtColor(img[..., 0], cv2.COLOR_GRAY2BGR)
    return np.ascontiguousarray(img[..., :3])


def read_image(path):
    """Robust loader: works with non-ASCII / OneDrive paths where cv2.imread fails."""
    try:
        data = np.fromfile(path, np.uint8)
        return ensure_bgr(cv2.imdecode(data, cv2.IMREAD_UNCHANGED))
    except Exception:
        return None


class SynthSource:
    label = "Synthetic camera (demo)"

    def __init__(self, defect_rate=0.3):
        self.defect_rate = defect_rate
        self.rng = random.Random()
        self.last_kind = "good"

    def grab(self, kind=None):
        img, self.last_kind = synth.generate(kind, self.rng, self.defect_rate)
        return img

    def close(self):
        pass


class FileSource:
    """One or many image files of any size/format; cycles through them on each grab."""

    def __init__(self, paths, label=None):
        self.paths = [p for p in paths if os.path.isfile(p)]
        self.i = 0
        self.label = label or (os.path.basename(self.paths[0]) if len(self.paths) == 1 else f"{len(self.paths)} images")

    @classmethod
    def from_folder(cls, folder):
        files = sorted(os.path.join(folder, f) for f in os.listdir(folder) if f.lower().endswith(IMG_EXT))
        return cls(files, label=f"folder: {os.path.basename(folder)} ({len(files)} images)")

    def grab(self, kind=None):
        for _ in range(len(self.paths)):
            p = self.paths[self.i % len(self.paths)]
            self.i += 1
            img = read_image(p)
            if img is not None:
                return img
        return None

    def close(self):
        pass


class StaticSource:
    def __init__(self, img, label="Clipboard image"):
        self.img, self.label = ensure_bgr(img), label

    def grab(self, kind=None):
        return self.img.copy()

    def close(self):
        pass


BACKENDS = ["Auto", "DirectShow", "Media Foundation", "V4L2 / default"]


def _backend_ids(name):
    if name == "DirectShow":
        return [cv2.CAP_DSHOW]
    if name == "Media Foundation":
        return [cv2.CAP_MSMF]
    if name.startswith("V4L2"):
        return [cv2.CAP_ANY]
    # Auto: DirectShow first on Windows (best for ThinkPad / UVC webcams), then MSMF, then default
    return [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY] if sys.platform == "win32" else [cv2.CAP_ANY]


def open_capture(index, backend="Auto", size=None):
    for b in _backend_ids(backend):
        cap = cv2.VideoCapture(index, b)
        if cap.isOpened():
            if size:
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))   # needed for HD on many webcams
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
            ok = False
            for _ in range(6):                                  # warm-up: let auto-exposure settle
                ok, frame = cap.read()
            if ok and frame is not None:
                return cap
        cap.release()
    return None


class CameraSource:
    def __init__(self, index=0, backend="Auto", size=None):
        self.cap = open_capture(index, backend, size)
        if self.cap is None:
            raise RuntimeError(
                f"Could not open camera #{index}. Close other apps using the webcam (Teams, Zoom, Camera app), "
                f"check Windows Settings > Privacy > Camera, or try another backend / index (ThinkPad IR camera is often #1).")
        w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.label = f"Camera #{index} ({w}x{h})"

    def grab(self, kind=None):
        ok, img = self.cap.read()
        return ensure_bgr(img) if ok and img is not None else None

    def close(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None


def scan_cameras(max_index=5, backend="Auto"):
    """[(index, (w, h), looks_grayscale)] for every camera that delivers a frame."""
    found = []
    for i in range(max_index + 1):
        cap = open_capture(i, backend)
        if cap is None:
            continue
        ok, f = cap.read()
        if ok and f is not None:
            gray = f.ndim == 2 or (f.ndim == 3 and np.array_equal(f[..., 0], f[..., 1]) and np.array_equal(f[..., 1], f[..., 2]))
            found.append((i, (f.shape[1], f.shape[0]), bool(gray)))
        cap.release()
    return found
