"""Glyph library for the built-in OCR engine.

A *glyph canvas* is a 32 x 44 picture of one character, scaled so a capital letter is CAP pixels tall and placed on a
fixed baseline (so o / O, c / C, comma / apostrophe ... differ in the canvas, not only in shape).

The library is a large set of such canvases rendered from many real fonts (regular + bold + lighter/heavier strokes),
reduced with PCA so a lookup is a single small matrix product:

* shipped library   cortechvision/data/glyph_lib.npz   built by tools/build_glyph_library.py
* system fonts      rendered with Qt at first use from the fonts installed on THIS computer and cached in
                    ~/.cortechvision/  (so Arial, Times New Roman, Consolas, Segoe UI ... are matched exactly)
* taught glyphs     OCV "Teach font" canvases stored in the recipe; they get a small priority bonus.
"""
import hashlib
import json
import math
import os

import cv2
import numpy as np

CW, CH, BASE, CAP = 32, 44, 32, 24
ALL = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz.,:;-_/%+#()=!?&@*[]<>$'\""
LIB_VERSION = 3
DATA = os.environ.get("CORTECH_GLYPH_LIB") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "glyph_lib.npz")
CACHE_DIR = os.path.join(os.path.expanduser("~"), ".cortechvision")

# families tried first when scanning the fonts installed on the computer (others follow, quality-filtered)
COMMON_FAMILIES = [
    "Arial", "Times New Roman", "Courier New", "Verdana", "Tahoma", "Georgia", "Calibri", "Cambria", "Consolas",
    "Segoe UI", "Trebuchet MS", "Lucida Console", "Lucida Sans Unicode", "Arial Narrow", "Century Gothic",
    "Palatino Linotype", "Book Antiqua", "Candara", "Corbel", "Constantia", "Franklin Gothic Medium", "Gill Sans MT",
    "Bahnschrift", "Courier", "Microsoft Sans Serif", "Helvetica", "Helvetica Neue", "Menlo", "Monaco", "Courier Prime",
    "Roboto", "Roboto Mono", "Open Sans", "Noto Sans", "Noto Serif", "Noto Sans Mono", "Source Sans Pro",
    "Source Code Pro", "IBM Plex Mono", "IBM Plex Sans", "Lato", "Montserrat", "Arimo", "Tinos", "Cousine",
    "Liberation Sans", "Liberation Serif", "Liberation Mono", "DejaVu Sans", "DejaVu Serif", "DejaVu Sans Mono",
    "Inter", "Fira Sans", "Fira Mono", "Ubuntu", "Ubuntu Mono", "Cascadia Code", "Cascadia Mono", "OCR A Extended",
    "OCR-B", "Segoe UI Semibold", "Sitka Text", "Ebrima", "Nirmala UI", "Leelawadee UI", "Malgun Gothic",
]


# ------------------------------------------------------------------ canvases
def canon(glyph, s, below):
    """Binary glyph crop -> 32x44 canvas. s = scale (CAP / cap height), below = pixels the glyph's bottom lies under
    the baseline (descenders > 0, glyphs resting on the baseline = 0)."""
    h, w = glyph.shape
    gw, gh = max(1, int(round(w * s))), max(1, int(round(h * s)))
    g = cv2.resize(glyph, (gw, gh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((CH, CW), np.uint8)
    bottom = int(round(BASE + below * s))
    top, x0 = bottom - gh, (CW - gw) // 2
    ys0, ys1, xs0, xs1 = max(top, 0), min(bottom, CH), max(x0, 0), min(x0 + gw, CW)
    if ys1 > ys0 and xs1 > xs0:
        canvas[ys0:ys1, xs0:xs1] = g[ys0 - top:ys1 - top, xs0 - x0:xs1 - x0]
    return canvas


def vec(canvas):
    f = cv2.GaussianBlur(canvas.astype(np.float32) / 255.0, (0, 0), 1.0).ravel()
    f -= f.mean()
    n = float(np.linalg.norm(f))
    return f / n if n > 1e-6 else f


def _variants(glyph):
    """The glyph plus a slightly lighter and a slightly heavier stroke (print varies a lot)."""
    out = [glyph]
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    for fn in (cv2.dilate, cv2.erode):
        g = fn(glyph, k, iterations=max(1, round(min(glyph.shape) / 38)))
        if g.sum() > 0.35 * glyph.sum():
            out.append(g)
    return out


# ------------------------------------------------------------- Qt font rendering
def qt_available():
    try:
        from PySide6.QtGui import QGuiApplication
        return QGuiApplication.instance() is not None
    except Exception:
        return False


def render_family(family, bold, chars=ALL, px=100, variants=True):
    """[(char, canvas)] for one font; [] when the font is missing / unusable. Needs a QGuiApplication."""
    from PySide6.QtGui import QFont, QFontInfo, QFontMetrics, QImage, QPainter, QColor
    from PySide6.QtCore import QPointF
    font = QFont(family)
    font.setPixelSize(px)
    font.setBold(bool(bold))
    font.setStyleStrategy(QFont.PreferAntialias | QFont.NoFontMerging)
    font.setHintingPreference(QFont.PreferNoHinting)
    if QFontInfo(font).family().split(",")[0].strip().lower() != family.lower():
        return []                                                  # Qt substituted another font
    fm = QFontMetrics(font)
    W, H, bx, by = 320, 320, 60, 200
    img = QImage(W, H, QImage.Format_Grayscale8)

    def ink(ch):
        img.fill(0)
        p = QPainter(img)
        p.setRenderHint(QPainter.Antialiasing, True)
        p.setRenderHint(QPainter.TextAntialiasing, True)
        p.setFont(font)
        p.setPen(QColor(255, 255, 255))
        p.drawText(QPointF(bx, by), ch)
        p.end()
        bpl = img.bytesPerLine()
        a = np.frombuffer(img.constBits(), np.uint8, count=bpl * H).reshape(H, bpl)[:, :W]
        ys, xs = np.where(a > 110)
        return a, ys, xs

    if not (fm.inFontUcs4(ord("H")) and fm.inFontUcs4(ord("0"))):
        return []
    _, ys, xs = ink("H")
    if len(ys) == 0:
        return []
    cap = ys.max() - ys.min() + 1
    if cap < px * 0.4:
        return []
    s = CAP / cap
    out = []
    for ch in chars:
        if not fm.inFontUcs4(ord(ch)):
            continue
        a, ys, xs = ink(ch)
        if len(ys) < 6:
            continue
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        glyph = ((a[y0:y1, x0:x1] > 110) * 255).astype(np.uint8)
        for g in (_variants(glyph) if variants else [glyph]):
            out.append((ch, canon(g, s, y1 - by)))
    return out


def render_hershey(chars=ALL):
    """OpenCV's built-in vector fonts as extra (stencil-like / plotter-like) styles."""
    out = []
    for font in (cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX, cv2.FONT_HERSHEY_COMPLEX, cv2.FONT_HERSHEY_TRIPLEX):
        fs = 96.0 / max(1, cv2.getTextSize("H", font, 1.0, 2)[0][1])
        for tf in (0.07, 0.13):
            th = max(1, int(round(96 * tf)))

            def draw(ch):
                img = np.zeros((260, 260), np.uint8)
                cv2.putText(img, ch, (40, 170), font, fs, 255, th, cv2.LINE_AA)
                return img, *np.where(img > 110)

            _, ys, xs = draw("H")
            s = CAP / (ys.max() - ys.min() + 1)
            for ch in chars:
                img, ys, xs = draw(ch)
                if len(ys) == 0:
                    continue
                y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
                out.append((ch, canon(((img[y0:y1, x0:x1] > 110) * 255).astype(np.uint8), s, y1 - 170)))
    return out


# ------------------------------------------------------------------ the library
class Library:
    """Labelled glyph vectors in PCA space; scores() = best cosine similarity per character class."""

    def __init__(self, mean, basis, z, labels):
        self.mean, self.basis = mean, basis
        self.set(z, labels)

    def set(self, z, labels):
        labels = np.asarray(labels)
        order = np.argsort(labels, kind="stable")
        self.z = np.ascontiguousarray(z[order].astype(np.float32))
        lab = labels[order]
        self.classes, self.starts = np.unique(lab, return_index=True)

    def project(self, vecs):
        v = np.atleast_2d(vecs).astype(np.float32)
        z = (v - self.mean) @ self.basis.T if self.basis is not None else v
        n = np.linalg.norm(z, axis=1, keepdims=True)
        return z / np.maximum(n, 1e-6)

    def add(self, vecs, labels):
        labels = np.asarray(labels)
        allz = np.vstack([self.z, self.project(vecs)])
        alll = np.concatenate([np.repeat(self.classes, np.diff(np.append(self.starts, len(self.z)))), labels])
        self.set(allz, alll)

    def scores(self, q):
        """q: projected, normalised query (K,) -> (scores per class, class labels)."""
        sims = self.z @ q
        return np.maximum.reduceat(sims, self.starts), self.classes


def _pca(X, k=128):
    mean = X.mean(axis=0)
    C = np.cov((X - mean).T)
    w, V = np.linalg.eigh(C)
    B = V[:, np.argsort(w)[::-1][:k]].T.astype(np.float32)
    return mean.astype(np.float32), B


def build_library(canvases, labels, k=128):
    """canvases: (N, 44, 32) uint8 -> Library + arrays ready for np.savez."""
    X = np.array([vec(c) for c in canvases], np.float32)
    mean, B = _pca(X, k)
    lib = Library(mean, B, np.zeros((1, k), np.float32), np.array(["?"]))
    z = lib.project(X)
    lib.set(z, labels)
    return lib, dict(mean=mean, basis=B, z=z.astype(np.float16), labels=np.array([ord(c) for c in labels], np.uint16),
                     version=np.array([LIB_VERSION]))


_cache = {}


def shipped():
    if "ship" in _cache:
        return _cache["ship"]
    lib = None
    try:
        d = np.load(DATA)
        if int(d["version"][0]) == LIB_VERSION:
            lib = Library(d["mean"], d["basis"], d["z"].astype(np.float32), np.array([chr(c) for c in d["labels"]]))
    except Exception:
        lib = None
    if lib is None:                                   # fallback: OpenCV vector fonts only (weak, but never crashes)
        r = render_hershey()
        lib, _ = build_library(np.array([c for _, c in r]), [ch for ch, _ in r], k=96)
    _cache["ship"] = lib
    return lib


def _self_consistency(lib, items):
    """Fraction of a font's glyphs the shipped library classifies correctly (filters decorative / broken fonts)."""
    ok = tot = 0
    for ch, cv in items[::3]:
        q = lib.project(vec(cv))[0]
        sc, cl = lib.scores(q)
        ok += int(cl[int(np.argmax(sc))] == ch)
        tot += 1
    return ok / max(tot, 1)


def system_families(limit=70):
    from PySide6.QtGui import QFontDatabase
    fams = list(QFontDatabase.families())
    low = {f.lower(): f for f in fams}
    out = [low[f.lower()] for f in COMMON_FAMILIES if f.lower() in low]
    skip = ("emoji", "symbol", "dingbat", "wingding", "webding", "math", "cjk", "gothic ui", "unifont", "braille", "mt extra")
    for f in sorted(fams):
        if f in out or any(s in f.lower() for s in skip):
            continue
        out.append(f)
    return out[:limit * 3]


def system_library_extra(lib, max_fonts=50, progress=None):
    """(z, labels, n_fonts) for the fonts installed on this computer; cached on disk. None without Qt."""
    if not qt_available():
        return None
    try:
        fams = system_families(max_fonts)
    except Exception:
        return None
    key = hashlib.md5(("|".join(fams) + f"|v{LIB_VERSION}|{max_fonts}").encode()).hexdigest()[:12]
    path = os.path.join(CACHE_DIR, f"system_fonts_{key}.npz")
    try:
        d = np.load(path)
        return d["z"].astype(np.float32), np.array([chr(c) for c in d["labels"]]), int(d["n"][0])
    except Exception:
        pass
    zs, labs, used = [], [], 0
    for fam in fams:
        if used >= max_fonts:
            break
        items = []
        for bold in (False, True):
            try:
                items += render_family(fam, bold)
            except Exception:
                pass
        if len(items) < 120 or _self_consistency(lib, items) < 0.80:
            continue
        zs.append(lib.project(np.array([vec(c) for _, c in items], np.float32)))
        labs += [ch for ch, _ in items]
        used += 1
        if progress:
            progress(used, fam)
    if not zs:
        return None
    z = np.vstack(zs)
    try:
        os.makedirs(CACHE_DIR, exist_ok=True)
        np.savez_compressed(path, z=z.astype(np.float16), labels=np.array([ord(c) for c in labs], np.uint16), n=np.array([used]))
    except Exception:
        pass
    return z, np.array(labs), used


def full_library(progress=None):
    """Shipped library + the computer's own fonts (built once, then cached in memory and on disk)."""
    if "full" in _cache:
        return _cache["full"]
    base = shipped()
    extra = None
    if base.basis is not None and os.environ.get("CORTECH_NO_SYSTEM_FONTS") != "1":
        extra = system_library_extra(base, progress=progress)
    if extra is None:
        lib = base
        n_sys = 0
    else:
        z, labs, n_sys = extra
        lib = Library(base.mean, base.basis, np.vstack([base.z, z]),
                      np.concatenate([np.repeat(base.classes, np.diff(np.append(base.starts, len(base.z)))), labs]))
    lib.n_system_fonts = n_sys
    _cache["full"] = lib
    return lib


def taught(font_json, lib):
    """Taught glyph canvases (from the recipe) -> (z, labels), cached by content."""
    if not font_json:
        return np.zeros((0, lib.z.shape[1]), np.float32), np.array([])
    key = ("taught", hashlib.md5(font_json.encode()).hexdigest())
    if key not in _cache:
        import base64
        d = json.loads(font_json)
        v, l = [], []
        for ch, lst in d.items():
            for b in lst:
                img = cv2.imdecode(np.frombuffer(base64.b64decode(b), np.uint8), cv2.IMREAD_GRAYSCALE)
                if img is not None and img.shape == (CH, CW):
                    v.append(vec(img))
                    l.append(ch)
        _cache[key] = (lib.project(np.array(v, np.float32)), np.array(l)) if v else (np.zeros((0, lib.z.shape[1]), np.float32), np.array([]))
    return _cache[key]
