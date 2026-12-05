"""Synthetic bottle-cap camera so the app is fully usable without hardware."""
import random
import numpy as np
import cv2

W, H = 1920, 1200
RING_Y = 831          # top edge of the neck support ring (reference edge)
CAP_H = 380
CAP_X0, CAP_X1 = 465, 1430
CX = (CAP_X0 + CAP_X1) // 2
NOMINAL_GAP = 220     # px between cap bottom and ring  (~2.05 mm at 0.0093 mm/px)
TINTS = {"Blue": (1.0, 0.90, 0.78), "White": (1.0, 1.0, 1.0),
         "Red": (0.80, 0.72, 1.0), "Green": (0.82, 1.0, 0.84)}

_cache = {}


def _base():
    if "base" in _cache:
        return _cache["base"].copy()
    ys = np.arange(H, dtype=np.float32)[:, None]
    xs = np.arange(W, dtype=np.float32)[None, :]
    bg = 16 + 26 * (1 - ys / H) * (1 - 0.45 * ((xs - W / 2) / (W / 2)) ** 2)
    img = np.broadcast_to(bg, (H, W)).copy()
    half = np.where(ys < RING_Y, 430 + (ys - 500) * 0.05,
                    np.where(ys < RING_Y + 44, 482, 455 + 1.3 * (ys - 875)))
    half = np.clip(half, 1, None)
    u = (xs - CX) / half
    inside = (np.abs(u) <= 1) & (ys >= 440)
    glass = 52 + 45 * u ** 4 + 55 * np.exp(-((u + 0.78) / 0.05) ** 2) \
        + 38 * np.exp(-((u - 0.72) / 0.07) ** 2)
    ring = (ys >= RING_Y) & (ys < RING_Y + 44)
    glass = np.where(ring, 150 - 38 * u ** 2, glass)
    thread = (ys >= RING_Y + 44)
    glass = np.where(thread, glass + 32 * np.clip(np.sin((ys - 875) * 2 * np.pi / 38), 0, 1), glass)
    img = np.where(inside, glass, img)
    _cache["base"] = img.astype(np.float32)
    return _cache["base"].copy()


def _cap_layer(tint):
    key = ("cap", tint)
    if key in _cache:
        return _cache[key]
    w, h = CAP_X1 - CAP_X0, CAP_H
    xs = np.linspace(-1, 1, w)
    shade = 0.72 + 0.28 * np.sqrt(np.clip(1 - xs ** 2 * 0.9, 0, 1))
    ribs = 1 + 0.07 * np.cos(np.arange(w) * 2 * np.pi / 14)
    row = 232 * shade * ribs
    cap = np.tile(row, (h, 1)).astype(np.float32)
    cap[:40] *= np.linspace(1.08, 1.0, 40)[:, None]        # lit top face
    cap[-26:] *= 0.93                                       # bottom rim
    col = cap[..., None] * np.array(TINTS[tint], np.float32)[None, None, :]
    mask = np.zeros((h, w), np.uint8)
    cv2.rectangle(mask, (0, 0), (w - 1, h - 1), 255, -1)
    _cache[key] = (np.clip(col, 0, 255), mask)
    return _cache[key]


def render(gap=NOMINAL_GAP, tilt=0.0, cap=True, tint="Blue", rng=None, code="LOT 4821"):
    rng = rng or random
    img = _base()
    img = np.repeat(img[..., None], 3, axis=2)
    if cap:
        col, mask = _cap_layer(tint)
        layer = np.zeros((H, W, 3), np.float32)
        m = np.zeros((H, W), np.uint8)
        bottom = int(RING_Y - gap)
        top = bottom - CAP_H
        layer[top:bottom, CAP_X0:CAP_X1] = col
        m[top:bottom, CAP_X0:CAP_X1] = mask
        M = cv2.getRotationMatrix2D((CX, bottom), tilt, 1.0)
        layer = cv2.warpAffine(layer, M, (W, H), flags=cv2.INTER_LINEAR)
        m = cv2.warpAffine(m, M, (W, H), flags=cv2.INTER_LINEAR)
        a = (m.astype(np.float32) / 255.0)[..., None]
        img = img * (1 - a) + layer * a
    if code:                                              # printed lot code on the neck (demo for OCR / OCV tools)
        (tw, th), _ = cv2.getTextSize(code, cv2.FONT_HERSHEY_SIMPLEX, 1.7, 4)
        ink = np.zeros((H, W), np.uint8)                  # putText needs an 8-bit image (OpenCV 5 enforces it)
        cv2.putText(ink, code, (CX - tw // 2, 756), cv2.FONT_HERSHEY_SIMPLEX, 1.7, 255, 4, cv2.LINE_AA)
        a = (ink.astype(np.float32) / 255.0)[..., None]
        img = img * (1 - a) + 205.0 * a
    img = cv2.GaussianBlur(img, (0, 0), 1.0)
    img += np.random.default_rng(rng.randint(0, 10 ** 6) if hasattr(rng, "randint") else 0).normal(0, 2.5, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


KINDS = ["good", "high", "tilt", "nocap", "color", "badcode"]
DEFECT_KINDS = ["high", "tilt", "nocap", "color"]      # random defects ("badcode" only on request: it is an OCV demo)


def generate(kind=None, rng=None, defect_rate=0.3):
    rng = rng or random
    if kind is None:
        if rng.random() > defect_rate:
            kind = "good"
        else:
            kind = rng.choice(DEFECT_KINDS)
    gap = NOMINAL_GAP + rng.uniform(-5, 5)
    tilt = rng.uniform(-0.35, 0.35)
    cap, tint, code = True, "Blue", "LOT 4821"
    if kind == "high":
        gap = rng.uniform(290, 335)
    elif kind == "tilt":
        tilt = rng.choice([-1, 1]) * rng.uniform(2.5, 4.5)
    elif kind == "nocap":
        cap = False
    elif kind == "color":
        tint = rng.choice(["White", "Red", "Green"])
    elif kind == "badcode":
        code = "LOT 4827"
    return render(gap, tilt, cap, tint, rng, code), kind
