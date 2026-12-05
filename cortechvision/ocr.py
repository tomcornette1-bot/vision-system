"""Text recognition (OCR) and verification (OCV).

Engines
-------
Built-in    pure OpenCV/numpy. Characters are segmented, normalised (per-line baseline + cap height) and matched
            against a library of glyphs rendered from many real fonts (shipped) plus every font installed on this
            computer (rendered once with Qt, cached in ~/.cortechvision) plus any glyphs you *taught*.
Tesseract   optional: `pip install pytesseract` + the Tesseract program installed.
RapidOCR    optional: `pip install rapidocr-onnxruntime` (deep-learning OCR, handles arbitrary fonts).
Auto        taught font -> Built-in; else Tesseract; else RapidOCR; else Built-in.
"""
import base64
import json
import os
import re
import shutil

import cv2
import numpy as np

from . import glyphlib
from .glyphlib import CAP, canon, vec

CHARSETS = {
    "Alphanumeric + punctuation": "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz.,:;-_/%+#()=!?&@*[]<>$'\"",
    "Digits": "0123456789",
    "Digits + uppercase": "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ",
    "Uppercase": "ABCDEFGHIJKLMNOPQRSTUVWXYZ",
    "Letters": "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz",
}
ALL = CHARSETS["Alphanumeric + punctuation"]
_cache = {}


def charset_chars(name, custom=""):
    return custom if name == "Custom" and custom else CHARSETS.get(name, ALL)


def font_summary(font_json):
    if not font_json:
        return "(no font taught)"
    d = json.loads(font_json)
    return f"taught: {len(d)} characters ({''.join(sorted(d))})"


def library():
    return glyphlib.full_library()


def class_scores(q, lib, tz, tl):
    """Best cosine per character class (library + taught glyphs, which get a small bonus)."""
    sc, labs = lib.scores(q)
    if len(tl):
        ts = tz @ q + 0.05
        sc = sc.copy()
        labs = list(labs)
        idx = {c: i for i, c in enumerate(labs)}
        extra_l, extra_s = [], []
        for c in np.unique(tl):
            m = ts[tl == c].max()
            if c in idx:
                sc[idx[c]] = max(sc[idx[c]], m)
            else:
                extra_l.append(c)
                extra_s.append(m)
        if extra_l:
            sc = np.concatenate([sc, extra_s])
            labs += extra_l
    return sc, np.array(labs)


# ------------------------------------------------------------------- segmentation
def _binarize(gray, p):
    g = cv2.GaussianBlur(gray, (3, 3), 0)
    t_otsu, otsu = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    tc = p.get("text_color", "Auto")
    light = tc == "Light on dark" or (tc == "Auto" and otsu.mean() / 255 < 0.5)
    mode = p.get("thr_mode", "Otsu")
    if mode == "Otsu":                       # nudge towards the background so hairline strokes survive
        t = t_otsu + 0.2 * (255 - t_otsu) if not light else t_otsu * 0.8
        _, bw = cv2.threshold(g, float(t), 255, cv2.THRESH_BINARY)
        return bw if light else 255 - bw
    if mode == "Manual":
        _, bw = cv2.threshold(g, float(p.get("threshold", 128)), 255, cv2.THRESH_BINARY)
        return bw if light else 255 - bw
    if mode == "Adaptive":
        bs = max(11, (min(g.shape) // 2) | 1)
        return cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     cv2.THRESH_BINARY if light else cv2.THRESH_BINARY_INV, bs, -8 if light else 8)
    return otsu if light else 255 - otsu


def _cy(b):
    return (b[1] + b[3]) / 2.0


def segment(gray, p):
    """-> (lines, scale, ref_h). lines = lists of comp dicts (mask, box) in reading order, boxes in the (possibly
    up-scaled) working image. Each line also carries `.cap` / `.base` hypotheses via the dict returned in line_info."""
    f = 1.0
    if gray.shape[0] < 64:
        f = min(4.0, 64.0 / gray.shape[0])
        gray = cv2.resize(gray, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
    H, W = gray.shape
    bw = _binarize(gray, p)
    n, lab, st, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    comps = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if a < 5 or a > 0.6 * H * W or (w > 0.95 * W and h > 0.95 * H):
            continue
        comps.append([x, y, x + w, y + h, [i]])
    if not comps:
        return [], f, 0.0
    hs = np.array([c[3] - c[1] for c in comps], float)
    ref_h = float(np.median(hs[hs >= 0.6 * hs.max()]))
    uh = float(p.get("char_height", 0)) * f
    if uh > 0:
        ref_h = uh
    # merge fragments: i / j dots, : ; = % ! ? ...  (strong horizontal overlap, small vertical gap)
    comps.sort(key=lambda c: c[0])
    merged = True
    while merged:
        merged = False
        for a in range(len(comps)):
            for b in range(a + 1, len(comps)):
                A, B = comps[a], comps[b]
                ov = min(A[2], B[2]) - max(A[0], B[0])
                minw = min(A[2] - A[0], B[2] - B[0])
                gap = max(A[1], B[1]) - min(A[3], B[3])
                small = min(A[3] - A[1], B[3] - B[1]) < 0.65 * ref_h
                dots = max(A[3] - A[1], B[3] - B[1]) < 0.4 * ref_h                    # : and ; style dot pairs
                if ov > 0.5 * max(minw, 1) and gap < (0.7 if dots else 0.45) * ref_h and small:
                    comps[a] = [min(A[0], B[0]), min(A[1], B[1]), max(A[2], B[2]), max(A[3], B[3]), A[4] + B[4]]
                    del comps[b]
                    merged = True
                    break
            if merged:
                break
    items = []
    for x0, y0, x1, y1, ids in comps:
        # pieces of neighbouring rows / the region frame cut off by the region edge are not characters
        touch_tb = y0 <= 0 or y1 >= H
        if (touch_tb and (y1 - y0) < 0.7 * ref_h) or (x1 - x0) > 0.85 * W and (y1 - y0) < 0.25 * ref_h \
                or (x0 <= 0 or x1 >= W) and (x1 - x0) < 0.2 * ref_h and (y1 - y0) > 0.9 * H:
            continue
        m = (np.isin(lab[y0:y1, x0:x1], ids) * 255).astype(np.uint8)
        ys, xs = np.where(m > 0)
        if len(ys) < 4:
            continue
        gy0, gy1, gx0, gx1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        items.append(dict(mask=m[gy0:gy1, gx0:gx1], box=[x0 + gx0, y0 + gy0, x0 + gx1, y0 + gy1]))
    # lines: big components cluster by vertical centre; small ones (. , - ' ) join the nearest line
    big = sorted([g for g in items if g["box"][3] - g["box"][1] >= 0.45 * ref_h], key=lambda g: _cy(g["box"]))
    lines = []
    for g in big:
        if lines and abs(_cy(g["box"]) - np.mean([_cy(q["box"]) for q in lines[-1]])) < 0.6 * ref_h:
            lines[-1].append(g)
        else:
            lines.append([g])
    if not lines:
        return [], f, ref_h
    bigids = {id(g) for g in big}
    for g in items:
        if id(g) in bigids:
            continue
        d = [abs(_cy(g["box"]) - np.mean([_cy(q["box"]) for q in l])) for l in lines]
        k = int(np.argmin(d))
        if d[k] < 0.9 * ref_h:
            lines[k].append(g)
    lines.sort(key=lambda l: np.mean([_cy(g["box"]) for g in l]))
    for l in lines:
        l.sort(key=lambda g: g["box"][0])
    return lines, f, ref_h


def _line_geometry(line, ref_h):
    """-> (baseline y, [cap-height hypotheses]) for a text line."""
    boxes = [g["box"] for g in line]
    hh = np.array([b[3] - b[1] for b in boxes], float)
    big = [b for b, h in zip(boxes, hh) if h >= 0.5 * hh.max()]
    bots = np.sort([b[3] for b in big])
    tol = max(1.5, 0.08 * hh.max())
    best = (0, bots[-1])
    for i in range(len(bots)):                                   # largest cluster of equal bottoms = baseline
        cl = bots[(bots >= bots[i] - tol) & (bots <= bots[i] + tol)]
        if len(cl) > best[0]:
            best = (len(cl), float(np.median(cl)))
    base = best[1]
    on = [b for b in big if abs(b[3] - base) <= 1.6 * tol]
    tops = np.array([base - b[1] for b in on], float) if on else np.array([hh.max()])
    tier = tops[tops >= 0.88 * tops.max()]
    c0 = float(np.median(tier))
    hyps = [c0, c0 * 0.94]
    # lowercase-only line (no ascenders): the tall letters may be x-height, so also try a taller cap height
    if tops.max() < 1.15 * np.median(tops) and tops.max() < 0.82 * ref_h * 1.2:
        hyps.append(c0 * 1.4)
    return base, hyps


def _glyph_canvas(g, base, cap):
    b = g["box"]
    return canon(g["mask"], CAP / max(cap, 1.0), b[3] - base)


def _split_candidates(g, cap):
    """Possible cut positions (columns) for a wide, touching component, as lists of cut lists."""
    m = g["mask"]
    w = m.shape[1]
    cols = m.sum(axis=0).astype(float)
    out = []
    for k in (2, 3, 4):
        if w < 0.45 * cap * k:
            continue
        cuts = [0]
        for j in range(1, k):
            c = int(round(j * w / k))
            rad = max(2, int(0.3 * w / k))
            lo, hi = max(cuts[-1] + 3, c - rad), min(w - 3, c + rad)
            if hi > lo:
                c = lo + int(np.argmin(cols[lo:hi]))
            cuts.append(c)
        cuts.append(w)
        if all(b - a >= 3 for a, b in zip(cuts[:-1], cuts[1:])):
            out.append(cuts)
    return out


def _part(g, a, b):
    m = g["mask"][:, a:b]
    ys, xs = np.where(m > 0)
    if len(ys) < 4:
        return None
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    bx = g["box"]
    return dict(mask=m[y0:y1, x0:x1], box=[bx[0] + a + x0, bx[1] + y0, bx[0] + a + x1, bx[1] + y1])


def _recognise_line(line, base, cap, lib, tz, tl, allowed):
    """-> list of dict(char, score, box, canvas, scores, labels) for one line at a given cap-height hypothesis."""
    allowed_set = set(allowed) | set(tl.tolist() if len(tl) else [])

    def best(g):
        cv = _glyph_canvas(g, base, cap)
        sc, labs = class_scores(lib.project(vec(cv))[0], lib, tz, tl)
        ok = np.array([l in allowed_set for l in labs])
        sc = np.where(ok, sc, -9.0)
        i = int(np.argmax(sc))
        return dict(char=str(labs[i]), score=float(sc[i]), box=list(g["box"]), canvas=cv, scores=sc, labels=labs)

    # a stroke broken by thresholding (a hairline 0 -> "( )"): merge neighbours when the whole reads better
    line = list(line)
    i = 0
    while i < len(line) - 1:
        A, B = line[i], line[i + 1]
        gap = B["box"][0] - A["box"][2]
        hA, hB = A["box"][3] - A["box"][1], B["box"][3] - B["box"][1]
        wm = B["box"][2] - A["box"][0]
        if gap <= 0.2 * cap and wm <= 1.1 * cap and min(hA, hB) >= 0.5 * cap:
            x0, y0 = A["box"][0], min(A["box"][1], B["box"][1])
            x1, y1 = B["box"][2], max(A["box"][3], B["box"][3])
            m = np.zeros((y1 - y0, x1 - x0), np.uint8)
            for q in (A, B):
                qb = q["box"]
                m[qb[1] - y0:qb[3] - y0, qb[0] - x0:qb[2] - x0] |= q["mask"]
            G = dict(mask=m, box=[x0, y0, x1, y1])
            rm, ra, rb = best(G), best(A), best(B)
            if rm["score"] > 0.90 and rm["score"] > max(ra["score"], rb["score"]) + 0.03 and rm["char"] not in "Il1":
                line[i:i + 2] = [G]
                continue
        i += 1
    out = []
    for g in line:
        r = best(g)
        w = g["box"][2] - g["box"][0]
        if w > 1.05 * cap and g["box"][3] - g["box"][1] > 0.4 * cap and r["score"] < 0.93:
            bestsplit = None
            cand = _split_candidates(g, cap)
            wmask = g["mask"].shape[1]
            for c in range(max(3, int(0.25 * wmask)), min(wmask - 3, int(0.75 * wmask) + 1)):   # two-way cut: try every column
                cand.append([0, c, wmask])
            for cuts in cand:
                parts = [_part(g, a, b) for a, b in zip(cuts[:-1], cuts[1:])]
                if any(q is None for q in parts):
                    continue
                rs = [best(q) for q in parts]
                ms = float(np.mean([x["score"] for x in rs]))
                if ms > r["score"] + 0.10 and min(x["score"] for x in rs) > 0.70 and (bestsplit is None or ms > bestsplit[0]):
                    bestsplit = (ms, rs)
            if bestsplit:
                out += bestsplit[1]
                continue
        out.append(r)
    return out


OVERHANG_R = "TVWYAF7P/\\\"'"
OVERHANG_L = "TVWYA7/\\J"
_CONF_DIGIT = {"O": "0", "o": "0", "I": "1", "l": "1", "|": "1", "S": "5", "B": "8", "Z": "2"}
_CONF_ALPHA = {"0": "O", "1": "I", "5": "S", "8": "B"}


def _fix_il(word):
    """Capital I vs lower-case l (identical in many sans fonts): letters around decide."""
    if not any(c in "Il" for c in word):
        return word
    others = [c for c in word if c.isalpha() and c not in "Il"]
    low = sum(c.islower() for c in others)
    up = sum(c.isupper() for c in others)
    out = []
    for i, c in enumerate(word):
        if c in "Il":
            if not others:
                nxt = word[i + 1] if i + 1 < len(word) else ""
                c = "I" if (len(word) == 1 or (nxt and nxt in "Il")) and word.count("l") == 0 else c
            elif low and (up == 0 or i > 0):
                c = "l"
            else:
                c = "I"
        out.append(c)
    return "".join(out)


def _fix_confusables(word, allowed):
    """O/0, I/l/1, S/5 ... decided by the neighbouring characters: a mostly-numeric word gets digits, a letter word letters."""
    if len(word) < 2:
        return word
    d = sum(c.isdigit() for c in word)
    a = sum(c.isalpha() for c in word)
    if d > a:
        return "".join(_CONF_DIGIT.get(c, c) if _CONF_DIGIT.get(c, c) in allowed else c for c in word)
    if d and a >= 2 and a > d:                        # letters dominate: stray digits are look-alike letters
        word = "".join(("l" if c == "1" else _CONF_ALPHA.get(c, c)) if c.isdigit() and
                       ("l" if c == "1" else _CONF_ALPHA.get(c, c)) in allowed else c for c in word)
    if a and "l" in allowed and "I" in allowed:
        word = _fix_il(word)
    return word


def analyse(gray, p, font_json=""):
    """Built-in engine: -> dict(text, conf, chars, engine)."""
    allowed = charset_chars(p.get("charset", "Alphanumeric + punctuation"), p.get("custom_chars", ""))
    lines, f, ref_h = segment(gray, p)
    lib = library()
    tz, tl = glyphlib.taught(font_json, lib)
    out, texts = [], []
    fixed = bool(p.get("fix_confusables", True))
    uh = float(p.get("char_height", 0)) * f
    for line in lines:
        base, hyps = _line_geometry(line, ref_h)
        if uh > 0:
            hyps = [uh]
        best = None
        for hi, cap in enumerate(hyps):
            rs = _recognise_line(line, base, cap, lib, tz, tl, allowed)
            sc = float(np.mean([r["score"] for r in rs])) - 0.012 * hi
            if best is None or sc > best[0]:
                best = (sc, rs, cap)
        rs, cap = best[1], best[2]
        words = [""]
        gaps = [rs[i + 1]["box"][0] - rs[i]["box"][2] for i in range(len(rs) - 1)]
        base_thr = max(0.28 * cap, 2.3 * float(np.median(np.clip(gaps, 0, None)))) if gaps else 0.5 * cap
        for i, r in enumerate(rs):
            if i:
                a, b = rs[i - 1], r
                thr = base_thr
                for q in (a, b):                              # narrow glyphs (1 I l i) carry wide side bearings
                    if q["box"][2] - q["box"][0] < 0.45 * cap and q["char"].isalnum():
                        thr += 0.13 * cap
                if a["char"] in OVERHANG_R:                   # T V Y 7 ... overhang into the gap
                    thr -= 0.06 * cap
                if b["char"] in OVERHANG_L:
                    thr -= 0.06 * cap
                if b["char"] in ",.;:!?)" and gaps[i - 1] < 1.3 * cap:      # closing punctuation hugs the word before it
                    pass
                elif a["char"] in "([" and gaps[i - 1] < 1.3 * cap:
                    pass
                elif gaps[i - 1] > max(thr, 0.2 * cap):
                    words.append("")
            words[-1] += r["char"]
        if fixed:
            new = [_fix_confusables(w, set(allowed)) for w in words]
            if new != words:
                k = 0
                for w0, w1 in zip(words, new):
                    for j in range(len(w0)):
                        rs[k + j]["char"] = w1[j]
                    k += len(w0)
                words = new
        s = " ".join(words)
        for r in rs:
            r["box"] = [v / f for v in r["box"]]
        out += rs
        texts.append(s)
    conf = 100.0 * float(np.mean([max(0.0, min(1.0, o["score"])) for o in out])) if out else 0.0
    for o in out:
        o["score"] = min(1.0, max(0.0, o["score"]))
    return dict(text=" ".join(texts), conf=conf, chars=out, engine="Built-in")


# --------------------------------------------------------------------- engines
def _tess_cmd(p):
    c = (p.get("tesseract_path") or "").strip()
    if c and os.path.isfile(c):
        return c
    c = shutil.which("tesseract")
    if c:
        return c
    for guess in (r"C:\Program Files\Tesseract-OCR\tesseract.exe", r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"):
        if os.path.isfile(guess):
            return guess
    return None


def available_engines(p=None):
    p = p or {}
    out = {"Built-in": True}
    try:
        import pytesseract  # noqa: F401
        out["Tesseract"] = _tess_cmd(p) is not None
    except Exception:
        out["Tesseract"] = False
    try:
        try:
            import rapidocr_onnxruntime  # noqa: F401
        except Exception:
            import rapidocr  # noqa: F401
        out["RapidOCR"] = True
    except Exception:
        out["RapidOCR"] = False
    return out


def pick_engine(name, p, taught):
    av = available_engines(p)
    if name == "Auto":
        if taught:
            return "Built-in"
        return "Tesseract" if av["Tesseract"] else "RapidOCR" if av["RapidOCR"] else "Built-in"
    if not av.get(name, False):
        hint = {"Tesseract": "pip install pytesseract and install the Tesseract program (set its path on the Advanced tab if needed)",
                "RapidOCR": "pip install rapidocr-onnxruntime"}.get(name, "")
        raise RuntimeError(f"{name} engine is not available. {hint}")
    return name


def _read_tesseract(gray, p, allowed):
    import pytesseract
    pytesseract.pytesseract.tesseract_cmd = _tess_cmd(p)
    img = gray
    if img.shape[0] < 60:
        img = cv2.resize(img, None, fx=60.0 / img.shape[0], fy=60.0 / img.shape[0], interpolation=cv2.INTER_CUBIC)
    img = cv2.copyMakeBorder(img, 10, 10, 10, 10, cv2.BORDER_REPLICATE)
    wl = "" if allowed == ALL else f" -c tessedit_char_whitelist={allowed}"
    d = pytesseract.image_to_data(img, config=f"--psm 7{wl}", output_type=pytesseract.Output.DICT)
    words = [(t, float(c)) for t, c in zip(d["text"], d["conf"]) if t.strip() and float(c) >= 0]
    return " ".join(w for w, _ in words), (float(np.mean([c for _, c in words])) if words else 0.0)


def _read_rapid(gray, allowed):
    try:
        from rapidocr_onnxruntime import RapidOCR
    except Exception:
        from rapidocr import RapidOCR
    if "rapid" not in _cache:
        _cache["rapid"] = RapidOCR()
    eng = _cache["rapid"]
    img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    res = eng(img)
    items = []
    if isinstance(res, tuple):                       # rapidocr_onnxruntime: (list, elapse)
        for box, txt, sc in (res[0] or []):
            items.append((box[0][1], box[0][0], txt, float(sc)))
    else:                                            # rapidocr >= 2
        if getattr(res, "txts", None) is not None:
            for box, txt, sc in zip(res.boxes, res.txts, res.scores):
                items.append((box[0][1], box[0][0], txt, float(sc)))
    items.sort(key=lambda t: (round(t[0] / 20), t[1]))
    text = " ".join(t[2] for t in items)
    if allowed != ALL:
        text = "".join(c for c in text if c in allowed or c == " ")
    return text, (100.0 * float(np.mean([t[3] for t in items])) if items else 0.0)



def read(gray, p, font_json=""):
    """-> dict(text, conf, chars=[dict(char,score,box)], engine). `p` holds engine/charset/threshold options."""
    allowed = charset_chars(p.get("charset", "Alphanumeric + punctuation"), p.get("custom_chars", ""))
    eng = pick_engine(p.get("engine", "Auto"), p, bool(font_json))
    if eng == "Tesseract":
        t, c = _read_tesseract(gray, p, allowed)
        return dict(text=t, conf=c, chars=[], engine=eng)
    if eng == "RapidOCR":
        t, c = _read_rapid(gray, allowed)
        return dict(text=t, conf=c, chars=[], engine=eng)
    return analyse(gray, p, font_json)


def teach(gray, p, expected, font_json=""):
    chars = expected.replace(" ", "")
    if not chars:
        raise ValueError("Enter the Expected text first - it labels the characters being taught.")
    q = dict(p)
    q["charset"] = "Custom"
    q["custom_chars"] = "".join(sorted(set(chars)))
    q["fix_confusables"] = False
    res = analyse(gray, q, "")
    glyphs = res["chars"]
    if len(glyphs) != len(chars):
        raise ValueError(f"Found {len(glyphs)} characters in the region but the expected text has {len(chars)}. "
                         f"Adjust the region, threshold or text colour (spaces are ignored).")
    font = json.loads(font_json) if font_json else {}
    for g, ch in zip(glyphs, chars):
        ok, buf = cv2.imencode(".png", g["canvas"])
        font.setdefault(ch, []).append(base64.b64encode(buf.tobytes()).decode())
        font[ch] = font[ch][-6:]
    return json.dumps(font)


def verify(res, expected, mode="Exact", min_score=60.0, font_json=""):
    """-> (matched, score_percent, message). Spaces are ignored on both sides."""
    exp = expected.replace(" ", "")
    got = res["text"].replace(" ", "")
    ci = mode == "Case-insensitive"
    eq = (lambda a, b: a.lower() == b.lower()) if ci else (lambda a, b: a == b)
    chars = res["chars"]
    if not chars:                                    # external engines: text compare, confidence as score
        ok = (exp in got) if mode == "Contains" else eq(got, exp)
        return ok and res["conf"] >= min_score, res["conf"], "" if ok else f"read '{res['text']}'"
    if mode == "Contains":
        ok = exp.lower() in got.lower() if ci else exp in got
        return ok, res["conf"], "" if ok else f"read '{res['text']}'"
    if len(chars) != len(exp):
        return False, 0.0, f"read {len(chars)} characters, expected {len(exp)} ('{res['text']}')"
    per = []
    for c, e in zip(chars, exp):
        m = np.array([(l.lower() == e.lower()) if ci else (l == e) for l in c["labels"]])
        per.append(min(1.0, float(c["scores"][m].max())) if m.any() else 0.0)
    for c, e, s in zip(chars, exp, per):
        c["score"] = s
    score = 100.0 * float(np.mean(per))
    ok = eq(got, exp) and min(per) * 100.0 >= min_score
    return ok, score, "" if ok else (f"read '{res['text']}'" if not eq(got, exp) else f"weak character match ({min(per) * 100:.0f}%)")

