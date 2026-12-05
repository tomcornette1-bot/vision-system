"""Vision tool engine: every tool in the palette is implemented here.

A tool has parameters (auto-rendered in the properties panel), an ROI, a set of
published outputs with optional tolerances, and a run() that returns a Result
(values, geometry for other tools to reference, and overlay primitives).
"""
from __future__ import annotations
import base64
import copy
import re
import csv
import math
import os
import time
from collections import OrderedDict
from dataclasses import dataclass, field

import cv2
import numpy as np

POLS = ["Dark to Light", "Light to Dark", "Any"]
MODES = ["Single Edge", "Strongest Edge", "Last Edge"]
DIRS = ["Top to Bottom", "Bottom to Top", "Left to Right", "Right to Left"]


@dataclass
class P:
    key: str
    label: str
    kind: str          # combo | threshold | slider | int | float | bool | text | file | tool
    default: object
    opts: object = None
    adv: bool = False


@dataclass
class Result:
    ok: bool = True
    valid: bool = True        # a measurement was produced (even if outside tolerance)
    values: dict = field(default_factory=dict)
    geom: dict = field(default_factory=dict)
    overlay: list = field(default_factory=list)
    msg: str = ""
    profile: dict | None = None
    thumb: np.ndarray | None = None
    skipped: bool = False
    rows: list = field(default_factory=list)      # extra result rows (scripts)
    log: list = field(default_factory=list)       # script console output
    ms: float = 0.0                               # execution time of this tool alone (dependencies excluded)
    eff_roi: tuple | None = None                  # (x, y, w, h, angle) the tool actually ran on
    anchor_line: tuple | None = None              # (anchor point, region centre) when anchored


class Context:
    def __init__(self, bgr, tools, mm_per_px=0.0093, side_effects=False):
        self.bgr = bgr
        self.gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        self.H, self.W = self.gray.shape
        self.tools = {t.name: t for t in tools}
        self.results = {}
        self.mm = mm_per_px
        self.side = side_effects
        self.final = True
        self.reason = ""
        self.rows = []
        self.outputs_fired = []
        self._stack = set()
        self._kids = []

    def result(self, name):
        if name in self.results:
            return self.results[name]
        t = self.tools.get(name)
        if t is None:
            return Result(False, msg=f"Missing tool '{name}'")
        if name in self._stack:
            return Result(False, msg="Circular reference")
        self._stack.add(name)
        t0 = time.perf_counter()
        self._kids.append(0.0)
        try:
            r = t.execute(self)
        finally:
            total = (time.perf_counter() - t0) * 1000.0
            kids = self._kids.pop()
            if self._kids:
                self._kids[-1] += total
        r.ms = max(0.0, total - kids)
        self._stack.discard(name)
        self.results[name] = r
        return r

    def crop(self, roi):
        x = int(max(0, min(self.W - 2, round(roi[0]))))
        y = int(max(0, min(self.H - 2, round(roi[1]))))
        w = int(max(2, min(self.W - x, round(roi[2]))))
        h = int(max(2, min(self.H - y, round(roi[3]))))
        return x, y, w, h, self.gray[y:y + h, x:x + w]


# ----------------------------------------------------------------- helpers
def _orient(crop, direction):
    a = crop.astype(np.float32)
    if direction == "Bottom to Top":
        a = a[::-1]
    elif direction == "Left to Right":
        a = a.T
    elif direction == "Right to Left":
        a = a.T[::-1]
    return np.ascontiguousarray(a)


def _to_img(direction, x0, y0, w, h, s, c):
    if direction == "Top to Bottom":
        return (x0 + c, y0 + s)
    if direction == "Bottom to Top":
        return (x0 + c, y0 + (h - 1) - s)
    if direction == "Left to Right":
        return (x0 + s, y0 + c)
    return (x0 + (w - 1) - s, y0 + c)


def _smooth(a, sigma):
    if sigma <= 0:
        return a
    k = int(2 * math.ceil(3 * sigma) + 1)
    return cv2.GaussianBlur(a, (1, k), sigmaX=0.01, sigmaY=float(sigma))


def _smooth1d(p, sigma):
    if sigma <= 0:
        return p
    r = int(math.ceil(3 * sigma))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    pad = np.pad(p, r, mode="edge")
    return np.convolve(pad, k, mode="valid")


def _cross(p, thr, pol, width=5):
    """Sub-pixel threshold crossings: list of (pos, strength, sign)."""
    n = len(p)
    hw = max(1, int(width) // 2)
    a, b = p[:-1], p[1:]
    out = []
    want_rise = pol in ("Dark to Light", "Any")
    want_fall = pol in ("Light to Dark", "Any")
    for sign, idx in ((1, np.where((a < thr) & (b >= thr))[0]), (-1, np.where((a >= thr) & (b < thr))[0])):
        if (sign == 1 and not want_rise) or (sign == -1 and not want_fall):
            continue
        for i in idx:
            pos = i + (thr - p[i]) / (p[i + 1] - p[i])
            st = abs(p[min(n - 1, i + hw)] - p[max(0, i + 1 - hw)])
            out.append((float(pos), float(st), sign))
    return sorted(out)


def _pick(cr, mode):
    if mode == "Strongest Edge":
        return max(cr, key=lambda e: e[1])
    if mode == "Last Edge":
        return cr[-1]
    return cr[0]


def _fit_circle(pts):
    x, y = pts[:, 0], pts[:, 1]
    A = np.c_[2 * x, 2 * y, np.ones(len(x))]
    sol = np.linalg.lstsq(A, x * x + y * y, rcond=None)[0]
    cx, cy = sol[0], sol[1]
    return cx, cy, math.sqrt(max(sol[2] + cx * cx + cy * cy, 0))


def _line_angle(l):
    return math.degrees(math.atan2(l[1][1] - l[0][1], l[1][0] - l[0][0]))


def _foot(pt, l):
    (x1, y1), (x2, y2) = l
    dx, dy = x2 - x1, y2 - y1
    t = ((pt[0] - x1) * dx + (pt[1] - y1) * dy) / (dx * dx + dy * dy + 1e-12)
    return (x1 + t * dx, y1 + t * dy)


def _dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _hsv_class(crop_bgr):
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    mask = hsv[..., 2] > 70
    frac = float(mask.mean())
    if frac < 0.25:
        return "Empty", 0.9
    h = float(np.median(hsv[..., 0][mask]))
    s = float(hsv[..., 1][mask].mean())
    if s < 30:
        return "White", min(1.0, 0.6 + (30 - s) / 60)
    if h < 8 or h >= 160:
        name = "Red"
    elif h < 35:
        name = "Yellow"
    elif h < 85:
        name = "Green"
    elif h < 135:
        name = "Blue"
    else:
        name = "Purple"
    return name, min(1.0, 0.5 + s / 200)


POINTS = ["Midpoint", "Start", "End", "Center"]


def tool_point(r, which="Midpoint"):
    """A connection point of a tool result: midpoint / start / end of its line, or its centre."""
    g = r.geom
    if which == "Center" and r.eff_roi:
        x, y, w, h, _ = r.eff_roi
        return (x + w / 2, y + h / 2)
    if "line" in g:
        a, b = g["line"]
        if which == "Start":
            return a
        if which == "End":
            return b
        if "line2" in g and "point" in g:          # edge pair / caliper: centre between the two lines
            return g["point"]
        return ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
    if "circle" in g:
        return (g["circle"][0], g["circle"][1])
    if "point" in g:
        return g["point"]
    if r.eff_roi:
        x, y, w, h, _ = r.eff_roi
        return (x + w / 2, y + h / 2)
    return None


def _rot_ctx(ctx, x, y, w, h, ang):
    """Sub-context whose image is the rotated region, plus a mapper back to image coordinates."""
    w, h = max(2, int(round(w))), max(2, int(round(h)))
    th = math.radians(ang)
    c, s = math.cos(th), math.sin(th)
    cx, cy = x + w / 2, y + h / 2
    M = np.array([[c, -s, cx - (c * w / 2 - s * h / 2)], [s, c, cy - (s * w / 2 + c * h / 2)]], np.float32)
    crop = cv2.warpAffine(ctx.bgr, M, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REPLICATE)
    sub = copy.copy(ctx)
    sub.bgr = crop
    sub.gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    sub.H, sub.W = crop.shape[:2]
    return sub, (lambda u, v: (cx + c * (u - w / 2) - s * (v - h / 2), cy + s * (u - w / 2) + c * (v - h / 2)))


def _map_result(r, f):
    m = lambda p: f(p[0], p[1])
    g = r.geom
    for k in ("line", "line2"):
        if k in g:
            g[k] = (m(g[k][0]), m(g[k][1]))
    if "point" in g:
        g["point"] = m(g["point"])
    if "circle" in g:
        cx, cy = m(g["circle"][:2])
        g["circle"] = (cx, cy, g["circle"][2])
    new = []
    for o in r.overlay:
        k = o[0]
        if k == "line":
            new.append(("line", m(o[1]), m(o[2])))
        elif k in ("poly", "dpoly"):
            new.append((k, [m(q) for q in o[1]], o[2]))
        elif k == "circle":
            cx, cy = m((o[1], o[2]))
            new.append(("circle", cx, cy, o[3]))
        elif k == "points":
            new.append(("points", [m(q) for q in o[1]]))
        elif k == "dim":
            new.append(("dim", m(o[1]), m(o[2]), *o[3:]))
        else:
            new.append(o)
    r.overlay = new
    v = r.values
    for kx, ky in (("cx", "cy"), ("x", "y")):
        if kx in v and ky in v:
            v[kx], v[ky] = m((v[kx], v[ky]))


def tool_refs(t):
    refs = set()
    if t.anchor.get("ref"):
        refs.add(t.anchor["ref"])
    for p in t.PARAMS:
        if p.kind == "tool" and t.params.get(p.key):
            refs.add(t.params[p.key])
    if t.params.get("ref"):
        refs.add(t.params["ref"])
    return refs


def depends_on(by_name, a, b, _seen=None):
    """True if tool a (transitively) depends on tool b -- used to refuse circular links."""
    _seen = _seen or set()
    if a == b:
        return True
    if a in _seen or a not in by_name:
        return False
    _seen.add(a)
    return any(depends_on(by_name, r, b, _seen) for r in tool_refs(by_name[a]))


# -------------------------------------------------------------------- base
class Tool:
    TYPE = "tool"
    LABEL = "Tool"
    PARAMS: list = []
    OUTPUTS: list = []
    DEFAULT_ROI = (700, 400, 400, 200)
    NEEDS_ROI = True
    HAS_PROFILE = False
    LEARNS = False
    GEOM = False          # produces geometry other tools can reference

    def __init__(self, name, roi=None):
        self.name = name
        self.enabled = True
        self.angle = 0.0                 # region rotation in degrees (clockwise on screen)
        self.anchor = dict(ref="", point="Midpoint", dx=0.0, dy=0.0, inherit=False)
        self.roi = list(roi or self.DEFAULT_ROI)
        self.params = {p.key: p.default for p in self.PARAMS}
        self.outputs = [dict(o) for o in self.OUTPUTS]
        # on-image label settings: show/hide + the offset the user dragged each chip to
        self.ui = dict(show_name=True, show_text=True, name_dx=0.0, name_dy=0.0, text_dx=0.0, text_dy=0.0)

    def to_dict(self):
        return dict(type=self.TYPE, name=self.name, enabled=self.enabled, roi=self.roi, angle=self.angle,
                    anchor=self.anchor, params=self.params, outputs=self.outputs, ui=self.ui)

    def load(self, d):
        self.name = d.get("name", self.name)
        self.enabled = d.get("enabled", True)
        self.roi = list(d.get("roi", self.roi))
        self.angle = float(d.get("angle", 0.0))
        self.anchor.update(d.get("anchor", {}))
        self.ui.update(d.get("ui", {}))
        self.params.update(d.get("params", {}))
        if "outputs" in d:
            self.outputs = d["outputs"]
        return self

    def effective_roi(self, ctx):
        """(roi, anchor_line, error): the region this tool really runs on this cycle."""
        x, y, w, h = self.roi
        ang = float(self.angle)
        a = self.anchor
        ref = a.get("ref", "")
        if not ref or ref == self.name:
            return (x, y, w, h, ang), None, None
        rr = ctx.result(ref)
        pt = tool_point(rr, a.get("point", "Midpoint")) if (rr.valid and not rr.skipped) else None
        if pt is None:
            return None, None, f"Anchor '{ref}' unavailable"
        dx, dy = a.get("dx", 0.0), a.get("dy", 0.0)
        if a.get("inherit") and ("line" in rr.geom or "pose_angle" in rr.geom):
            la = (_line_angle(rr.geom["line"]) + 90) % 180 - 90 if "line" in rr.geom else float(rr.geom["pose_angle"])
            c, s_ = math.cos(math.radians(la)), math.sin(math.radians(la))
            dx, dy = c * dx - s_ * dy, s_ * dx + c * dy
            ang += la
        cx, cy = pt[0] + dx, pt[1] + dy
        return (cx - w / 2, cy - h / 2, w, h, ang), (pt, (cx, cy)), None

    def _run_on_region(self, ctx):
        if not self.NEEDS_ROI:
            return self.run(ctx)
        eff, aline, err = self.effective_roi(ctx)
        if err:
            return Result(False, msg=err)
        x, y, w, h, ang = eff
        saved = self.roi
        try:
            if abs(ang) < 0.01:
                self.roi = [x, y, w, h]
                r = self.run(ctx)
            else:
                sub, mapper = _rot_ctx(ctx, x, y, w, h, ang)
                self.roi = [0, 0, sub.W, sub.H]
                r = self.run(sub)
                _map_result(r, mapper)
        finally:
            self.roi = saved
        r.eff_roi, r.anchor_line = eff, aline
        return r

    def execute(self, ctx):
        if not self.enabled:
            return Result(True, msg="Disabled", skipped=True)
        try:
            r = self._run_on_region(ctx)
        except Exception as e:                      # a tool must never crash the cycle
            r = Result(False, msg=f"Error: {e}")
        r.valid = r.ok                  # measurement exists; tolerance below may still fail the tool
        if r.ok:
            for o in self.outputs:
                v = r.values.get(o["key"])
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    lo, hi = o.get("min"), o.get("max")
                    if (lo is not None and v < lo) or (hi is not None and v > hi):
                        side = "Out of Range" if o.get("unit") == "°" else ("Low" if (lo is not None and v < lo) else "High")
                        r.ok, r.msg = False, f"{o['label']} {side}"
                        break
        return r

    def run(self, ctx):
        raise NotImplementedError


def _out(key, label, unit="", show=False, fmt="%.2f", mn=None, mx=None):
    return dict(key=key, label=label, unit=unit, show=show, fmt=fmt, min=mn, max=mx)


EDGE_PARAMS = [
    P("polarity", "Edge Polarity", "combo", "Dark to Light", POLS),
    P("threshold", "Threshold", "threshold", 120),
    P("smoothing", "Smoothing", "slider", 3, (0, 20)),
    P("edge_width", "Edge Width (px)", "slider", 5, (1, 30)),
    P("mode", "Measurement Mode", "combo", "Single Edge", MODES),
    P("direction", "Scan Direction", "combo", "Bottom to Top", DIRS),
    P("scan_step", "Scan Line Spacing (px)", "int", 4, (1, 200), adv=True),
    P("min_points", "Min Edge Points", "int", 5, (2, 1000), adv=True),
]


# ------------------------------------------------------------- edge tools
class LineEdge(Tool):
    TYPE, LABEL, GEOM, HAS_PROFILE = "line_edge", "Line Edge", True, True
    PARAMS = EDGE_PARAMS
    OUTPUTS = [_out("angle", "Edge Angle", "°"), _out("position", "Edge Position", "px"),
               _out("rms", "Edge Straightness", "px")]
    DEFAULT_ROI = (700, 470, 550, 230)

    def run(self, ctx):
        p = self.params
        x0, y0, w, h, crop = ctx.crop(self.roi)
        d = p["direction"]
        a = _smooth(_orient(crop, d), p["smoothing"])
        prof = a.mean(axis=1)
        r = Result(thumb=np.clip(a, 0, 255).astype(np.uint8))
        pts = []
        for c in range(0, a.shape[1], max(1, int(p["scan_step"]))):
            cr = _cross(a[:, c], p["threshold"], p["polarity"], p["edge_width"])
            if cr:
                pts.append((_pick(cr, p["mode"]), c))
        r.profile = dict(data=prof, thr=p["threshold"], edge=None)
        if len(pts) < max(3, int(p["min_points"])):
            r.ok, r.msg = False, "Edge not found"
            return r
        ss = np.array([e[0][0] for e in pts])
        img = np.array([_to_img(d, x0, y0, w, h, e[0][0], e[1]) for e in pts], np.float32)
        vx, vy, cx, cy = [float(v) for v in cv2.fitLine(img, cv2.DIST_HUBER, 0, 0.01, 0.01).flatten()]
        vert_scan = d in ("Top to Bottom", "Bottom to Top")
        if vert_scan:
            if vx < 0:
                vx, vy = -vx, -vy
            ang = math.degrees(math.atan2(vy, vx))
            ends = [(float(x), cy + (x - cx) * vy / (vx + 1e-12)) for x in (x0, x0 + w - 1)]
            pos = float(img[:, 1].mean())
        else:
            if vy < 0:
                vx, vy = -vx, -vy
            ang = math.degrees(math.atan2(vx, vy))
            ends = [(cx + (y - cy) * vx / (vy + 1e-12), float(y)) for y in (y0, y0 + h - 1)]
            pos = float(img[:, 0].mean())
        rms = float(np.sqrt(np.mean(((img[:, 0] - cx) * vy - (img[:, 1] - cy) * vx) ** 2)))
        r.profile["edge"] = float(ss.mean())
        r.values = dict(angle=ang, position=pos, rms=rms, points=len(pts))
        r.geom = dict(line=(ends[0], ends[1]), point=(cx, cy))
        r.overlay = [("line", ends[0], ends[1]), ("points", [tuple(q) for q in img[::max(1, len(img) // 10)]])]
        return r


class RectangleEdge(Tool):
    TYPE, LABEL, GEOM = "rect_edge", "Rectangle Edge", True
    PARAMS = [P("polarity", "Object", "combo", "Bright", ["Bright", "Dark"]),
              P("threshold", "Threshold", "threshold", 120),
              P("min_area", "Min Area (px²)", "int", 2000, (1, 10 ** 8), adv=True)]
    OUTPUTS = [_out("width", "Rect Width", "px"), _out("height", "Rect Height", "px"),
               _out("angle", "Rect Angle", "°")]
    DEFAULT_ROI = (500, 200, 900, 450)

    def run(self, ctx):
        p = self.params
        x0, y0, w, h, crop = ctx.crop(self.roi)
        mode = cv2.THRESH_BINARY if p["polarity"] == "Bright" else cv2.THRESH_BINARY_INV
        _, bw = cv2.threshold(crop, p["threshold"], 255, mode)
        cs, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cs = [c for c in cs if cv2.contourArea(c) >= p["min_area"]]
        if not cs:
            return Result(False, msg="Rectangle not found")
        c = max(cs, key=cv2.contourArea)
        (cx, cy), (rw, rh), ang = cv2.minAreaRect(c)
        box = cv2.boxPoints(((cx, cy), (rw, rh), ang)) + np.array([x0, y0])
        if rw < rh:
            rw, rh, ang = rh, rw, ang + 90
        ang = (ang + 90) % 180 - 90
        r = Result(values=dict(width=rw, height=rh, angle=ang, cx=cx + x0, cy=cy + y0))
        r.geom = dict(point=(cx + x0, cy + y0))
        r.overlay = [("poly", [tuple(b) for b in box], True), ("points", [(cx + x0, cy + y0)])]
        return r


class CircleEdge(Tool):
    TYPE, LABEL, GEOM = "circle_edge", "Circle Edge", True
    PARAMS = [P("polarity", "Edge Polarity", "combo", "Dark to Light", POLS),
              P("threshold", "Threshold", "threshold", 120),
              P("smoothing", "Smoothing", "slider", 2, (0, 20)),
              P("direction", "Scan Direction", "combo", "Inside to Outside", ["Inside to Outside", "Outside to Inside"]),
              P("rays", "Number of Rays", "int", 90, (8, 720), adv=True)]
    OUTPUTS = [_out("radius", "Circle Radius", "px"), _out("rms", "Circle Roundness", "px")]
    DEFAULT_ROI = (760, 300, 400, 400)

    def run(self, ctx):
        p = self.params
        x0, y0, w, h, _ = ctx.crop(self.roi)
        cx, cy, R = x0 + w / 2, y0 + h / 2, min(w, h) / 2
        n = int(p["rays"])
        ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
        rs = np.arange(0, R, 1.0)
        mx = (cx + np.outer(np.cos(ang), rs)).astype(np.float32)
        my = (cy + np.outer(np.sin(ang), rs)).astype(np.float32)
        samp = cv2.remap(ctx.gray.astype(np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        a = np.ascontiguousarray(samp.T)
        inward = p["direction"] == "Outside to Inside"
        if inward:
            a = np.ascontiguousarray(a[::-1])
        a = _smooth(a, p["smoothing"])
        pts = []
        for k in range(n):
            cr = _cross(a[:, k], p["threshold"], p["polarity"])
            if cr:
                s = cr[0][0]
                rad = (len(rs) - 1 - s) if inward else s
                pts.append((cx + rad * math.cos(ang[k]), cy + rad * math.sin(ang[k])))
        if len(pts) < 8:
            return Result(False, msg="Circle edge not found")
        pts = np.array(pts)
        for _ in range(2):
            ccx, ccy, rr = _fit_circle(pts)
            res = np.abs(np.hypot(pts[:, 0] - ccx, pts[:, 1] - ccy) - rr)
            keep = res <= max(2.0, 2.5 * np.median(res))
            if keep.sum() >= 8:
                pts = pts[keep]
        ccx, ccy, rr = _fit_circle(pts)
        rms = float(np.sqrt(np.mean((np.hypot(pts[:, 0] - ccx, pts[:, 1] - ccy) - rr) ** 2)))
        r = Result(values=dict(cx=ccx, cy=ccy, radius=rr, rms=rms))
        r.geom = dict(circle=(ccx, ccy, rr), point=(ccx, ccy))
        r.overlay = [("circle", ccx, ccy, rr), ("points", [(ccx, ccy)])]
        return r


class _PairBase(Tool):
    """Shared scan logic for Edge Pair / Caliper / Gap-Width."""
    INVERT = False

    def _pairs(self, ctx, average):
        p = self.params
        x0, y0, w, h, crop = ctx.crop(self.roi)
        d = p["direction"]
        a = _smooth(_orient(crop, d), p["smoothing"])
        first = p["polarity"]
        if self.INVERT:
            first = "Light to Dark" if first == "Dark to Light" else "Dark to Light"
        sign1 = 1 if first == "Dark to Light" else -1
        cols = [a.mean(axis=1)] if average else [a[:, c] for c in range(0, a.shape[1], max(1, int(p["scan_step"])))]
        idx = [0] if average else list(range(0, a.shape[1], max(1, int(p["scan_step"]))))
        found = []
        for c, col in zip(idx, cols):
            cr = _cross(col, p["threshold"], "Any", p["edge_width"])
            for i, e in enumerate(cr):
                if e[2] == sign1:
                    nxt = [q for q in cr[i + 1:] if q[2] == -sign1]
                    if nxt:
                        found.append((e[0], nxt[0][0], c))
                    break
        return x0, y0, w, h, d, a, found


class EdgePair(_PairBase):
    TYPE, LABEL, GEOM, HAS_PROFILE = "edge_pair", "Edge Pair", True, True
    PARAMS = [P("polarity", "First Edge", "combo", "Dark to Light", ["Dark to Light", "Light to Dark"]),
              P("threshold", "Threshold", "threshold", 120),
              P("smoothing", "Smoothing", "slider", 2, (0, 20)),
              P("edge_width", "Edge Width (px)", "slider", 5, (1, 30)),
              P("direction", "Scan Direction", "combo", "Left to Right", DIRS)]
    OUTPUTS = [_out("width_mm", "Pair Width", "mm"), _out("width_px", "Pair Width", "px"),
               _out("center", "Pair Center", "px")]
    DEFAULT_ROI = (380, 300, 1120, 120)

    def run(self, ctx):
        x0, y0, w, h, d, a, found = self._pairs(ctx, True)
        r = Result(thumb=np.clip(a, 0, 255).astype(np.uint8))
        r.profile = dict(data=a.mean(axis=1), thr=self.params["threshold"], edge=None)
        if not found:
            r.ok, r.msg = False, "Edge pair not found"
            return r
        s1, s2, _ = found[0]
        r.profile["edge"] = s1
        ncol = a.shape[1]
        l1 = (_to_img(d, x0, y0, w, h, s1, 0), _to_img(d, x0, y0, w, h, s1, ncol - 1))
        l2 = (_to_img(d, x0, y0, w, h, s2, 0), _to_img(d, x0, y0, w, h, s2, ncol - 1))
        wpx = abs(s2 - s1)
        mid = _to_img(d, x0, y0, w, h, (s1 + s2) / 2, ncol / 2)
        r.values = dict(width_px=wpx, width_mm=wpx * ctx.mm, center=(s1 + s2) / 2)
        r.geom = dict(line=l1, line2=l2, point=mid)
        r.overlay = [("line", *l1), ("line", *l2)]
        return r


class Caliper(_PairBase):
    TYPE, LABEL, GEOM = "caliper", "Caliper", True
    PARAMS = [P("polarity", "First Edge", "combo", "Dark to Light", ["Dark to Light", "Light to Dark"]),
              P("threshold", "Threshold", "threshold", 110),
              P("smoothing", "Smoothing", "slider", 2, (0, 20)),
              P("edge_width", "Edge Width (px)", "slider", 5, (1, 30)),
              P("direction", "Scan Direction", "combo", "Left to Right", DIRS),
              P("scan_step", "Caliper Spacing (px)", "int", 6, (1, 200), adv=True)]
    OUTPUTS = [_out("width_mm", "Cap Width", "mm", False, "%.2f", 8.4, 9.6), _out("width_px", "Width", "px"),
               _out("min_mm", "Min Width", "mm"), _out("max_mm", "Max Width", "mm")]
    DEFAULT_ROI = (380, 300, 1120, 60)

    def run(self, ctx):
        x0, y0, w, h, d, a, found = self._pairs(ctx, False)
        if len(found) < 2:
            return Result(False, msg="Width not found")
        wd = np.array([abs(f[1] - f[0]) for f in found])
        mm = wd * ctx.mm
        e1 = [_to_img(d, x0, y0, w, h, f[0], f[2]) for f in found]
        e2 = [_to_img(d, x0, y0, w, h, f[1], f[2]) for f in found]
        r = Result(values=dict(width_px=float(wd.mean()), width_mm=float(mm.mean()),
                               min_mm=float(mm.min()), max_mm=float(mm.max()), n=len(found)))
        r.geom = dict(line=(e1[0], e1[-1]), line2=(e2[0], e2[-1]),
                      point=((e1[0][0] + e2[-1][0]) / 2, (e1[0][1] + e2[-1][1]) / 2))
        r.overlay = [("line", e1[0], e1[-1]), ("line", e2[0], e2[-1]), ("points", e1[::4] + e2[::4])]
        return r


class GapWidth(Caliper):
    TYPE, LABEL = "gap_width", "Gap / Width"
    INVERT = True
    OUTPUTS = [_out("width_mm", "Gap", "mm", False, "%.2f"), _out("width_px", "Gap", "px"),
               _out("min_mm", "Min Gap", "mm"), _out("max_mm", "Max Gap", "mm")]
    DEFAULT_ROI = (700, 620, 550, 60)


# ----------------------------------------------------------- blob / feature
class Blob(Tool):
    TYPE, LABEL, GEOM = "blob", "Blob", True
    PARAMS = [P("polarity", "Objects", "combo", "Bright", ["Bright", "Dark"]),
              P("thr_mode", "Threshold Mode", "combo", "Manual", ["Manual", "Otsu"]),
              P("threshold", "Threshold", "threshold", 120),
              P("min_area", "Min Area (px²)", "int", 20000, (1, 10 ** 8)),
              P("max_area", "Max Area (px²)", "int", 10 ** 7, (1, 10 ** 9)),
              P("min_count", "Min Blob Count", "int", 1, (0, 1000))]
    OUTPUTS = [_out("present", "Present", "", False, "%s"), _out("count", "Blob Count", "", False, "%d"),
               _out("area", "Largest Blob Area", "px²", False, "%.0f")]
    DEFAULT_ROI = (560, 150, 800, 420)

    def run(self, ctx):
        p = self.params
        x0, y0, w, h, crop = ctx.crop(self.roi)
        t = cv2.THRESH_BINARY if p["polarity"] == "Bright" else cv2.THRESH_BINARY_INV
        if p["thr_mode"] == "Otsu":
            t |= cv2.THRESH_OTSU
        _, bw = cv2.threshold(crop, p["threshold"], 255, t)
        n, lab, st, cen = cv2.connectedComponentsWithStats(bw)
        keep = [i for i in range(1, n) if p["min_area"] <= st[i, cv2.CC_STAT_AREA] <= p["max_area"]]
        present = len(keep) >= max(1, p["min_count"])
        r = Result(ok=present, msg="" if present else "No blob found")
        big = max(keep, key=lambda i: st[i, cv2.CC_STAT_AREA]) if keep else None
        r.values = dict(present="Yes" if present else "No", count=len(keep),
                        area=float(st[big, cv2.CC_STAT_AREA]) if big else 0.0)
        if big:
            cx, cy = cen[big][0] + x0, cen[big][1] + y0
            r.geom = dict(point=(cx, cy))
            m = np.isin(lab, keep).astype(np.uint8)
            cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for c in cs[:8]:
                pts = cv2.approxPolyDP(c, 3, True)[:, 0, :] + np.array([x0, y0])
                r.overlay.append(("poly", [tuple(q) for q in pts], True))
            r.overlay.append(("points", [(cx, cy)]))
        return r


class Contour(Tool):
    TYPE, LABEL = "contour", "Contour"
    PARAMS = [P("lo", "Canny Low", "slider", 50, (1, 255)), P("hi", "Canny High", "slider", 150, (1, 255)),
              P("smoothing", "Smoothing", "slider", 2, (0, 10)),
              P("min_len", "Min Contour Length (px)", "int", 100, (1, 10 ** 6)),
              P("min_count", "Min Contour Count", "int", 1, (0, 1000))]
    OUTPUTS = [_out("count", "Contour Count", "", False, "%d"), _out("longest", "Longest Contour", "px", False, "%.0f")]
    DEFAULT_ROI = (560, 150, 800, 450)

    def run(self, ctx):
        p = self.params
        x0, y0, w, h, crop = ctx.crop(self.roi)
        g = cv2.GaussianBlur(crop, (0, 0), max(0.1, p["smoothing"])) if p["smoothing"] else crop
        ed = cv2.Canny(g, p["lo"], p["hi"])
        cs, _ = cv2.findContours(ed, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        cs = [c for c in cs if cv2.arcLength(c, False) >= p["min_len"]]
        r = Result(ok=len(cs) >= p["min_count"], msg="" if len(cs) >= p["min_count"] else "Too few contours")
        r.values = dict(count=len(cs), longest=max((cv2.arcLength(c, False) for c in cs), default=0.0))
        for c in sorted(cs, key=lambda c: -len(c))[:12]:
            pts = cv2.approxPolyDP(c, 2, False)[:, 0, :] + np.array([x0, y0])
            r.overlay.append(("poly", [tuple(q) for q in pts], False))
        return r


class Corner(Tool):
    TYPE, LABEL, GEOM = "corner", "Corner", True
    PARAMS = [P("max_corners", "Max Corners", "int", 10, (1, 500)),
              P("quality", "Quality", "float", 0.1, (0.001, 1.0)),
              P("min_dist", "Min Distance (px)", "int", 20, (1, 1000))]
    OUTPUTS = [_out("count", "Corner Count", "", False, "%d"), _out("x", "Corner X", "px"), _out("y", "Corner Y", "px")]
    DEFAULT_ROI = (440, 180, 300, 300)

    def run(self, ctx):
        p = self.params
        x0, y0, w, h, crop = ctx.crop(self.roi)
        c = cv2.goodFeaturesToTrack(crop, int(p["max_corners"]), float(p["quality"]), int(p["min_dist"]))
        if c is None:
            return Result(False, msg="No corners found")
        pts = [(float(q[0][0] + x0), float(q[0][1] + y0)) for q in c]
        r = Result(values=dict(count=len(pts), x=pts[0][0], y=pts[0][1]))
        r.geom = dict(point=pts[0])
        r.overlay = [("points", pts)]
        return r


class LineFit(Tool):
    TYPE, LABEL, GEOM = "line_fit", "Line Fit", True
    PARAMS = [P("lo", "Canny Low", "slider", 50, (1, 255)), P("hi", "Canny High", "slider", 150, (1, 255)),
              P("smoothing", "Smoothing", "slider", 2, (0, 10)),
              P("min_points", "Min Edge Points", "int", 30, (2, 100000), adv=True)]
    OUTPUTS = [_out("angle", "Fit Angle", "°"), _out("rms", "Fit Residual", "px")]
    DEFAULT_ROI = (700, 560, 550, 120)

    def run(self, ctx):
        p = self.params
        x0, y0, w, h, crop = ctx.crop(self.roi)
        g = cv2.GaussianBlur(crop, (0, 0), max(0.1, p["smoothing"])) if p["smoothing"] else crop
        ys, xs = np.nonzero(cv2.Canny(g, p["lo"], p["hi"]))
        if len(xs) < p["min_points"]:
            return Result(False, msg="Not enough edge points")
        pts = np.c_[xs + x0, ys + y0].astype(np.float32)
        vx, vy, cx, cy = [float(v) for v in cv2.fitLine(pts, cv2.DIST_HUBER, 0, 0.01, 0.01).flatten()]
        if vx < 0:
            vx, vy = -vx, -vy
        t = max(w, h)
        ends = ((cx - vx * t, cy - vy * t), (cx + vx * t, cy + vy * t))
        rms = float(np.sqrt(np.mean(((pts[:, 0] - cx) * vy - (pts[:, 1] - cy) * vx) ** 2)))
        r = Result(values=dict(angle=math.degrees(math.atan2(vy, vx)), rms=rms, n=len(xs)))
        # clip drawn line to ROI
        r.geom = dict(line=ends, point=(cx, cy))
        ok, a1, b1 = cv2.clipLine((x0, y0, w, h), (int(ends[0][0]), int(ends[0][1])), (int(ends[1][0]), int(ends[1][1])))
        r.overlay = [("line", a1, b1)] if ok else []
        return r


class CircleFit(Tool):
    TYPE, LABEL, GEOM = "circle_fit", "Circle Fit", True
    PARAMS = [P("min_r", "Min Radius (px)", "int", 40, (1, 5000)), P("max_r", "Max Radius (px)", "int", 300, (2, 5000)),
              P("sensitivity", "Sensitivity", "slider", 40, (5, 200)),
              P("smoothing", "Smoothing", "slider", 2, (0, 10))]
    OUTPUTS = [_out("radius", "Circle Radius", "px"), _out("cx", "Center X", "px"), _out("cy", "Center Y", "px")]
    DEFAULT_ROI = (760, 300, 400, 400)

    def run(self, ctx):
        p = self.params
        x0, y0, w, h, crop = ctx.crop(self.roi)
        g = cv2.GaussianBlur(crop, (0, 0), max(0.1, p["smoothing"])) if p["smoothing"] else crop
        c = cv2.HoughCircles(g, cv2.HOUGH_GRADIENT, 1.2, max(10, min(w, h) // 4), param1=150,
                             param2=int(p["sensitivity"]), minRadius=int(p["min_r"]), maxRadius=int(p["max_r"]))
        if c is None:
            return Result(False, msg="Circle not found")
        cx, cy, rr = [float(v) for v in c[0][0]]
        r = Result(values=dict(cx=cx + x0, cy=cy + y0, radius=rr))
        r.geom = dict(circle=(cx + x0, cy + y0, rr), point=(cx + x0, cy + y0))
        r.overlay = [("circle", cx + x0, cy + y0, rr), ("points", [(cx + x0, cy + y0)])]
        return r


class _Match(Tool):
    """Find a learned model inside the search region (the tool's ROI).

    The model is a sub-rectangle of the region (Model X/Y/W/H, relative to the region's top-left) learned from the current
    image. It is learned automatically on the first run and whenever you press "Learn model". Pattern Match also searches
    rotated / scaled versions; Template Match is a plain normalised correlation."""
    LEARNS = True
    GEOM = True
    ANGLES = False
    LEARN_LABEL = "Learn model from current image"
    MODEL_PARAMS = [P("model_w", "Model Width px (0 = auto)", "int", 0, (0, 4000)),
                    P("model_h", "Model Height px (0 = auto)", "int", 0, (0, 4000)),
                    P("model_dx", "Model X offset in region", "int", 0, (0, 4000)),
                    P("model_dy", "Model Y offset in region", "int", 0, (0, 4000)),
                    P("show_model", "Show model box", "bool", True),
                    P("template_b64", "Template", "text", "", adv=True)]

    # -- model handling
    def _model_box(self, w, h):
        p = self.params
        mw, mh = int(p.get("model_w", 0)), int(p.get("model_h", 0))
        if mw <= 0 or mh <= 0:
            mw, mh = max(16, int(w * 0.4)), max(16, int(h * 0.4))
            dx, dy = (w - mw) // 2, (h - mh) // 2
        else:
            dx, dy = int(p.get("model_dx", 0)), int(p.get("model_dy", 0))
        mw, mh = min(mw, int(w)), min(mh, int(h))
        dx, dy = max(0, min(int(w) - mw, dx)), max(0, min(int(h) - mh, dy))
        return dx, dy, mw, mh

    def _learn_from(self, crop):
        h, w = crop.shape[:2]
        dx, dy, mw, mh = self._model_box(w, h)
        tpl = crop[dy:dy + mh, dx:dx + mw]
        p = self.params
        p["model_w"], p["model_h"], p["model_dx"], p["model_dy"] = mw, mh, dx, dy
        ok, buf = cv2.imencode(".png", tpl)
        p["template_b64"] = base64.b64encode(buf.tobytes()).decode()
        return tpl

    def learn(self, ctx):
        eff, _, err = self.effective_roi(ctx)
        if err:
            raise RuntimeError(err)
        x, y, w, h, ang = eff
        crop = ctx.crop([x, y, w, h])[4] if abs(ang) < 0.01 else _rot_ctx(ctx, x, y, w, h, ang)[0].gray
        tpl = self._learn_from(crop)
        if float(tpl.std()) < 2.0:
            raise RuntimeError("The model area has no contrast (flat colour). Move / resize the model box (Model X/Y/W/H "
                               "on the Region tab) over something with edges, then learn again.")

    # -- search
    @staticmethod
    def _match_once(crop, tpl, ang, s, down):
        t = tpl
        if s != 1.0:
            t = cv2.resize(t, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
        if ang:
            M = cv2.getRotationMatrix2D((t.shape[1] / 2, t.shape[0] / 2), ang, 1)
            t = cv2.warpAffine(t, M, (t.shape[1], t.shape[0]), borderMode=cv2.BORDER_REPLICATE)
        c = crop
        if down != 1.0:
            c = cv2.resize(c, None, fx=down, fy=down, interpolation=cv2.INTER_AREA)
            t = cv2.resize(t, None, fx=down, fy=down, interpolation=cv2.INTER_AREA)
        if t.shape[0] < 4 or t.shape[1] < 4 or t.shape[0] > c.shape[0] or t.shape[1] > c.shape[1]:
            return None
        res = cv2.matchTemplate(c, t, cv2.TM_CCOEFF_NORMED)
        res = np.nan_to_num(res, nan=-1.0, posinf=-1.0, neginf=-1.0)
        _, mx, _, loc = cv2.minMaxLoc(res)
        return float(mx), (loc[0] / down, loc[1] / down), (t.shape[1] / down, t.shape[0] / down)

    def run(self, ctx):
        p = self.params
        x0, y0, w, h, crop = ctx.crop(self.roi)
        auto = False
        if not p.get("template_b64"):
            tpl = self._learn_from(crop)                    # first run: learn the model from what is in the region now
            auto = True
        else:
            tpl = cv2.imdecode(np.frombuffer(base64.b64decode(p["template_b64"]), np.uint8), cv2.IMREAD_GRAYSCALE)
        if tpl is None or float(tpl.std()) < 2.0:
            return Result(False, msg="Model has no contrast - move the model box over an edge/feature and learn again")
        if tpl.shape[0] > crop.shape[0] or tpl.shape[1] > crop.shape[1]:
            return Result(False, msg="Search region is smaller than the model - enlarge the region")
        down = 0.5 if min(tpl.shape) >= 40 and self.ANGLES else 1.0
        best = None
        if self.ANGLES:
            rng, srng = float(p["angle_range"]), float(p["scale_range"]) / 100
            st = max(2.0, rng / 5) if rng > 0 else 1.0
            angs = [0.0] + [a for a in np.arange(-rng, rng + 0.01, st) if abs(a) > 1e-6] if rng > 0 else [0.0]
            scs = [1.0] + ([1 - srng, 1 + srng] if srng > 0 else [])
            for s_ in scs:
                for a in angs:
                    m = self._match_once(crop, tpl, a, s_, down)
                    if m and (best is None or m[0] > best[0]):
                        best = m + (a, s_)
            if best is not None and (rng > 0 or srng > 0):                       # refine around the best coarse pose
                a0, s0 = best[3], best[4]
                for a in (np.linspace(a0 - st, a0 + st, 7) if rng > 0 else [0.0]):
                    for s_ in (np.linspace(s0 - srng / 2, s0 + srng / 2, 3) if srng > 0 else [1.0]):
                        m = self._match_once(crop, tpl, float(a), float(s_), 1.0)
                        if m and m[0] >= best[0] - 1e-9:
                            best = m + (float(a), float(s_))
        else:
            m = self._match_once(crop, tpl, 0.0, 1.0, 1.0)
            if m:
                best = m + (0.0, 1.0)
        if best is None:
            return Result(False, msg="Search region is smaller than the model - enlarge the region")
        score, loc, (tw, th), ang, s_ = best
        ok = score * 100 >= p["min_score"]
        cx, cy = x0 + loc[0] + tw / 2, y0 + loc[1] + th / 2
        r = Result(ok=ok, msg="" if ok else f"Match score low ({score * 100:.0f}%)")
        r.values = dict(score=score * 100, x=cx, y=cy, angle=-ang, scale=s_ * 100)
        r.geom = dict(point=(cx, cy), pose_angle=-ang)
        a = math.radians(-ang)
        ca, sa = math.cos(a), math.sin(a)
        corners = [(cx + ca * u - sa * v, cy + sa * u + ca * v) for u, v in
                   ((-tw / 2, -th / 2), (tw / 2, -th / 2), (tw / 2, th / 2), (-tw / 2, th / 2))]
        r.overlay = [("poly", corners, True), ("points", [(cx, cy)])]
        if p.get("show_model", True):
            dx, dy, mw, mh = self._model_box(w, h)
            r.overlay.append(("dpoly", [(x0 + dx, y0 + dy), (x0 + dx + mw, y0 + dy), (x0 + dx + mw, y0 + dy + mh), (x0 + dx, y0 + dy + mh)], True))
        if auto:
            r.msg = r.msg or ""
            r.values["learned"] = "auto"
        return r


MATCH_OUT = [_out("score", "Match Score", "%", False, "%.1f"), _out("x", "Match X", "px"), _out("y", "Match Y", "px"),
             _out("angle", "Match Angle", "°", False, "%.1f"), _out("scale", "Match Scale", "%", False, "%.0f")]


class PatternMatch(_Match):
    TYPE, LABEL, ANGLES = "pattern_match", "Pattern Match", True
    PARAMS = [P("min_score", "Min Score (%)", "slider", 70, (1, 100)),
              P("angle_range", "Angle Range (±°)", "slider", 10, (0, 45)),
              P("scale_range", "Scale Range (±%)", "slider", 10, (0, 30))] + _Match.MODEL_PARAMS
    OUTPUTS = MATCH_OUT
    DEFAULT_ROI = (440, 180, 600, 400)


class TemplateMatch(_Match):
    TYPE, LABEL = "template_match", "Template Match"
    PARAMS = [P("min_score", "Min Score (%)", "slider", 80, (1, 100))] + _Match.MODEL_PARAMS
    OUTPUTS = MATCH_OUT
    DEFAULT_ROI = (440, 180, 600, 400)


# ------------------------------------------------------------- measurement
ANGLE_TYPES = ["Acute (0-90)", "Open (0-180)", "Signed (-90..90)"]


def _endpoint(ctx, p, s, force_mid=False):
    """Endpoint 'a'/'b' of a Distance / Line: a point on a tool (midpoint, start, end, centre) or a free point."""
    ref = p.get("ref_" + s, "")
    if ref:
        r = ctx.result(ref)
        if not r.valid or r.skipped:
            return None
        return tool_point(r, "Midpoint" if force_mid else p.get("point_" + s, "Midpoint"))
    return (float(p.get("x" + s, 0.0)), float(p.get("y" + s, 0.0)))


def _line_intersect(A, B):
    (x1, y1), (x2, y2), (x3, y3), (x4, y4) = A[0], A[1], B[0], B[1]
    den = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(den) < 1e-9:
        return None
    px = ((x1 * y2 - y1 * x2) * (x3 - x4) - (x1 - x2) * (x3 * y4 - y3 * x4)) / den
    py = ((x1 * y2 - y1 * x2) * (y3 - y4) - (y1 - y2) * (x3 * y4 - y3 * x4)) / den
    return (px, py)


def _dist_params(mode):
    free = dict(adv=True)
    return [P("ref_a", "Reference A", "tool", ""), P("point_a", "Point on A", "combo", "Midpoint", POINTS),
            P("ref_b", "Reference B", "tool", ""), P("point_b", "Point on B", "combo", "Midpoint", POINTS),
            P("mode", "Mode", "combo", mode, ["Auto", "Point to Point", "Midpoint to Midpoint", "Angle"]),
            P("angle_type", "Angle Type", "combo", "Acute (0-90)", ANGLE_TYPES),
            P("xa", "Free Point A - X", "float", 0.0, (-1e6, 1e6), **free), P("ya", "Free Point A - Y", "float", 0.0, (-1e6, 1e6), **free),
            P("xb", "Free Point B - X", "float", 0.0, (-1e6, 1e6), **free), P("yb", "Free Point B - Y", "float", 0.0, (-1e6, 1e6), **free),
            P("dim_offset", "Dimension Line Offset px (drag the line)", "float", 0.0, (-1e5, 1e5), **free),
            P("arc_radius", "Angle Arc Radius px (0 = auto, drag the arc)", "float", 0.0, (0, 1e5), **free)]


class Distance(Tool):
    """Distance between two points / lines, or the angle between two lines.

    Endpoints are draggable on the image and snap to tool midpoints / ends / centres (Point to Point)."""
    TYPE, LABEL, NEEDS_ROI = "distance", "Distance", False
    PARAMS = _dist_params("Auto")
    OUTPUTS = [_out("distance_mm", "Distance", "mm", False), _out("distance_px", "Distance", "px"),
               _out("angle", "Angle", "°")]

    def run(self, ctx):
        p = self.params
        mode = p["mode"]
        if mode == "Angle":
            return self._angle(ctx)
        bound = (bool(p["ref_a"]), bool(p["ref_b"]))
        if mode in ("Point to Point", "Midpoint to Midpoint"):
            a = _endpoint(ctx, p, "a", mode == "Midpoint to Midpoint")
            f = _endpoint(ctx, p, "b", mode == "Midpoint to Midpoint")
            if a is None or f is None:
                return Result(False, msg="Endpoint tool not available")
            d = _dist(a, f)
            ang = math.degrees(math.atan2(f[1] - a[1], f[0] - a[0]))
        else:
            ra, rb = ctx.result(p["ref_a"]), ctx.result(p["ref_b"])
            if not (ra.valid and rb.valid) or ra.skipped or rb.skipped:
                return Result(False, msg="Reference tool not available")
            ga, gb = ra.geom, rb.geom
            bound = (True, True)
            if "line" in ga and "line" in gb:
                A, B = ga["line"], gb["line"]
                mid = ((A[0][0] + A[1][0]) / 2, (A[0][1] + A[1][1]) / 2)
                d = _dist(mid, _foot(mid, B))
                ang = (_line_angle(A) - _line_angle(B) + 90) % 180 - 90
                a = (A[0][0] + 0.88 * (A[1][0] - A[0][0]), A[0][1] + 0.88 * (A[1][1] - A[0][1]))
                f = _foot(a, B)
            elif "point" in ga and "line" in gb:
                a = ga["point"]
                f = _foot(a, gb["line"])
                d, ang = _dist(a, f), 0.0
            elif "point" in ga and "point" in gb:
                a, f = ga["point"], gb["point"]
                d = _dist(a, f)
                ang = math.degrees(math.atan2(f[1] - a[1], f[0] - a[0]))
            else:
                return Result(False, msg="References have no geometry")
        mm = d * ctx.mm
        r = Result(values=dict(distance_mm=mm, distance_px=d, angle=ang))
        r.geom = dict(point=f)
        free_both = mode == "Point to Point" and not (bound[0] or bound[1])
        r.overlay = [("dim", a, f, f"{self.name}\n{mm:.2f} mm", float(p.get("dim_offset", 0.0)), free_both),
                     ("handles", a, f, bound[0], bound[1])]
        return r

    def _angle(self, ctx):
        p = self.params
        ra, rb = ctx.result(p["ref_a"]), ctx.result(p["ref_b"])
        if not (ra.valid and rb.valid) or ra.skipped or rb.skipped:
            return Result(False, msg="Reference tool not available")
        if "line" not in ra.geom or "line" not in rb.geom:
            return Result(False, msg="Angle needs two lines (Line Edge, Line Fit, Line...)")
        A, B = ra.geom["line"], rb.geom["line"]
        signed = (_line_angle(A) - _line_angle(B) + 90) % 180 - 90
        mid = lambda L: ((L[0][0] + L[1][0]) / 2, (L[0][1] + L[1][1]) / 2)
        ma, mb = mid(A), mid(B)
        X = _line_intersect(A, B)
        overlay, acute = [], abs(signed)
        value = {"Acute (0-90)": acute, "Signed (-90..90)": signed}.get(p["angle_type"])
        if X is None:                                            # parallel lines
            value = 0.0 if value is None else value
            lx, ly = (ma[0] + mb[0]) / 2, (ma[1] + mb[1]) / 2
            overlay.append(("label", lx, ly, f"{self.name}\n{value:.2f}° (parallel)"))
        else:
            ua = (ma[0] - X[0], ma[1] - X[1])
            ub = (mb[0] - X[0], mb[1] - X[1])
            na, nb = math.hypot(*ua) or 1.0, math.hypot(*ub) or 1.0
            ua, ub = (ua[0] / na, ua[1] / na), (ub[0] / nb, ub[1] / nb)
            wedge = math.degrees(math.acos(max(-1.0, min(1.0, ua[0] * ub[0] + ua[1] * ub[1]))))
            if (p["angle_type"] != "Open (0-180)") and wedge > 90:
                ub, wedge = (-ub[0], -ub[1]), 180 - wedge
            value = wedge if value is None else value
            far = not (-0.3 * ctx.W <= X[0] <= 1.3 * ctx.W and -0.3 * ctx.H <= X[1] <= 1.3 * ctx.H)
            if far:                                              # lines meet far outside the image: label between them
                lx, ly = (ma[0] + mb[0]) / 2, (ma[1] + mb[1]) / 2
                overlay.append(("label", lx, ly, f"{self.name}\n{value:.2f}°"))
                X = None
            else:
                cross = ua[0] * ub[1] - ua[1] * ub[0]
                a0 = math.degrees(math.atan2(ua[1], ua[0]))
                rad = float(p.get("arc_radius", 0.0)) or max(30.0, min(150.0, 0.3 * min(na, nb)))
                overlay.append(("arc", X[0], X[1], rad, a0, math.copysign(wedge, cross)))
                for L, m_ in ((A, ma), (B, mb)):                  # dashed extensions to the intersection
                    near = min(L, key=lambda q: _dist(q, X))
                    if _dist(near, X) > 3:
                        overlay.append(("dline", near, X))
                bx, by = ua[0] + ub[0], ua[1] + ub[1]
                bn = math.hypot(bx, by)
                bx, by = (bx / bn, by / bn) if bn > 1e-6 else (-ua[1], ua[0])
                overlay.append(("label", X[0] + bx * (rad + 12), X[1] + by * (rad + 12), f"{self.name}\n{value:.2f}°"))
                overlay.append(("points", [X]))
        r = Result(values=dict(angle=value, angle_signed=signed, angle_acute=acute))
        r.geom = dict(point=X if X is not None else mid(A))
        r.overlay = overlay
        return r


class Angle(Distance):
    TYPE, LABEL = "angle", "Angle"
    PARAMS = _dist_params("Angle")
    OUTPUTS = [_out("angle", "Angle", "°", False), _out("distance_mm", "Distance", "mm")]


# ---------------------------------------------------------------- geometry
class Midpoint(Tool):
    TYPE, LABEL, NEEDS_ROI, GEOM = "midpoint", "Midpoint", False, True
    PARAMS = [P("ref_a", "Point A", "tool", ""), P("ref_b", "Point B", "tool", "")]
    OUTPUTS = [_out("x", "Midpoint X", "px"), _out("y", "Midpoint Y", "px")]

    def run(self, ctx):
        ra, rb = ctx.result(self.params["ref_a"]), ctx.result(self.params["ref_b"])
        a = tool_point(ra, "Midpoint") if ra.valid else None
        b = tool_point(rb, "Midpoint") if rb.valid else None
        if a is None or b is None:
            return Result(False, msg="Reference points not available")
        m = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        r = Result(values=dict(x=m[0], y=m[1]), geom=dict(point=m))
        r.overlay = [("line", a, b), ("points", [m])]
        return r


class ConnectorLine(Tool):
    """A line between two points. Each end is either free or attached to a point of another tool
    (midpoint / start / end / centre). Drag the end handles on the image: they snap to those points."""
    TYPE, LABEL, NEEDS_ROI, GEOM = "connector", "Line (Points)", False, True
    PARAMS = [P("ref_a", "Start - Tool", "tool", ""), P("point_a", "Start - Point", "combo", "Midpoint", POINTS),
              P("ref_b", "End - Tool", "tool", ""), P("point_b", "End - Point", "combo", "Midpoint", POINTS),
              P("xa", "Free Start - X", "float", 100.0, (-1e6, 1e6), adv=True), P("ya", "Free Start - Y", "float", 100.0, (-1e6, 1e6), adv=True),
              P("xb", "Free End - X", "float", 300.0, (-1e6, 1e6), adv=True), P("yb", "Free End - Y", "float", 100.0, (-1e6, 1e6), adv=True)]
    OUTPUTS = [_out("length_mm", "Line Length", "mm"), _out("length_px", "Line Length", "px"),
               _out("angle", "Line Angle", "°")]

    def run(self, ctx):
        p = self.params
        a, b = _endpoint(ctx, p, "a"), _endpoint(ctx, p, "b")
        if a is None or b is None:
            return Result(False, msg="Connected tool not available")
        d = _dist(a, b)
        ang = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))
        r = Result(values=dict(length_px=d, length_mm=d * ctx.mm, angle=ang))
        r.geom = dict(line=(a, b), point=((a[0] + b[0]) / 2, (a[1] + b[1]) / 2))
        r.overlay = [("line", a, b), ("handles", a, b, bool(p["ref_a"]), bool(p["ref_b"]))]
        return r


class Intersection(Tool):
    TYPE, LABEL, NEEDS_ROI, GEOM = "intersection", "Line Intersection", False, True
    PARAMS = [P("ref_a", "Line A", "tool", ""), P("ref_b", "Line B", "tool", "")]
    OUTPUTS = [_out("x", "Intersection X", "px"), _out("y", "Intersection Y", "px")]

    def run(self, ctx):
        ra, rb = ctx.result(self.params["ref_a"]), ctx.result(self.params["ref_b"])
        if not (ra.valid and rb.valid and "line" in ra.geom and "line" in rb.geom):
            return Result(False, msg="Reference lines not available")
        (x1, y1), (x2, y2) = ra.geom["line"]
        (x3, y3), (x4, y4) = rb.geom["line"]
        den = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
        if abs(den) < 1e-9:
            return Result(False, msg="Lines are parallel")
        px = ((x1 * y2 - y1 * x2) * (x3 - x4) - (x1 - x2) * (x3 * y4 - y3 * x4)) / den
        py = ((x1 * y2 - y1 * x2) * (y3 - y4) - (y1 - y2) * (x3 * y4 - y3 * x4)) / den
        r = Result(values=dict(x=px, y=py), geom=dict(point=(px, py)))
        r.overlay = [("points", [(px, py)])]
        return r


# ---------------------------------------------------------- classification
class ClassifyYolo(Tool):
    TYPE, LABEL = "classify_yolo", "Classify (YOLO)"
    PARAMS = [P("expected", "Expected Class (blank = any)", "text", "Blue"),
              P("model_path", "ONNX Model (YOLO-cls)", "file", "", adv=True),
              P("class_names", "Class Names (comma separated)", "text", "Blue,White,Red,Green", adv=True),
              P("input_size", "Model Input Size", "int", 224, (32, 2048), adv=True),
              P("min_conf", "Min Confidence (%)", "slider", 40, (0, 100), adv=True)]
    OUTPUTS = [_out("class", "Class", "", False, "%s"), _out("conf", "Confidence", "%", False, "%.0f")]
    DEFAULT_ROI = (640, 250, 600, 200)
    _nets = {}

    def _infer(self, crop):
        p = self.params
        path = p["model_path"]
        if path and os.path.isfile(path):
            net = self._nets.get(path) or cv2.dnn.readNetFromONNX(path)
            self._nets[path] = net
            sz = int(p["input_size"])
            blob = cv2.dnn.blobFromImage(crop, 1 / 255.0, (sz, sz), swapRB=True)
            net.setInput(blob)
            out = net.forward().flatten().astype(np.float64)
            e = np.exp(out - out.max())
            pr = e / e.sum()
            names = [n.strip() for n in p["class_names"].split(",")]
            i = int(pr.argmax())
            return (names[i] if i < len(names) else f"class{i}"), float(pr[i]), "ONNX"
        name, conf = _hsv_class(crop)
        return name, conf, "HSV fallback (no model loaded)"

    def run(self, ctx):
        x0, y0, w, h, _ = ctx.crop(self.roi)
        name, conf, engine = self._infer(ctx.bgr[y0:y0 + h, x0:x0 + w])
        exp = self.params["expected"].strip()
        ok = (not exp or exp.lower() == "any" or name.lower() == exp.lower()) and conf * 100 >= self.params["min_conf"]
        r = Result(ok=ok, msg="" if ok else "Wrong Type")
        r.values = {"class": name, "conf": conf * 100, "engine": engine}
        r.overlay = [("label_roi", f"{name} {conf * 100:.0f}%")]
        return r


class ColorClassify(ClassifyYolo):
    TYPE, LABEL = "color_classify", "Color Classify"
    PARAMS = [P("expected", "Expected Class (blank = any)", "text", "Blue"),
              P("min_conf", "Min Confidence (%)", "slider", 40, (0, 100), adv=True)]

    def _infer(self, crop):
        n, c = _hsv_class(crop)
        return n, c, "HSV color"


# -------------------------------------------------------------------- logic
class Decision(Tool):
    TYPE, LABEL, NEEDS_ROI = "decision", "Decision", False
    PARAMS = [P("mode", "Pass When", "combo", "All tools pass", ["All tools pass", "Any tool passes"])]
    OUTPUTS = [_out("decision", "Decision", "", False, "%s")]

    def run(self, ctx):
        rs = [(n, ctx.result(n)) for n, t in ctx.tools.items()
              if t is not self and t.enabled and t.TYPE not in OUTPUT_TYPES and t.TYPE != "decision"
              and not (t.TYPE == "script" and t.params.get("is_decision", True))]
        bad = [(n, r) for n, r in rs if not r.ok]
        ok = (not bad) if self.params["mode"] == "All tools pass" else (len(bad) < len(rs))
        r = Result(ok=ok, values=dict(decision="PASS" if ok else "FAIL"))
        if not ok:
            r.msg = bad[0][1].msg or f"{bad[0][0]} failed"
        return r


class Script(Tool):
    TYPE, LABEL, NEEDS_ROI = "script", "Script", False
    PARAMS = [P("is_decision", "Use as final PASS/FAIL decision", "bool", True),
              P("script", "Script", "script", "")]
    OUTPUTS = [_out("decision", "Script Decision", "", False, "%s")]

    def __init__(self, name, roi=None):
        super().__init__(name, roi)
        from .scripting import DEFAULT_SCRIPT
        self.params["script"] = DEFAULT_SCRIPT

    def run(self, ctx):
        from .scripting import run_script
        return run_script(self, ctx)


# -------------------------------------------------------------------- OCR / OCV
class _TextRead(Tool):
    GEOM = True
    COMMON = [P("engine", "Engine", "combo", "Auto", ["Auto", "Built-in", "Tesseract", "RapidOCR"]),
              P("charset", "Allowed Characters", "combo", "Alphanumeric + punctuation",
                ["Alphanumeric + punctuation", "Digits", "Digits + uppercase", "Uppercase", "Letters", "Custom"]),
              P("text_color", "Text Color", "combo", "Auto", ["Auto", "Dark on light", "Light on dark"]),
              P("thr_mode", "Threshold Mode", "combo", "Otsu", ["Otsu", "Manual", "Adaptive"]),
              P("threshold", "Threshold", "threshold", 128),
              P("custom_chars", "Custom Characters", "text", "", adv=True),
              P("char_height", "Character Height px (0 = auto)", "int", 0, (0, 5000), adv=True),
              P("tesseract_path", "Tesseract Program (optional)", "file", "", adv=True),
              P("font", "Taught Font", "text", "", adv=True)]
    DEFAULT_ROI = (700, 700, 520, 80)

    def _read(self, ctx):
        from . import ocr
        x, y, w, h, crop = ctx.crop(self.roi)
        return ocr, ocr.read(crop, self.params, self.params.get("font", "")), (x, y)

    def _overlay(self, res, label):
        ov = []
        for c in res["chars"]:
            x0, y0, x1, y1 = c["box"]
            ov.append(("poly", [(x0, y0), (x1, y0), (x1, y1), (x0, y1)], True))
        ov.append(("label_roi", label))
        return ov


class OCR(_TextRead):
    TYPE, LABEL = "ocr", "OCR"
    PARAMS = [P("min_conf", "Min Confidence (%)", "slider", 40, (0, 100)),
              P("pattern", "Must Match Pattern (regex, optional)", "text", "")] + _TextRead.COMMON
    OUTPUTS = [_out("text", "Text Read", "", False, "%s"), _out("conf", "Read Confidence", "%", False, "%.0f"),
               _out("count", "Characters", "", False, "%d")]

    def run(self, ctx):
        ocr, res, _ = self._read(ctx)
        p = self.params
        text = res["text"]
        ok, msg = bool(text.strip()), ""
        if not ok:
            msg = "No text found"
        elif res["conf"] < p["min_conf"]:
            ok, msg = False, f"Low read confidence ({res['conf']:.0f}%)"
        elif p["pattern"] and not re.fullmatch(p["pattern"], text):
            ok, msg = False, f"Text '{text}' does not match pattern"
        r = Result(ok=ok, msg=msg, values=dict(text=text, conf=res["conf"], count=len(text.replace(" ", "")),
                                               engine=res["engine"]))
        r.overlay = self._overlay(res, text or "(nothing read)")
        return r


class OCV(_TextRead):
    """Optical character verification: is the printed text exactly what is expected, and is it legible?"""
    TYPE, LABEL, LEARNS = "ocv", "OCV", True
    LEARN_LABEL = "Teach font from region (uses Expected text)"
    PARAMS = [P("expected", "Expected Text", "text", "LOT 4821"),
              P("match", "Match Mode", "combo", "Exact", ["Exact", "Case-insensitive", "Contains"]),
              P("min_score", "Min Character Score (%)", "slider", 60, (0, 100))] + _TextRead.COMMON
    OUTPUTS = [_out("matched", "Text Verified", "", False, "%s"), _out("score", "Verify Score", "%", False, "%.0f"),
               _out("text", "Text Read", "", False, "%s")]

    def run(self, ctx):
        ocr, res, _ = self._read(ctx)
        p = self.params
        ok, score, why = ocr.verify(res, p["expected"], p["match"], p["min_score"], p.get("font", ""))
        r = Result(ok=ok, msg="" if ok else f"OCV mismatch: {why}",
                   values=dict(matched="Yes" if ok else "No", score=score, text=res["text"], engine=res["engine"]))
        r.overlay = self._overlay(res, f"{res['text']}   {score:.0f}%")
        return r

    def learn(self, ctx):
        from . import ocr
        eff, _, err = self.effective_roi(ctx)
        if err:
            raise RuntimeError(err)
        x, y, w, h, ang = eff
        crop = ctx.crop([x, y, w, h])[4] if abs(ang) < 0.01 else _rot_ctx(ctx, x, y, w, h, ang)[0].gray
        self.params["font"] = ocr.teach(crop, self.params, self.params["expected"], self.params.get("font", ""))


# ---------------------------------------------------------------- text on screen
_PH = re.compile(r"\{([^{}:]+?)(?::([^{}]*))?\}")


def _fmt_text(ctx, text):
    def rep(m):
        key, fmt = m.group(1).strip(), m.group(2)
        special = {"result": "PASS" if ctx.final else "FAIL", "reason": ctx.reason, "time": time.strftime("%H:%M:%S"),
                   "date": time.strftime("%Y-%m-%d")}
        if key in special:
            return special[key]
        if "." in key:
            name, k = key.rsplit(".", 1)
            if name in ctx.tools:
                r = ctx.result(name)
                v = {"ok": r.ok, "msg": r.msg}.get(k, r.values.get(k, ctx.tools[name].params.get(k)))
                if v is None:
                    return "?"
                try:
                    return format(v, fmt) if fmt else (f"{v:.2f}" if isinstance(v, float) else str(v))
                except (ValueError, TypeError):
                    return str(v)
        return m.group(0)
    return _PH.sub(rep, text.replace("\\n", "\n"))


class TextLabel(Tool):
    """Puts text on the image. Placeholders: {Tool Name.value}  {Tool Name.value:.2f}  {result}  {reason}  {time}.
    Drag it on the image; drop it on a tool's midpoint to attach it."""
    TYPE, LABEL, NEEDS_ROI = "text", "Text Label", False
    COLORS = {"White": "#ffffff", "Green": "#27e040", "Red": "#ff3b30", "Yellow": "#ffd21f", "Cyan": "#4dd0ff"}
    PARAMS = [P("text", "Text  ({Tool.value} {result} {reason})", "text", "{result}   Height {Distance 1.distance_mm:.2f} mm"),
              P("size", "Font Size", "slider", 20, (8, 96)),
              P("color", "Color", "combo", "Auto (PASS/FAIL)", ["Auto (PASS/FAIL)"] + list(COLORS)),
              P("background", "Background Box", "bool", True),
              P("ref", "Attach To Tool", "tool", ""), P("point", "Attach To Point", "combo", "Midpoint", POINTS),
              P("x", "X  (offset if attached)", "int", 60, (-50000, 50000)), P("y", "Y  (offset if attached)", "int", 60, (-50000, 50000))]
    OUTPUTS = [_out("text", "Text", "", False, "%s")]

    def run(self, ctx):
        p = self.params
        x, y = float(p["x"]), float(p["y"])
        if p["ref"]:
            rr = ctx.result(p["ref"])
            pt = tool_point(rr, p["point"]) if rr.valid and not rr.skipped else None
            if pt is None:
                return Result(False, msg=f"'{p['ref']}' not available")
            x, y = pt[0] + x, pt[1] + y
        txt = _fmt_text(ctx, p["text"])
        col = ("#27e040" if ctx.final else "#ff3b30") if p["color"].startswith("Auto") else self.COLORS.get(p["color"], "#ffffff")
        r = Result(values=dict(text=txt))
        r.geom = dict(point=(x, y))
        r.overlay = [("text", (x, y), txt, col, int(p["size"]), bool(p["background"]))]
        return r


class RangeCheck(Tool):
    TYPE, LABEL, NEEDS_ROI = "range_check", "Range Check", False
    PARAMS = [P("ref", "Source Tool", "tool", ""), P("key", "Value Key", "text", "distance_mm"),
              P("lo", "Minimum", "float", 0.0, (-1e9, 1e9)), P("hi", "Maximum", "float", 1.0, (-1e9, 1e9))]
    OUTPUTS = [_out("value", "Checked Value", "", False)]

    def run(self, ctx):
        p = self.params
        rs = ctx.result(p["ref"])
        v = rs.values.get(p["key"])
        if not isinstance(v, (int, float)):
            return Result(False, msg="Value not available")
        ok = p["lo"] <= v <= p["hi"]
        return Result(ok, values=dict(value=v), msg="" if ok else "Out of range")


# ------------------------------------------------------------------ output
class DigitalOutput(Tool):
    TYPE, LABEL, NEEDS_ROI = "digital_output", "Digital Output", False
    PARAMS = [P("line", "Output Line (1-8)", "int", 1, (1, 8)),
              P("when", "Energize When", "combo", "Result is PASS", ["Result is PASS", "Result is FAIL"]),
              P("pulse_ms", "Pulse (ms, 0 = hold)", "int", 0, (0, 10000))]
    OUTPUTS = [_out("state", "Output State", "", False, "%s")]

    def run(self, ctx):
        on = ctx.final if "PASS" in self.params["when"] else (not ctx.final)
        ctx.outputs_fired.append((int(self.params["line"]), on))
        return Result(True, values=dict(state="ON" if on else "OFF"))


class CsvLog(Tool):
    TYPE, LABEL, NEEDS_ROI = "csv_log", "Log to CSV", False
    PARAMS = [P("path", "CSV File", "file", os.path.join(os.path.expanduser("~"), "cortechvision_log.csv"))]
    OUTPUTS = [_out("rows", "Rows Logged", "", False, "%d")]

    def run(self, ctx):
        if not ctx.side:
            return Result(True, values=dict(rows=0), msg="Logging runs in Live/Run only")
        row = [time.strftime("%Y-%m-%d %H:%M:%S"), "PASS" if ctx.final else "FAIL", ctx.reason] + \
              [f"{lab}={val}" for lab, val, _ in ctx.rows]
        new = not os.path.exists(self.params["path"])
        with open(self.params["path"], "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["time", "result", "reason", "values..."])
            w.writerow(row)
        return Result(True, values=dict(rows=1))


OUTPUT_TYPES = {"digital_output", "csv_log", "text"}

# (group, [classes]) -- palette order matches the GUI
PALETTE = OrderedDict([
    ("Edges & Features", [LineEdge, RectangleEdge, CircleEdge, EdgePair, Blob, Contour, Corner, LineFit,
                          CircleFit, ConnectorLine, Distance, Caliper, GapWidth, PatternMatch, TemplateMatch]),
    ("Geometry", [Midpoint, ConnectorLine, Intersection]),
    ("Measurement", [Distance, Angle]),
    ("Classification", [ClassifyYolo, ColorClassify]),
    ("OCR / OCV", [OCR, OCV]),
    ("Logic", [Decision, Script, RangeCheck]),
    ("Output", [TextLabel, DigitalOutput, CsvLog]),
])
REGISTRY = {c.TYPE: c for g in PALETTE.values() for c in g}
PALETTE_LABELS = {("Edges & Features", "distance"): "Distance / Angle",
                  ("Edges & Features", "connector"): "Line (connect points)"}
