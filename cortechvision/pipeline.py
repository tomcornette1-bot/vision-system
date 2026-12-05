"""Runs a recipe (ordered tool list) on an image; recipe load/save; starter recipe."""
import json
import time
from dataclasses import dataclass, field

from .tools import REGISTRY, OUTPUT_TYPES, Context, Result

DEFAULT_CFG = dict(mm_per_px=0.0093, live_ms=1000, defect_rate=0.30, snap_points=True)


@dataclass
class RunResult:
    ok: bool
    reason: str
    results: dict
    rows: list              # (label, text, ok)
    cycle_ms: float
    outputs: list = field(default_factory=list)


def _fmt(o, v):
    if isinstance(v, str):
        return v
    try:
        s = (o.get("fmt") or "%.2f") % v
    except Exception:
        s = str(v)
    u = o.get("unit", "")
    if u in ("°", "%"):
        return s + u
    return f"{s} {u}".strip()


def run_pipeline(bgr, tools, cfg, side_effects=False):
    t0 = time.perf_counter()
    ctx = Context(bgr, tools, cfg.get("mm_per_px", 0.0093), side_effects)
    main = [t for t in tools if t.TYPE not in OUTPUT_TYPES]
    for t in main:
        ctx.result(t.name)
    active = [t for t in main if t.enabled]
    decisions = [t for t in active if t.TYPE == "decision" or (t.TYPE == "script" and t.params.get("is_decision", True))]
    if decisions:
        ok = all(ctx.results[t.name].ok for t in decisions)
    else:
        ok = all(ctx.results[t.name].ok for t in active) and bool(active)
    reason = ""
    if not ok:
        for t in active:
            r = ctx.results[t.name]
            if not r.ok and t.TYPE != "decision":
                reason = r.msg or f"{t.name} failed"
                break
        reason = reason or next((ctx.results[t.name].msg for t in decisions if ctx.results[t.name].msg), "Failed")
    ctx.final, ctx.reason = ok, reason
    rows = []
    for t in active:
        r = ctx.results[t.name]
        rows.extend(r.rows)                     # rows published by scripts
        for o in t.outputs:
            if o.get("show") and o["key"] in r.values:
                v = r.values[o["key"]]
                good = r.ok
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    good = (o.get("min") is None or v >= o["min"]) and (o.get("max") is None or v <= o["max"])
                    if not r.ok and r.msg.startswith("Edge not found"):
                        good = False
                elif t.TYPE.endswith("classify") or t.TYPE == "classify_yolo":
                    good = r.ok
                rows.append((o["label"], _fmt(o, v), bool(good)))
            elif o.get("show"):
                rows.append((o["label"], "—", False))
    ctx.rows = rows
    for t in tools:
        if t.TYPE in OUTPUT_TYPES:
            ctx.result(t.name)
    cycle = (time.perf_counter() - t0) * 1000
    rows.append(("Inspection Time", f"{cycle:.1f} ms", True))
    return RunResult(ok, reason, ctx.results, rows, cycle, ctx.outputs_fired)


def unique_name(label, tools):
    names = {t.name for t in tools}
    n = 1
    while f"{label} {n}" in names:
        n += 1
    return f"{label} {n}"


def make_tool(type_key, tools, name=None, center=None):
    cls = REGISTRY[type_key]
    base = {"line_edge": "Edge Tool", "connector": "Line", "text": "Text"}.get(type_key, cls.LABEL)
    t = cls(name or unique_name(base, tools))
    if center is not None and cls.NEEDS_ROI:
        w, h = t.roi[2], t.roi[3]
        t.roi[0], t.roi[1] = int(center[0] - w / 2), int(center[1] - h / 2)
    if center is not None and type_key == "connector":        # dropped on the image: a free line, snap it by dragging
        t.params.update(ref_a="", ref_b="", xa=center[0] - 120, ya=center[1], xb=center[0] + 120, yb=center[1])
        return t
    if center is not None and type_key == "text":
        t.params.update(x=int(center[0]), y=int(center[1]))
        return t
    # auto-wire reference pickers to the most recent geometry-producing tools
    refs = [p.key for p in cls.PARAMS if p.kind == "tool" and p.key.startswith("ref_")]
    if refs:
        geo = [x.name for x in tools if x.GEOM]
        for i, k in enumerate(refs):
            if len(geo) >= len(refs):
                t.params[k] = geo[-len(refs) + i]
            elif geo:
                t.params[k] = geo[min(i, len(geo) - 1)]
    return t


def default_recipe():
    """Starter recipe mirroring the reference GUI's tool list."""
    t1 = REGISTRY["line_edge"]("Edge Tool 1")
    t1.roi = [700, 470, 550, 230]
    t1.outputs[0].update(label="Cap Tilt", unit="°", show=True, fmt="%.1f", min=-1.0, max=1.0)
    d1 = REGISTRY["distance"]("Distance 1")
    d1.params.update(ref_a="Edge Tool 1", ref_b="Edge Tool 2")
    d1.outputs[0].update(label="Cap Height", show=True, min=1.70, max=2.40)
    t2 = REGISTRY["line_edge"]("Edge Tool 2")
    t2.roi = [700, 770, 520, 110]
    t2.params.update(direction="Top to Bottom", threshold=105)
    w1 = REGISTRY["caliper"]("Width 1")
    w1.roi = [380, 300, 1120, 60]
    bl = REGISTRY["blob"]("Cap Present")
    bl.outputs[0].update(label="Cap Present", show=True)
    cc = REGISTRY["classify_yolo"]("Cap Classify")
    cc.outputs[0].update(label="Cap Type", show=True)
    dec = REGISTRY["decision"]("Decision")
    return [t1, d1, t2, w1, bl, cc, dec], dict(DEFAULT_CFG)


def rescale_tools(tools, sx, sy):
    """Scale every region (and anchor offset) when the image size changes."""
    for t in tools:
        t.roi = [int(round(t.roi[0] * sx)), int(round(t.roi[1] * sy)),
                 max(8, int(round(t.roi[2] * sx))), max(8, int(round(t.roi[3] * sy)))]
        t.anchor["dx"] = float(t.anchor.get("dx", 0.0)) * sx
        t.anchor["dy"] = float(t.anchor.get("dy", 0.0)) * sy


def save_recipe(path, tools, cfg):
    with open(path, "w") as f:
        json.dump(dict(version=2, config=cfg, tools=[t.to_dict() for t in tools]), f, indent=1)


def load_recipe(path):
    with open(path) as f:
        d = json.load(f)
    tools = []
    for td in d["tools"]:
        if td["type"] in REGISTRY:
            tools.append(REGISTRY[td["type"]](td["name"]).load(td))
    cfg = dict(DEFAULT_CFG)
    cfg.update(d.get("config", {}))
    return tools, cfg
