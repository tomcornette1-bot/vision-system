"""Restricted decision scripting.

Scripts are a small subset of Python: assignments, if/elif/else, a single level of `for`,
comprehensions, arithmetic, comparisons, and a fixed set of functions (see API below).
No imports, functions, classes, while-loops, nested loops, or underscore names.

NOTE: this is a *restricted language*, not a hardened sandbox. Only run recipes you trust.

API available inside a script
-----------------------------
tool("Name")            -> proxy for that tool (runs it first if needed)
    .ok .msg .name .type .enabled .roi (x,y,w,h) .rotation      status / region
    .<value>            any measured value:  .distance_mm  .angle  .position  .count ...
    .<param>            any parameter:       .threshold  .polarity ...   (values win over params)
    .point .line .midpoint                                       geometry in image pixels
    .v("key", default)  value by name (needed for names like "class")
    .p("key", default)  parameter by name
    .set("param", val)  change a parameter      (applied in Live/Run only)
    .set_roi(x,y,w,h, angle=None) / .enable(True|False)           (Live/Run only)
tool_names()  failed_tools()  mm  image_w  image_h
fail("reason")  check(cond, "reason")  publish("Label", value, "unit", ok=True)  log(...)
math: sqrt sin cos tan atan2 radians degrees hypot floor ceil pi
"""
import ast
import math
import traceback
from types import SimpleNamespace

from .tools import OUTPUT_TYPES, Result

DEFAULT_SCRIPT = '''# Decision script (restricted Python). Read other tools with tool("Name").
# Values:   tool("Distance 1").distance_mm     tool("Edge Tool 1").angle
# Params:   tool("Edge Tool 1").threshold      Status: .ok  .msg
# Actions:  fail("reason")   check(cond, "reason")   publish("Label", value, "unit")   log(...)
#           tool("Edge Tool 1").set("threshold", 100)   (applies in Live/Run only)

height = tool("Distance 1").distance_mm
tilt = tool("Edge Tool 1").angle

if height is None or tilt is None:
    fail("Measurement missing")
else:
    check(1.7 <= height <= 2.4, "Cap height out of range")
    check(abs(tilt) <= 1.0, "Cap tilted")
    publish("Cap Height (script)", height, "mm")
'''


class ScriptError(Exception):
    pass


_FORBIDDEN = (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda,
              ast.While, ast.Global, ast.Nonlocal, ast.Try, ast.With, ast.Raise, ast.Delete, ast.Await,
              ast.Yield, ast.YieldFrom, ast.AsyncFor, ast.AsyncWith)
_BAD_ATTRS = {"format", "format_map", "mro"}


def _check(node, depth=0):
    if isinstance(node, _FORBIDDEN):
        raise ScriptError(f"line {node.lineno}: '{type(node).__name__}' is not allowed in scripts")
    if isinstance(node, ast.Name) and node.id.startswith("_"):
        raise ScriptError(f"line {node.lineno}: names starting with '_' are not allowed")
    if isinstance(node, ast.Attribute):
        if node.attr.startswith("_") or node.attr in _BAD_ATTRS:
            raise ScriptError(f"line {node.lineno}: attribute '{node.attr}' is not allowed")
        if isinstance(node.ctx, ast.Store):
            raise ScriptError(f"line {node.lineno}: cannot assign to attributes - use tool(...).set('param', value)")
    if isinstance(node, (ast.For, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
        if depth >= 1:
            raise ScriptError(f"line {node.lineno}: nested loops are not allowed")
        if not isinstance(node, ast.For) and len(node.generators) > 1:
            raise ScriptError(f"line {node.lineno}: comprehensions with several 'for' parts are not allowed")
        depth += 1
    for ch in ast.iter_child_nodes(node):
        _check(ch, depth)


def validate(src):
    """Raises SyntaxError or ScriptError if the script is invalid / not allowed."""
    tree = ast.parse(src, "<script>", "exec")
    _check(tree)
    return tree


def _range(*a):
    r = range(*[int(x) for x in a])
    if len(r) > 10000:
        raise ScriptError("range() is limited to 10000 items")
    return r


class ToolProxy:
    def __init__(self, tool, res, ctx, state):
        self._t, self._r, self._c, self._s = tool, res, ctx, state

    def __getattr__(self, name):
        t, r = self._t, self._r
        special = {"ok": lambda: bool(r.ok), "msg": lambda: r.msg, "name": lambda: t.name, "type": lambda: t.TYPE,
                   "enabled": lambda: t.enabled, "rotation": lambda: float(t.angle),
                   "roi": lambda: tuple((r.eff_roi or (*t.roi, t.angle))[:4])}
        if name in special:
            return special[name]()
        if name in r.values:
            return r.values[name]
        if name in t.params:
            return t.params[name]
        g = r.geom
        if name == "point" and "point" in g:
            return g["point"]
        if name == "line" and "line" in g:
            return g["line"]
        if name == "midpoint":
            from .tools import tool_point
            return tool_point(r, "Midpoint")
        if not r.ok:
            return None                       # tool failed -> no measurement; script can test `is None`
        avail = sorted(set(special) | set(r.values) | set(t.params))
        raise ScriptError(f"tool '{t.name}' has no property '{name}'. Available: {', '.join(avail)}")

    def v(self, key, default=None):
        return self._r.values.get(key, default)

    def p(self, key, default=None):
        return self._t.params.get(key, default)

    def _writable(self, what):
        if not self._c.side:
            self._s.log.append(f"(ignored: {what} - changes apply in Live/Run only)")
            return False
        return True

    def set(self, key, value):
        t = self._t
        if key not in t.params:
            raise ScriptError(f"tool '{t.name}' has no parameter '{key}'")
        if not self._writable(f"{t.name}.{key}"):
            return
        old = t.params[key]
        t.params[key] = (bool(value) if isinstance(old, bool) else int(round(value)) if isinstance(old, int)
                         else float(value) if isinstance(old, float) else str(value))
        self._s.log.append(f"set {t.name}.{key} = {t.params[key]}  (takes effect next cycle)")

    def set_roi(self, x, y, w, h, angle=None):
        if self._t.NEEDS_ROI and self._writable(f"{self._t.name} region"):
            self._t.roi = [float(x), float(y), float(w), float(h)]
            if angle is not None:
                self._t.angle = float(angle)

    def enable(self, flag=True):
        if self._writable(f"{self._t.name}.enabled"):
            self._t.enabled = bool(flag)


def _env(tool, ctx, st):
    def _tool(name):
        t = ctx.tools.get(name)
        if t is None:
            raise ScriptError(f"No tool named '{name}'. Tools: {', '.join(ctx.tools)}")
        if t is tool:
            raise ScriptError("a script cannot read itself")
        return ToolProxy(t, ctx.result(name), ctx, st)

    def publish(label, value, unit="", ok=True, fmt="%.2f"):
        txt = value if isinstance(value, str) else (fmt % value if isinstance(value, float) else str(value))
        st.rows.append((str(label), (f"{txt} {unit}".strip() if unit not in ("°", "%") else f"{txt}{unit}"), bool(ok)))

    def fail(reason="Script failed"):
        st.failed = True
        st.reason = st.reason or str(reason)

    def check(cond, reason="Check failed"):
        if not cond:
            fail(reason)

    def log(*a):
        st.log.append(" ".join(str(x) for x in a))

    def failed_tools():
        return [n for n, t in ctx.tools.items()
                if t is not tool and t.enabled and t.TYPE not in OUTPUT_TYPES and t.TYPE not in ("decision", "script")
                and not ctx.result(n).ok]

    env = dict(tool=_tool, tool_names=lambda: list(ctx.tools), publish=publish, fail=fail, check=check, log=log,
               failed_tools=failed_tools, mm=ctx.mm, image_w=ctx.W, image_h=ctx.H, pi=math.pi)
    for n in ("sqrt", "sin", "cos", "tan", "atan2", "radians", "degrees", "hypot", "floor", "ceil"):
        env[n] = getattr(math, n)
    return env


_BUILTINS = dict(abs=abs, min=min, max=max, round=round, len=len, sum=sum, all=all, any=any, float=float, int=int,
                 str=str, bool=bool, sorted=sorted, list=list, tuple=tuple, dict=dict, enumerate=enumerate, zip=zip,
                 range=_range)


def run_script(tool, ctx):
    src = tool.params.get("script", "")
    st = SimpleNamespace(failed=False, reason="", log=[], rows=[])
    try:
        validate(src)
    except SyntaxError as e:
        return Result(False, msg=f"Syntax error (line {e.lineno}): {e.msg}", log=[f"Syntax error line {e.lineno}: {e.msg}"])
    except ScriptError as e:
        return Result(False, msg=f"Not allowed: {e}", log=[f"Not allowed: {e}"])
    g = {"__builtins__": dict(_BUILTINS)}
    g.update(_env(tool, ctx, st))
    try:
        exec(compile(src, "<script>", "exec"), g)
    except Exception as e:
        line = next((f.lineno for f in reversed(traceback.extract_tb(e.__traceback__)) if f.filename == "<script>"), None)
        where = f" (line {line})" if line else ""
        msg = f"Script error{where}: {e}" if isinstance(e, ScriptError) else f"Script error{where}: {type(e).__name__}: {e}"
        return Result(False, msg=msg, log=st.log + [msg], rows=st.rows)
    ok = not st.failed
    r = Result(ok, values=dict(decision="PASS" if ok else "FAIL"), msg=st.reason, rows=st.rows, log=st.log)
    return r
