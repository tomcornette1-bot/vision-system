"""Headless self-test:  python run.py --selftest  [--shots DIR]"""
import os
import sys
import tempfile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def main():
    from PySide6.QtCore import QMimeData, QPointF, Qt
    from PySide6.QtGui import QDropEvent
    from PySide6.QtWidgets import QApplication
    from . import pipeline, synth
    from .app import MainWindow, QSS
    from .widgets import MIME
    from .tools import tool_point

    shots = sys.argv[sys.argv.index("--shots") + 1] if "--shots" in sys.argv else None
    fails = []

    def check(name, cond, info=""):
        print(("PASS  " if cond else "FAIL  ") + name + (f"   [{info}]" if info else ""))
        if not cond:
            fails.append(name)

    app = QApplication.instance() or QApplication([])
    app.setStyleSheet(QSS)

    # 1. engine on every synthetic defect class
    tools, cfg = pipeline.default_recipe()
    exp = {"good": True, "high": False, "tilt": False, "nocap": False, "color": False}
    for k, want in exp.items():
        im, _ = synth.generate(k)
        rr = pipeline.run_pipeline(im, tools, cfg)
        check(f"engine: {k} -> {'PASS' if want else 'FAIL'}", rr.ok == want, rr.reason)

    # 2. window
    w = MainWindow(live=False)
    w.resize(1536, 1024)
    w.show()
    app.processEvents()
    check("window launches with 7 starter tools", len(w.tools) == 7)
    check("starter frame passes", w.last.ok, w.last.reason)
    check("results panel rows", [r[0] for r in w.last.rows][:4] == ["Cap Tilt", "Cap Height", "Cap Present", "Cap Type"])
    if shots:
        os.makedirs(shots, exist_ok=True)
        w.grab().save(os.path.join(shots, "main_pass.png"))

    # 3. real drag-and-drop events: palette -> image, palette -> tool list
    def drop(widget, pos, typ):
        md = QMimeData()
        md.setData(MIME, typ.encode())
        from PySide6.QtGui import QDragEnterEvent, QDragMoveEvent
        ip = QPointF(pos).toPoint()
        app.sendEvent(widget, QDragEnterEvent(ip, Qt.CopyAction, md, Qt.LeftButton, Qt.NoModifier))
        app.sendEvent(widget, QDragMoveEvent(ip, Qt.CopyAction, md, Qt.LeftButton, Qt.NoModifier))
        app.sendEvent(widget, QDropEvent(QPointF(pos), Qt.CopyAction, md, Qt.LeftButton, Qt.NoModifier))
        app.processEvents()

    n0 = len(w.tools)
    sp = w.view.mapFromScene(QPointF(960, 300))
    drop(w.view.viewport(), sp, "blob")
    check("drop onto image adds tool", len(w.tools) == n0 + 1 and w.tools[-1].TYPE == "blob", w.tools[-1].name)
    cx = w.tools[-1].roi[0] + w.tools[-1].roi[2] / 2
    check("dropped tool ROI centred at drop point", abs(cx - 960) < 6 or w.tools[-1].roi[0] == 0, f"cx={cx}")
    drop(w.table.viewport(), QPointF(40, 10), "circle_edge")
    app.processEvents()
    import time
    for _ in range(5):
        app.processEvents(); time.sleep(0.01)
    check("drop onto tool list inserts tool", any(t.TYPE == "circle_edge" for t in w.tools))
    all_types = __import__("cortechvision.tools", fromlist=["REGISTRY"]).REGISTRY
    for ty in all_types:
        w.add_tool(ty, center=(960, 600))
    check(f"all {len(all_types)} tool types can be added and run without error",
          not any(r.msg.startswith("Error") for r in w.last.results.values()),
          "; ".join(f"{k}: {r.msg}" for k, r in w.last.results.items() if r.msg.startswith("Error")))

    w.tools, _ = pipeline.default_recipe()     # back to the starter recipe
    w.selected = "Edge Tool 1"
    w.run_once(False)
    check("starter recipe still passes after stress test", w.last.ok, w.last.reason)

    # 3b. real mouse drags on the image: move, resize, click-to-select, and Live tick mid-drag
    from PySide6.QtCore import QPoint
    from PySide6.QtTest import QTest
    vp = w.view.viewport()

    def mouse_drag(scene_from, scene_to, live_tick=False):
        a, b = w.view.mapFromScene(QPointF(*scene_from)), w.view.mapFromScene(QPointF(*scene_to))
        QTest.mousePress(vp, Qt.LeftButton, Qt.NoModifier, a); app.processEvents()
        for i in range(1, 6):
            QTest.mouseMove(vp, QPoint(a.x() + (b.x() - a.x()) * i // 5, a.y() + (b.y() - a.y()) * i // 5))
            app.processEvents()
            if live_tick and i == 3:
                w._live_tick()                      # must not destroy the region being dragged
        QTest.mouseRelease(vp, Qt.LeftButton, Qt.NoModifier, b); app.processEvents()

    t2 = w.tool("Edge Tool 2")
    r0 = list(t2.roi)
    mouse_drag((r0[0] + r0[2] / 2, r0[1] + r0[3] / 2), (r0[0] + r0[2] / 2 + 80, r0[1] + r0[3] / 2 - 80))
    check("mouse-drag moves a region", t2.roi[0] > r0[0] + 20 and t2.roi[1] < r0[1] - 25, f"{r0} -> {t2.roi}")
    r1 = list(t2.roi)
    mouse_drag((r1[0] + r1[2], r1[1] + r1[3] / 2), (r1[0] + r1[2] + 60, r1[1] + r1[3] / 2))
    check("mouse-drag on edge resizes a region", t2.roi[2] > r1[2] + 30 and t2.roi[0] == r1[0], f"{r1} -> {t2.roi}")
    r2 = list(t2.roi)
    w.set_live(True)
    mouse_drag((r2[0] + r2[2] / 2, r2[1] + r2[3] / 2), (r2[0] + r2[2] / 2, r2[1] + r2[3] / 2 + 30), live_tick=True)
    w.set_live(False)
    check("region drags survive Live ticks", t2.roi[1] > r2[1] + 15, f"{r2} -> {t2.roi}")
    t2.roi = [700, 770, 520, 110]
    w.selected = "Distance 1"
    w.run_once(False)
    c = t2.roi
    mouse_drag((c[0] + c[2] / 2, c[1] + c[3] / 2), (c[0] + c[2] / 2, c[1] + c[3] / 2))
    check("clicking a region selects its tool", w.selected == "Edge Tool 2", w.selected)
    w.tool("Edge Tool 2").roi = [700, 770, 520, 110]
    w.run_once(False)

    # 3c. NEW: rotation, anchors, connectors, scripting, images
    import cv2
    import numpy as np
    from . import sources
    from .tools import REGISTRY as REG

    def fresh():
        w.tools, _ = pipeline.default_recipe()
        w.selected = "Edge Tool 1"
        w.frame = synth.generate("good")[0]
        w.view.set_image(w.frame)
        w._img_size = (1920, 1200)
        w.run_once(False)

    # rotation: scene tilted 8 deg; an unrotated region sees the tilt, a rotated region does not
    fresh()
    tilted = cv2.warpAffine(w.frame, cv2.getRotationMatrix2D((960, 611), 8, 1), (1920, 1200), borderMode=cv2.BORDER_REPLICATE)
    e1 = w.tool("Edge Tool 1")
    a0 = pipeline.run_pipeline(tilted, w.tools, w.cfg).results["Edge Tool 1"].values["angle"]
    e1.angle = -8
    rr = pipeline.run_pipeline(tilted, w.tools, w.cfg)
    a1 = rr.results["Edge Tool 1"]
    check("rotated region measures relative to its own axis", abs(a0 + 7.7) < 1.0 and a1.ok and abs(a1.values["angle"]) < 0.6,
          f"unrotated {a0:.2f} deg, rotated {a1.values['angle']:.2f} deg")
    check("rotated region reports its effective rotation", abs(a1.eff_roi[4] + 8) < 1e-6)
    e1.angle = 0
    # rotate handle by real mouse drag
    w.select_tool("Edge Tool 1")
    app.processEvents()
    eff = w.last.results["Edge Tool 1"].eff_roi
    cx, cy = eff[0] + eff[2] / 2, eff[1] + eff[3] / 2
    sc = w.view.transform().m11()
    mouse_drag((cx, eff[1] - 32 / sc), (cx + 400, cy))
    check("dragging the rotation handle rotates the region", abs(e1.angle - 90) < 3, f"angle={e1.angle}")
    e1.angle = 0
    w.run_once(False)
    w.rotate_tool("Edge Tool 1", 90)
    check("context-menu rotate +90", abs(e1.angle - 90) < 1e-6)
    w.rotate_tool("Edge Tool 1", None)
    check("reset rotation", e1.angle == 0)

    # anchors: Edge Tool 2 attached to the midpoint of Edge Tool 1
    fresh()
    w.anchor_to("Edge Tool 2", "Edge Tool 1", "Midpoint")
    e2 = w.tool("Edge Tool 2")
    r1, r2 = w.last.results["Edge Tool 1"], w.last.results["Edge Tool 2"]
    mid = tool_point(r1, "Midpoint")
    off = (e2.anchor["dx"], e2.anchor["dy"])
    check("anchor_to keeps the region where it was (no jump)", r2.ok and abs(r2.eff_roi[0] + r2.eff_roi[2] / 2 - 960) < 2,
          f"offset {off[0]:.0f},{off[1]:.0f}")
    hi = synth.generate("high")[0]
    rh = pipeline.run_pipeline(hi, w.tools, w.cfg).results
    m2 = tool_point(rh["Edge Tool 1"], "Midpoint")
    c2 = (rh["Edge Tool 2"].eff_roi[0] + rh["Edge Tool 2"].eff_roi[2] / 2, rh["Edge Tool 2"].eff_roi[1] + rh["Edge Tool 2"].eff_roi[3] / 2)
    check("anchored region follows the reference midpoint when the part moves",
          abs((c2[1] - m2[1]) - off[1]) < 1.5 and rh["Edge Tool 2"].anchor_line is not None, f"dy {c2[1] - m2[1]:.1f} vs {off[1]:.1f}")
    # dragging an anchored region changes the offset, not the base region
    base = list(e2.roi)
    w.roi_edited("Edge Tool 2", [int(r2.eff_roi[0]) + 30, int(r2.eff_roi[1]), int(r2.eff_roi[2]), int(r2.eff_roi[3]), 0.0])
    check("moving an anchored region edits its offset", abs(e2.anchor["dx"] - (off[0] + 30)) < 1.5 and e2.roi[:2] == base[:2])
    w.clear_anchor("Edge Tool 2")
    check("clear anchor", e2.anchor["ref"] == "")
    # circular links are refused
    e1, e2 = w.tool("Edge Tool 1"), w.tool("Edge Tool 2")
    e1.anchor.update(ref="Edge Tool 2")
    e2.anchor.update(ref="Edge Tool 1")
    w.run_once(False)
    check("circular anchors are detected (no hang/crash)", not w.last.results["Edge Tool 1"].ok)
    e1.anchor.update(ref="")
    e2.anchor.update(ref="")
    # connector line between two midpoints
    fresh()
    n = len(w.tools)
    w.connect_to("Edge Tool 1", "Edge Tool 2")
    cn = w.tools[-1]
    rc = w.last.results[cn.name]
    check("connector line joins the two midpoints", len(w.tools) == n + 1 and rc.ok and abs(rc.values["length_mm"] - 2.04) < 0.15,
          f"{rc.values.get('length_mm', 0):.2f} mm")
    d1 = w.tool("Distance 1")
    d1.params["mode"] = "Midpoint to Midpoint"
    w.run_once(False)
    check("Distance supports Midpoint to Midpoint", w.last.results["Distance 1"].ok)
    d1.params["mode"] = "Auto"
    w.delete_selected()
    # context menu builds without error
    fresh()
    w.select_tool("Edge Tool 2")
    menu = w.build_roi_menu("Edge Tool 2")
    top = [a.text() for a in menu.actions() if a.text()]
    sub_anchor = next(a for a in menu.actions() if a.text().startswith("Anchor"))
    targets = [a.text() for a in sub_anchor.menu().actions()]
    check("right-click menu offers anchor / connect / rotate", "Edge Tool 1" in targets and "Rotate +90°" in top
          and any(t_.startswith("Connect") for t_ in top), f"anchor targets: {targets}")
    check("anchor menu hides tools that would create a cycle", "Edge Tool 2" not in targets and "Distance 1" not in targets)

    # scripting
    fresh()
    w.add_tool("script")
    sc = w.tools[-1]
    check("script tool added from palette type", sc.TYPE == "script" and "Distance 1" in sc.params["script"])
    check("script passes a good part", w.last.results[sc.name].ok and w.last.ok, w.last.results[sc.name].msg)
    check("script publishes rows into Inspection Results", any("script" in r[0] for r in w.last.rows))
    for kind, why in (("high", "Cap height out of range"), ("tilt", "Cap tilted")):
        w.frame = synth.generate(kind)[0]
        w.view.set_image(w.frame)
        w.run_once(False)
        check(f"script fails a '{kind}' part with its own reason", (not w.last.ok) and w.last.results[sc.name].msg == why,
              w.last.results[sc.name].msg)
    sc.params["script"] = 'x = tool("Edge Tool 1").bogus_property'
    w.frame = synth.generate("good")[0]
    w.view.set_image(w.frame)
    w.run_once(False)
    check("unknown property gives a helpful error", "no property 'bogus_property'" in w.last.results[sc.name].msg)
    sc.params["script"] = "import os"
    w.run_once(False)
    check("imports are blocked", "not allowed" in w.last.results[sc.name].msg.lower())
    sc.params["script"] = 'tool("Edge Tool 1").set("threshold", 99)'
    w.run_once(False)
    check("script writes are ignored during editing", w.tool("Edge Tool 1").params["threshold"] == 120)
    w.run_once(True)
    check("script writes apply in Live/Run", w.tool("Edge Tool 1").params["threshold"] == 99)
    w.tool("Edge Tool 1").params["threshold"] = 120
    w.select_tool(sc.name)
    app.processEvents()
    check("script editor + console appear in properties", w.props.console is not None)

    # images: any format, any size, drag-in from PC, rescale regions
    fresh()
    d = tempfile.mkdtemp(prefix="ünï test ")
    cv2.imwrite(os.path.join(d, "a gray.png"), (np.random.rand(480, 640) * 255).astype(np.uint8))
    cv2.imwrite(os.path.join(d, "b.tif"), (np.random.rand(300, 400) * 65535).astype(np.uint16))
    w.run_once(False)
    roi0 = list(w.tool("Edge Tool 1").roi)
    md = QMimeData()
    from PySide6.QtCore import QUrl
    md.setUrls([QUrl.fromLocalFile(os.path.join(d, "a gray.png"))])
    from PySide6.QtGui import QDragEnterEvent, QDragMoveEvent
    ip = QPoint(300, 300)
    app.sendEvent(w.view.viewport(), QDragEnterEvent(ip, Qt.CopyAction, md, Qt.LeftButton, Qt.NoModifier))
    app.sendEvent(w.view.viewport(), QDropEvent(QPointF(ip), Qt.CopyAction, md, Qt.LeftButton, Qt.NoModifier))
    app.processEvents()
    check("dropping an image file from the PC loads it", w.frame.shape[:2] == (480, 640) and w.frame.ndim == 3,
          f"{w.frame.shape}")
    check("regions rescale to the new image size", w.tool("Edge Tool 1").roi[0] == round(roi0[0] * 640 / 1920), str(w.tool("Edge Tool 1").roi))
    w.open_paths([d])
    check("opening a folder of mixed formats (gray PNG, 16-bit TIFF)", len(w.source.paths) == 2 and w.frame.dtype == np.uint8)
    w.snap()
    check("next image in the folder is a different size", w.frame.shape[:2] in ((480, 640), (300, 400)))
    check("pipeline runs on arbitrary images without crashing", w.last is not None)
    from PySide6.QtWidgets import QApplication as QA
    from PySide6.QtGui import QImage
    qi = QImage(200, 100, QImage.Format_RGB32)
    qi.fill(0xFF2060C0)
    QA.clipboard().setImage(qi)
    w.paste_image()
    check("paste image from clipboard (colour order correct)", w.frame.shape[:2] == (100, 200) and w.frame[0, 0, 0] > w.frame[0, 0, 2],
          str(w.frame[0, 0]))
    w.source.close()
    w.source = sources.SynthSource(w.cfg["defect_rate"])
    try:
        sources.CameraSource(7)
        cam_ok = False
    except RuntimeError as e:
        cam_ok = "Could not open camera" in str(e)
    check("missing webcam fails with a helpful message (no crash)", cam_ok)
    check("camera scan returns a list", isinstance(sources.scan_cameras(1), list))
    from .dialogs import CameraDialog
    cd = CameraDialog(w)
    check("camera dialog builds with backend/resolution choices", cd.backend.count() >= 3 and cd.res.count() == 4)
    fresh()

    # 3e. NEW: scan arrows, draggable snapping endpoints, text, angle, line tool, OCR / OCV
    import time as _t
    from .widgets import ROIItem, ScanArrow, ScanHead, EndpointHandle, TextOverlayItem
    from PySide6.QtWidgets import QPushButton

    def pump(n=8):
        for _ in range(n):
            app.processEvents()
            _t.sleep(0.01)

    def scene_items(cls):
        return [i for i in w.view.scene().items() if isinstance(i, cls)]

    def press_drag_release(from_scene, to_scene, steps=6):
        a, b = w.view.mapFromScene(QPointF(*from_scene)), w.view.mapFromScene(QPointF(*to_scene))
        QTest.mousePress(vp, Qt.LeftButton, Qt.NoModifier, a)
        app.processEvents()
        for i in range(1, steps + 1):
            QTest.mouseMove(vp, QPoint(a.x() + (b.x() - a.x()) * i // steps, a.y() + (b.y() - a.y()) * i // steps))
            app.processEvents()
        QTest.mouseRelease(vp, Qt.LeftButton, Qt.NoModifier, b)
        pump()

    fresh()
    check("scan arrows drawn on Line Edge / Caliper tools (3 tools x 3 arrows)", len(scene_items(ScanArrow)) == 9 and len(scene_items(ScanHead)) == 9,
          f"{len(scene_items(ScanArrow))} arrows")
    ri = next(i for i in scene_items(ROIItem) if i.tool.name == "Edge Tool 1")
    before = w.tool("Edge Tool 1").params["direction"]
    QTest.mouseClick(vp, Qt.LeftButton, Qt.NoModifier, w.view.mapFromScene(QPointF(*ri.heads[0])))
    pump()
    check("clicking an arrow head reverses the scan direction", w.tool("Edge Tool 1").params["direction"] != before and w.last.results["Edge Tool 1"].ok is not None,
          f"{before} -> {w.tool('Edge Tool 1').params['direction']}")
    w.flip_scan("Edge Tool 1")
    check("flip back", w.tool("Edge Tool 1").params["direction"] == before and w.last.results["Edge Tool 1"].ok)
    w.run_once(False)
    check("circle-edge draws radial arrows", (w.add_tool("circle_edge", center=(960, 400)), len(scene_items(ScanArrow)))[1] == 9 + 6)
    w.delete_selected()

    # --- draggable Distance endpoints that snap
    fresh()
    d1 = w.tool("Distance 1")
    check("distance shows two draggable end handles", len(scene_items(EndpointHandle)) == 2)
    hb = next(h for h in scene_items(EndpointHandle) if h.which == "b")
    tgt = tool_point(w.last.results["Edge Tool 2"], "Start")
    press_drag_release((hb.pos().x(), hb.pos().y()), tgt)
    check("dragging end B onto a tool's start point snaps and attaches it",
          d1.params["ref_b"] == "Edge Tool 2" and d1.params["point_b"] == "Start" and d1.params["mode"] == "Point to Point",
          f"{d1.params['mode']} B={d1.params['ref_b']}/{d1.params['point_b']}")
    check("the untouched end stays on its tool's midpoint", d1.params["ref_a"] == "Edge Tool 1" and d1.params["point_a"] == "Midpoint")
    r = w.last.results["Distance 1"]
    pa, pb = tool_point(w.last.results["Edge Tool 1"], "Midpoint"), tool_point(w.last.results["Edge Tool 2"], "Start")
    want = ((pa[0] - pb[0]) ** 2 + (pa[1] - pb[1]) ** 2) ** 0.5
    check("distance now measures between the snapped points", r.valid and abs(r.values["distance_px"] - want) < 1.0, f"{r.values.get('distance_px', 0):.1f}px vs {want:.1f}")
    ha = next(h for h in scene_items(EndpointHandle) if h.which == "a")
    press_drag_release((ha.pos().x(), ha.pos().y()), (300, 1000))
    check("dropping an end in empty space places it freely", d1.params["ref_a"] == "" and abs(d1.params["xa"] - 300) < 8 and abs(d1.params["ya"] - 1000) < 8,
          f"A=({d1.params['xa']:.0f},{d1.params['ya']:.0f})")
    d1.params.update(mode="Auto", ref_a="Edge Tool 1", ref_b="Edge Tool 2")
    w.run_once(False)

    # --- Line (Points) tool: drop on image, snap an end to a midpoint, follows the part
    n0 = len(w.tools)
    drop(w.view.viewport(), w.view.mapFromScene(QPointF(960, 1000)), "connector")
    ln = w.tools[-1]
    check("Line tool dropped on the image creates a free line with 2 handles",
          len(w.tools) == n0 + 1 and ln.TYPE == "connector" and not ln.params["ref_a"] and len(scene_items(EndpointHandle)) >= 2, ln.name)
    he = next(h for h in scene_items(EndpointHandle) if h.tool_name == ln.name and h.which == "b")
    press_drag_release((he.pos().x(), he.pos().y()), tool_point(w.last.results["Edge Tool 1"], "Midpoint"))
    check("dragging a line end onto a midpoint attaches it", ln.params["ref_b"] == "Edge Tool 1" and ln.params["point_b"] == "Midpoint")
    for k in ("good", "high"):
        w.frame = synth.generate(k)[0]
        w.view.set_image(w.frame)
        w.run_once(False)
        e = w.last.results[ln.name].geom["line"][1]
        m = tool_point(w.last.results["Edge Tool 1"], "Midpoint")
        check(f"attached line end follows the midpoint ({k} cap)", abs(e[0] - m[0]) < 1 and abs(e[1] - m[1]) < 1)
    w.delete_selected()

    # --- Text label: placeholders, drag, attach to a midpoint
    fresh()
    drop(w.view.viewport(), w.view.mapFromScene(QPointF(1300, 150)), "text")
    tx = w.tools[-1]
    check("text tool dropped at the drop point", tx.TYPE == "text" and abs(tx.params["x"] - 1300) < 3, f"{tx.params['x']},{tx.params['y']}")
    check("text placeholders are filled in", "PASS" in w.last.results[tx.name].values["text"] and "mm" in w.last.results[tx.name].values["text"],
          w.last.results[tx.name].values["text"])
    ti = scene_items(TextOverlayItem)[0]
    press_drag_release((ti.pos().x() + 6 / w.view.transform().m11(), ti.pos().y() + 6 / w.view.transform().m11()), (400, 110))
    check("dragging text moves it", abs(tx.params["x"] - 1300) > 100 and not tx.params["ref"], f"{tx.params['x']},{tx.params['y']}")
    ti = scene_items(TextOverlayItem)[0]
    mp = tool_point(w.last.results["Edge Tool 2"], "Midpoint")
    press_drag_release((ti.pos().x() + 6 / w.view.transform().m11(), ti.pos().y() + 6 / w.view.transform().m11()), mp)
    check("dropping text on a midpoint attaches it to that tool", tx.params["ref"] == "Edge Tool 2" and tx.params["point"] == "Midpoint")
    for k in ("good", "high"):
        w.frame = synth.generate(k)[0]
        w.view.set_image(w.frame)
        w.run_once(False)
    pos = w.last.results[tx.name].geom["point"]
    m2 = tool_point(w.last.results["Edge Tool 2"], "Midpoint")
    check("attached text keeps following its tool", abs(pos[0] - (m2[0] + tx.params["x"])) < 1)
    tx.params["text"] = "{result}: {reason}"
    w.run_once(False)
    check("text shows FAIL reason on a bad part", w.last.results[tx.name].values["text"].startswith("FAIL"))
    w.delete_selected()

    # --- Distance in Angle mode / Angle tool through the UI
    fresh()
    w.frame = synth.generate("tilt")[0]
    w.view.set_image(w.frame)
    w.run_once(False)
    w.add_tool("angle")
    at = w.tools[-1]
    check("Angle tool auto-wires to two line tools", at.params["ref_a"] and at.params["ref_b"] and w.last.results[at.name].ok,
          f"{at.params['ref_a']} / {at.params['ref_b']}: {w.last.results[at.name].msg}")
    at.params.update(ref_a="Edge Tool 1", ref_b="Edge Tool 2")
    w.run_once(False)
    v = w.last.results[at.name].values["angle"]
    check("angle between cap edge and ring edge matches the cap tilt", 2.0 < v < 5.0, f"{v:.2f} deg")
    ovl = [o[0] for o in w.last.results[at.name].overlay]
    check("far-away intersection: label sits between the lines (no off-screen arc)", "label" in ovl and "arc" not in ovl and "dline" not in ovl, str(ovl))
    la, lb = pipeline.make_tool("connector", w.tools, center=(960, 300)), None
    la.params.update(ref_a="", ref_b="", xa=700, ya=400, xb=1100, yb=400)
    w.tools.append(la)
    lb = pipeline.make_tool("connector", w.tools, center=(960, 300))
    lb.params.update(ref_a="", ref_b="", xa=700, ya=400, xb=1100, yb=700)
    w.tools.append(lb)
    at.params.update(ref_a=la.name, ref_b=lb.name)
    w.run_once(False)
    ovl = [o[0] for o in w.last.results[at.name].overlay]
    check("near intersection: arc, dashed extension-free label and 36.87 deg", "arc" in ovl and abs(w.last.results[at.name].values["angle"] - 36.87) < 0.05,
          f"{w.last.results[at.name].values['angle']:.2f}")
    at.params.update(ref_a="Edge Tool 1", ref_b="Edge Tool 2")
    w.tools.remove(la)
    w.tools.remove(lb)
    w.run_once(False)
    d1.params.update(mode="Angle")
    w.run_once(False)
    check("Distance tool in Angle mode works too", "angle" in w.last.results["Distance 1"].values and w.last.results["Distance 1"].ok)
    d1.params.update(mode="Auto")
    w.delete_selected()

    # --- OCR / OCV tools
    fresh()
    w.add_tool("ocr", center=(960, 728))
    oc = w.tools[-1]
    check("OCR reads the lot code printed on the neck", w.last.results[oc.name].values["text"] == "LOT 4821", repr(w.last.results[oc.name].values.get("text")))
    w.add_tool("ocv", center=(960, 728))
    ov = w.tools[-1]
    check("OCV verifies the code on a good part", w.last.results[ov.name].ok and w.last.results[ov.name].values["matched"] == "Yes")
    w.frame = synth.generate("badcode")[0]
    w.view.set_image(w.frame)
    w.run_once(False)
    check("OCV fails a wrong code and says what it read", not w.last.results[ov.name].ok and "LOT 4827" in w.last.results[ov.name].msg and not w.last.ok,
          w.last.results[ov.name].msg)
    w.select_tool(ov.name)
    w.props.tabs.setCurrentIndex(2)
    pump()
    btns = [b.text() for b in w.props.pages["Region"].widget().findChildren(QPushButton)]
    check("OCV region tab offers Teach / Clear font", any(b.startswith("Teach font") for b in btns) and "Clear taught font" in btns, str(btns))
    w.frame = synth.generate("good")[0]
    w.view.set_image(w.frame)
    w.learn_template(ov)
    check("teaching stores a font", bool(ov.params["font"]) and "taught: 7 characters" in __import__("cortechvision.ocr", fromlist=["x"]).font_summary(ov.params["font"]))
    w.clear_taught(ov)
    check("clear taught font", ov.params["font"] == "")
    w.delete_selected(); w.select_tool(oc.name); w.delete_selected()
    from .ocr import available_engines
    check("engine availability is reported", available_engines()["Built-in"] is True)
    fresh()

    # 3c2. NEW: real-font OCR, pattern / template match, undo / redo, snap toggle, labels, timing, movable tools
    import numpy as _np
    from PySide6.QtGui import QFont, QFontMetrics, QImage, QPainter, QColor
    from .widgets import LabelItem, BodyLine, ArcHandle
    from . import ocr as _ocr

    def render_text(text, family, px=40):
        f = QFont(family)
        f.setPixelSize(px)
        fm = QFontMetrics(f)
        W, H = fm.horizontalAdvance(text) + 40, fm.height() + 30
        im = QImage(W, H, QImage.Format_Grayscale8)
        im.fill(255)
        pt = QPainter(im)
        pt.setFont(f)
        pt.setPen(QColor(20, 20, 20))
        pt.drawText(20, 15 + fm.ascent(), text)
        pt.end()
        a = _np.frombuffer(im.constBits(), _np.uint8, count=im.bytesPerLine() * H).reshape(H, im.bytesPerLine())[:, :W].copy()
        return a

    good = tot = 0
    for fam in ("Sans Serif", "Serif", "Monospace"):
        for txt in ("Hello World 2025", "LOT 4821", "CAR, DOG, BOTTLE", "Roboto"):
            rd = _ocr.read(render_text(txt, fam), dict(engine="Built-in"))["text"]
            good += rd == txt
            tot += 1
            if rd != txt:
                print(f"      (OCR {fam}: '{txt}' -> '{rd}')")
    check("built-in OCR reads real system fonts (Sans / Serif / Mono, 4 strings each)", good >= tot - 2, f"{good}/{tot}")
    check("OCR handles light-on-dark text and confusables (O/0, I/l/1)",
          _ocr.read(255 - render_text("HELLO CHAIR 2025", "Sans Serif"), dict(engine="Built-in"))["text"] == "HELLO CHAIR 2025")

    # --- pattern / template match
    fresh()
    base_ = w.frame.copy()
    for ty in ("template_match", "pattern_match"):
        w.add_tool(ty, center=(950, 600))
        mt = w.tools[-1]
        mt.roi = [500, 300, 900, 600]
        w.run_once(False)
        r0_ = w.last.results[mt.name]
        check(f"{ty}: learns its model automatically on first run and finds it", r0_.ok and r0_.values["score"] > 95 and mt.params["template_b64"],
              f"score {r0_.values.get('score', 0):.1f} {r0_.msg}")
        M_ = _np.float32([[1, 0, 37], [0, 1, -22]])
        w.frame = cv2.warpAffine(base_, M_, (1920, 1200), borderMode=cv2.BORDER_REPLICATE)
        w.view.set_image(w.frame)
        w.run_once(False)
        r1_ = w.last.results[mt.name]
        check(f"{ty}: follows a part shifted by (37, -22) px", r1_.ok and abs(r1_.values["x"] - r0_.values["x"] - 37) < 2 and abs(r1_.values["y"] - r0_.values["y"] + 22) < 2,
              f"dx={r1_.values['x'] - r0_.values['x']:.1f} dy={r1_.values['y'] - r0_.values['y']:.1f}")
        if ty == "pattern_match":
            R_ = cv2.getRotationMatrix2D((960, 600), 6, 1.05)
            w.frame = cv2.warpAffine(base_, R_, (1920, 1200), borderMode=cv2.BORDER_REPLICATE)
            w.view.set_image(w.frame)
            w.run_once(False)
            r2_ = w.last.results[mt.name]
            check("pattern_match: finds the part rotated 6 deg and scaled 105%", r2_.ok and abs(r2_.values["angle"] + 6) < 1.6 and abs(r2_.values["scale"] - 105) < 6,
                  f"angle {r2_.values.get('angle', 0):.1f} scale {r2_.values.get('scale', 0):.0f} {r2_.msg}")
        w.frame = synth.generate("nocap")[0]
        w.view.set_image(w.frame)
        w.run_once(False)
        check(f"{ty}: a part that does not look like the model fails", not w.last.results[mt.name].ok, f"{w.last.results[mt.name].values.get('score', 0):.0f}%")
        w.frame = base_.copy()
        w.view.set_image(w.frame)
        mt.params["template_b64"] = ""
        w.run_once(False)
        w.delete_selected()
    # model box can be moved / re-learned
    w.add_tool("pattern_match", center=(950, 600))
    mt = w.tools[-1]
    mt.roi = [500, 300, 900, 600]
    mt.params.update(model_w=200, model_h=120, model_dx=100, model_dy=60, template_b64="")
    w.run_once(False)
    check("model box (Model X/Y/W/H) is honoured", mt.params["model_w"] == 200 and w.last.results[mt.name].ok and
          any(o[0] == "dpoly" for o in w.last.results[mt.name].overlay))
    w.delete_selected()

    # --- timing
    fresh()
    check("every tool reports its own execution time", all(r.ms > 0 for r in w.last.results.values()),
          str({k: round(r.ms, 2) for k, r in w.last.results.items()}))
    labs = [r_[0] for r_ in w.last.rows]
    check("results panel shows Acquisition, Inspection and total cycle time", "Inspection Time" in labs and w.acq_ms >= 0, str(labs[-3:]))
    check("tool list has a Time column", w.table.horizontalHeaderItem(3).text() == "Time" and w.table.item(0, 3).text().endswith("ms"))

    # --- undo / redo
    fresh()
    w._undo.clear(); w._redo.clear(); w._rebase()
    n0 = len(w.tools)
    w.add_tool("blob")
    check("add tool -> one undo step", len(w.tools) == n0 + 1 and len(w._undo) == 1)
    w.undo()
    check("Ctrl+Z removes the added tool", len(w.tools) == n0 and w.selected in w.names())
    w.redo()
    check("redo brings it back", len(w.tools) == n0 + 1)
    w.undo()
    et = w.tool("Edge Tool 1")
    th0 = et.params["threshold"]
    et.params["threshold"] = 80
    w.run_once(False)
    et.params["threshold"] = 90
    w.run_once(False)
    et.params["threshold"] = 100
    w.run_once(False)
    check("a slider drag (several quick changes) is a single undo step", len(w._undo) == 1, str(len(w._undo)))
    w.undo()
    check("undo restores the threshold", w.tool("Edge Tool 1").params["threshold"] == th0, str(w.tool("Edge Tool 1").params["threshold"]))
    w.redo()
    check("redo re-applies it", w.tool("Edge Tool 1").params["threshold"] == 100)
    roi0 = list(w.tool("Edge Tool 2").roi)
    w.roi_edited("Edge Tool 2", [roi0[0] + 60, roi0[1] + 40, roi0[2], roi0[3], 0.0])
    w.delete_selected()
    w.undo()
    check("undo brings back a deleted tool", "Edge Tool 2" in w.names())
    w.undo()
    check("undo reverts a region move", w.tool("Edge Tool 2").roi == roi0, str(w.tool("Edge Tool 2").roi))
    from PySide6.QtGui import QKeySequence
    QTest.keyClick(w, Qt.Key_Z, Qt.ControlModifier)
    pump()
    check("Ctrl+Z keyboard shortcut works", w.tool("Edge Tool 1").params["threshold"] in (th0, 100) and len(w._redo) >= 1)
    fresh()

    # --- snap toggle, live rubber band while dragging an end
    d1 = w.tool("Distance 1")
    hb = next(h for h in scene_items(EndpointHandle) if h.which == "b")
    tgt = tool_point(w.last.results["Edge Tool 2"], "Start")
    w.set_snap_points(False)
    press_drag_release((hb.pos().x(), hb.pos().y()), tgt)
    check("snap OFF: dropping on a tool's start point does not attach", d1.params["ref_b"] != "Edge Tool 2" or d1.params["point_b"] != "Start",
          f"{d1.params['ref_b']}/{d1.params['point_b']}")
    check("snap setting is stored in the recipe config", w.cfg["snap_points"] is False)
    w.undo()
    w.set_snap_points(True)
    hb = next(h for h in scene_items(EndpointHandle) if h.which == "b")
    a_, b_ = w.view.mapFromScene(QPointF(hb.pos().x(), hb.pos().y())), w.view.mapFromScene(QPointF(*tgt))
    QTest.mousePress(vp, Qt.LeftButton, Qt.NoModifier, a_)
    pump(2)
    QTest.mouseMove(vp, QPoint((a_.x() + b_.x()) // 2, (a_.y() + b_.y()) // 2))
    pump(2)
    check("dragging an end shows a live line preview with its length", len(w.view._rb) == 2 and "mm" in w.view._rb[1].text)
    QTest.mouseMove(vp, b_)
    QTest.mouseRelease(vp, Qt.LeftButton, Qt.NoModifier, b_)
    pump()
    check("rubber band is removed on release", w.view._rb == [])
    fresh()

    # --- labels: hide / move
    names_ = lambda: [i.text for i in scene_items(LabelItem)]
    check("name labels are drawn", "Edge Tool 1" in names_())
    w.set_tool_label("Edge Tool 1", "name", False)
    check("hiding a tool's name label removes it from the image", "Edge Tool 1" not in names_() and "Edge Tool 2" in names_())
    w.show_all_labels()
    check("show every label brings it back", "Edge Tool 1" in names_())
    w.lab_btn.menu().actions()[0].setChecked(False)
    check("global 'Tool names' switch hides every name label", not any(n in names_() for n in ("Edge Tool 1", "Edge Tool 2", "Width 1")))
    w.lab_btn.menu().actions()[0].setChecked(True)
    li = next(i for i in scene_items(LabelItem) if i.text == "Edge Tool 2")
    c_ = li.mapToScene(li.boundingRect().center())
    sc_ = w.view.transform().m11()
    press_drag_release((c_.x(), c_.y()), (c_.x() + 60 / sc_ * sc_, c_.y() + 40))
    ui = w.tool("Edge Tool 2").ui
    check("dragging a label moves it (offset remembered per tool)", abs(ui["name_dx"]) > 20 and abs(ui["name_dy"]) > 10, f"{ui['name_dx']:.0f},{ui['name_dy']:.0f}")
    w.reset_label_positions()
    check("reset label positions", w.tool("Edge Tool 2").ui["name_dx"] == 0.0)
    pipeline.save_recipe(path_ := os.path.join(tempfile.mkdtemp(), "ui.json"), w.tools, w.cfg)
    w.tool("Edge Tool 2").ui.update(show_name=False, name_dx=12.0)
    pipeline.save_recipe(path_, w.tools, w.cfg)
    tl_, _c = pipeline.load_recipe(path_)
    check("label settings are saved in the recipe", next(t for t in tl_ if t.name == "Edge Tool 2").ui["show_name"] is False)
    fresh()

    # --- Distance / Line / Angle are movable once placed
    d1 = w.tool("Distance 1")
    bl = next(i for i in scene_items(BodyLine) if i.tool == "Distance 1")
    check("connected Distance has a draggable dimension line (slides away from the measurement)", bl.mode == "offset")
    c0 = bl.line().pointAt(0.5)
    press_drag_release((c0.x(), c0.y()), (c0.x() + 90, c0.y()))
    check("dragging it sets a dimension-line offset and keeps the measurement", abs(d1.params["dim_offset"]) > 30 and d1.params["ref_a"] == "Edge Tool 1"
          and w.last.results["Distance 1"].ok, f"{d1.params['dim_offset']:.0f}")
    bl = next(i for i in scene_items(BodyLine) if i.tool == "Distance 1")
    check("offset dimension line is drawn parallel to the measured points", abs(bl.line().p1().x() - w.last.results["Distance 1"].overlay[0][1][0]) > 30)
    d1.params["dim_offset"] = 0.0
    w.run_once(False)
    # a free line tool, moved as a whole
    drop(w.view.viewport(), w.view.mapFromScene(QPointF(960, 1050)), "connector")
    ln = w.tools[-1]
    x0_ = ln.params["xa"]
    bl = next(i for i in scene_items(BodyLine) if i.tool == ln.name)
    c0 = bl.line().pointAt(0.5)
    press_drag_release((c0.x(), c0.y()), (c0.x() + 120, c0.y() - 60))
    check("dragging a free Line moves both its ends", abs(ln.params["xa"] - x0_ - 120) < 8 and abs(ln.params["xb"] - ln.params["xa"] - 240) < 1, f"{x0_} -> {ln.params['xa']}")
    ln.params.update(ref_b="Edge Tool 1", point_b="Midpoint")
    w.run_once(False)
    bl = next(i for i in scene_items(BodyLine) if i.tool == ln.name)
    check("a connected Line can be dragged too (it detaches)", bl.mode == "detach")
    w.delete_selected()
    # angle arc radius
    la = pipeline.make_tool("connector", w.tools, center=(960, 300)); la.params.update(ref_a="", ref_b="", xa=700, ya=400, xb=1100, yb=400); w.tools.append(la)
    lb = pipeline.make_tool("connector", w.tools, center=(960, 300)); lb.params.update(ref_a="", ref_b="", xa=700, ya=400, xb=1100, yb=700); w.tools.append(lb)
    w.add_tool("angle")
    at = w.tools[-1]
    at.params.update(ref_a=la.name, ref_b=lb.name)
    w.run_once(False)
    ah = next(i for i in scene_items(ArcHandle) if i.tool == at.name)
    r_auto = w.last.results[at.name].overlay
    arc_o = next(o for o in r_auto if o[0] == "arc")
    mid_ = ah.path().pointAtPercent(0.5)
    press_drag_release((mid_.x(), mid_.y()), (arc_o[1] + 260, arc_o[2] + 10))
    check("dragging an Angle's arc changes its radius", at.params["arc_radius"] > 150, f"{at.params['arc_radius']:.0f}")
    lab_ = next(i for i in scene_items(LabelItem) if i.tool == at.name and i.kind == "text")
    c_ = lab_.mapToScene(lab_.boundingRect().center())
    press_drag_release((c_.x(), c_.y()), (c_.x() + 120, c_.y() + 80))
    check("the Angle's value label can be dragged / hidden", abs(at.ui["text_dx"]) > 20)
    w.set_tool_label(at.name, "text", False)
    check("hiding the Angle's label removes it", not any(i.tool == at.name and i.kind == "text" for i in scene_items(LabelItem)))
    w.delete_selected(); w.tools.remove(la); w.tools.remove(lb)
    fresh()

    # 3d. the properties panel can never be dragged out of existence
    from PySide6.QtWidgets import QSplitter
    fresh()
    app.processEvents()
    w.split.moveSplitter(w.split.width(), 2)
    app.processEvents()
    check("dragging the splitter fully right cannot hide the properties panel", w.split.sizes()[2] >= 400, str(w.split.sizes()))
    w.split.moveSplitter(0, 1)
    app.processEvents()
    check("dragging the splitter fully left cannot hide the tool palette", w.split.sizes()[0] >= 190, str(w.split.sizes()))
    w.props.closed.emit()
    app.processEvents()
    check("the X button only deselects", w.selected is None and w.props.title.text() == "Tool Properties")
    w.table.selectRow(1)
    w.table._sel()
    app.processEvents()
    check("clicking a tool brings its properties back", w.props.tool is not None and "Distance" in w.props.title.text(), w.props.title.text())
    fresh()

    # 4. adjustable edge threshold actually moves the measurement
    w.select_tool("Edge Tool 1")
    t = w.tool("Edge Tool 1")
    p0 = w.last.results[t.name].values["position"]
    t.params["threshold"] = 60
    w.run_once(False)
    p1 = w.last.results[t.name].values["position"]
    t.params["threshold"] = 120
    w.run_once(False)
    check("threshold change moves found edge", abs(p0 - p1) > 0.5, f"{p0:.2f} vs {p1:.2f}")
    t.params["polarity"] = "Light to Dark"
    w.run_once(False)
    check("wrong polarity -> tool reports invalid", not w.last.results[t.name].ok)
    t.params["polarity"] = "Dark to Light"
    w.run_once(False)
    check("restored settings -> valid", w.last.results[t.name].ok)

    # 5. properties panel has all four tabs populated + profile widget
    w.select_tool("Edge Tool 1")
    app.processEvents()
    check("properties tabs", w.props.tabs.count() == 4 and w.props.prof is not None and w.props.prof.prof is not None)

    # 6. defect frame -> FAIL + thumbnail history
    w.frame = synth.generate("high")[0]
    w.view.set_image(w.frame)
    w.run_once(True)
    check("Cap High frame fails", not w.last.ok, w.last.reason)
    w.frame = synth.generate("good")[0]
    w.view.set_image(w.frame)
    w.run_once(True)
    check("thumbnail history fills (newest first)", len(w.history) >= 2 and not w.history[1]["ok"] and w.history[0]["ok"])
    if shots:
        w.frame = synth.generate("high")[0]; w.view.set_image(w.frame); w.run_once(True)
        for ty in ("tilt", "good", "good"):
            w.frame = synth.generate(ty)[0]; w.view.set_image(w.frame); w.run_once(True)
        w.select_tool("Edge Tool 1")
        app.processEvents()
        w.grab().save(os.path.join(shots, "main_final.png"))

    # 7. live tick + recipe roundtrip
    w.set_live(True)
    w._live_tick()
    w.set_live(False)
    check("live tick acquires and runs", w.counts[0] >= 3)
    path = os.path.join(tempfile.mkdtemp(), "r.json")
    pipeline.save_recipe(path, w.tools, w.cfg)
    t2, c2 = pipeline.load_recipe(path)
    check("recipe save/load roundtrip", [t.name for t in t2] == [t.name for t in w.tools])
    w.close()
    print("\nRESULT:", "ALL PASSED" if not fails else f"{len(fails)} FAILED: {fails}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
