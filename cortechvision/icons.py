"""Programmatically drawn icons (no image assets needed)."""
import math
from PySide6.QtCore import Qt, QPointF, QRectF
from PySide6.QtGui import QColor, QIcon, QPainter, QPen, QPixmap, QPolygonF, QBrush

_cache = {}


def _pm(size, fn, color):
    pm = QPixmap(size, size)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    pen = QPen(QColor(color), max(1.6, size / 13))
    pen.setCapStyle(Qt.RoundCap)
    pen.setJoinStyle(Qt.RoundJoin)
    p.setPen(pen)
    p.setBrush(Qt.NoBrush)
    p.scale(size / 24.0, size / 24.0)
    fn(p, QColor(color))
    p.end()
    return pm


def _poly(p, pts, close=True):
    q = QPolygonF([QPointF(*a) for a in pts])
    p.drawPolygon(q) if close else p.drawPolyline(q)


def _fill(p, c):
    p.setBrush(QBrush(c))


DRAW = {
    "line_edge": lambda p, c: (p.drawLine(4, 20, 20, 4)),
    "rect_edge": lambda p, c: p.drawRect(QRectF(4, 5, 16, 14)),
    "circle_edge": lambda p, c: p.drawEllipse(QRectF(4, 4, 16, 16)),
    "edge_pair": lambda p, c: (p.drawLine(4, 6, 4, 18), p.drawLine(20, 6, 20, 18), p.drawLine(4, 12, 20, 12)),
    "blob": lambda p, c: (p.setPen(QPen(c, 1.8, Qt.DashLine)), p.drawEllipse(QRectF(4, 4, 16, 16)), p.drawEllipse(QRectF(9, 9, 6, 6))),
    "contour": lambda p, c: _poly(p, [(5, 8), (12, 3), (19, 8), (19, 16), (12, 21), (5, 16)]),
    "corner": lambda p, c: (p.drawLine(8, 4, 8, 20), p.drawLine(5, 4, 11, 4), p.drawLine(5, 20, 11, 20)),
    "line_fit": lambda p, c: (p.drawLine(4, 19, 20, 5), _fill(p, c), p.drawEllipse(QRectF(6, 12, 2.6, 2.6)), p.drawEllipse(QRectF(14, 6, 2.6, 2.6))),
    "circle_fit": lambda p, c: (p.drawEllipse(QRectF(4, 4, 16, 16)), _fill(p, c), p.drawEllipse(QRectF(11, 11, 2, 2))),
    "distance": lambda p, c: (p.drawLine(5, 20, 19, 4), p.drawLine(5, 20, 5, 14), p.drawLine(5, 20, 11, 20), p.drawLine(19, 4, 19, 10), p.drawLine(19, 4, 13, 4)),
    "caliper": lambda p, c: (p.drawLine(4, 4, 4, 20), p.drawLine(20, 4, 20, 20), p.drawLine(4, 12, 20, 12), p.drawLine(4, 12, 8, 9), p.drawLine(4, 12, 8, 15)),
    "gap_width": lambda p, c: (p.drawLine(3, 6, 3, 18), p.drawLine(21, 6, 21, 18), p.drawLine(9, 12, 15, 12), p.drawLine(3, 12, 6, 12), p.drawLine(18, 12, 21, 12)),
    "pattern_match": lambda p, c: (p.drawRect(QRectF(4, 4, 16, 16)), p.drawRect(QRectF(9, 9, 6, 6))),
    "template_match": lambda p, c: (p.drawRect(QRectF(4, 4, 16, 16)), p.drawLine(4, 12, 20, 12), p.drawLine(12, 4, 12, 20), p.drawLine(8, 8, 9, 9)),
    "midpoint": lambda p, c: (p.drawLine(4, 12, 20, 12), _fill(p, c), p.drawEllipse(QRectF(10.5, 10.5, 3, 3))),
    "intersection": lambda p, c: (p.drawLine(4, 4, 20, 20), p.drawLine(4, 20, 20, 4)),
    "angle": lambda p, c: (p.drawLine(4, 20, 20, 20), p.drawLine(4, 20, 17, 6), p.drawArc(QRectF(-2, 14, 14, 12), 0, 50 * 16)),
    "classify_yolo": lambda p, c: (p.drawRect(QRectF(4, 4, 16, 16)), p.drawLine(8, 12, 11, 15), p.drawLine(11, 15, 17, 8)),
    "color_classify": lambda p, c: (p.drawEllipse(QRectF(4, 4, 16, 16)), p.drawLine(12, 4, 12, 20), p.drawLine(4, 12, 20, 12)),
    "decision": lambda p, c: _poly(p, [(12, 3), (21, 12), (12, 21), (3, 12)]),
    "range_check": lambda p, c: (p.drawLine(3, 12, 21, 12), p.drawLine(7, 7, 7, 17), p.drawLine(17, 7, 17, 17)),
    "digital_output": lambda p, c: (p.drawRect(QRectF(5, 5, 14, 14)), p.drawLine(2, 9, 5, 9), p.drawLine(2, 15, 5, 15), p.drawLine(19, 12, 22, 12)),
    "csv_log": lambda p, c: (p.drawRect(QRectF(5, 3, 14, 18)), p.drawLine(8, 9, 16, 9), p.drawLine(8, 13, 16, 13), p.drawLine(8, 17, 13, 17)),
    # toolbar
    "new": lambda p, c: (_poly(p, [(6, 3), (14, 3), (19, 8), (19, 21), (6, 21)]), p.drawLine(14, 3, 14, 8), p.drawLine(14, 8, 19, 8)),
    "open": lambda p, c: _poly(p, [(3, 6), (9, 6), (11, 9), (20, 9), (20, 19), (3, 19)]),
    "save": lambda p, c: (p.drawRect(QRectF(4, 4, 16, 16)), p.drawRect(QRectF(8, 4, 8, 6)), p.drawRect(QRectF(7, 14, 10, 6))),
    "live": lambda p, c: (_fill(p, c), _poly(p, [(7, 4), (20, 12), (7, 20)])),
    "snap": lambda p, c: (p.drawRoundedRect(QRectF(3, 7, 18, 13), 2, 2), p.drawEllipse(QRectF(8, 9.5, 8, 8)), p.drawLine(8, 7, 10, 4), p.drawLine(10, 4, 14, 4), p.drawLine(14, 4, 16, 7)),
    "run": lambda p, c: (_fill(p, c), _poly(p, [(7, 4), (20, 12), (7, 20)])),
    "stop": lambda p, c: (_fill(p, c), p.drawRoundedRect(QRectF(6, 6, 12, 12), 2, 2)),
    "config": lambda p, c: (p.drawEllipse(QRectF(8, 8, 8, 8)), [p.drawLine(12 + 6 * math.cos(a * math.pi / 4), 12 + 6 * math.sin(a * math.pi / 4), 12 + 9.5 * math.cos(a * math.pi / 4), 12 + 9.5 * math.sin(a * math.pi / 4)) for a in range(8)], p.drawEllipse(QRectF(4.5, 4.5, 15, 15))),
    "camera": lambda p, c: (p.drawRoundedRect(QRectF(3, 7, 18, 13), 2, 2), p.drawEllipse(QRectF(8, 9.5, 8, 8)), p.drawLine(8, 7, 10, 4), p.drawLine(10, 4, 14, 4), p.drawLine(14, 4, 16, 7)),
    "io": lambda p, c: (p.drawEllipse(QRectF(9.5, 9.5, 5, 5)), [p.drawLine(12, 12, 12 + 8 * math.cos(a), 12 + 8 * math.sin(a)) for a in (0.3, 2.4, 4.5)], [p.drawEllipse(QRectF(12 + 8 * math.cos(a) - 2, 12 + 8 * math.sin(a) - 2, 4, 4)) for a in (0.3, 2.4, 4.5)]),
    "help": lambda p, c: (p.drawEllipse(QRectF(3, 3, 18, 18)), p.drawArc(QRectF(8.5, 7, 7, 6), 0, 180 * 16), p.drawLine(12, 13, 12, 15), p.drawPoint(12, 18)),
    "plus": lambda p, c: (p.drawLine(12, 5, 12, 19), p.drawLine(5, 12, 19, 12)),
    "copy": lambda p, c: (p.drawRect(QRectF(8, 8, 11, 11)), p.drawPolyline(QPolygonF([QPointF(6, 15), QPointF(5, 15), QPointF(5, 5), QPointF(15, 5), QPointF(15, 6)]))),
    "trash": lambda p, c: (p.drawLine(5, 7, 19, 7), p.drawRect(QRectF(7, 7, 10, 13)), p.drawLine(10, 4, 14, 4), p.drawLine(10, 10, 10, 17), p.drawLine(14, 10, 14, 17)),
    "up": lambda p, c: (p.drawLine(12, 19, 12, 5), p.drawLine(6, 11, 12, 5), p.drawLine(18, 11, 12, 5)),
    "down": lambda p, c: (p.drawLine(12, 5, 12, 19), p.drawLine(6, 13, 12, 19), p.drawLine(18, 13, 12, 19)),
    "zoom_in": lambda p, c: (p.drawEllipse(QRectF(4, 4, 12, 12)), p.drawLine(14, 14, 20, 20), p.drawLine(7, 10, 13, 10), p.drawLine(10, 7, 10, 13)),
    "zoom_out": lambda p, c: (p.drawEllipse(QRectF(4, 4, 12, 12)), p.drawLine(14, 14, 20, 20), p.drawLine(7, 10, 13, 10)),
    "hand": lambda p, c: (p.drawRoundedRect(QRectF(7, 10, 11, 10), 3, 3), [p.drawLine(x, 10, x, 4 + abs(x - 11)) for x in (8.5, 11, 13.5, 16)]),
    "check": lambda p, c: (p.setPen(QPen(c, 3.2, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)), p.drawPolyline(QPolygonF([QPointF(4, 13), QPointF(10, 19), QPointF(20, 6)]))),
    "cross": lambda p, c: (p.setPen(QPen(c, 3.2, Qt.SolidLine, Qt.RoundCap)), p.drawLine(6, 6, 18, 18), p.drawLine(18, 6, 6, 18)),
    "script": lambda p, c: (p.drawPolyline(QPolygonF([QPointF(9, 6), QPointF(3, 12), QPointF(9, 18)])), p.drawPolyline(QPolygonF([QPointF(15, 6), QPointF(21, 12), QPointF(15, 18)])), p.drawLine(13.5, 5, 10.5, 19)),
    "connector": lambda p, c: (_fill(p, c), p.drawEllipse(QRectF(3, 15, 5, 5)), p.drawEllipse(QRectF(16, 4, 5, 5)), p.setPen(QPen(c, 1.8)), p.drawLine(7, 16, 17, 8)),
    "image": lambda p, c: (p.drawRoundedRect(QRectF(3, 4, 18, 16), 2, 2), p.drawEllipse(QRectF(7, 8, 3.5, 3.5)), p.drawPolyline(QPolygonF([QPointF(3, 18), QPointF(9, 13), QPointF(13, 16), QPointF(17, 11), QPointF(21, 16)]))),
    "rotate": lambda p, c: (p.drawArc(QRectF(4, 4, 16, 16), 40 * 16, 270 * 16), p.drawLine(18, 4, 18, 9), p.drawLine(18, 9, 13, 9)),
    "text": lambda p, c: (p.drawLine(5, 6, 19, 6), p.drawLine(12, 6, 12, 19), p.drawLine(9, 19, 15, 19)),
    "ocr": lambda p, c: (p.drawRect(QRectF(3, 4, 18, 16)), p.drawLine(8, 16, 12, 7), p.drawLine(12, 7, 16, 16), p.drawLine(9.5, 13, 14.5, 13)),
    "ocv": lambda p, c: (p.drawRect(QRectF(3, 4, 18, 16)), p.drawLine(7, 12, 10, 15), p.drawLine(10, 15, 17, 8)),
    "undo": lambda p, c: (p.drawPolyline(QPolygonF([QPointF(9, 5), QPointF(4, 10), QPointF(9, 15)])), p.drawArc(QRectF(4, 7, 16, 12), 90 * 16, -180 * 16), p.drawLine(4, 10, 12, 10)),
    "redo": lambda p, c: (p.drawPolyline(QPolygonF([QPointF(15, 5), QPointF(20, 10), QPointF(15, 15)])), p.drawArc(QRectF(4, 7, 16, 12), 90 * 16, 180 * 16), p.drawLine(20, 10, 12, 10)),
    "magnet": lambda p, c: (p.drawArc(QRectF(5, 4, 14, 14), 0, 180 * 16), p.drawLine(5, 11, 5, 19), p.drawLine(19, 11, 19, 19), p.drawLine(3, 19, 7, 19), p.drawLine(17, 19, 21, 19)),
    "dot": lambda p, c: (_fill(p, c), p.drawEllipse(QRectF(3, 3, 18, 18))),
}


def icon(name, size=24, color="#cfe0f5"):
    key = (name, size, color)
    if key not in _cache:
        fn = DRAW.get(name, DRAW["line_edge"])
        _cache[key] = QIcon(_pm(size, fn, color))
    return _cache[key]


def pixmap(name, size=18, color="#cfe0f5"):
    return _pm(size, DRAW.get(name, DRAW["line_edge"]), color)
