"""Custom Qt widgets: canvas, palette, tool list, properties, results, thumbnails."""
import math

import numpy as np
from PySide6.QtCore import Qt, Signal, QPointF, QRectF, QRect, QMimeData, QSize, QTimer
from PySide6.QtGui import (QFontDatabase, QColor, QFont, QFontMetrics, QImage, QPainter, QPen, QBrush, QPixmap,
                           QLinearGradient, QPolygonF, QCursor, QDrag)
from PySide6.QtWidgets import (QPlainTextEdit, QAbstractItemView, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog,
                               QFormLayout, QFrame, QGraphicsEllipseItem, QGraphicsItem, QGraphicsLineItem,
                               QGraphicsPathItem, QGraphicsPixmapItem, QGraphicsPolygonItem, QGraphicsRectItem,
                               QGraphicsScene, QGraphicsView, QGridLayout, QHBoxLayout, QHeaderView, QLabel,
                               QLineEdit, QPushButton, QScrollArea, QSlider, QSpinBox, QTabWidget,
                               QTableWidget, QTableWidgetItem, QToolButton, QTreeWidget, QTreeWidgetItem,
                               QVBoxLayout, QWidget)
from PySide6.QtGui import QGuiApplication, QPainterPath, QPainterPathStroker

from . import icons
from .tools import PALETTE, PALETTE_LABELS, POINTS, REGISTRY, depends_on, tool_point

MIME = "application/x-cortechvision-tool"
GREEN, RED, YELLOW, BLUE = "#27e040", "#ff3b30", "#ffd21f", "#2f7bff"


def bgr_to_pixmap(bgr, size=None):
    h, w = bgr.shape[:2]
    qi = QImage(bgr.data, w, h, 3 * w, QImage.Format_BGR888).copy()
    pm = QPixmap.fromImage(qi)
    return pm.scaled(size, Qt.KeepAspectRatio, Qt.SmoothTransformation) if size else pm


# ------------------------------------------------------------------ palette
class ToolPalette(QTreeWidget):
    toolActivated = Signal(str)

    def __init__(self):
        super().__init__()
        self.setHeaderHidden(True)
        self.setDragEnabled(True)
        self.setDragDropMode(QAbstractItemView.DragOnly)
        self.setIconSize(QSize(20, 20))
        self.setIndentation(14)
        self.setExpandsOnDoubleClick(False)
        for gi, (group, classes) in enumerate(PALETTE.items()):
            g = QTreeWidgetItem([group])
            g.setFlags(Qt.ItemIsEnabled)
            self.addTopLevelItem(g)
            for cls in classes:
                it = QTreeWidgetItem([PALETTE_LABELS.get((group, cls.TYPE), cls.LABEL)])
                it.setIcon(0, icons.icon(cls.TYPE, 20, "#e6f0ff"))
                it.setData(0, Qt.UserRole, cls.TYPE)
                it.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable | Qt.ItemIsDragEnabled)
                it.setToolTip(0, "Drag onto the image or the tool list (double-click to add)")
                g.addChild(it)
            g.setExpanded(gi == 0)
        self.itemDoubleClicked.connect(self._dbl)
        self.itemClicked.connect(lambda it, c: it.childCount() and it.setExpanded(not it.isExpanded()))

    def _dbl(self, it, col):
        t = it.data(0, Qt.UserRole)
        if t:
            self.toolActivated.emit(t)

    def mimeData(self, items):
        md = QMimeData()
        t = items[0].data(0, Qt.UserRole) if items else None
        if t:
            md.setData(MIME, t.encode())
            md.setText(t)
        return md


# -------------------------------------------------------------- canvas items
class LabelItem(QGraphicsItem):
    """A text chip on the image. With a `view` it can be dragged (the offset from its home position is remembered
    per tool) and has a right-click menu (hide / reset)."""

    def __init__(self, text, color, align="left", view=None, tool=None, kind=None, home=None):
        super().__init__()
        self.setFlag(QGraphicsItem.ItemIgnoresTransformations)
        self.text, self.color, self.align = text, QColor(color), align
        self.view, self.tool, self.kind, self.home = view, tool, kind, home
        self._moved, self._off = False, QPointF()
        if view is not None and tool is not None:
            self.setAcceptedMouseButtons(Qt.LeftButton | Qt.RightButton)
            self.setCursor(Qt.OpenHandCursor)
            self.setToolTip("Drag to move this label. Right-click: hide / reset position.")
        else:
            self.setAcceptedMouseButtons(Qt.NoButton)
        self.font = QFont("Sans Serif", 10)
        self.font.setBold(True)
        fm = QFontMetrics(self.font)
        self.lines = text.split("\n")
        self.w = max(fm.horizontalAdvance(l) for l in self.lines) + 18
        self.h = fm.height() * len(self.lines) + 8
        self.setZValue(9)

    def _x(self):
        return -self.w if self.align == "right" else 0

    def boundingRect(self):
        return QRectF(self._x() - 2, -2, self.w + 4, self.h + 4)

    def paint(self, p, opt, widget=None):
        p.setRenderHint(QPainter.Antialiasing)
        p.setBrush(QColor(8, 16, 28, 215))
        p.setPen(QPen(self.color, 2))
        p.drawRoundedRect(QRectF(self._x(), 0, self.w, self.h), 3, 3)
        p.setFont(self.font)
        p.setPen(self.color)
        p.drawText(QRectF(self._x(), 0, self.w, self.h), Qt.AlignCenter, self.text)

    def mousePressEvent(self, e):
        if e.button() == Qt.RightButton:
            self.view.labelContext.emit(self.tool, self.kind, e.screenPos())
            e.accept()
            return
        self._moved, self._off = False, e.scenePos() - self.pos()
        self.view.dragging = True
        self.setCursor(Qt.ClosedHandCursor)
        e.accept()

    def mouseMoveEvent(self, e):
        self._moved = True
        self.setPos(e.scenePos() - self._off)

    def mouseReleaseEvent(self, e):
        if e.button() != Qt.LeftButton:
            return
        self.setCursor(Qt.OpenHandCursor)
        self.view.dragging = False
        if self._moved and self.home is not None:
            self.view.labelMoved.emit(self.tool, self.kind, self.pos().x() - self.home[0], self.pos().y() - self.home[1])


class BodyLine(QGraphicsLineItem):
    """The drawn line of a Distance / Line (Points) tool: drag it to move the whole tool (free ends), to detach & move a
    connected line, or to slide a connected Distance's dimension line away from the measured points."""

    def __init__(self, view, tool, a, b, pen, mode, base):
        super().__init__(a[0], a[1], b[0], b[1])
        self.view, self.tool, self.mode, self.base = view, tool, mode, base
        self.setPen(pen)
        self.setAcceptedMouseButtons(Qt.LeftButton)
        self.setCursor(Qt.SizeAllCursor)
        self.setToolTip({"move": "Drag to move this tool", "detach": "Drag to move (its ends become free points)",
                         "offset": "Drag to slide the dimension line away from the measured points"}[mode])
        self.ghost, self.start, self.moved = None, QPointF(), False

    def shape(self):
        path = QPainterPath()
        l = self.line()
        path.moveTo(l.p1())
        path.lineTo(l.p2())
        st = QPainterPathStroker()
        st.setWidth(14 / max(self.view.transform().m11(), 0.02))
        return st.createStroke(path)

    def boundingRect(self):
        return self.shape().boundingRect().united(super().boundingRect())

    def _ends(self, pos):
        (ax, ay), (bx, by) = self.base
        if self.mode == "offset":
            L = math.hypot(bx - ax, by - ay) or 1.0
            nx, ny = -(by - ay) / L, (bx - ax) / L
            off = (pos.x() - ax) * nx + (pos.y() - ay) * ny
            return (ax + nx * off, ay + ny * off, bx + nx * off, by + ny * off), off
        dx, dy = pos.x() - self.start.x(), pos.y() - self.start.y()
        return (ax + dx, ay + dy, bx + dx, by + dy), None

    def mousePressEvent(self, e):
        self.start, self.moved = e.scenePos(), False
        self.view.dragging = True
        g = QGraphicsLineItem()
        gp = QPen(QColor("#4dd0ff"), 2, Qt.DashLine)
        gp.setCosmetic(True)
        g.setPen(gp)
        g.setZValue(12)
        g.setAcceptedMouseButtons(Qt.NoButton)
        self.scene().addItem(g)
        self.ghost = g
        e.accept()

    def mouseMoveEvent(self, e):
        self.moved = True
        (x1, y1, x2, y2), _ = self._ends(e.scenePos())
        self.ghost.setLine(x1, y1, x2, y2)

    def mouseReleaseEvent(self, e):
        self.view.dragging = False
        if self.ghost is not None:
            self.scene().removeItem(self.ghost)
            self.ghost = None
        if not self.moved:
            self.view.toolClicked.emit(self.tool)
            return
        ends, off = self._ends(e.scenePos())
        if self.mode == "offset":
            self.view.paramEdited.emit(self.tool, "dim_offset", float(off))
        else:
            self.view.bodyMoved.emit(self.tool, self.mode, list(ends))


class ArcHandle(QGraphicsPathItem):
    """The arc of an Angle tool: drag towards / away from the corner to change its radius."""

    def __init__(self, view, tool, center, path, pen):
        super().__init__(path)
        self.view, self.tool, self.center = view, tool, center
        self.setPen(pen)
        self.setAcceptedMouseButtons(Qt.LeftButton)
        self.setCursor(Qt.SizeAllCursor)
        self.setToolTip("Drag to change the arc radius")
        self.ghost, self.moved = None, False

    def shape(self):
        st = QPainterPathStroker()
        st.setWidth(16 / max(self.view.transform().m11(), 0.02))
        return st.createStroke(self.path())

    def mousePressEvent(self, e):
        self.moved = False
        self.view.dragging = True
        g = QGraphicsEllipseItem()
        gp = QPen(QColor("#4dd0ff"), 2, Qt.DashLine)
        gp.setCosmetic(True)
        g.setPen(gp)
        g.setZValue(12)
        g.setAcceptedMouseButtons(Qt.NoButton)
        self.scene().addItem(g)
        self.ghost = g
        e.accept()

    def mouseMoveEvent(self, e):
        self.moved = True
        r = math.hypot(e.scenePos().x() - self.center[0], e.scenePos().y() - self.center[1])
        self.ghost.setRect(self.center[0] - r, self.center[1] - r, 2 * r, 2 * r)

    def mouseReleaseEvent(self, e):
        self.view.dragging = False
        if self.ghost is not None:
            self.scene().removeItem(self.ghost)
            self.ghost = None
        if self.moved:
            r = math.hypot(e.scenePos().x() - self.center[0], e.scenePos().y() - self.center[1])
            self.view.paramEdited.emit(self.tool, "arc_radius", float(max(8.0, r)))
        else:
            self.view.toolClicked.emit(self.tool)


class ROIItem(QGraphicsRectItem):
    """A rotatable region. Local rect is centred on the item origin; the item position is the region centre."""

    def __init__(self, tool, view, color, selected, eff):
        x, y, w, h, ang = eff
        super().__init__(QRectF(-w / 2, -h / 2, w, h))
        self.tool, self.view, self.color, self.sel = tool, view, QColor(color), selected
        self.setPos(x + w / 2, y + h / 2)
        self.setRotation(ang)
        self.setAcceptHoverEvents(True)
        self.setZValue(7 if selected else 5)
        self._mode = None
        self.heads = []                     # scene positions of scan-arrow heads (click one to reverse the scan)
        pen = QPen(self.color, 2)
        pen.setCosmetic(True)
        self.setPen(pen)
        self.setBrush(QColor(255, 210, 31, 18) if selected else Qt.NoBrush)

    def _head_hit(self, scene_pos):
        sc = self._sc()
        return any(math.hypot(h[0] - scene_pos.x(), h[1] - scene_pos.y()) * sc < 16 for h in self.heads)

    def _sc(self):
        return max(self.view.transform().m11(), 1e-6)

    def _handle(self):
        return QPointF(0, self.rect().top() - 32 / self._sc())

    def boundingRect(self):
        return super().boundingRect().adjusted(-40, -260, 40, 40)

    def shape(self):
        sc = self._sc()
        path = QPainterPath()
        path.addRect(self.rect().adjusted(-7 / sc, -7 / sc, 7 / sc, 7 / sc))
        if self.sel:
            path.addEllipse(self._handle(), 11 / sc, 11 / sc)
        return path

    def _zone(self, pos):
        sc, r = self._sc(), self.rect()
        if self.sel and (pos - self._handle()).manhattanLength() < 16 / sc:
            return "rot"
        m = 9 / sc
        if not r.adjusted(-m, -m, m, m).contains(pos):
            return None
        return (abs(pos.x() - r.left()) < m, abs(pos.x() - r.right()) < m,
                abs(pos.y() - r.top()) < m, abs(pos.y() - r.bottom()) < m)

    def hoverMoveEvent(self, e):
        z = self._zone(e.pos())
        if self.heads and self._head_hit(e.scenePos()):
            self.setCursor(Qt.PointingHandCursor)
            self.setToolTip("Scan direction - click the arrow head to reverse it")
            return
        self.setToolTip("")
        if z == "rot":
            cur = Qt.PointingHandCursor
        elif z and any(z):
            l, r, t, b = z
            cur = (Qt.SizeFDiagCursor if (l and t) or (r and b) else Qt.SizeBDiagCursor if (l and b) or (r and t)
                   else Qt.SizeHorCursor if (l or r) else Qt.SizeVerCursor)
        else:
            cur = Qt.SizeAllCursor
        self.setCursor(cur)

    def mousePressEvent(self, e):
        if e.button() != Qt.LeftButton:
            e.ignore()
            return
        z = self._zone(e.pos())
        self._mode = ("rotate", None) if z == "rot" else (("resize", z) if z and any(z) else ("move", None))
        self._start, self._r0 = e.scenePos(), QRectF(self.rect())
        self._pos0, self._ang0 = QPointF(self.pos()), self.rotation()
        self._moved = False
        self.view.dragging = True          # the overlay must not be rebuilt while a drag is in progress
        e.accept()

    def mouseMoveEvent(self, e):
        if not self._mode:
            return
        self._moved = True
        W, H = self.view.img_size
        d = e.scenePos() - self._start
        kind = self._mode[0]
        if kind == "move":
            self.setPos(QPointF(max(0, min(W, self._pos0.x() + d.x())), max(0, min(H, self._pos0.y() + d.y()))))
        elif kind == "resize":
            th = math.radians(self._ang0)
            c, s = math.cos(th), math.sin(th)
            dl = QPointF(c * d.x() + s * d.y(), -s * d.x() + c * d.y())      # drag expressed in the region's frame
            r = QRectF(self._r0)
            l, rr, t, b = self._mode[1]
            if l: r.setLeft(min(r.right() - 12, r.left() + dl.x()))
            if rr: r.setRight(max(r.left() + 12, r.right() + dl.x()))
            if t: r.setTop(min(r.bottom() - 12, r.top() + dl.y()))
            if b: r.setBottom(max(r.top() + 12, r.bottom() + dl.y()))
            cl = r.center()
            self.setRect(QRectF(-r.width() / 2, -r.height() / 2, r.width(), r.height()))
            self.setPos(self._pos0 + QPointF(c * cl.x() - s * cl.y(), s * cl.x() + c * cl.y()))
        else:
            v = e.scenePos() - self.pos()
            ang = math.degrees(math.atan2(v.y(), v.x())) + 90
            if e.modifiers() & Qt.ShiftModifier:
                ang = round(ang / 15) * 15
            self.setRotation(((ang + 180) % 360) - 180)

    def mouseReleaseEvent(self, e):
        if not self._mode:
            return
        self._mode = None
        self.view.dragging = False
        if not self._moved:
            if self.heads and self._head_hit(e.scenePos()):
                self.view.scanFlip.emit(self.tool.name)
            else:
                self.view.toolClicked.emit(self.tool.name)
            return
        r, c = self.rect(), self.pos()
        self.view.roiEdited.emit(self.tool.name, [int(round(c.x() - r.width() / 2)), int(round(c.y() - r.height() / 2)),
                                                  int(round(r.width())), int(round(r.height())),
                                                  round(self.rotation(), 1)])

    def contextMenuEvent(self, e):
        self.view.roiContext.emit(self.tool.name, e.screenPos())
        e.accept()

    def paint(self, p, opt, widget=None):
        super().paint(p, opt, widget)
        if self.sel:
            sc = self._sc()
            s = 7 / sc
            r = self.rect()
            p.setBrush(self.color)
            pen = QPen(self.color, 2)
            pen.setCosmetic(True)
            p.setPen(pen)
            p.drawLine(QPointF(0, r.top()), self._handle())
            p.drawEllipse(self._handle(), 6 / sc, 6 / sc)
            p.setPen(Qt.NoPen)
            for pt in (r.topLeft(), r.topRight(), r.bottomLeft(), r.bottomRight()):
                p.drawRect(QRectF(pt.x() - s / 2, pt.y() - s / 2, s, s))


class DiamondItem(QGraphicsPolygonItem):
    """Midpoint marker: shows where other tools can connect / anchor."""

    def __init__(self, x, y, color):
        super().__init__(QPolygonF([QPointF(0, -7), QPointF(7, 0), QPointF(0, 7), QPointF(-7, 0)]))
        self.setFlag(QGraphicsItem.ItemIgnoresTransformations)
        self.setPos(x, y)
        self.setBrush(QColor("#ffffff"))
        self.setPen(QPen(QColor(color), 2))
        self.setZValue(8)
        self.setAcceptedMouseButtons(Qt.NoButton)
        self.setToolTip("Midpoint - right-click a region to anchor or connect it here")


class ScanArrow(QGraphicsLineItem):
    """Shaft of a scan-direction arrow (decorative). Click the arrow HEAD to reverse the direction."""

    def __init__(self, p0, p1, color):
        super().__init__(p0[0], p0[1], p1[0], p1[1])
        pen = QPen(QColor(color), 3)
        pen.setCosmetic(True)
        pen.setCapStyle(Qt.RoundCap)
        self.setPen(pen)
        self.setOpacity(0.85)
        self.setAcceptedMouseButtons(Qt.NoButton)       # the shaft never steals clicks: grabbing the region still moves it


class ScanHead(QGraphicsPolygonItem):
    """Arrow head (decorative). The owning ROIItem turns a click on it into 'reverse scan direction'."""

    def __init__(self, tip, angle_deg, color):
        super().__init__(QPolygonF([QPointF(0, 0), QPointF(-14, -7), QPointF(-14, 7)]))
        self.setFlag(QGraphicsItem.ItemIgnoresTransformations)
        self.setPos(tip[0], tip[1])
        self.setRotation(angle_deg)
        self.setBrush(QColor(color))
        self.setPen(QPen(QColor(20, 20, 20), 1))
        self.setOpacity(0.9)
        self.setAcceptedMouseButtons(Qt.NoButton)


class EndpointHandle(QGraphicsEllipseItem):
    """Draggable end of a Distance / Line. While dragging, tool midpoints / ends / centres are shown and the handle snaps."""

    def __init__(self, view, tool_name, which, x, y, color, bound, other=None):
        super().__init__(-7, -7, 14, 14)
        self.view, self.tool_name, self.which, self._moved, self.other = view, tool_name, which, False, other
        self.setFlag(QGraphicsItem.ItemIgnoresTransformations)
        self.setPos(x, y)
        self.setBrush(QColor(77, 208, 255, 220) if bound else QColor(255, 255, 255, 200))
        self.setPen(QPen(QColor(color), 2))
        self.setZValue(10)
        self.setCursor(Qt.SizeAllCursor)
        self.setAcceptedMouseButtons(Qt.LeftButton)
        self.setToolTip(("Attached" if bound else "Free") + " end - drag it; it snaps to tool midpoints / ends / centres")

    def mousePressEvent(self, e):
        self._moved = False
        self.view.dragging = True
        self.view.begin_snap(self.tool_name)
        e.accept()

    def mouseMoveEvent(self, e):
        self._moved = True
        snap = self.view.snap_update(e.scenePos())
        pos = QPointF(*snap[2]) if snap else e.scenePos()
        self.setPos(pos)
        if self.other is not None:                      # live preview of the line / dimension being formed
            self.view.rubber_band(self.other, (pos.x(), pos.y()), self.tool_name)

    def mouseReleaseEvent(self, e):
        snap = self.view.snap_update(e.scenePos())
        self.view.end_snap()
        self.view.clear_rubber()
        self.view.dragging = False
        if self._moved:
            p = QPointF(*snap[2]) if snap else e.scenePos()
            self.view.endpointDropped.emit(self.tool_name, self.which, p.x(), p.y(), (snap[0], snap[1]) if snap else None)


class TextOverlayItem(QGraphicsItem):
    """On-image text from a Text Label tool. Drag it; drop on a snap point to attach it to a tool."""

    def __init__(self, view, tool_name, text, color, size, bg):
        super().__init__()
        self.view, self.tool_name, self.color, self.bg = view, tool_name, QColor(color), bg
        self.setFlag(QGraphicsItem.ItemIgnoresTransformations)
        self.font = QFont("Sans Serif")
        self.font.setPixelSize(int(size))
        self.font.setBold(True)
        fm = QFontMetrics(self.font)
        self.lines = text.split("\n")
        self.w = max(fm.horizontalAdvance(l) for l in self.lines) + 14
        self.h = fm.height() * len(self.lines) + 8
        self.lh = fm.height()
        self.setZValue(9)
        self.setCursor(Qt.SizeAllCursor)
        self.setAcceptedMouseButtons(Qt.LeftButton)
        self.setToolTip("Text label - drag to move; drop on a tool's midpoint to attach it")
        self._moved, self._off = False, QPointF()

    def boundingRect(self):
        return QRectF(-1, -1, self.w + 2, self.h + 2)

    def paint(self, p, opt, widget=None):
        p.setRenderHint(QPainter.Antialiasing)
        if self.bg:
            p.setBrush(QColor(8, 16, 28, 190))
            p.setPen(Qt.NoPen)
            p.drawRoundedRect(QRectF(0, 0, self.w, self.h), 4, 4)
        p.setFont(self.font)
        p.setPen(self.color)
        for i, l in enumerate(self.lines):
            p.drawText(QRectF(7, 4 + i * self.lh, self.w, self.lh), Qt.AlignLeft | Qt.AlignVCenter, l)

    def mousePressEvent(self, e):
        self._moved, self._off = False, e.scenePos() - self.pos()
        self.view.dragging = True
        self.view.begin_snap(self.tool_name)
        e.accept()

    def mouseMoveEvent(self, e):
        self._moved = True
        snap = self.view.snap_update(e.scenePos())
        self.setPos(QPointF(*snap[2]) if snap else e.scenePos() - self._off)

    def mouseReleaseEvent(self, e):
        snap = self.view.snap_update(e.scenePos())
        self.view.end_snap()
        self.view.dragging = False
        if self._moved:
            p = QPointF(*snap[2]) if snap else e.scenePos() - self._off
            self.view.endpointDropped.emit(self.tool_name, "text", p.x(), p.y(), (snap[0], snap[1]) if snap else None)


class DotItem(QGraphicsEllipseItem):
    def __init__(self, x, y, color, r=4.5):
        super().__init__(-r, -r, 2 * r, 2 * r)
        self.setFlag(QGraphicsItem.ItemIgnoresTransformations)
        self.setPos(x, y)
        self.setBrush(QColor(color))
        self.setPen(QPen(QColor(20, 20, 20), 1))
        self.setZValue(8)
        self.setAcceptedMouseButtons(Qt.NoButton)


# -------------------------------------------------------------------- canvas
class ImageView(QGraphicsView):
    toolClicked = Signal(str)
    roiEdited = Signal(str, list)
    toolDropped = Signal(str, QPointF)
    pixelInfo = Signal(int, int, int)
    zoomChanged = Signal(float)
    roiContext = Signal(str, object)
    filesDropped = Signal(list)
    scanFlip = Signal(str)
    endpointDropped = Signal(str, str, float, float, object)
    labelMoved = Signal(str, str, float, float)
    labelContext = Signal(str, str, object)
    bodyMoved = Signal(str, str, list)
    paramEdited = Signal(str, str, float)

    def __init__(self):
        super().__init__()
        self.setScene(QGraphicsScene(self))
        self.setBackgroundBrush(QColor("#05080d"))
        self.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        self.setAcceptDrops(True)
        self.setMouseTracking(True)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.AnchorViewCenter)
        self.setFrameShape(QFrame.NoFrame)
        self.img_size = (1920, 1200)
        self._pix = None
        self._bgr = None
        self._gray = None
        self._items = []
        self._fit = True
        self._cross = []
        self.dragging = False
        self.snap_provider = None
        self._snap_c, self._snap_items, self._snap_hl = [], [], None
        self.snap_enabled = True                      # Alt inverts this while dragging
        self.show_names, self.show_values, self.show_msgs, self.show_text_tools = True, True, True, True
        self.mm_per_px = 0.0093
        self._rb = []

    # --- image
    def set_image(self, bgr):
        import cv2
        h, w = bgr.shape[:2]
        self._bgr = bgr
        self._gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        pm = bgr_to_pixmap(bgr)
        first = self._pix is None or self.img_size != (w, h)
        self.img_size = (w, h)
        if self._pix is None:
            self._pix = self.scene().addPixmap(pm)
            self._pix.setZValue(0)
        else:
            self._pix.setPixmap(pm)
        self.scene().setSceneRect(0, 0, w, h)
        for c in self._cross:
            self.scene().removeItem(c)
        pen = QPen(QColor(BLUE), 1.3, Qt.DashLine)
        pen.setCosmetic(True)
        self._cross = [QGraphicsLineItem(w / 2, 0, w / 2, h), QGraphicsLineItem(0, h / 2, w, h / 2)]
        for c in self._cross:
            c.setPen(pen)
            c.setZValue(1)
            c.setAcceptedMouseButtons(Qt.NoButton)
            self.scene().addItem(c)
        if first and self._fit:
            self.fit()

    def fit(self):
        self._fit = True
        self.fitInView(self.sceneRect(), Qt.KeepAspectRatio)
        self.zoomChanged.emit(self.transform().m11() * 100)

    def set_zoom(self, pct):
        self._fit = False
        self.resetTransform()
        self.scale(pct / 100, pct / 100)
        self.zoomChanged.emit(pct)

    def zoom_by(self, f):
        self._fit = False
        self.scale(f, f)
        self.zoomChanged.emit(self.transform().m11() * 100)

    def set_hand(self, on):
        self.setDragMode(QGraphicsView.ScrollHandDrag if on else QGraphicsView.NoDrag)

    def wheelEvent(self, e):
        self.zoom_by(1.15 if e.angleDelta().y() > 0 else 1 / 1.15)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        if self._fit and self._pix is not None:
            self.fitInView(self.sceneRect(), Qt.KeepAspectRatio)
            self.zoomChanged.emit(self.transform().m11() * 100)

    def mouseMoveEvent(self, e):
        super().mouseMoveEvent(e)
        if self._gray is not None:
            p = self.mapToScene(e.position().toPoint())
            x, y = int(p.x()), int(p.y())
            if 0 <= x < self.img_size[0] and 0 <= y < self.img_size[1]:
                self.pixelInfo.emit(x, y, int(self._gray[y, x]))

    # --- drag & drop from the palette
    def _accepts(self, e):
        return e.mimeData().hasFormat(MIME) or e.mimeData().hasUrls()

    def dragEnterEvent(self, e):
        e.acceptProposedAction() if self._accepts(e) else e.ignore()

    def dragMoveEvent(self, e):
        e.acceptProposedAction() if self._accepts(e) else e.ignore()

    def dropEvent(self, e):
        if e.mimeData().hasUrls() and not e.mimeData().hasFormat(MIME):
            self.filesDropped.emit([u.toLocalFile() for u in e.mimeData().urls() if u.isLocalFile()])
            e.acceptProposedAction()
        elif e.mimeData().hasFormat(MIME):
            t = bytes(e.mimeData().data(MIME)).decode()
            self.toolDropped.emit(t, self.mapToScene(e.position().toPoint()))
            e.acceptProposedAction()

    # --- snapping while dragging endpoints / text
    def _snap_active(self):
        alt = bool(QGuiApplication.keyboardModifiers() & Qt.AltModifier)
        return self.snap_enabled != alt

    def begin_snap(self, tool_name):
        self._snap_c = list(self.snap_provider(tool_name)) if self.snap_provider else []
        self._snap_items = []
        for _, _, pt in self._snap_c:
            ring = QGraphicsEllipseItem(-6, -6, 12, 12)
            ring.setFlag(QGraphicsItem.ItemIgnoresTransformations)
            ring.setPos(pt[0], pt[1])
            ring.setPen(QPen(QColor("#4dd0ff"), 2))
            ring.setZValue(11)
            ring.setAcceptedMouseButtons(Qt.NoButton)
            ring.setVisible(self._snap_active())
            self.scene().addItem(ring)
            self._snap_items.append(ring)
        hl = QGraphicsEllipseItem(-13, -13, 26, 26)
        hl.setFlag(QGraphicsItem.ItemIgnoresTransformations)
        hl.setPen(QPen(QColor("#ffffff"), 3))
        hl.setZValue(12)
        hl.setVisible(False)
        hl.setAcceptedMouseButtons(Qt.NoButton)
        self.scene().addItem(hl)
        self._snap_hl = hl
        self._snap_items.append(hl)

    def snap_update(self, scene_pos):
        active = self._snap_active()
        for it in self._snap_items[:-1]:
            it.setVisible(active)
        best, bd = None, 1e18
        thr = 24 / max(self.transform().m11(), 1e-6)
        for c in (self._snap_c if active else []):
            d = math.hypot(c[2][0] - scene_pos.x(), c[2][1] - scene_pos.y())
            if d < thr and d < bd:
                best, bd = c, d
        if self._snap_hl is not None:
            self._snap_hl.setVisible(best is not None)
            if best:
                self._snap_hl.setPos(best[2][0], best[2][1])
        return best

    def end_snap(self):
        for it in self._snap_items:
            self.scene().removeItem(it)
        self._snap_items, self._snap_c, self._snap_hl = [], [], None

    # --- live preview while an endpoint is being dragged
    def rubber_band(self, other, pos, tool_name):
        self.clear_rubber()
        li = QGraphicsLineItem(other[0], other[1], pos[0], pos[1])
        pen = QPen(QColor("#4dd0ff"), 2.4)
        pen.setCosmetic(True)
        li.setPen(pen)
        li.setZValue(11)
        li.setAcceptedMouseButtons(Qt.NoButton)
        self.scene().addItem(li)
        d = math.hypot(pos[0] - other[0], pos[1] - other[1])
        ang = math.degrees(math.atan2(pos[1] - other[1], pos[0] - other[0]))
        lab = LabelItem(f"{d * self.mm_per_px:.3f} mm\n{d:.1f} px   {ang:.1f}°", "#4dd0ff", "left")
        sc = max(self.transform().m11(), 0.02)
        lab.setPos((pos[0] + other[0]) / 2 + 14 / sc, (pos[1] + other[1]) / 2 - 12 / sc)
        lab.setZValue(13)
        self.scene().addItem(lab)
        self._rb = [li, lab]

    def clear_rubber(self):
        for it in self._rb:
            self.scene().removeItem(it)
        self._rb = []

    def _scan_arrows(self, add, t, eff, col):
        """Arrows showing the scan direction of edge-type tools (click one to reverse)."""
        x, y, w, h, ang = eff
        th = math.radians(ang)
        c, s_ = math.cos(th), math.sin(th)
        cx, cy = x + w / 2, y + h / 2
        to_scene = lambda lx, ly: (cx + c * lx - s_ * ly, cy + s_ * lx + c * ly)
        d = t.params["direction"]
        segs = []
        if d in ("Inside to Outside", "Outside to Inside"):
            R = min(w, h) / 2
            a, b = (0.25 * R, 0.7 * R) if d.startswith("Inside") else (0.7 * R, 0.25 * R)
            for k in range(6):
                u = k * math.pi / 3
                segs.append((to_scene(a * math.cos(u), a * math.sin(u)), to_scene(b * math.cos(u), b * math.sin(u))))
        else:
            dx, dy = {"Top to Bottom": (0, 1), "Bottom to Top": (0, -1), "Left to Right": (1, 0), "Right to Left": (-1, 0)}[d]
            along = h if dy else w
            cross = w if dy else h
            L = 0.6 * along
            for frac in (0.2, 0.5, 0.8):
                off = (frac - 0.5) * cross * 0.9
                px, py = -dy * off, dx * off
                segs.append((to_scene(px - dx * L / 2, py - dy * L / 2), to_scene(px + dx * L / 2, py + dy * L / 2)))
        for p0, p1 in segs:
            add(ScanArrow(p0, p1, col), 8)
            add(ScanHead(p1, math.degrees(math.atan2(p1[1] - p0[1], p1[0] - p0[0])), col), 8)
        return [p1 for _, p1 in segs]

    # --- overlays
    def show_results(self, tools, results, selected):
        for it in self._items:
            self.scene().removeItem(it)
        self._items = []
        sc = self.scene()

        def add(it, z=6):
            it.setZValue(z) if z else None
            sc.addItem(it)
            self._items.append(it)
            return it

        sc_ = max(self.transform().m11(), 0.02)

        def chip(t, kind, text, col, align, home, z=9):
            """A label chip: its home position + the user's remembered offset; hidden when switched off."""
            ui = t.ui
            if kind == "name" and not (self.show_names and ui.get("show_name", True)):
                return None
            if kind == "text" and not (self.show_values and ui.get("show_text", True)):
                return None
            if kind == "msg" and not self.show_msgs:
                return None
            lab = LabelItem(text, col, align, view=self, tool=t.name, kind=kind if kind != "msg" else None, home=home) \
                if kind != "msg" else LabelItem(text, col, align)
            lab.setPos(home[0] + ui.get(kind + "_dx", 0.0), home[1] + ui.get(kind + "_dy", 0.0))
            add(lab, z)
            return lab

        order = [t for t in tools if t.name != selected] + [t for t in tools if t.name == selected]
        for t in order:
            if not t.enabled:
                continue
            r = results.get(t.name)
            ok = r.ok if r else True
            sel = t.name == selected
            col = YELLOW if sel else (GREEN if ok else RED)
            pen = QPen(QColor(col), 2)
            pen.setCosmetic(True)
            bbox = (t.roi[0], t.roi[1], t.roi[0] + t.roi[2], t.roi[1] + t.roi[3])
            if t.NEEDS_ROI:
                eff = r.eff_roi if (r and r.eff_roi) else (t.roi[0], t.roi[1], t.roi[2], t.roi[3], t.angle)
                ri = ROIItem(t, self, col, sel, eff)
                add(ri, 7 if sel else 5)
                th = math.radians(eff[4])
                c, s_ = math.cos(th), math.sin(th)
                cx, cy = eff[0] + eff[2] / 2, eff[1] + eff[3] / 2
                cs = [(cx + c * dx - s_ * dy, cy + s_ * dx + c * dy)
                      for dx, dy in ((-eff[2] / 2, -eff[3] / 2), (eff[2] / 2, -eff[3] / 2),
                                     (eff[2] / 2, eff[3] / 2), (-eff[2] / 2, eff[3] / 2))]
                bbox = (min(q[0] for q in cs), min(q[1] for q in cs), max(q[0] for q in cs), max(q[1] for q in cs))
                chip(t, "name", t.name, col, "right", (bbox[0] - 6, bbox[1] + 12))
                if "direction" in t.params:
                    ri.heads = self._scan_arrows(add, t, eff, col)
            if not r:
                continue
            if r.anchor_line:
                ap = QPen(QColor("#4dd0ff"), 1.6, Qt.DashLine)
                ap.setCosmetic(True)
                li = QGraphicsLineItem(r.anchor_line[0][0], r.anchor_line[0][1], r.anchor_line[1][0], r.anchor_line[1][1])
                li.setPen(ap)
                add(li, 6)
            if "line" in r.geom and t.NEEDS_ROI is not None:
                m = tool_point(r, "Midpoint")
                if m:
                    add(DiamondItem(m[0], m[1], col), 8)
            for o in r.overlay:
                k = o[0]
                if k == "line":
                    if t.TYPE == "connector":
                        free = not (t.params.get("ref_a") or t.params.get("ref_b"))
                        li = BodyLine(self, t.name, o[1], o[2], pen, "move" if free else "detach", (o[1], o[2]))
                    else:
                        li = QGraphicsLineItem(o[1][0], o[1][1], o[2][0], o[2][1])
                        li.setPen(pen)
                    add(li)
                elif k == "poly":
                    path = QPainterPath()
                    pts = o[1]
                    if pts:
                        path.moveTo(*pts[0])
                        for q in pts[1:]:
                            path.lineTo(*q)
                        if o[2]:
                            path.closeSubpath()
                    pi = QGraphicsPathItem(path)
                    pi.setPen(pen)
                    add(pi)
                elif k == "dpoly":
                    path = QPainterPath()
                    path.moveTo(*o[1][0])
                    for q in o[1][1:]:
                        path.lineTo(*q)
                    path.closeSubpath()
                    pi = QGraphicsPathItem(path)
                    dp = QPen(QColor("#4dd0ff"), 1.4, Qt.DashLine)
                    dp.setCosmetic(True)
                    pi.setPen(dp)
                    pi.setAcceptedMouseButtons(Qt.NoButton)
                    add(pi, 5)
                elif k == "circle":
                    ci = QGraphicsEllipseItem(o[1] - o[3], o[2] - o[3], 2 * o[3], 2 * o[3])
                    ci.setPen(pen)
                    add(ci)
                elif k == "points":
                    for q in o[1]:
                        add(DotItem(q[0], q[1], col), 8)
                elif k == "dim":
                    (ax, ay), (bx, by), text = o[1], o[2], o[3]
                    off = o[4] if len(o) > 4 else 0.0
                    free_both = o[5] if len(o) > 5 else False
                    L = math.hypot(bx - ax, by - ay) or 1.0
                    nx, ny = -(by - ay) / L, (bx - ax) / L
                    a2, b2 = (ax + nx * off, ay + ny * off), (bx + nx * off, by + ny * off)
                    if abs(off) > 0.5:                                        # extension lines to the measured points
                        for p0, p1 in (((ax, ay), a2), ((bx, by), b2)):
                            ex = QGraphicsLineItem(p0[0], p0[1], p1[0], p1[1])
                            ep = QPen(QColor(col), 1.2, Qt.DashLine)
                            ep.setCosmetic(True)
                            ex.setPen(ep)
                            ex.setAcceptedMouseButtons(Qt.NoButton)
                            add(ex, 6)
                    add(BodyLine(self, t.name, a2, b2, pen, "move" if free_both else "offset", ((ax, ay), (bx, by))))
                    for (px, py), (qx, qy) in ((a2, b2), (b2, a2)):
                        ah = QGraphicsPolygonItem(QPolygonF([QPointF(0, 0), QPointF(-12, -5), QPointF(-12, 5)]))
                        ah.setFlag(QGraphicsItem.ItemIgnoresTransformations)
                        ah.setRotation(math.degrees(math.atan2(py - qy, px - qx)))       # tip points away from the other end
                        ah.setBrush(QColor(col))
                        ah.setPen(QPen(QColor(col), 1))
                        ah.setPos(px, py)
                        ah.setAcceptedMouseButtons(Qt.NoButton)
                        add(ah, 8)
                    lab0 = LabelItem(text, col, "left")
                    chip(t, "text", text, col, "left", (max(a2[0], b2[0]) + 26 / sc_, (a2[1] + b2[1]) / 2 - lab0.h / 2 / sc_))
                elif k == "handles":
                    for which, (hx, hy), bnd, oth in (("a", o[1], o[3], o[2]), ("b", o[2], o[4], o[1])):
                        add(EndpointHandle(self, t.name, which, hx, hy, col, bnd, oth), 10)
                elif k == "text":
                    if not self.show_text_tools:
                        continue
                    ti = TextOverlayItem(self, t.name, o[2], o[3], o[4], o[5])
                    ti.setPos(o[1][0], o[1][1])
                    add(ti, 9)
                elif k == "arc":
                    rect = QRectF(o[1] - o[3], o[2] - o[3], 2 * o[3], 2 * o[3])
                    path = QPainterPath()
                    path.arcMoveTo(rect, -o[4])
                    path.arcTo(rect, -o[4], -o[5])
                    apen = QPen(QColor(col), 3)
                    apen.setCosmetic(True)
                    ai = ArcHandle(self, t.name, (o[1], o[2]), path, apen)
                    add(ai, 7)
                elif k == "dline":
                    dl = QGraphicsLineItem(o[1][0], o[1][1], o[2][0], o[2][1])
                    dpen = QPen(QColor(col), 1.6, Qt.DashLine)
                    dpen.setCosmetic(True)
                    dl.setPen(dpen)
                    add(dl, 6)
                elif k == "label":
                    chip(t, "text", o[3], col, "left", (o[1], o[2]))
                elif k == "label_roi" and t.NEEDS_ROI:
                    chip(t, "text", o[1], col, "left", (bbox[0] + 6, bbox[1] + 6))
            if not ok and r.msg and t.NEEDS_ROI:
                chip(t, "msg", r.msg, RED, "left", (bbox[0] + 6, bbox[3] + 8))


# ----------------------------------------------------------------- tool list
class ToolTable(QTableWidget):
    toolSelected = Signal(str)
    toolDropped = Signal(str, int)
    rowMoved = Signal(int, int)

    def __init__(self):
        super().__init__(0, 5)
        self.setHorizontalHeaderLabels(["#", "Name", "Type", "Time", "Status"])
        self.verticalHeader().hide()
        self.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.setSelectionMode(QAbstractItemView.SingleSelection)
        self.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.setShowGrid(False)
        self.setAcceptDrops(True)
        self.setDragEnabled(True)
        self.setDragDropMode(QAbstractItemView.DragDrop)
        self.setDefaultDropAction(Qt.CopyAction)
        self.setDropIndicatorShown(True)
        self.setIconSize(QSize(16, 16))
        h = self.horizontalHeader()
        h.setSectionResizeMode(0, QHeaderView.Fixed)
        self.setColumnWidth(0, 30)
        h.setSectionResizeMode(1, QHeaderView.Stretch)
        h.setSectionResizeMode(2, QHeaderView.Stretch)
        h.setSectionResizeMode(3, QHeaderView.Fixed)
        self.setColumnWidth(3, 70)
        h.setSectionResizeMode(4, QHeaderView.Fixed)
        self.setColumnWidth(4, 64)
        self.itemSelectionChanged.connect(self._sel)
        self._names = []

    def _sel(self):
        r = self.currentRow()
        if 0 <= r < len(self._names):
            self.toolSelected.emit(self._names[r])

    def rebuild(self, tools, results, selected):
        self.blockSignals(True)
        self._names = [t.name for t in tools]
        self.setRowCount(len(tools))
        for i, t in enumerate(tools):
            r = results.get(t.name)
            cells = [str(i + 1), t.name, t.LABEL if t.TYPE != "distance" else "Distance",
                     (f"{r.ms:.1f} ms" if r.ms >= 0.05 else "<0.1 ms") if (r is not None and t.enabled) else "", ""]
            for c, txt in enumerate(cells):
                it = QTableWidgetItem(txt)
                it.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable | Qt.ItemIsDragEnabled)
                if not t.enabled:
                    it.setForeground(QColor("#6d7b90"))
                self.setItem(i, c, it)
            st = self.item(i, 4)
            self.item(i, 3).setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
            if not t.enabled:
                st.setIcon(icons.icon("dot", 16, "#6d7b90"))
            elif r is not None:
                st.setIcon(icons.icon("check", 16, GREEN) if r.ok else icons.icon("cross", 16, RED))
                st.setToolTip(r.msg)
            self.setRowHeight(i, 29)
        if selected in self._names:
            self.selectRow(self._names.index(selected))
        self.blockSignals(False)

    def dragEnterEvent(self, e):
        e.acceptProposedAction()

    def dragMoveEvent(self, e):
        e.acceptProposedAction()

    def dropEvent(self, e):
        row = self.rowAt(int(e.position().y()))
        if e.mimeData().hasFormat(MIME):
            self.toolDropped.emit(bytes(e.mimeData().data(MIME)).decode(), row)
        elif e.source() is self and self.currentRow() >= 0:
            self.rowMoved.emit(self.currentRow(), row if row >= 0 else self.rowCount() - 1)
        e.setDropAction(Qt.CopyAction)
        e.accept()


# ------------------------------------------------------------------- results
class ResultsPanel(QFrame):
    def __init__(self):
        super().__init__()
        v = QVBoxLayout(self)
        v.setContentsMargins(10, 8, 10, 8)
        t = QLabel("Inspection Results")
        t.setObjectName("panelTitle")
        v.addWidget(t)
        self.banner = QLabel("PASS")
        self.banner.setAlignment(Qt.AlignCenter)
        self.banner.setFixedHeight(46)
        v.addWidget(self.banner)
        self.grid = QGridLayout()
        self.grid.setColumnStretch(0, 1)
        v.addLayout(self.grid)
        v.addStretch(1)
        self.set_state(None, [])

    def set_state(self, ok, rows, reason=""):
        if ok is None:
            txt, css = "—", "#26384f"
        else:
            txt, css = ("PASS", "#1a7f1f") if ok else ("FAIL", "#b3261e")
        self.banner.setText(txt + (f"   {reason}" if reason and not ok else ""))
        self.banner.setStyleSheet(f"background:{css}; color:white; font-size:22px; font-weight:bold; "
                                  f"border:1px solid rgba(255,255,255,40);")
        while self.grid.count():
            w = self.grid.takeAt(0).widget()
            if w:
                w.hide()
                w.setParent(None)
                w.deleteLater()
        for i, (lab, val, good) in enumerate(rows):
            a, b = QLabel(lab), QLabel(val)
            a.setStyleSheet("font-size:14px;")
            b.setStyleSheet("font-size:14px;")
            c = QLabel()
            if not lab.endswith("Time"):
                c.setPixmap(icons.pixmap("check" if good else "cross", 16, GREEN if good else RED))
            self.grid.addWidget(a, i, 0)
            self.grid.addWidget(b, i, 1)
            self.grid.addWidget(c, i, 2)


# ---------------------------------------------------------------- thumbnails
class ThumbWidget(QFrame):
    clicked = Signal(int)

    def __init__(self, idx):
        super().__init__()
        self.idx = idx
        v = QVBoxLayout(self)
        v.setContentsMargins(3, 3, 3, 3)
        v.setSpacing(1)
        self.img = QLabel()
        self.img.setFixedSize(86, 58)
        self.img.setAlignment(Qt.AlignCenter)
        self.st = QLabel("")
        self.st.setAlignment(Qt.AlignCenter)
        self.sub = QLabel("")
        self.sub.setAlignment(Qt.AlignCenter)
        self.sub.setWordWrap(True)
        self.sub.setFixedHeight(46)
        self.sub.setStyleSheet("font-size:10px;")
        v.addWidget(self.img)
        v.addWidget(self.st)
        v.addWidget(self.sub)
        self.setObjectName("thumb")
        self.setProperty("current", False)

    def set_entry(self, e, current):
        if e is None:
            self.img.clear()
            self.st.setText("")
            self.sub.setText("")
            return
        self.img.setPixmap(bgr_to_pixmap(e["img"], QSize(86, 58)))
        self.st.setText("PASS" if e["ok"] else "FAIL")
        self.st.setStyleSheet(f"color:{GREEN if e['ok'] else RED}; font-weight:bold; font-size:15px;")
        self.sub.setText(("" if e["ok"] else e["reason"] + "\n") + e["time"])
        self.setProperty("current", current)
        self.style().unpolish(self)
        self.style().polish(self)

    def mousePressEvent(self, e):
        self.clicked.emit(self.idx)


class ThumbStrip(QFrame):
    selected = Signal(int)
    N = 5

    def __init__(self):
        super().__init__()
        v = QVBoxLayout(self)
        v.setContentsMargins(10, 8, 10, 8)
        t = QLabel("Live Thumbnails")
        t.setObjectName("panelTitle")
        v.addWidget(t)
        h = QHBoxLayout()
        h.setSpacing(4)
        self.w = [ThumbWidget(i) for i in range(self.N)]
        for w in self.w:
            w.clicked.connect(self.selected)
            h.addWidget(w)
        v.addLayout(h)

    def update_entries(self, entries, current=0):
        for i, w in enumerate(self.w):
            w.set_entry(entries[i] if i < len(entries) else None, i == current)


# ------------------------------------------------------- properties widgets
class GradientBar(QWidget):
    def __init__(self, val):
        super().__init__()
        self.val = val
        self.setFixedHeight(22)

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = QRectF(8, 1, self.width() - 16, 13)
        g = QLinearGradient(r.left(), 0, r.right(), 0)
        g.setColorAt(0, QColor(0, 0, 0))
        g.setColorAt(1, QColor(255, 255, 255))
        p.fillRect(r, g)
        x = r.left() + r.width() * self.val / 255
        p.setBrush(QColor("#ff3030"))
        p.setPen(QPen(QColor("#ff9090"), 1))
        p.drawPolygon(QPolygonF([QPointF(x, 12), QPointF(x - 6, 21), QPointF(x + 6, 21)]))


class SliderSpin(QWidget):
    valueChanged = Signal(int)

    def __init__(self, lo, hi, val, gradient=False):
        super().__init__()
        g = QGridLayout(self)
        g.setContentsMargins(0, 0, 0, 0)
        g.setHorizontalSpacing(8)
        g.setVerticalSpacing(0)
        self.sl = QSlider(Qt.Horizontal)
        self.sl.setRange(lo, hi)
        self.sp = QSpinBox()
        self.sp.setRange(lo, hi)
        self.sp.setFixedWidth(62)
        self.sl.setValue(int(val))
        self.sp.setValue(int(val))
        g.addWidget(self.sl, 0, 0)
        g.addWidget(self.sp, 0, 1)
        self.bar = GradientBar(int(val)) if gradient else None
        if self.bar:
            g.addWidget(self.bar, 1, 0)
        self.sl.valueChanged.connect(self._from_slider)
        self.sp.valueChanged.connect(self._from_spin)

    def _from_slider(self, v):
        self.sp.blockSignals(True); self.sp.setValue(v); self.sp.blockSignals(False)
        self._emit(v)

    def _from_spin(self, v):
        self.sl.blockSignals(True); self.sl.setValue(v); self.sl.blockSignals(False)
        self._emit(v)

    def _emit(self, v):
        if self.bar:
            self.bar.val = v
            self.bar.update()
        self.valueChanged.emit(v)


class ProfileWidget(QWidget):
    """Gray-value profile along the scan direction with threshold and found edge."""

    def __init__(self):
        super().__init__()
        self.setMinimumHeight(190)
        self.prof, self.thumb = None, None

    def set_data(self, prof, thumb):
        self.prof, self.thumb = prof, thumb
        self.update()

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor("#000"))
        W, H = self.width(), self.height()
        strip = QRect(38, 4, W - 38 - 150, 66)
        plot = QRect(38, 76, W - 38 - 150, H - 76 - 12)
        p.setPen(QColor("#33475f"))
        p.drawRect(strip)
        p.drawRect(plot)
        f = QFont("Sans Serif", 8)
        p.setFont(f)
        p.setPen(QColor("#d0d8e4"))
        for v in (255, 128, 0):
            y = plot.bottom() - plot.height() * v / 255
            p.drawText(QRectF(0, y - 8, 34, 16), Qt.AlignRight | Qt.AlignVCenter, str(v))
        # legend
        lx = plot.right() + 14
        for i, (txt, col, dash) in enumerate((("Gray Value", "#ffffff", False), ("Threshold", "#ff3030", True),
                                               ("Edge Position", "#27e040", True))):
            y = plot.top() + 12 + i * 22
            pen = QPen(QColor(col), 2, Qt.DashLine if dash else Qt.SolidLine)
            p.setPen(pen)
            p.drawLine(lx, y, lx + 26, y)
            p.setPen(QColor("#d0d8e4"))
            p.drawText(lx + 32, y + 4, txt)
        if not self.prof:
            return
        data = np.asarray(self.prof["data"], float)
        n = len(data)
        if n < 2:
            return
        if self.thumb is not None:
            t = np.ascontiguousarray(self.thumb.T)
            t = np.stack([t] * 3, -1)
            qi = QImage(t.data, t.shape[1], t.shape[0], 3 * t.shape[1], QImage.Format_RGB888).copy()
            p.drawImage(strip, qi.scaled(strip.size(), Qt.IgnoreAspectRatio, Qt.SmoothTransformation))
        xs = lambda i: plot.left() + plot.width() * i / (n - 1)
        ys = lambda v: plot.bottom() - plot.height() * max(0, min(255, v)) / 255
        pen = QPen(QColor("#ff3030"), 1.5, Qt.DashLine)
        p.setPen(pen)
        p.drawLine(plot.left(), ys(self.prof["thr"]), plot.right(), ys(self.prof["thr"]))
        path = QPainterPath(QPointF(xs(0), ys(data[0])))
        for i in range(1, n):
            path.lineTo(xs(i), ys(data[i]))
        p.setPen(QPen(QColor("#ffffff"), 2))
        p.drawPath(path)
        if self.prof.get("edge") is not None:
            x = xs(self.prof["edge"])
            p.setPen(QPen(QColor("#27e040"), 1.5, Qt.DashLine))
            p.drawLine(x, strip.top(), x, plot.bottom())
            p.setPen(QPen(QColor("#ffd21f"), 1.5))
            p.drawLine(x - 14, strip.center().y(), x + 14, strip.center().y())


# ---------------------------------------------------------------- properties
class PropsPanel(QFrame):
    changed = Signal(object)
    renamed = Signal(str, str)
    learn = Signal(object)
    clearTaught = Signal(object)
    closed = Signal()

    def __init__(self):
        super().__init__()
        self.tool = None
        self.names, self.size = [], (1920, 1200)
        self.get_tools = lambda: []
        self.get_results = lambda: {}
        self.console = self.angle_spin = self.dx_spin = self.dy_spin = None
        v = QVBoxLayout(self)
        v.setContentsMargins(10, 8, 10, 8)
        head = QHBoxLayout()
        self.title = QLabel("Tool Properties")
        self.title.setObjectName("panelTitle")
        head.addWidget(self.title, 1)
        x = QToolButton()
        x.setIcon(icons.icon("cross", 16, "#cfe0f5"))
        x.setAutoRaise(True)
        x.setToolTip("Deselect tool (click a tool in the list or on the image to show its properties again)")
        x.clicked.connect(self.closed)
        head.addWidget(x)
        v.addLayout(head)
        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        v.addWidget(self.tabs, 1)
        self.pages = {}
        for n in ("General", "Advanced", "Region", "Output"):
            sc = QScrollArea()
            sc.setWidgetResizable(True)
            sc.setFrameShape(QFrame.NoFrame)
            self.tabs.addTab(sc, n)
            self.pages[n] = sc
        self._empty()

    def _empty(self):
        for sc in self.pages.values():
            lab = QLabel("Select a tool in the tool list or on the image,\nor drag a tool from the palette onto the image.")
            lab.setAlignment(Qt.AlignCenter)
            lab.setStyleSheet("color:#7f93ad;")
            sc.setWidget(lab)
        self.title.setText("Tool Properties")

    def _page(self, name):
        w = QWidget()
        form = QFormLayout(w)
        form.setContentsMargins(4, 8, 4, 4)
        form.setVerticalSpacing(9)
        form.setLabelAlignment(Qt.AlignLeft)
        self.pages[name].setWidget(w)
        return form

    def set_tool(self, tool, names, size, result=None):
        self.tool, self.names, self.size = tool, names, size
        self.console = self.angle_spin = self.dx_spin = self.dy_spin = None
        if tool is None:
            self._empty()
            return
        self.title.setText(f"Tool Properties - {tool.LABEL}")
        gen, adv = self._page("General"), self._page("Advanced")
        nm = QLineEdit(tool.name)
        nm.editingFinished.connect(lambda: self._rename(nm))
        gen.addRow("Name", nm)
        for p in tool.PARAMS:
            if p.kind == "script":
                gen.addRow(self._field(p, tool))
                continue
            (adv if p.adv else gen).addRow(p.label, self._field(p, tool))
        if not tool.PARAMS:
            gen.addRow(self._note("This tool has no parameters."))
        if not any(p.adv for p in tool.PARAMS):
            adv.addRow(self._note("No advanced parameters."))
        if tool.TYPE in ("ocr", "ocv"):
            from .ocr import available_engines
            av = available_engines(tool.params)
            gen.addRow(self._note("Engines: " + ", ".join(f"{k} {'✓' if v else '✗ (not installed)'}" for k, v in av.items()) +
                                  ".  Auto uses a taught font first, then Tesseract, then RapidOCR, then Built-in."))
        # edge profile block
        self.prof_chk = self.prof = self.found = self.status = self.statxt = None
        if tool.HAS_PROFILE:
            self.prof_chk = QCheckBox("Show Edge Profile")
            self.prof_chk.setChecked(tool.params.get("show_profile", True))
            self.prof = ProfileWidget()
            self.prof.setVisible(self.prof_chk.isChecked())
            self.prof_chk.toggled.connect(self._toggle_profile)
            gen.addRow(self.prof_chk)
            gen.addRow(self.prof)
        self.found = QLabel("—")
        self.found.setObjectName("readout")
        self.found.setWordWrap(True)
        gen.addRow("Found Edge Position (px)" if tool.TYPE == "line_edge" else "Result", self.found)
        self.status = QLabel("—")
        gen.addRow("Status", self.status)
        self._region(tool)
        self._output(tool)
        self.update_result(result)

    @staticmethod
    def _note(text):
        lab = QLabel(text)
        lab.setWordWrap(True)
        lab.setStyleSheet("color:#8fa6c4;")
        return lab

    def _toggle_profile(self, on):
        self.tool.params["show_profile"] = on
        self.prof.setVisible(on)

    def _rename(self, edit):
        new = edit.text().strip()
        old = self.tool.name
        if not new or new == old or new in self.names:
            edit.setText(old)
            return
        self.renamed.emit(old, new)
        self.title.setText(f"Tool Properties - {self.tool.LABEL}")

    def _set(self, key, val):
        self.tool.params[key] = val
        self.changed.emit(self.tool)

    def _field(self, p, tool):
        v = tool.params.get(p.key, p.default)
        k = p.kind
        if k == "combo":
            w = QComboBox()
            w.addItems(p.opts)
            w.setCurrentText(str(v))
            w.currentTextChanged.connect(lambda t, key=p.key: self._set(key, t))
        elif k in ("threshold", "slider"):
            lo, hi = p.opts or (0, 255)
            w = SliderSpin(lo, hi, v, gradient=(k == "threshold"))
            w.valueChanged.connect(lambda x, key=p.key: self._set(key, x))
        elif k == "int":
            w = QSpinBox()
            w.setRange(int(p.opts[0]), int(min(p.opts[1], 2 ** 31 - 1)))
            w.setValue(int(v))
            w.valueChanged.connect(lambda x, key=p.key: self._set(key, x))
        elif k == "float":
            w = QDoubleSpinBox()
            w.setDecimals(3)
            w.setSingleStep(0.05)
            w.setRange(*p.opts)
            w.setValue(float(v))
            w.valueChanged.connect(lambda x, key=p.key: self._set(key, x))
        elif k == "bool":
            w = QCheckBox()
            w.setChecked(bool(v))
            w.toggled.connect(lambda x, key=p.key: self._set(key, x))
        elif k == "tool":
            w = QComboBox()
            w.addItems([""] + [n for n in self.names if n != tool.name])
            w.setCurrentText(str(v))
            w.currentTextChanged.connect(lambda t, key=p.key: self._set(key, t))
        elif k == "file":
            w = QWidget()
            h = QHBoxLayout(w)
            h.setContentsMargins(0, 0, 0, 0)
            ed = QLineEdit(str(v))
            b = QPushButton("…")
            b.setFixedWidth(30)
            ed.editingFinished.connect(lambda key=p.key, e=ed: self._set(key, e.text()))

            def browse(key=p.key, e=ed):
                f, _ = QFileDialog.getOpenFileName(self, "Select file", e.text())
                if f:
                    e.setText(f)
                    self._set(key, f)
            b.clicked.connect(browse)
            h.addWidget(ed)
            h.addWidget(b)
        elif k == "script":
            w = self._script_field(p, tool, str(v))
        else:  # text
            w = QLineEdit(str(v))
            w.editingFinished.connect(lambda key=p.key, e=w: self._set(key, e.text()))
            if p.key in ("template_b64", "font"):
                w.setReadOnly(True)
                if p.key == "font":
                    from .ocr import font_summary
                    w.setText(font_summary(v))
                else:
                    w.setText("(learned)" if v else "(none)")
                w.editingFinished.disconnect()
        return w

    def _script_field(self, p, tool, text):
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(4)
        ins = QComboBox()
        ins.addItem("Insert tool property…")
        res = self.get_results()
        for t in self.get_tools():
            if t.name == tool.name:
                continue
            r = res.get(t.name)
            keys = [k for k in (r.values if r else {}) if k.isidentifier()]
            ins.addItems([f'tool("{t.name}").{k}' for k in keys] + [f'tool("{t.name}").ok'] +
                         [f'tool("{t.name}").{pk}' for pk in t.params if pk.isidentifier() and pk not in keys
                          and pk not in ("script", "template_b64")])
        ed = QPlainTextEdit(text)
        ed.setFont(QFontDatabase.systemFont(QFontDatabase.FixedFont))
        ed.setLineWrapMode(QPlainTextEdit.NoWrap)
        ed.setMinimumHeight(250)
        ed.setTabStopDistance(28)
        timer = QTimer(w)
        timer.setSingleShot(True)
        timer.setInterval(450)
        timer.timeout.connect(lambda key=p.key: self._set(key, ed.toPlainText()))
        ed.textChanged.connect(timer.start)
        ins.activated.connect(lambda i: (ed.insertPlainText(ins.itemText(i)) if i > 0 else None, ins.setCurrentIndex(0), ed.setFocus()))
        self.console = QPlainTextEdit()
        self.console.setReadOnly(True)
        self.console.setFont(QFontDatabase.systemFont(QFontDatabase.FixedFont))
        self.console.setMaximumHeight(96)
        self.console.setPlaceholderText("Script console: log() output and errors appear here")
        v.addWidget(ins)
        v.addWidget(ed)
        v.addWidget(self.console)
        return w

    def _region(self, tool):
        form = self._page("Region")
        self.roi_spins = []
        if not tool.NEEDS_ROI:
            form.addRow(self._note("This tool works on other tools' results and has no region."))
            self._label_opts(form, tool)
            return
        for i, (lab, mx) in enumerate((("X", self.size[0]), ("Y", self.size[1]), ("Width", self.size[0]), ("Height", self.size[1]))):
            s = QSpinBox()
            s.setRange(0, mx)
            s.setValue(int(tool.roi[i]))
            s.valueChanged.connect(lambda val, idx=i: self._roi(idx, val))
            self.roi_spins.append(s)
            form.addRow(lab + " (px)", s)
        self.angle_spin = QDoubleSpinBox()
        self.angle_spin.setRange(-180, 180)
        self.angle_spin.setDecimals(1)
        self.angle_spin.setSingleStep(1.0)
        self.angle_spin.setSuffix(" °")
        self.angle_spin.setValue(float(tool.angle))
        self.angle_spin.valueChanged.connect(lambda val: (setattr(self.tool, "angle", float(val)), self.changed.emit(self.tool)))
        form.addRow("Rotation", self.angle_spin)
        form.addRow(self._note("Drag the region to move it, its edges/corners to resize, the round handle above it to rotate "
                           "(hold Shift to snap to 15°)."))
        hdr = QLabel("Anchor — attach this region to another tool")
        hdr.setStyleSheet("font-weight:600; padding-top:8px;")
        form.addRow(hdr)
        by_name = {t.name: t for t in self.get_tools()}
        ref = QComboBox()
        ref.addItems([""] + [n for n in self.names if n != tool.name and not depends_on(by_name, n, tool.name)])
        ref.setCurrentText(tool.anchor.get("ref", ""))
        ref.currentTextChanged.connect(lambda t_: self._anchor("ref", t_))
        pt = QComboBox()
        pt.addItems(POINTS)
        pt.setCurrentText(tool.anchor.get("point", "Midpoint"))
        pt.currentTextChanged.connect(lambda t_: self._anchor("point", t_))
        self.dx_spin, self.dy_spin = QDoubleSpinBox(), QDoubleSpinBox()
        for sp, key in ((self.dx_spin, "dx"), (self.dy_spin, "dy")):
            sp.setRange(-20000, 20000)
            sp.setDecimals(1)
            sp.setSuffix(" px")
            sp.setValue(float(tool.anchor.get(key, 0.0)))
            sp.valueChanged.connect(lambda val, k=key: self._anchor(k, float(val)))
        inh = QCheckBox("Rotate with the reference line")
        inh.setChecked(bool(tool.anchor.get("inherit")))
        inh.toggled.connect(lambda on: self._anchor("inherit", bool(on)))
        form.addRow("Anchor to tool", ref)
        form.addRow("Attach to point", pt)
        form.addRow("Offset X", self.dx_spin)
        form.addRow("Offset Y", self.dy_spin)
        form.addRow(inh)
        form.addRow(self._note("An anchored region follows the chosen point of the other tool every cycle (e.g. the midpoint "
                           "of Edge Tool 1), so it keeps tracking when the part moves. Tip: right-click a region on the image."))
        self._label_opts(form, tool)
        if tool.LEARNS:
            b = QPushButton(getattr(tool, "LEARN_LABEL", "Learn template from region"))
            b.clicked.connect(lambda: self.learn.emit(tool))
            form.addRow(b)
            if "font" in tool.params:
                cb = QPushButton("Clear taught font")
                cb.clicked.connect(lambda: self.clearTaught.emit(tool))
                form.addRow(cb)

    def _label_opts(self, form, tool):
        hdr = QLabel("On-image labels")
        hdr.setStyleSheet("font-weight:600; padding-top:8px;")
        form.addRow(hdr)

        def toggle(key, on):
            tool.ui[key] = bool(on)
            self.changed.emit(tool)

        if tool.NEEDS_ROI:
            c1 = QCheckBox("Show the name label")
            c1.setChecked(bool(tool.ui.get("show_name", True)))
            c1.toggled.connect(lambda on: toggle("show_name", on))
            form.addRow(c1)
        c2 = QCheckBox("Show the result value / text label")
        c2.setChecked(bool(tool.ui.get("show_text", True)))
        c2.toggled.connect(lambda on: toggle("show_text", on))
        form.addRow(c2)

        def reset():
            tool.ui.update(name_dx=0.0, name_dy=0.0, text_dx=0.0, text_dy=0.0)
            self.changed.emit(tool)
        rb = QPushButton("Reset label positions")
        rb.clicked.connect(reset)
        form.addRow(rb)
        form.addRow(self._note("Drag a label on the image to move it; right-click it to hide it."))

    def _anchor(self, key, val):
        self.tool.anchor[key] = val
        self.changed.emit(self.tool)

    def _roi(self, idx, val):
        self.tool.roi[idx] = val
        self.changed.emit(self.tool)

    def refresh_roi(self):
        if self.tool and self.tool.NEEDS_ROI and getattr(self, "roi_spins", None):
            for i, s in enumerate(self.roi_spins):
                s.blockSignals(True)
                s.setValue(int(self.tool.roi[i]))
                s.blockSignals(False)
            for sp, v in ((self.angle_spin, self.tool.angle), (self.dx_spin, self.tool.anchor.get("dx", 0.0)),
                          (self.dy_spin, self.tool.anchor.get("dy", 0.0))):
                if sp is not None:
                    sp.blockSignals(True)
                    sp.setValue(float(v))
                    sp.blockSignals(False)

    def _output(self, tool):
        form = self._page("Output")
        en = QCheckBox("Tool enabled")
        en.setChecked(tool.enabled)
        en.toggled.connect(lambda on: (setattr(tool, "enabled", on), self.changed.emit(tool)))
        form.addRow(en)
        tb = QTableWidget(len(tool.outputs), 6)
        tb.setHorizontalHeaderLabels(["Show", "Value", "Label", "Unit", "Min", "Max"])
        tb.verticalHeader().hide()
        tb.setMinimumHeight(40 + 30 * len(tool.outputs))
        tb.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        tb.setColumnWidth(0, 44)
        tb.horizontalHeader().setSectionResizeMode(0, QHeaderView.Fixed)
        for r, o in enumerate(tool.outputs):
            it = QTableWidgetItem()
            it.setFlags(Qt.ItemIsEnabled | Qt.ItemIsUserCheckable)
            it.setCheckState(Qt.Checked if o.get("show") else Qt.Unchecked)
            tb.setItem(r, 0, it)
            k = QTableWidgetItem(o["key"])
            k.setFlags(Qt.ItemIsEnabled)
            tb.setItem(r, 1, k)
            tb.setItem(r, 2, QTableWidgetItem(o["label"]))
            tb.setItem(r, 3, QTableWidgetItem(o.get("unit", "")))
            tb.setItem(r, 4, QTableWidgetItem("" if o.get("min") is None else str(o["min"])))
            tb.setItem(r, 5, QTableWidgetItem("" if o.get("max") is None else str(o["max"])))
        tb.itemChanged.connect(self._out_edit)
        self._out_tb = tb
        form.addRow(tb)
        form.addRow(self._note("Show = list in Inspection Results.  Min/Max = tolerance; a value outside fails the tool."))

    def _out_edit(self, it):
        o = self.tool.outputs[it.row()]
        c, txt = it.column(), it.text().strip()
        if c == 0:
            o["show"] = it.checkState() == Qt.Checked
        elif c == 2:
            o["label"] = txt or o["key"]
        elif c == 3:
            o["unit"] = txt
        elif c in (4, 5):
            try:
                o["min" if c == 4 else "max"] = float(txt) if txt else None
            except ValueError:
                it.setText("")
                o["min" if c == 4 else "max"] = None
        self.changed.emit(self.tool)

    def update_result(self, r):
        if self.tool is None or self.found is None:
            return
        if r is None:
            return
        if self.console is not None:
            lines = list(r.log)
            if not r.ok and r.msg and r.msg not in lines:
                lines.append(r.msg)
            self.console.setPlainText("\n".join(lines) if lines else ("OK" if r.ok else ""))
        if self.prof is not None and r.profile is not None:
            self.prof.set_data(r.profile, r.thumb)
        if self.tool.TYPE == "line_edge":
            txt = f"{r.values['position']:.2f}" if "position" in r.values else "—"
        else:
            parts = []
            for k, v in r.values.items():
                if k == "engine":
                    continue
                parts.append(f"{k}: {v:.2f}" if isinstance(v, float) else f"{k}: {v}")
                if len(parts) == 3:
                    break
            txt = "   ".join(parts) or "—"
        self.found.setText(txt)
        if r.skipped:
            self.status.setText("● Disabled")
            self.status.setStyleSheet("color:#7f93ad;")
        elif r.ok:
            self.status.setText("●  Valid")
            self.status.setStyleSheet(f"color:{GREEN}; font-weight:bold;")
        else:
            self.status.setText(f"●  Invalid — {r.msg}")
            self.status.setStyleSheet(f"color:{RED}; font-weight:bold;")
