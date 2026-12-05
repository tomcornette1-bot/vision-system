"""OCR accuracy benchmark: renders test strings with Qt in several fonts / sizes and reports the read accuracy.

    CORTECH_NO_SYSTEM_FONTS=1 CORTECH_GLYPH_LIB=/tmp/ho/glyph_lib.npz QT_QPA_PLATFORM=offscreen \
        python tools/ocr_benchmark.py "TeX Gyre Termes,Lora,Poppins,Loma,Utopia,TeX Gyre Adventor"
"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from PySide6.QtGui import QGuiApplication, QFont, QImage, QPainter, QColor, QFontMetrics  # noqa: E402
from PySide6.QtCore import QPointF  # noqa: E402
from cortechvision import ocr  # noqa: E402

TEXTS = ["0123456789", "LOT 4821", "ABCDEFGHIJKLMNOPQRSTUVWXYZ", "DOG, BOTTLE, CHAIR", "Roboto", "Hello World",
         "EXP 12/2027", "SN: A7K93", "Cap-Quality 99%"]


def render(text, fam, px, bold=False, noise=0):
    f = QFont(fam)
    f.setPixelSize(px)
    f.setBold(bold)
    fm = QFontMetrics(f)
    w, h = fm.horizontalAdvance(text) + 40, fm.height() + 30
    img = QImage(w, h, QImage.Format_Grayscale8)
    img.fill(255)
    p = QPainter(img)
    p.setRenderHint(QPainter.TextAntialiasing, True)
    p.setFont(f)
    p.setPen(QColor(20, 20, 20))
    p.drawText(QPointF(20, 15 + fm.ascent()), text)
    p.end()
    bpl = img.bytesPerLine()
    a = np.frombuffer(img.constBits(), np.uint8, count=bpl * h).reshape(h, bpl)[:, :w].copy()
    if noise:
        a = np.clip(a.astype(float) + np.random.default_rng(1).normal(0, noise, a.shape), 0, 255).astype(np.uint8)
    return a


def main():
    app = QGuiApplication([])  # noqa: F841
    fams = sys.argv[1].split(",") if len(sys.argv) > 1 else ["DejaVu Sans"]
    sizes = [int(s) for s in (sys.argv[2].split(",") if len(sys.argv) > 2 else ["28", "44"])]
    tot = ok = chars = cerr = 0
    for fam in fams:
        fo = ft = 0
        for px in sizes:
            for t in TEXTS:
                g = render(t, fam, px, noise=6)
                r = ocr.read(g, dict(engine="Built-in"))
                good = r["text"] == t
                fo += good
                ft += 1
                if not good:
                    print(f"  [{fam} {px}px] '{t}' -> '{r['text']}'")
        print(f"{fam:20s} exact {fo}/{ft}")
        ok += fo
        tot += ft
    print(f"TOTAL exact {ok}/{tot} = {100 * ok / tot:.0f}%")


if __name__ == "__main__":
    main()
