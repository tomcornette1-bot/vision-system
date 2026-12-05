"""Build cortechvision/data/glyph_lib.npz from the fonts available on this machine (developer tool, not needed to run).

    QT_QPA_PLATFORM=offscreen python tools/build_glyph_library.py [--holdout] [--out path]

--holdout leaves the HOLDOUT families out (used by tools/ocr_benchmark.py to measure generalisation to unseen fonts).
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from cortechvision import glyphlib as G  # noqa: E402

TRAIN = ["DejaVu Sans", "DejaVu Sans Condensed", "DejaVu Sans Mono", "DejaVu Serif", "FreeMono", "FreeSans", "FreeSerif",
         "Liberation Sans", "Liberation Serif", "Liberation Mono", "Carlito", "Caladea", "Inter", "Inter Light",
         "Inter Medium", "Bitstream Charter", "Courier 10 Pitch", "GFS Baskerville", "LM Roman 10", "LM Sans 10",
         "LM Mono 10", "LM Mono Prop 10", "LM Roman Demi 10", "LM Sans Demi Cond 10", "TeX Gyre Heros", "TeX Gyre Heros Cn",
         "TeX Gyre Pagella", "TeX Gyre Bonum", "TeX Gyre Schola", "TeX Gyre Cursor", "Noto Sans CJK JP", "Noto Serif CJK JP",
         "Noto Sans Mono CJK JP", "WenQuanYi Zen Hei", "WenQuanYi Zen Hei Mono", "IPAGothic", "Courier"]
HOLDOUT = ["TeX Gyre Termes", "TeX Gyre Adventor", "Lora", "Loma", "Utopia", "Poppins"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--holdout", action="store_true")
    ap.add_argument("--out", default=G.DATA)
    a = ap.parse_args()
    from PySide6.QtGui import QGuiApplication
    app = QGuiApplication([])  # noqa: F841
    fams = TRAIN if a.holdout else TRAIN + HOLDOUT
    canv, labs, used = [], [], 0
    for fam in fams:
        n0 = len(canv)
        for bold in (False, True):
            for ch, c in G.render_family(fam, bold):
                canv.append(c)
                labs.append(ch)
        if len(canv) > n0:
            used += 1
        print(f"{fam:28s} {len(canv) - n0:5d}")
    for ch, c in G.render_hershey():
        canv.append(c)
        labs.append(ch)
    print(f"{used} fonts, {len(canv)} glyph images")
    lib, npz = G.build_library(np.array(canv), labs, k=128)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    np.savez_compressed(a.out, **npz)
    print("wrote", a.out, os.path.getsize(a.out) // 1024, "KB")


if __name__ == "__main__":
    main()
