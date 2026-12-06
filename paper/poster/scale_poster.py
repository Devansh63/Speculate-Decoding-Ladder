#!/usr/bin/env python3
"""Scale the 36 x 48 inch poster to 30 x 40 inches (same 3:4 shape).

Run from the repo root, after build_poster.py:

    python3 paper/poster/scale_poster.py

Reads  paper/poster/speculation_ladder_poster.pptx       (36 x 48)
Writes paper/poster/speculation_ladder_poster_30x40.pptx (30 x 40)

Every position, size, font size, line width, paragraph spacing, indent and
text inset on the slide, its layout and its master is multiplied by 30/36, so
the smaller poster is the larger one shrunk, not a new layout. Text boxes that
rely on PowerPoint's default inset get it written out, scaled.
"""
import os

from pptx import Presentation

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "speculation_ladder_poster.pptx")
DST = os.path.join(HERE, "speculation_ladder_poster_30x40.pptx")
F = 30.0 / 36.0

A = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
INSETS = {"lIns": 91440, "rIns": 91440, "tIns": 45720, "bIns": 45720}


def scale_attr(el, name):
    v = el.get(name)
    if v is not None and v.lstrip("-").isdigit():
        el.set(name, str(int(round(int(v) * F))))


def scale_tree(root):
    for el in root.iter():
        tag = el.tag
        if tag in (A + "off", A + "chOff"):
            scale_attr(el, "x"); scale_attr(el, "y")
        elif tag in (A + "ext", A + "chExt"):
            scale_attr(el, "cx"); scale_attr(el, "cy")
        elif tag in (A + "rPr", A + "defRPr", A + "endParaRPr"):
            scale_attr(el, "sz")
        elif tag == A + "ln":
            scale_attr(el, "w")
        elif tag == A + "spcPts":
            scale_attr(el, "val")
        elif tag == A + "bodyPr":
            for k, default in INSETS.items():
                if el.get(k) is None:
                    el.set(k, str(default))
                scale_attr(el, k)
        if tag == A + "pPr" or (tag.startswith(A + "lvl") and tag.endswith("pPr")):
            scale_attr(el, "marL"); scale_attr(el, "indent")
        if tag == A + "tab":
            scale_attr(el, "pos")


prs = Presentation(SRC)
prs.slide_width = int(round(prs.slide_width * F))
prs.slide_height = int(round(prs.slide_height * F))
seen = set()
for slide in prs.slides:
    for part in (slide, slide.slide_layout, slide.slide_layout.slide_master):
        if id(part) not in seen:
            seen.add(id(part))
            scale_tree(part._element)
prs.save(DST)
print("wrote", DST, "at %.1f x %.1f in" % (prs.slide_width / 914400, prs.slide_height / 914400))
