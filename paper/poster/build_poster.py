#!/usr/bin/env python3
"""Build the poster from the course template and the figures (5 Dec 2026).

Run from the repo root, after paper/figures/make_figures.py:

    python3 paper/poster/build_poster.py

Reads  paper/poster/course_template_36x48.pptx  (the course's file, unchanged)
Writes paper/poster/speculation_ladder_poster.pptx  (36 x 48 in, portrait; the
same 3:4 shape as 30 x 40, so it prints at either size)

All text is in this file. Each number names its source in SOURCES below.
The panel "LIVE" is the slot for the combined drafter's first GPU run (dtai6):
edit LIVE_TITLE and LIVE_LINES when code/dtai6_check.py has output.
"""
import copy
import os

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(os.path.dirname(HERE), "figures")

SOURCES = """
10.5%: per-prompt best against DFlash k 7 everywhere, notes/2026-12-02-dtai3-complete.md section 2
4.3%, 6.6%, 4.2%, 9.9%: analysis/offline-router/router_live_v3/report_card.csv (v2 plus the sync 0.9 scenario)
2,319 prompts, 1,306 documents, 832,434 tokens: the same report card's inputs (train_replay.py)
2,729 prompts: results/gh200r_replay/replay_validation.csv
+0.77: notes/2026-12-02-dtai3-complete.md section 2 (next-step acceptance against the previous step's)
2.36x and 1.60x: results/gh200r load cells, QA 2K, code/dtai3_speedups.py
resume test: code/dtai5_check.py on gh200d5_agent_16K and gh200d5_codeedit_8K (94 requests)
58 checks: code/test_combined_drafter.py
live run: code/dtai6_check.py on pieces fmce8 (codeedit 8K) and fmqa2 (qa 2K), jobs 3729767 and 3729768;
  decode seconds off 77.65+99.00, DFlash 38.48+37.03, n-gram 18.57+75.29, router 20.73+42.42
"""

NAVY, ORANGE, INK, MUTED = RGBColor(0x13, 0x29, 0x4B), RGBColor(0xFF, 0x5F, 0x05), RGBColor(0x25, 0x25, 0x25), RGBColor(0x55, 0x5A, 0x60)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

LIVE_TITLE = "Live in vLLM on the GPU: the router runs"
LIVE_LINES = [
    [("46% less decode time than DFlash ", True), ("on code edits (3.74× against 2.02× over no speculation). On QA it is 14.5% slower: the n-gram scan beside each DFlash step.", False)],
    [("Both together: 16% faster than always DFlash, 33% faster than always n-gram. ", True), ("All 300 outputs match plain decoding (30 prompts per workload, one run).", False)],
]

prs = Presentation(os.path.join(HERE, "course_template_36x48.pptx"))
slide = prs.slides[0]
S = {sh.name: sh for sh in slide.shapes}


def place(sh, x=None, y=None, w=None, h=None):
    if x is not None: sh.left = Inches(x)
    if y is not None: sh.top = Inches(y)
    if w is not None: sh.width = Inches(w)
    if h is not None: sh.height = Inches(h)


def write(sh, paras, size, color=INK, bold=False, align=PP_ALIGN.LEFT, after=10, anchor=MSO_ANCHOR.TOP, line=1.05):
    """paras: list of paragraphs; a paragraph is a string or a list of (text, bold) runs."""
    tf = sh.text_frame
    tf.word_wrap = True
    tf.auto_size = None
    tf.vertical_anchor = anchor
    body = tf._txBody
    for p in list(body.findall("{http://schemas.openxmlformats.org/drawingml/2006/main}p"))[1:]:
        body.remove(p)
    first = tf.paragraphs[0]
    for r in list(first.runs):
        r._r.getparent().remove(r._r)
    for i, para in enumerate(paras):
        p = first if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(after)
        p.line_spacing = line
        for text, b in ([(para, bold)] if isinstance(para, str) else para):
            r = p.add_run()
            r.text = text
            r.font.size = Pt(size)
            r.font.bold = b
            r.font.name = "Arial"
            r.font.color.rgb = color


def textbox(x, y, w, h, paras, size, **kw):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tb.text_frame.margin_left = tb.text_frame.margin_right = Inches(0.05)
    write(tb, paras, size, **kw)
    return tb


def panel(x, y, w, h, fill, line, width=2.0):
    sh = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.adjustments[0] = 0.06
    sh.fill.solid(); sh.fill.fore_color.rgb = fill
    sh.line.color.rgb = line; sh.line.width = Pt(width)
    sh.shadow.inherit = False
    return sh


def picture(name, x, y, w=None, h=None):
    path = os.path.join(FIG, name)
    iw, ih = Image.open(path).size
    if w is None: w = h * iw / ih
    if h is None: h = w * ih / iw
    slide.shapes.add_picture(path, Inches(x), Inches(y), Inches(w), Inches(h))
    return w, h


def drop(*names):
    for n in names:
        S[n]._element.getparent().remove(S[n]._element)


def bullets(items):
    return [[("• ", False)] + (it if isinstance(it, list) else [(it, False)]) for it in items]


for name in ("Rounded Rectangle 25", "Rounded Rectangle 30", "Rounded Rectangle 39", "Rounded Rectangle 60"):
    S[name].adjustments[0] = 0.02   # the template's default corner radius cuts into the text

# ------------------------------------------------------------------ header
write(S["TextBox 3"], ["CS 598 HSA  |  HARDWARE AND SOFTWARE FOR AI  |  FALL 2026"], 26, color=WHITE, bold=True)
place(S["TextBox 4"], y=1.35, w=17.6, h=1.3)
write(S["TextBox 4"], ["The Speculation Ladder"], 84, color=WHITE, bold=True, anchor=MSO_ANCHOR.MIDDLE)
place(S["TextBox 5"], y=2.85, w=17.6, h=1.5)
write(S["TextBox 5"], ["No single drafter wins: routing between n-gram and DFlash speculative decoding inside vLLM"],
      36, color=WHITE, line=1.0)
place(S["TextBox 6"], y=4.75, w=17.6, h=0.7)
write(S["TextBox 6"], ["Devansh Agrawal  •  Sahil Sashi"], 30, color=WHITE, bold=True)
drop("Oval 13", "TextBox 14", "TextBox 15", "Oval 16", "TextBox 17", "TextBox 18", "Oval 19", "TextBox 20", "TextBox 21")
for oval, tag, name, x, who in (("Oval 7", "TextBox 8", "TextBox 9", 20.6, "Devansh Agrawal"),
                                ("Oval 10", "TextBox 11", "TextBox 12", 25.4, "Sahil Sashi")):
    place(S[oval], x=x, y=0.95, w=3.3, h=3.3)
    place(S[tag], x=x, y=2.35, w=3.3, h=0.5)
    write(S[tag], ["PHOTO"], 20, color=MUTED, align=PP_ALIGN.CENTER)
    place(S[name], x=x - 0.6, y=4.45, w=4.5, h=0.6)
    write(S[name], [who], 24, color=WHITE, bold=True, align=PP_ALIGN.CENTER)

# ------------------------------------------------------------------ 1 problem
write(S["TextBox 27"], ["1  PROBLEM STATEMENT"], 38, color=WHITE, bold=True)
place(S["TextBox 28"], y=8.45, h=4.6)
write(S["TextBox 28"], bullets([
    [("Speculative decoding: ", True), ("a cheap drafter proposes tokens and the target model checks them in one pass. Output is unchanged.", False)],
    "vLLM and SGLang turn on one drafter at launch, for every request.",
    "The fastest drafter depends on the request: its context length and how much the answer copies the prompt.",
    [("Question: ", True), ("how much decode time does a fixed choice leave behind, and can a router inside the engine recover it?", False)],
]), 28, after=9)
place(S["TextBox 29"], y=13.25, h=1.0)
write(S["TextBox 29"], ["Takeaway: the best drafter changes from request to request, and within a single answer."], 27, color=ORANGE, bold=True)

# ------------------------------------------------------------------ 2 state of the art
write(S["TextBox 32"], ["2  STATE OF THE ART + WHAT'S DIFFERENT"], 38, color=WHITE, bold=True)
write(S["TextBox 33"], ["Closest prior work"], 29, color=NAVY, bold=True)
write(S["TextBox 36"], ["Our delta"], 29, color=NAVY, bold=True)
place(S["TextBox 34"], x=18.75, y=9.1, w=7.5, h=4.0)
write(S["TextBox 34"], bullets([
    [("Performance or Illusion? ", True), ("(MLSys 2026): n-gram beats EAGLE on code edits in vLLM. Context length not varied.", False)],
    [("WhiFlash ", True), ("(2026): switches EAGLE-3 and DFlash per step. Batch 1, no serving engine.", False)],
    [("BanditSpec ", True), ("(ICML 2025): bandit over drafter kinds. Prompts cut to 512 tokens.", False)],
]), 26, after=8)
place(S["TextBox 37"], x=26.75, y=9.1, w=7.9, h=4.0)
write(S["TextBox 37"], bullets([
    [("Context length is the axis: ", True), ("2K to 32K, 9 workloads, chat format, in vLLM 0.33.0.", False)],
    [("A router on accepted lengths only: ", True), ("the one signal the engine's drafter already has.", False)],
    [("A combined n-gram + DFlash drafter ", True), ("that runs in an unmodified engine.", False)],
]), 26, after=8)
place(S["TextBox 38"], y=13.25, h=1.0)
write(S["TextBox 38"], ["Novelty: we map where n-gram overtakes DFlash as context grows, and route on it inside the engine."], 27, color=ORANGE, bold=True)

# ------------------------------------------------------------------ 3 insight + approach
write(S["TextBox 41"], ["3  KEY INSIGHT + APPROACH"], 38, color=WHITE, bold=True)
place(S["TextBox 42"], y=16.2, h=1.1)
write(S["TextBox 42"], [[("Key insight: ", True), ("DFlash's speedup falls with context in every task; n-gram's holds or rises when the answer copies the prompt. The winner flips, and where it flips depends on the task.", False)]], 29, color=NAVY)
drop("TextBox 44")
frame = S["Rounded Rectangle 43"]
place(frame, x=1.4, y=17.5, w=22.2, h=10.5)
frame.fill.solid(); frame.fill.fore_color.rgb = WHITE
frame.line.color.rgb = RGBColor(0xC9, 0xD1, 0xDC); frame.line.dash_style = None
frame.adjustments[0] = 0.03
w1, _ = picture("fig1_crossover.png", 1.6, 17.65, h=10.2)
w2 = 22.2 - 0.2 - w1 - 0.5
iw, ih = Image.open(os.path.join(FIG, "fig4_combined.png")).size
h2 = w2 * ih / iw
picture("fig4_combined.png", 1.6 + w1 + 0.3, 17.5 + (10.5 - h2) / 2, w=w2)
place(S["TextBox 45"], x=1.5, y=28.15, w=22.0, h=1.5)
write(S["TextBox 45"], [[("Left: ", True), ("speedup over no speculation, one request at a time (GH200, Qwen3-8B). ", False),
                         ("Right: ", True), ("the combined drafter. Both drafters stay ready; the router picks who drafts each 32-token window.", False)]],
      24, color=MUTED)

write(S["TextBox 46"], ["Approach"], 30, color=NAVY, bold=True)
place(S["TextBox 46"], x=24.1, y=17.55)
steps = [
    [("Characterize. ", True), ("2,729 prompts, 9 workloads, 2K to 32K; accepted length recorded at every step.", False)],
    [("Simulate. ", True), ("Replay both drafters at every answer position; choose one per 32-token window.", False)],
    [("Build. ", True), ("One drafter holding both, swapped into vLLM 0.33.0 with no engine edits.", False)],
    [("Evaluate. ", True), ("Against always DFlash k 7, on source documents the router never saw.", False)],
]
for i, (oval, num, txt) in enumerate((("Oval 47", "TextBox 48", "TextBox 49"), ("Oval 50", "TextBox 51", "TextBox 52"),
                                      ("Oval 53", "TextBox 54", "TextBox 55"), ("Oval 56", "TextBox 57", "TextBox 58"))):
    y = 18.5 + 2.05 * i
    place(S[oval], x=24.15, y=y + 0.05, w=0.85, h=0.85)
    place(S[num], x=24.15, y=y + 0.05, w=0.85, h=0.85)
    write(S[num], [str(i + 1)], 26, color=WHITE, bold=True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, after=0)
    place(S[txt], x=25.25, y=y - 0.05, w=9.4, h=1.9)
    write(S[txt], [steps[i]], 25, after=0)
place(S["TextBox 59"], x=24.1, y=26.75, w=10.5, h=2.8)
write(S["TextBox 59"], [[("Design principle: ", True), ("n-gram's recent accepted length predicts its next (Spearman +0.77, step to step), and DFlash stays ready while idle by storing context without its drafting pass.", False)]],
      25, color=NAVY)

# ------------------------------------------------------------------ 4 results + methodology
write(S["TextBox 62"], ["4  KEY RESULTS + METHODOLOGY"], 38, color=WHITE, bold=True)
write(S["TextBox 63"], ["Methodology"], 30, color=NAVY, bold=True)
place(S["TextBox 64"], y=32.5, w=9.7, h=8.3)
write(S["TextBox 64"], bullets([
    [("Hardware and engine: ", True), ("NVIDIA GH200 (NCSA DeltaAI), vLLM 0.33.0.", False)],
    [("Models: ", True), ("Qwen3-8B target, DFlash drafter, GPU n-gram lookup; 7 draft tokens.", False)],
    [("Workloads: ", True), ("9 tasks at 2K to 32K context, chat format, greedy, up to 1,024 new tokens.", False)],
    [("Baselines: ", True), ("no speculation; always DFlash.", False)],
    [("Metric: ", True), ("decode time saved, summed over prompts.", False)],
    [("Correctness: ", True), ("only prompts whose output equals plain decoding, token for token.", False)],
    [("Statistics: ", True), ("5 folds by source document; 95% intervals from 2,000 bootstrap draws.", False)],
]), 25, after=8)
place(S["TextBox 65"], y=41.0)
write(S["TextBox 65"], ["Limitations"], 30, color=NAVY, bold=True)
place(S["TextBox 66"], y=41.65, w=9.7, h=3.5)
write(S["TextBox 66"], bullets([
    "Router savings are simulated from recorded runs, one request at a time.",
    "Under load the gain shrinks: DFlash 2.36× at 4 requests, 1.60× at 32 (QA, 2K).",
    "DFlash's drafting pass is skipped for a whole batch or not at all.",
]), 25, after=8)

drop("TextBox 68")
frame = S["Rounded Rectangle 67"]
place(frame, x=11.4, y=31.7, w=23.2, h=9.9)
frame.fill.solid(); frame.fill.fore_color.rgb = WHITE
frame.line.color.rgb = RGBColor(0xC9, 0xD1, 0xDC); frame.line.dash_style = None
frame.adjustments[0] = 0.03
wr, hr = picture("fig2_router.png", 11.6, 32.0, w=13.6)
px = 11.6 + wr + 0.3
pw = 34.6 - 0.25 - px
panel(px, 31.95, pw, 4.5, RGBColor(0xEE, 0xF3, 0xFA), RGBColor(0xC9, 0xD1, 0xDC))
textbox(px + 0.2, 32.1, pw - 0.4, 0.7, ["Measured on the GPU: resume test"], 25, color=NAVY, bold=True)
textbox(px + 0.2, 32.85, pw - 0.4, 3.5, [
    [("≈ 0 extra steps ", True), ("when DFlash is switched on mid-answer: −0.9 to +0.6 plain decode steps to catch up.", False)],
    "It then accepts as many tokens as a run that used it from the start (94 requests, 2 workloads).",
], 24, after=10)
panel(px, 36.75, pw, 4.6, RGBColor(0xFF, 0xF4, 0xEC), ORANGE)
textbox(px + 0.2, 36.9, pw - 0.4, 0.7, [LIVE_TITLE], 25, color=NAVY, bold=True)
textbox(px + 0.2, 37.65, pw - 0.4, 3.6, LIVE_LINES, 24, after=10)

place(S["TextBox 69"], x=11.5, y=41.72, w=23.0, h=0.8)
write(S["TextBox 69"], ["Simulated on 2,319 single-request prompts (832K answer tokens). Bars: decode time saved; whiskers: 95% interval over 1,306 source documents. Measured cost: 0.86 and 0.97 of a drafting pass on two workloads."],
      21, color=MUTED)
place(S["Rounded Rectangle 70"], x=11.4, y=42.75, w=23.2, h=2.1)
place(S["TextBox 71"], x=11.7, y=42.85, w=22.6, h=1.9)
write(S["TextBox 71"], [[("FINAL TAKEAWAY: ", True), ("no single drafter wins. Choosing per prompt beats DFlash everywhere by 10.5%; a router reading only accepted lengths recovers 4.3% in simulation at the measured switching cost, and live in vLLM beats both fixed drafters on a code-edit and QA mix by 16% and 33%.", True)]],
      27, color=NAVY, anchor=MSO_ANCHOR.MIDDLE, after=0)

# ------------------------------------------------------------------ footer
write(S["TextBox 73"], ["CS 598 HSA  |  Hardware and Software for AI  |  Final Project Showdown"], 22, color=MUTED)
place(S["TextBox 74"], x=20.0, w=14.9)
write(S["TextBox 74"], ["github.com/Devansh63/Speculate-Decoding-Ladder"], 22, color=NAVY, bold=True, align=PP_ALIGN.RIGHT)

out = os.path.join(HERE, "speculation_ladder_poster.pptx")
prs.save(out)
print("wrote", out)
