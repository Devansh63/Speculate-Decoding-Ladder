#!/usr/bin/env python3
"""Figures for the poster and the report (5 Dec 2026).

Run from the repo root:

    python3 paper/figures/make_figures.py

Writes PNG (300 dpi) and PDF into paper/figures/. Every number is read from a
file in the repo; nothing is typed in by hand.

  fig1_crossover    speedup over no speculation, batch 1, by workload and
                    context length. Source: analysis/offline-router/
                    batch1_prompts.csv (built by load_batch1.py from
                    results/gh200r). Same rule as code/dtai3_speedups.py: total
                    decode time of the off arm over the arm's, on the prompts
                    where the arm wrote the off arm's tokens. N-gram is the
                    better of k 5 and k 11.
  fig2_router       simulated decode time saved against always DFlash k 7, with
                    95% intervals. Source: analysis/offline-router/
                    router_live_v3/report_card.csv (windows of 32 tokens, folds
                    held out by source document).
  fig3_load         throughput relative to no speculation against concurrency,
                    QA at 2K. Source: results/gh200r, the c cells, as
                    code/dtai3_speedups.py reads them.
  fig4_combined     the combined drafter. A drawing; its two numbers (window
                    32, threshold 2.75) are the settings of code/dtai6_job.sh.
"""
import collections
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))

INK, INK2, INK3 = "#0b0b0b", "#52514e", "#8a897f"
GRID, SURFACE, NEUTRAL = "#dddcd6", "#ffffff", "#ecebe6"
DFLASH, NGRAM = "#2a78d6", "#eb6834"          # the two drafters, everywhere
DFLASH_DARK, NGRAM_DARK = "#104281", "#9c3a12"
ROUTER, RULE, CEIL = "#6250d6", "#1baf7a", "#b9b8b0"

plt.rcParams.update({
    "font.family": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 20, "text.color": INK, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": GRID,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "pdf.fonttype": 42,
})


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(HERE, f"{name}.{ext}"), dpi=300, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print("wrote", name)


# ---------------------------------------------------------------- figure 1
ROWS = [("fewshot", "Few-shot"), ("summ", "Summarisation"), ("chat", "Chat (WildChat)"),
        ("qa", "QA (LongBench v2)"), ("ragquote", "RAG, quote"), ("code", "Code completion"),
        ("agent", "Agent traces"), ("mdqa", "Multi-doc QA"), ("codeedit", "Code edits")]
COLS = ["2K", "8K", "16K", "32K"]


def crossover():
    d = pd.read_csv(os.path.join(ROOT, "analysis/offline-router/batch1_prompts.csv"))

    def speedup(g, arm):
        m = g[g[arm + "_same"] == 1]
        return m.off_decode_s.sum() / m[arm + "_decode_s"].sum()

    cells = {}
    for (wl, ln), g in d.groupby(["workload", "length"]):
        cells[(wl, ln)] = (speedup(g, "df7"), max(speedup(g, "ng5"), speedup(g, "ng11")))

    cmap = LinearSegmentedColormap.from_list(
        "drafters", [DFLASH_DARK, DFLASH, "#b7d3f6", NEUTRAL, "#f6c3ab", NGRAM, NGRAM_DARK])
    lim = 1.6  # log2 of n-gram speedup over DFlash speedup, clipped

    fig, ax = plt.subplots(figsize=(11.5, 10.2))
    for i, (wl, label) in enumerate(ROWS):
        for j, ln in enumerate(COLS):
            x, y = j, len(ROWS) - 1 - i
            if (wl, ln) not in cells:
                ax.add_patch(plt.Rectangle((x + 0.03, y + 0.04), 0.94, 0.92, facecolor=SURFACE,
                                           edgecolor=GRID, linewidth=1.5, hatch="///"))
                ax.text(x + 0.5, y + 0.5, "not run", ha="center", va="center", color=INK3, fontsize=17,
                        bbox=dict(facecolor=SURFACE, edgecolor="none", pad=3))
                continue
            df, ng = cells[(wl, ln)]
            v = float(np.clip(np.log2(ng / df), -lim, lim))
            ax.add_patch(plt.Rectangle((x + 0.03, y + 0.04), 0.94, 0.92,
                                       facecolor=cmap((v + lim) / (2 * lim)), edgecolor="none"))
            dark = abs(v) > 0.55 * lim
            c1, c2 = ("#ffffff", "#ffffff") if dark else (INK, INK2)
            tie = abs(ng / df - 1) < 0.01
            win, lose = ("DFlash", "n-gram") if df >= ng else ("n-gram", "DFlash")
            hi, lo = max(df, ng), min(df, ng)
            top = f"tie {hi:.2f}×" if tie else f"{win} {hi:.2f}×"
            ax.text(x + 0.5, y + 0.60, top, ha="center", va="center", color=c1, fontsize=21, fontweight="bold")
            ax.text(x + 0.5, y + 0.28, "DFlash and n-gram" if tie else f"{lose} {lo:.2f}×",
                    ha="center", va="center", color=c2, fontsize=16)
    ax.set_xlim(0, len(COLS)); ax.set_ylim(0, len(ROWS))
    ax.set_xticks([j + 0.5 for j in range(len(COLS))], COLS, fontsize=22)
    ax.set_yticks([len(ROWS) - 0.5 - i for i in range(len(ROWS))], [r[1] for r in ROWS], fontsize=21)
    ax.tick_params(length=0, pad=8, labeltop=True, labelbottom=False)
    ax.tick_params(axis="y", colors=INK)
    ax.xaxis.set_label_position("top")
    ax.set_xlabel("Prompt length (tokens of context)", fontsize=20, labelpad=12)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.legend(handles=[Patch(facecolor=DFLASH, label="DFlash k 7 faster"),
                       Patch(facecolor=NEUTRAL, label="about equal"),
                       Patch(facecolor=NGRAM, label="n-gram faster")],
              loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=3, frameon=False, fontsize=19,
              handlelength=1.2, handleheight=1.0, columnspacing=2.0)
    save(fig, "fig1_crossover")


# ---------------------------------------------------------------- figure 2
def router():
    r = pd.read_csv(os.path.join(ROOT, "analysis/offline-router/router_live_v3/report_card.csv"))
    r = r[r.window_tokens == 32]
    series = [("threshold rule", "source document", "Threshold rule (runs in the engine)", RULE),
              ("live router", "source document", "Trained router", ROUTER),
              ("window ceiling", "none (hindsight)", "Best possible, with hindsight", CEIL)]
    scen = [("sync 0", "free"), ("sync 0.5", "half a drafting pass"), ("sync 0.9", "0.9 of a pass\n(measured on the GPU)")]

    fig, ax = plt.subplots(figsize=(13.5, 8.2))
    w = 0.25
    for si, (pol, held, label, col) in enumerate(series):
        for gi, (sc, _) in enumerate(scen):
            row = r[(r.scenario == sc) & (r.policy == pol) & (r.held_out_by == held)].iloc[0]
            x = gi + (si - 1) * (w + 0.02)
            ax.bar(x, row.saved_vs_always_df7_pct, w, color=col, label=label if gi == 0 else None, zorder=2)
            ax.plot([x, x], [row.lo, row.hi], color=INK, linewidth=2, zorder=3)
            for e in (row.lo, row.hi):
                ax.plot([x - 0.035, x + 0.035], [e, e], color=INK, linewidth=2, zorder=3)
            ax.text(x, row.hi + 0.25, f"{row.saved_vs_always_df7_pct + 1e-6:.1f}%", ha="center", va="bottom",
                    fontsize=20, fontweight="bold")
    ax.set_xticks(range(len(scen)), [s[1] for s in scen], fontsize=20)
    ax.tick_params(axis="x", length=0, pad=10, colors=INK)
    ax.set_xlabel("Cost per step of keeping DFlash ready while n-gram drafts", fontsize=20, labelpad=12)
    ax.set_ylabel("Decode time saved vs always DFlash k 7", fontsize=20, labelpad=12)
    ax.set_ylim(0, 12.8)
    ax.set_yticks(range(0, 13, 2), [f"{v}%" for v in range(0, 13, 2)])
    ax.grid(axis="y", color=GRID, linewidth=1, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(INK3)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize=18,
              handlelength=1.2, handleheight=1.0, columnspacing=1.6)
    save(fig, "fig2_router")


# ---------------------------------------------------------------- figure 3
def load():
    res = os.path.join(ROOT, "results/gh200r")
    L = collections.defaultdict(dict)
    for d in glob.glob(os.path.join(res, "gh200r_*")):
        if not os.path.isdir(d) or "psmoke" in d:
            continue
        head, cell, _ = os.path.basename(d)[len("gh200r_"):].rsplit("_", 2)
        if not cell.startswith("c"):
            continue
        for line in open(os.path.join(d, "results.jsonl")):
            x = json.loads(line)
            arm = "off" if x["rung"] == "off" else f"{x['rung'][0]}{x['k']}"
            L[(head, x["max_num_seqs"])][arm] = x["gen_tokens"] / x["elapsed_s"]
    conc = sorted(c for (h, c) in L if h == "qa_2K" and "off" in L[(h, c)])
    fig, ax = plt.subplots(figsize=(8.6, 8.2))
    for arm, label, col in (("d7", "DFlash k 7", DFLASH), ("n5", "n-gram k 5", NGRAM)):
        y = [L[("qa_2K", c)][arm] / L[("qa_2K", c)]["off"] for c in conc]
        ax.plot(range(len(conc)), y, color=col, linewidth=3.5, marker="o", markersize=13,
                markeredgecolor=SURFACE, markeredgewidth=2.5, zorder=3)
        ax.text(len(conc) - 1 + 0.15, y[-1], label, color=INK, fontsize=20, va="center", fontweight="bold")
        for i in (0, len(conc) - 1):
            ax.text(i, y[i] + 0.09, f"{y[i]:.2f}×", ha="center", va="bottom", fontsize=19)
    ax.axhline(1.0, color=INK3, linewidth=1.5, linestyle=(0, (4, 3)), zorder=1)
    ax.text(-0.25, 1.03, "no speculation", color=INK2, fontsize=17, va="bottom")
    ax.set_xticks(range(len(conc)), [str(c) for c in conc], fontsize=20)
    ax.set_xlim(-0.3, len(conc) - 1 + 1.25)
    ax.set_ylim(0.8, 2.75)
    ax.set_yticks([1.0, 1.5, 2.0, 2.5], ["1.0×", "1.5×", "2.0×", "2.5×"])
    ax.set_xlabel("Requests in flight (QA, 2K context)", fontsize=20, labelpad=12)
    ax.set_ylabel("Throughput vs no speculation", fontsize=20, labelpad=12)
    ax.grid(axis="y", color=GRID, linewidth=1, zorder=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(INK3)
    ax.tick_params(length=0, pad=8)
    save(fig, "fig3_load")


# ---------------------------------------------------------------- figure 4
def box(ax, x, y, w, h, title, lines, edge, face, title_color=INK):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.18",
                                facecolor=face, edgecolor=edge, linewidth=3.5, zorder=2))
    ax.text(x + w / 2, y + h - 0.42, title, ha="center", va="center", fontsize=23, fontweight="bold",
            color=title_color, zorder=3)
    for i, t in enumerate(lines):
        ax.text(x + w / 2, y + h - 0.98 - 0.46 * i, t, ha="center", va="center", fontsize=17.5,
                color=INK2, zorder=3)


def arrow(ax, a, b, color, style="-", rad=0.0, width=3.5):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>,head_length=0.55,head_width=0.3", mutation_scale=22,
                                 color=color, linewidth=width, linestyle=style,
                                 connectionstyle=f"arc3,rad={rad}", zorder=1, shrinkA=0, shrinkB=0))


def label(ax, x, y, text, color=INK2, ha="center", size=17):
    ax.text(x, y, text, ha=ha, va="center", fontsize=size, color=color, zorder=4, linespacing=1.25,
            bbox=dict(facecolor=SURFACE, edgecolor="none", pad=2.5))


def combined():
    fig, ax = plt.subplots(figsize=(13.5, 9.6))
    ax.set_xlim(0, 13.5); ax.set_ylim(0, 9.6); ax.axis("off")

    box(ax, 4.0, 7.45, 5.5, 1.85, "Target model: Qwen3-8B",
        ["verifies up to 7 draft tokens per step", "output identical to plain decoding"], INK2, "#f5f4f0")
    box(ax, 0.25, 3.55, 5.0, 1.95, "N-gram lookup, k 7",
        ["copies from the prompt", "scans every step, even when idle"], NGRAM, "#fdeee7")
    box(ax, 8.25, 3.55, 5.0, 1.95, "DFlash drafter, k 7",
        ["small model, predicts 7 tokens", "idle: stores context, skips drafting"], DFLASH, "#e6f0fc")
    box(ax, 3.35, 0.2, 6.8, 2.4, "Window router",
        ["every 32 answer tokens:", "n-gram accepted ≥ 2.75 per draft → n-gram", "otherwise → DFlash"],
        ROUTER, "#efedfb")

    # drafts up to the target
    arrow(ax, (2.75, 5.5), (5.1, 7.45), NGRAM)
    arrow(ax, (10.75, 5.5), (8.4, 7.45), DFLASH)
    label(ax, 3.55, 6.6, "draft tokens", ha="right")
    label(ax, 9.95, 6.6, "draft tokens", ha="left")
    # accepted lengths down the middle to the router
    arrow(ax, (6.75, 7.45), (6.75, 2.6), INK2)
    label(ax, 6.75, 4.55, "accepted\nlengths")
    # the router's choice
    arrow(ax, (3.35, 1.3), (1.9, 3.55), ROUTER, rad=-0.25)
    arrow(ax, (10.15, 1.3), (11.6, 3.55), ROUTER, rad=0.25)
    label(ax, 1.3, 1.95, "drafts the\nnext window?")
    label(ax, 12.2, 1.95, "drafts the\nnext window?")
    # hidden states keep DFlash current
    arrow(ax, (9.5, 8.6), (12.3, 5.5), DFLASH, style=(0, (4, 3)), rad=-0.35, width=3)
    label(ax, 11.95, 7.75, "hidden states,\nevery step", color=INK2)
    save(fig, "fig4_combined")


if __name__ == "__main__":
    crossover()
    router()
    load()
    combined()
