#!/usr/bin/env python3
"""The step-cost grid (dtai7 steps C and C2): what a decode step costs each
arm at each prompt length and number of requests in flight, the cost ratio
R(L, B) a drafter's acceptance has to beat, and prediction P7 (load leaves
acceptance alone). Run from the repo root:

    python3 analysis/dtai7/cost_grid.py [--root results/gh200d7] [--out analysis/dtai7/out]

A step's cost is a request's decode seconds over its decode steps (accepted
draft tokens plus one per step for a speculative arm; answer tokens less the
first for the off arm), the median over the cell's requests. All c cells hold
256-token answers on the cg prompts (LongBench-v2 documents in dtai3's QA
format), so every request is decoding for most of the cell.

Writes, under --out:
  cost_table.csv     L, B, arm: requests, median ms per step (with the 25th
                     and 75th percentiles), requests in flight (peak and mean
                     from the engine's timestamps), and R = arm / off at the
                     same L and B
  cost_model.json    per arm, the least-squares fit
                         ms_per_step = c0 + c1 B + c2 L' + c3 B L'
                     (L' = prompt tokens / 10,000), with each cell's error
                     when it is left out of the fit; analysis/dtai7/
                     router_lengthload.py reads it
  load_acceptance.csv   each drafter's tokens per step at B against B = 1 on
                     the prompts both cells ran (the first 8 cg prompts are
                     in every c cell)
  predictions_cost.txt  P7
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common  # noqa: E402
from common import io  # noqa: E402

ARMS = ["off", "ng7", "df7", "df7w3072"]


def features(L, B):
    Lp = L / 10000.0
    return [1.0, B, Lp, B * Lp]


def fit(cells):
    """cells: [(L, B, ms)] -> coefficients and leave-one-out errors."""
    import numpy as np
    X = np.array([features(L, B) for L, B, _ in cells])
    y = np.array([m for _, _, m in cells])
    coef = np.linalg.lstsq(X, y, rcond=None)[0]
    loo = []
    for i in range(len(cells)):
        if len(cells) <= 5:
            break
        keep = [j for j in range(len(cells)) if j != i]
        c = np.linalg.lstsq(X[keep], y[keep], rcond=None)[0]
        loo.append({"L": cells[i][0], "B": cells[i][1], "measured": float(y[i]),
                    "predicted": float(X[i] @ c), "error_pct": float(100 * (X[i] @ c - y[i]) / y[i])})
    return [float(v) for v in coef], loo


def predict(model, arm, L, B):
    c = model["arms"][arm]["coef"]
    return sum(a * b for a, b in zip(c, features(L, B)))


def main():
    import numpy as np
    import pandas as pd
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results/gh200d7")
    ap.add_argument("--out", default=os.path.join(HERE, "out"))
    a = ap.parse_args()
    df = common.requests_table(a.root)
    if df.empty:
        sys.exit(f"no dtai7 rows under {a.root}")
    c = df[df["kind"] == "c"]
    if c.empty:
        sys.exit("no c cells (step C) yet")
    os.makedirs(a.out, exist_ok=True)
    conc = {}
    for cell in io.cells(a.root):
        if cell.kind == "c":
            for arm, r in cell.arms().items():
                conc[(cell.L, r.get("max_num_seqs"), arm)] = io.achieved_concurrency(cell.requests(r))
    rows = []
    for (L, B, arm), g in c.groupby(["L", "conc", "arm"]):
        ms = g["ms_step"].dropna()
        if ms.empty:
            continue
        peak, avg = conc.get((L, B, arm), (None, None))
        rows.append({"L": int(L), "B": int(B), "arm": arm, "n": len(ms), "ms_step": float(ms.median()),
                     "ms_step_p25": float(ms.quantile(0.25)), "ms_step_p75": float(ms.quantile(0.75)),
                     "in_flight_peak": peak, "in_flight_mean": avg})
    t = pd.DataFrame(rows)
    off = {(r.L, r.B): r.ms_step for r in t[t["arm"] == "off"].itertuples()}
    t["R"] = [r.ms_step / off[(r.L, r.B)] if (r.L, r.B) in off else float("nan") for r in t.itertuples()]
    t = t.sort_values(["arm", "L", "B"])
    t.to_csv(os.path.join(a.out, "cost_table.csv"), index=False)

    model = {"form": "ms_per_step = c0 + c1*B + c2*L' + c3*B*L', L' = prompt tokens / 10000",
             "source": "dtai7 c cells", "arms": {}}
    for arm in ARMS:
        g = t[t["arm"] == arm]
        if len(g) < 4:
            continue
        coef, loo = fit([(r.L, r.B, r.ms_step) for r in g.itertuples()])
        errs = [abs(x["error_pct"]) for x in loo]
        model["arms"][arm] = {"coef": coef, "cells": len(g), "loo": loo,
                              "loo_mean_abs_pct": float(np.mean(errs)) if errs else None,
                              "loo_max_abs_pct": float(np.max(errs)) if errs else None}
    json.dump(model, open(os.path.join(a.out, "cost_model.json"), "w"), indent=1)

    # P7: tokens per step at B against B = 1, on the prompts both ran
    rows, worst = [], 0.0
    for arm in ("ng7", "df7"):
        g = c[c["arm"] == arm]
        for L, gl in g.groupby("L"):
            base = gl[gl["conc"] == 1]
            if base.empty:
                continue
            b1 = dict(zip(base["id"], base["tps"]))
            for B, gb in gl[gl["conc"] > 1].groupby("conc"):
                x = dict(zip(gb["id"], gb["tps"]))
                ids = [i for i in x if i in b1 and x[i] is not None and b1[i] is not None]
                if not ids:
                    continue
                ratio = float(np.mean([x[i] for i in ids]) / np.mean([b1[i] for i in ids]))
                rows.append({"arm": arm, "L": int(L), "B": int(B), "n": len(ids), "ratio_to_B1": ratio})
                if B >= 4:
                    worst = max(worst, abs(ratio - 1))
    la = pd.DataFrame(rows)
    la.to_csv(os.path.join(a.out, "load_acceptance.csv"), index=False)
    ok = not la.empty and worst <= 0.03
    line = (f"P7: {'PASS' if ok else 'FAIL'}  tokens per step at 4 or more requests in flight against batch 1, "
            f"same prompts: largest departure {100 * worst:.1f}% over {len(la)} cells; passes at 3% or less")
    open(os.path.join(a.out, "predictions_cost.txt"), "w").write(line + "\n")
    print(t.to_string(index=False, max_rows=200))
    for arm, m in model["arms"].items():
        print(f"{arm}: coef {['%.4g' % x for x in m['coef']]}, leave-one-out mean |error| "
              f"{m['loo_mean_abs_pct']:.1f}%, worst {m['loo_max_abs_pct']:.1f}%" if m["loo_mean_abs_pct"] is not None
              else f"{arm}: {m['cells']} cells")
    print(line)


if __name__ == "__main__":
    main()
