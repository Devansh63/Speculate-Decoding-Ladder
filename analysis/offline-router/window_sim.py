#!/usr/bin/env python3
"""Window-level routing, SIMULATED, on dtai3's batch-1 prompts (plan step 6).

Run from the repo root, after load_batch1.py (needs numpy, pandas, scikit-learn):

    python3 analysis/offline-router/window_sim.py

No run ever changed drafter inside an answer. This script replays recorded
per-step acceptance and asks what a policy that re-chooses the arm every W
answer tokens would have cost, under the assumptions below.

What it computes, for windows of 8, 32 and 128 answer tokens:

  Time of an arm in a window. From the acceptance cell: an arm's decode
  seconds divided by its number of steps gives its seconds per step on that
  prompt; a step that accepted a tokens produced a+1 tokens, and its time is
  spread evenly over them. Steps are laid on answer positions starting at
  position 1 (the first token comes out of prefill; --shift 0 lays them from
  position 0 instead, as a sensitivity). A window's time is the sum over its
  tokens. The off arm's time per token is its decode seconds over tokens.

  Policies:
    always DFlash k 7 (or k 15)   the baseline
    per-request ceiling           one arm per prompt, the best with hindsight
    window ceiling                the best arm per window with hindsight; with
                                  a switching cost, the cheapest path (dynamic
                                  programme), still with hindsight
    learned window policy         gradient-boosted trees, one per arm,
                                  predicting log(window time / off time) from
                                  prompt tokens, the window's position and the
                                  previous window's target log-probability and
                                  top-two gap; held out by source document
                                  (5 folds). Variants add the previous window's
                                  n-gram accepted tokens per step, and the task
    cost-aware                    the same predictions, but the policy stays on
                                  its arm unless the predicted saving of moving
                                  exceeds the switching cost

  Switching cost: 0, 1 or 2 plain decode steps (the off arm's seconds per
  token on that prompt) charged each time the arm changes between windows.

  Prompts: batch 1, thinking off, padding controls left out, and only those
  where every arm in play wrote greedy's tokens (positions must mean the
  same text for every arm). "with k 15" therefore runs on the minority of
  prompts where DFlash k 15 matched greedy, and is a selected sample.

  Leave one task family out (32-token windows): the learned policy trained
  on every other task family, with no task label among its features.

Writes window_results.csv and window_leave_one_task_out.csv next to this
script. Intervals: 95%, 2,000
bootstrap draws over source documents.
"""
import argparse
import gzip
import hashlib
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
NDRAW, SEED = 2000, 20261203


def token_times(acc, decode_s, n, shift):
    """Seconds attributed to each answer position 0..n-1 for a speculative arm."""
    acc = np.asarray(acc)
    per_step = decode_s / len(acc)
    t = np.repeat(per_step / (acc + 1), acc + 1)
    out = np.zeros(n)
    m = min(len(t), n - shift)
    out[shift:shift + m] = t[:m]
    if shift + m < n:            # the recorded steps end before the answer does: charge whole steps
        out[shift + m:] = per_step
    return out


def build(arms, W, shift):
    d = pd.read_csv(os.path.join(HERE, "batch1_prompts.csv"))
    d = d[~d.workload.str.startswith("eq_")]
    S = json.load(gzip.open(os.path.join(HERE, "cache", "steps.json.gz"), "rt"))
    P = []
    for r in d.itertuples():
        st = S[f"{r.workload}|{r.length}|{r.id}"]
        n = st["n"]
        if n < 3 or any(a not in st["arms"] or st["arms"][a]["first_diff"] is not None for a in arms) or not st["lp"]:
            continue
        off_tok = st["off_decode_s"] / (n - 1)
        T = [np.r_[0.0, np.full(n - 1, off_tok)]]
        for a in arms:
            T.append(token_times(st["arms"][a]["acc"], st["arms"][a]["decode_s"], n, shift))
        T = np.array(T)                                   # arms+1 x n
        edges = np.arange(1, n, W)
        M = np.add.reduceat(T[:, 1:], edges - 1, axis=1).T    # windows x (off + arms)
        lp = np.add.reduceat(np.array(st["lp"][:n], float)[1:], edges - 1)
        gp = np.add.reduceat(np.clip(np.array(st["gap"][:n], float)[1:], 0, 5), edges - 1)
        cnt = np.diff(np.r_[edges, n])
        ng = arms.index("ng11") + 1 if "ng11" in arms else None
        P.append({"wl": r.workload, "doc": r.doc, "ptok": r.prompt_tokens, "M": M, "off_tok": off_tok,
                  "lp": lp / cnt, "gap": gp / cnt, "cnt": cnt,
                  "ngrate": (M[:, 0] / np.maximum(M[:, ng], 1e-9)) if ng else None})
    return P


def dp_path_cost(M, pen):
    """Cheapest path over windows when a change of arm costs pen."""
    best = M[0].copy()
    for w in range(1, len(M)):
        stay = best
        move = best.min() + pen
        best = np.minimum(stay, move) + M[w]
    return best.min()


FAMILY = {"codeedit_ai": "codeedit", "twins_real": "chat", "twins_ai": "chat"}


def family(w):
    return "specbench" if w.startswith("sb_") else FAMILY.get(w, w)


def run(arms, W, shift, label, rows, by_task=False):
    """by_task: folds are task families (train on the others, test on the held-out one)."""
    P = build(arms, W, shift)
    fams = sorted({family(p["wl"]) for p in P})
    names = ["off"] + arms
    base_i = names.index("df15" if "df15" in arms else "df7")
    k7_i = names.index("df7")
    wls = sorted({p["wl"] for p in P})
    # ---- window table for the learned policy
    X, Y, own, fold = [], [], [], []
    for i, p in enumerate(P):
        nw = len(p["M"])
        prev = lambda v: np.r_[np.nan, v[:-1]]
        f = np.column_stack([np.full(nw, np.log(p["ptok"])), np.arange(nw) * W, prev(p["lp"]), prev(p["gap"]),
                             prev(p["ngrate"]) if p["ngrate"] is not None else np.full(nw, np.nan),
                             np.full(nw, wls.index(p["wl"]))])
        X.append(f); Y.append(np.log((p["M"] + 1e-6) / (p["M"][:, [0]] + 1e-6))); own.append(np.full(nw, i))
        fold.append(np.full(nw, fams.index(family(p["wl"])) if by_task
                            else int(hashlib.md5(p["doc"].encode()).hexdigest(), 16) % 5))
    X, Y, own, fold = np.vstack(X), np.vstack(Y), np.concatenate(own), np.concatenate(fold)
    sets = {"learned: prompt tokens, position, previous window's logprobs": [0, 1, 2, 3],
            "learned: + previous window's n-gram rate": [0, 1, 2, 3, 4],
            "learned: + task": [0, 1, 2, 3, 4, 5]}
    if by_task:
        del sets["learned: + task"]
    pred = {}
    for name, cols in sets.items():
        Z = np.zeros_like(Y)
        cat = [cols.index(5)] if 5 in cols else None
        for k in np.unique(fold):
            tr, te = fold != k, fold == k
            for j in range(1, Y.shape[1]):
                m = HistGradientBoostingRegressor(max_iter=120, max_depth=5, learning_rate=0.1, random_state=0,
                                                  categorical_features=cat).fit(X[tr][:, cols], Y[tr, j])
                Z[te, j] = m.predict(X[te][:, cols])
        pred[name] = Z
    # ---- per-prompt costs of every policy
    docs = np.array([p["doc"] for p in P])
    ntok = np.array([p["cnt"].sum() for p in P])
    cost = {}
    cost["always " + names[base_i]] = np.array([p["M"][:, base_i].sum() for p in P])
    cost["always df7"] = np.array([p["M"][:, k7_i].sum() for p in P])
    cost["always off"] = np.array([p["M"][:, 0].sum() for p in P])
    cost["per-request ceiling"] = np.array([p["M"].sum(0).min() for p in P])
    switches = {}
    for c in (0, 1, 2):
        cost[("window ceiling", c)] = np.array([dp_path_cost(p["M"], c * p["off_tok"]) for p in P])
    start = np.r_[0, np.cumsum([len(p["M"]) for p in P])]
    for name, Z in pred.items():
        for c in (0, 1, 2):
            for aware in ((False, True) if c else (False,)):
                tot = np.zeros(len(P)); sw = np.zeros(len(P))
                for i, p in enumerate(P):
                    z = Z[start[i]:start[i + 1]]; M = p["M"]; pen = c * p["off_tok"]
                    if not aware:
                        path = z.argmin(1)
                    else:
                        path = np.empty(len(M), int); cur = z[0].argmin(); path[0] = cur
                        for w in range(1, len(M)):
                            est = np.exp(z[w]) * M[w, 0]          # predicted seconds per arm; the off time is known
                            new = est.argmin()
                            if new != cur and est[new] + pen < est[cur]:
                                cur = new
                            path[w] = cur
                    nsw = int((np.diff(path) != 0).sum())
                    tot[i] = M[np.arange(len(M)), path].sum() + pen * nsw; sw[i] = nsw
                key = (name + (", cost-aware" if aware else ""), c)
                cost[key] = tot; switches[key] = sw.sum() / ntok.sum() * 1000
    # ---- bootstrap over source documents
    keys = list(cost)
    ud, inv = np.unique(docs, return_inverse=True)
    A = np.zeros((len(ud), len(keys)))
    for j, k in enumerate(keys):
        np.add.at(A[:, j], inv, cost[k])
    rng = np.random.default_rng(SEED)
    B = rng.multinomial(len(ud), np.full(len(ud), 1 / len(ud)), size=NDRAW) @ A
    col = {k: j for j, k in enumerate(keys)}
    b_name = "always " + names[base_i]
    def sv(k, ref):
        s = 100 * (1 - cost[k].sum() / cost[ref].sum())
        lo, hi = np.percentile(100 * (1 - B[:, col[k]] / B[:, col[ref]]), [2.5, 97.5])
        return s, lo, hi
    zero = {}
    for k in keys:
        if k in (b_name, "always off"):
            continue
        pol, c = k if isinstance(k, tuple) else (k, 0)
        s, lo, hi = sv(k, b_name)
        s2, lo2, hi2 = sv(k, "per-request ceiling")
        base0 = zero.setdefault(pol.replace(", cost-aware", ""), s) if c == 0 else zero.get(pol.replace(", cost-aware", ""))
        rows.append({"arms": label, "window": W, "shift": shift, "prompts": len(P), "documents": len(ud),
                     "tokens": int(ntok.sum()), "baseline": b_name, "policy": pol, "switch_cost_steps": c,
                     "saved_vs_baseline_pct": s, "lo": lo, "hi": hi,
                     "saved_vs_request_ceiling_pct": s2, "ceil_lo": lo2, "ceil_hi": hi2,
                     "share_of_zero_cost_saving_pct": 100 * s / base0 if base0 and c else (100.0 if c == 0 else np.nan),
                     "switches_per_1000_tokens": switches.get(k, np.nan),
                     "speedup_vs_off": cost["always off"].sum() / cost[k].sum()})
    return len(P)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shift", type=int, default=None, help="only this step-to-position shift (0 or 1); default: 1, plus 0 at W=8")
    ap.add_argument("--skip-main", action="store_true", help="only the leave-one-task-family-out run")
    a = ap.parse_args()
    if not os.path.exists(os.path.join(HERE, "cache", "steps.json.gz")):
        sys.exit("run analysis/offline-router/load_batch1.py first")
    # leave one task family out, 32-token windows, no task label among the features
    lrows = []
    run(["ng5", "ng11", "df7"], 32, 1, "without k15, task family held out", lrows, by_task=True)
    L = pd.DataFrame(lrows)
    L.round(3).to_csv(os.path.join(HERE, "window_leave_one_task_out.csv"), index=False)
    print("\n== leave one task family out; window 32; baseline always df7")
    for _, r in L.iterrows():
        print(f"  {r.policy:75s} cost {r.switch_cost_steps}  saved {r.saved_vs_baseline_pct:5.1f}% [{r.lo:5.1f}, {r.hi:5.1f}]")
    if a.skip_main:
        return
    rows = []
    for label, arms in (("without k15", ["ng5", "ng11", "df7"]), ("with k15 (prompts where k15 matched greedy)", ["ng5", "ng11", "df7", "df15"])):
        for W in (8, 32, 128):
            shifts = [a.shift] if a.shift is not None else ([1, 0] if (W == 8 and label == "without k15") else [1])
            for sh in shifts:
                n = run(arms, W, sh, label, rows)
                print(f"done: {label}, window {W}, shift {sh}: {n} prompts", flush=True)
    R = pd.DataFrame(rows)
    R.round(3).to_csv(os.path.join(HERE, "window_results.csv"), index=False)
    pd.set_option("display.width", 250, "display.max_rows", 400, "display.max_colwidth", 70)
    R["saved"] = [f"{s:5.1f}% [{lo:5.1f}, {hi:5.1f}]" for s, lo, hi in zip(R.saved_vs_baseline_pct, R.lo, R.hi)]
    R["over request ceiling"] = [f"{s:5.1f}% [{lo:5.1f}, {hi:5.1f}]" for s, lo, hi in zip(R.saved_vs_request_ceiling_pct, R.ceil_lo, R.ceil_hi)]
    for (lab, W, sh), g in R.groupby(["arms", "window", "shift"], sort=False):
        print(f"\n== {lab}; window {W} tokens; steps laid from position {sh}; {g.prompts.iloc[0]} prompts, "
              f"{g.documents.iloc[0]} documents, {g.tokens.iloc[0]} tokens; baseline {g.baseline.iloc[0]}")
        print(g[["policy", "switch_cost_steps", "saved", "over request ceiling", "share_of_zero_cost_saving_pct",
                 "switches_per_1000_tokens", "speedup_vs_off"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
