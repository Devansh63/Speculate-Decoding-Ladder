#!/usr/bin/env python3
"""Does the threshold rule still work with ng_prev as the combined drafter measures it?

Run from the repo root, after load_batch1.py (about a minute):

    python3 analysis/offline-router/router_live_v2/live_measure_check.py

The rule (n-gram for a window when ng_prev >= t, else DFlash) was tuned with
ng_prev = accepted tokens per step along n-gram's own chain of steps over the
previous window (train_replay.py). code/combined_drafter.py cannot have that
number when DFlash drafted the window. It makes an n-gram draft at every step
the engine takes, scores each against the tokens then produced, and averages
the scores that settle inside the window. This script recomputes the rule's
saving with that measure, on the same dtai3 batch-1 recordings and the exact
n-gram replay, with the same time model (train_live_router.times).

The measure, per window, as the drafter would have it:
  n-gram drafted the window   drafts at n-gram's step positions, stepped from
                              the window's first token
  DFlash drafted the window   drafts at the positions of DFlash's recorded
                              steps that fall in the window
  A draft at position p with accepted length a settles when the answer
  reaches p + min(a + 1, 7); it counts in the window that token falls in. A
  draft that the answer's end cuts short is never scored.

The policy is path dependent (the measure depends on who drafted), so each
prompt is walked window by window. Rows written:
  measure    "training" (the feature the rule was tuned on) or "drafter"
  threshold  "frozen": the value in model.json for the scenario;
             "held-out": tuned on the other four folds of source documents
  lag_steps  steps of each window still run under the previous window's arm,
             because the choice reaches the CPU late (0, and 2 as a bad case)
Saving is against plain always DFlash k 7, 95% interval from 2,000 bootstrap
draws over source documents, as in the report card.

Approximations, beyond those of the report card: after an n-gram window the
real DFlash steps would not start where the recorded ones did; the recorded
positions are used. The lag is charged as a share of the window's steps.
"""
import gzip
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import train_replay as v2  # noqa: E402
tr = v2.tr

W, K = 32, tr.K
TAUS = tr.TAUS
SCEN = [("sync 0", 0.0), ("sync 0.5", 0.5), ("sync 1", 1.0)]


def window_means(pos, acc, n, nw):
    """Mean score, per window, of drafts at answer positions `pos`, each counted where it settles."""
    pos = np.asarray(pos, dtype=int)
    a = acc[pos]
    settle = pos + np.minimum(a + 1, K)              # the answer must reach this length
    ok = settle <= n
    w = (settle[ok] - 2) // W                        # window of the token that settles it (windows start at 1)
    w = np.minimum(w, nw - 1)
    s, c = np.zeros(nw), np.zeros(nw)
    np.add.at(s, w, a[ok]); np.add.at(c, w, 1)
    return np.where(c > 0, s / np.maximum(c, 1), np.nan)


def measures():
    """Per prompt, in train_replay.build's order: the drafter's measure after an n-gram window and after a DFlash window."""
    d = pd.read_csv(os.path.join(tr.ROOT, "batch1_prompts.csv"))
    d = d[~d.workload.str.startswith("eq_")]
    S = json.load(gzip.open(os.path.join(tr.ROOT, "cache", "steps.json.gz"), "rt"))
    R = json.load(gzip.open(v2.REPLAY, "rt"))
    out = []
    for r in d.itertuples():
        key = f"{r.workload}|{r.length}|{r.id}"
        st = S[key]
        n = st["n"]
        if n < 3 or any(x not in st["arms"] or st["arms"][x]["first_diff"] is not None for x in ("ng5", "ng11", "df7")) or not st["lp"]:
            continue
        acc = np.zeros(n + K + 1, dtype=int)
        raw = np.minimum(np.asarray(R[key]["n11"], dtype=int), K)[:n]
        acc[:len(raw)] = raw
        edges = np.arange(1, n, W)
        ends = np.r_[edges[1:], n]
        ng_pos = []
        for pos, end in zip(edges, ends):
            while pos < end:
                ng_pos.append(pos); pos += acc[pos] + 1
        ad = np.asarray(st["arms"]["df7"]["acc"], dtype=int)
        df_pos = 1 + np.r_[0, np.cumsum(ad + 1)[:-1]]
        df_pos = df_pos[df_pos < n]
        tail = np.arange(df_pos[-1] + ad[len(df_pos) - 1] + 1, n) if len(df_pos) else np.arange(1, n)
        df_pos = np.r_[df_pos, tail].astype(int)     # past the recording, lay() charges one step per token
        nw = len(edges)
        out.append((window_means(ng_pos, acc, n, nw), window_means(df_pos, acc, n, nw)))
    return out


def walk(P, F, frac, lag, drafter):
    """[prompt, threshold] seconds and n-gram tokens of the rule, walked window by window."""
    C, G = np.zeros((len(P), len(TAUS))), np.zeros((len(P), len(TAUS)))
    for i, p in enumerate(P):
        M = tr.times(p, frac)
        steps = np.column_stack([p["s_ng"], p["s_df"]])
        trained = p["X"][:, tr.FEATS.index("ng_prev")]            # row w: the training feature of window w - 1
        f_ng, f_df = F[i]
        nw = len(M)
        cur = np.ones(len(TAUS), dtype=int)                       # 1 = DFlash in the first window
        C[i] += M[0, 1]
        for w in range(1, nw):
            if drafter:
                feat = np.where(cur == 0, f_ng[w - 1], f_df[w - 1])
            else:
                feat = np.full(len(TAUS), trained[w])
            new = np.where(np.nan_to_num(feat, nan=-1.0) >= TAUS, 0, 1)
            share = np.where(new != cur, np.minimum(lag / np.maximum(steps[w, cur], 1e-9), 1.0), 0.0)
            C[i] += (1 - share) * M[w, new] + share * M[w, cur]
            G[i] += p["cnt"][w] * (new == 0)
            cur = new
    return C, G


def main():
    P = v2.build(W)
    F = measures()
    assert len(F) == len(P) and all(len(f[0]) == len(p["cnt"]) for f, p in zip(F, P)), "prompt order differs from train_replay.build"
    docs = np.array([p["doc"] for p in P])
    ntok = np.array([p["cnt"].sum() for p in P])
    plain = np.array([p["t_df"].sum() for p in P])
    fold = np.array([int(hashlib.md5(x.encode()).hexdigest(), 16) % 5 for x in docs])
    ud, inv = np.unique(docs, return_inverse=True)
    draws = np.random.default_rng(tr.SEED).multinomial(len(ud), np.full(len(ud), 1 / len(ud)), size=tr.NDRAW)
    by_doc = lambda v: np.bincount(inv, weights=v, minlength=len(ud))
    frozen = json.load(open(os.path.join(HERE, "model.json")))["scenarios"]

    # how the two measures compare, window by window
    tf = np.concatenate([p["X"][1:, tr.FEATS.index("ng_prev")] for p in P])
    a = np.concatenate([f[0][:-1] for f in F]); b = np.concatenate([f[1][:-1] for f in F])
    print(f"{len(P)} prompts, {len(ud)} source documents, {int(ntok.sum())} answer tokens, {len(tf)} windows with a previous window")
    agree = []
    for name, m in (("after an n-gram window", a), ("after a DFlash window", b)):
        k = ~np.isnan(m) & ~np.isnan(tf)
        row = {"drafter_measure": name, "windows": int(k.sum()), "windows_without_a_scored_draft": int(np.isnan(m).sum()),
               "mean_training": round(float(tf[k].mean()), 3), "mean_drafter": round(float(m[k].mean()), 3),
               "correlation": round(float(np.corrcoef(tf[k], m[k])[0, 1]), 3)}
        for t in sorted({s["rule_threshold_ng_prev"] for s in frozen.values()}):
            row[f"same_side_of_{t:g}_pct"] = round(100 * float(((tf[k] >= t) == (m[k] >= t)).mean()), 1)
        agree.append(row); print("  ", row)
    pd.DataFrame(agree).to_csv(os.path.join(HERE, "live_measure_agreement.csv"), index=False)

    rows = []
    for name, frac in SCEN:
        t0 = frozen[name]["rule_threshold_ng_prev"]
        j0 = int(np.argmin(np.abs(TAUS - t0)))
        for drafter in (False, True):
            for lag in (0, 2):
                C, G = walk(P, F, frac, lag, drafter)
                picks = {"frozen": np.full(len(P), j0)}
                held = np.zeros(len(P), dtype=int)
                for k in np.unique(fold):
                    held[fold == k] = C[fold != k].sum(0).argmin()
                picks["held-out"] = held
                for how, j in picks.items():
                    t = C[np.arange(len(P)), j]
                    g = G[np.arange(len(P)), j]
                    B = 100 * (1 - (draws @ by_doc(t)) / (draws @ by_doc(plain)))
                    lo, hi = np.percentile(B, [2.5, 97.5])
                    rows.append({"scenario": name, "measure": "drafter" if drafter else "training", "threshold": how,
                                 "threshold_values": "/".join(f"{x:g}" for x in sorted(set(TAUS[j]))), "lag_steps": lag,
                                 "saved_vs_always_df7_pct": round(100 * (1 - t.sum() / plain.sum()), 2),
                                 "lo": round(lo, 2), "hi": round(hi, 2),
                                 "ngram_token_share_pct": round(100 * g.sum() / ntok.sum(), 1),
                                 "best_threshold_all_data": float(TAUS[C.sum(0).argmin()])})
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(HERE, "live_measure_check.csv"), index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
