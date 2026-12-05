#!/usr/bin/env python3
"""Per-step drafter designs for a combined n-gram + DFlash drafter, simulated on dtai3 batch 1.

Run from the repo root after analysis/offline-router/load_batch1.py (it builds the
cache this reads), about two minutes on a laptop:

    python3 analysis/drafter-designs/step_sim.py

Inputs, all already in the repository:
  analysis/offline-router/batch1_prompts.csv and cache/steps.json.gz   (load_batch1.py)
  results/gh200r_replay/ngram_accept.json.gz   n-gram k 11's accepted length at every
                                               answer position (code/ngram_replay.py);
                                               k 7 is min(k 11, 7) exactly
Same prompts as router_live_v2: n-gram k 5, k 11 and DFlash k 7 all wrote greedy's
tokens, logprobs present (2,319 prompts).

The question. router_live_v2 decides every 32 tokens, on the CPU, and its saving comes
from two things: skipping DFlash's drafting pass while n-gram drafts, and n-gram's
longer accepted runs while the answer copies. Only the second survives when the pass
cannot be skipped (batch above 1, where the pass runs for every row if any row wants
DFlash). A decision made on the GPU, per row and per step, never needs the CPU, so it
can be made every step and works at any batch size. This script prices both kinds of
drafter at the granularity of single steps.

Cost model (seconds), per prompt, the same as router_live_v2:
  ps_d     DFlash k 7 seconds per step (its timing cell / its recorded steps)
  ps_n     n-gram k 11 seconds per step (k 7's verify is a few tokens shorter: about
           0.5% overcharged, see LIMITS)
  off_tok  plain decoding seconds per token
  An n-gram step costs ps_n + f * max(ps_d - off_tok, 0): f = 0 if DFlash's drafting
  pass is skipped and keeping DFlash in step is free, f = 1 if the pass runs anyway
  (the select-only drafter, or a batch where some row wants DFlash).
  DFlash's tokens: its recorded steps are spread over the answer, 1 / (accepted + 1)
  of a step per token (router_live_v2's "lay"). A DFlash step started at position p
  covers tokens until that share sums to one step. This is exact when p falls on a
  recorded step boundary and an approximation elsewhere (see LIMITS).

Designs, each at f = 0 (skip, batch 1), 0.5 and 1 (select only):
  always DFlash          the baseline
  per-step hindsight     dynamic programming over positions: the cheapest sequence of
                         n-gram and DFlash steps given everything (an upper bound)
  lag-1 rule (t)         a GPU rule: draft with n-gram at a step when n-gram's draft at
                         the previous step would have had at least t tokens accepted
                         (known on the GPU once the previous step is verified; the
                         combined drafter already scores every n-gram draft). DFlash
                         on the first step. t chosen on training folds (5 folds by source
                         document), scored on the held-out fold.
  two-draft bound        both drafts verified each step (a two-branch tree), the longer
                         accepted run kept, at f = 1 plus nothing for the wider verify:
                         an upper bound for verifying both drafts.

Outputs next to this script: step_sim.csv (saving against always DFlash k 7 with 95%
intervals from 2,000 bootstrap draws over source documents, n-gram's share of tokens,
steps per 1,000 tokens).

LIMITS. Batch 1 recordings only. DFlash's acceptance at a position it did not draft
from is read off its own recorded steps, not measured. n-gram k 7 steps are priced at
k 11's seconds per step; k 11 steps cost about 1% more than k 5 steps on the same
prompts, so n-gram is slightly overcharged. Nothing here ran on a GPU.
"""
import argparse
import gzip
import hashlib
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
ap = argparse.ArgumentParser()
ap.add_argument("--offline-router", default=os.path.join(REPO, "analysis", "offline-router"))
ap.add_argument("--replay", default=os.path.join(REPO, "results", "gh200r_replay", "ngram_accept.json.gz"))
ap.add_argument("--draws", type=int, default=2000)
args = ap.parse_args()
K = 7


def load():
    d = pd.read_csv(os.path.join(args.offline_router, "batch1_prompts.csv"))
    d = d[~d.workload.str.startswith("eq_")]
    S = json.load(gzip.open(os.path.join(args.offline_router, "cache", "steps.json.gz"), "rt"))
    R = json.load(gzip.open(args.replay, "rt"))
    P = []
    for r in d.itertuples():
        key = f"{r.workload}|{r.length}|{r.id}"
        st = S[key]
        n = st["n"]
        if n < 3 or any(a not in st["arms"] or st["arms"][a]["first_diff"] is not None for a in ("ng5", "ng11", "df7")) or not st["lp"]:
            continue
        ad = np.asarray(st["arms"]["df7"]["acc"])
        frac = np.zeros(n)
        per = np.repeat(1.0 / (ad + 1), ad + 1)
        m = min(len(per), n - 1)
        frac[1:1 + m] = per[:m]
        frac[1 + m:] = 1.0
        acc = np.minimum(np.asarray(R[key]["n11"][:n], float), K)
        if len(acc) < n:
            acc = np.r_[acc, np.zeros(n - len(acc))]
        P.append(dict(wl=r.workload, doc=r.doc, n=n, acc=acc.astype(int), frac=frac,
                      cum=np.r_[0.0, np.cumsum(frac)],
                      ps_d=st["arms"]["df7"]["decode_s"] / len(ad),
                      ps_n=st["arms"]["ng11"]["decode_s"] / len(st["arms"]["ng11"]["acc"]),
                      off_tok=st["off_decode_s"] / (n - 1)))
    return P


def df_step_end(p, cum, n):
    """First position q > p where DFlash's steps from p add up to one (or the answer ends)."""
    q = int(np.searchsorted(cum, cum[p] + 1.0 - 1e-9, side="left"))
    return min(max(q, p + 1), n)


def prompt_designs(P_, f, taus):
    n, acc, cum, ps_d = P_["n"], P_["acc"], P_["cum"], P_["ps_d"]
    c_n = P_["ps_n"] + f * max(ps_d - P_["off_tok"], 0.0)
    q_df = np.array([df_step_end(p, cum, n) for p in range(n)] + [n])
    q_ng = np.minimum(np.arange(n + 1) + np.r_[acc, 0] + 1, n)
    base = (cum[n] - cum[1]) * ps_d
    # hindsight: J[p] = cheapest cost to write tokens p..n-1
    J = np.zeros(n + 1)
    use_ng = np.zeros(n + 1, bool)
    for p in range(n - 1, 0, -1):
        a = c_n + J[q_ng[p]]
        b = (cum[q_df[p]] - cum[p]) * ps_d + J[q_df[p]]
        use_ng[p] = a < b
        J[p] = min(a, b)
    hs_tok = 0; p = 1
    while p < n:
        if use_ng[p]:
            hs_tok += q_ng[p] - p; p = q_ng[p]
        else:
            p = q_df[p]
    out = {"always DFlash": (base, 0, 0, n - 1), "per-step hindsight": (J[1], hs_tok, 0, n - 1)}
    # lag-1 rules. The signal is what the GPU knows when the step starts: how many of the
    # n-gram draft made at the previous step's start are confirmed by the tokens written
    # since (the draft is k tokens; only p - prev of them can be checked yet).
    for t in taus:
        p, prev, cost, ng_tok, sw, last = 1, None, 0.0, 0, 0, "df"
        while p < n:
            ng = prev is not None and min(acc[prev], p - prev) >= t
            if ng:
                cost += c_n; q = q_ng[p]; ng_tok += q - p
            else:
                cost += (cum[q_df[p]] - cum[p]) * ps_d; q = q_df[p]
            cur = "ng" if ng else "df"
            sw += cur != last; last = cur
            prev, p = p, q
        out[f"lag-1 rule t={t}"] = (cost, ng_tok, sw, n - 1)
    # hybrid (batch 1): the GPU rule above picks the draft every step (cost with the pass
    # run, f = 1), and the CPU, which sees the GPU's choices two steps late, skips DFlash's
    # pass (cost c0, f = 0) when the rule chose n-gram at the two steps it can see. A
    # skipped pass leaves no DFlash draft, so that step uses n-gram's.
    if f == 1.0:
        c0 = P_["ps_n"]
        for t in taus:
            p, prev, cost, ng_tok, hist = 1, None, 0.0, 0, []
            while p < n:
                want = prev is not None and min(acc[prev], p - prev) >= t
                skip = len(hist) >= 3 and hist[-2] and hist[-3]
                if skip:
                    cost += c0; q = q_ng[p]; ng_tok += q - p; used = True
                elif want:
                    cost += c_n; q = q_ng[p]; ng_tok += q - p; used = True
                else:
                    cost += (cum[q_df[p]] - cum[p]) * ps_d; q = q_df[p]; used = False
                hist.append(want)
                prev, p = p, q
            out[f"hybrid t={t}"] = (cost, ng_tok, 0, n - 1)
    # two-draft bound (only meaningful at f = 1: both drafts are made every step)
    p, cost, ng_tok = 1, 0.0, 0
    while p < n:
        qn, qd = q_ng[p], q_df[p]
        cost += c_n
        if qn > qd:
            ng_tok += qn - p
        p = max(qn, qd)
    out["two-draft bound"] = (cost, ng_tok, 0, n - 1)
    return out


def main():
    P = load()
    docs = sorted({p["doc"] for p in P})
    di = {d: i for i, d in enumerate(docs)}
    idx = np.array([di[p["doc"]] for p in P])
    fold = np.array([int(hashlib.md5(str(p["doc"]).encode()).hexdigest(), 16) % 5 for p in P])
    rng = np.random.default_rng(0)
    Wb = rng.multinomial(len(docs), np.full(len(docs), 1 / len(docs)), size=args.draws).astype(float)
    pdoc = lambda v: np.bincount(idx, weights=v, minlength=len(docs))
    taus = list(range(1, K + 1))
    rows = []
    print(f"{len(P)} prompts, {len(docs)} documents, {sum(p['n'] - 1 for p in P)} answer tokens")
    for f in (0.0, 0.5, 1.0):
        res = [prompt_designs(p, f, taus) for p in P]
        names = list(res[0].keys())
        T = {nm: np.array([r[nm][0] for r in res]) for nm in names}
        NG = {nm: np.array([r[nm][1] for r in res]) for nm in names}
        SW = {nm: np.array([r[nm][2] for r in res]) for nm in names}
        TOK = np.array([r["always DFlash"][3] for r in res], float)
        base = T["always DFlash"]
        # held-out rules: pick t on the other folds
        picks = {}
        for fam in ("lag-1 rule", "hybrid"):
            if f"{fam} t=1" not in T:
                continue
            cv = np.zeros(len(P)); cv_ng = np.zeros(len(P)); cv_sw = np.zeros(len(P)); picks[fam] = []
            for k in range(5):
                tr, te = fold != k, fold == k
                best = min(taus, key=lambda t: T[f"{fam} t={t}"][tr].sum())
                picks[fam].append(best)
                cv[te] = T[f"{fam} t={best}"][te]
                cv_ng[te] = NG[f"{fam} t={best}"][te]; cv_sw[te] = SW[f"{fam} t={best}"][te]
            T[f"{fam}, t held out"], NG[f"{fam}, t held out"], SW[f"{fam}, t held out"] = cv, cv_ng, cv_sw
        bb = Wb @ pdoc(base)
        for nm in ["per-step hindsight", "lag-1 rule, t held out", "hybrid, t held out"] + [f"lag-1 rule t={t}" for t in taus] + ["two-draft bound"]:
            if nm not in T or (nm == "two-draft bound" and f != 1.0):
                continue
            v = T[nm]
            pt = 100 * (1 - v.sum() / base.sum())
            lo, hi = np.percentile(100 * (1 - (Wb @ pdoc(v)) / bb), [2.5, 97.5])
            rows.append(dict(f=f, design=nm, saved_vs_always_df7_pct=pt, lo=lo, hi=hi,
                             ngram_token_share_pct=100 * NG[nm].sum() / TOK.sum(),
                             switches_per_1000_tokens=1000 * SW[nm].sum() / TOK.sum(),
                             t_picked=",".join(map(str, picks.get(nm.split(",")[0], []))) if "held out" in nm else ""))
        print(f"f={f}: t picked per fold {picks}")
        if f in (0.0, 1.0):
            wl = pd.Series([p["wl"] for p in P])
            for nm in ("per-step hindsight", "lag-1 rule, t held out"):
                g = pd.DataFrame({"wl": wl, "v": T[nm], "b": base}).groupby("wl").sum()
                rows.extend(dict(f=f, design=f"{nm} | {w}", saved_vs_always_df7_pct=100 * (1 - r.v / r.b),
                                 share_of_df7_time_pct=100 * r.b / base.sum()) for w, r in g.iterrows())
    R = pd.DataFrame(rows)
    R.round(2).to_csv(os.path.join(HERE, "step_sim.csv"), index=False)
    show = R[~R.design.str.startswith("lag-1 rule t=") & ~R.design.str.contains(r"\|")]
    print(show.drop(columns=["share_of_df7_time_pct"], errors="ignore").round(2).to_string(index=False))
    per = R[R.design.str.contains(r"\|")]
    print(per[["f", "design", "saved_vs_always_df7_pct", "share_of_df7_time_pct"]].round(1).to_string(index=False))
    # per workload, lag-1 held out and hindsight at f = 0 and 1
    return P


if __name__ == "__main__":
    main()
