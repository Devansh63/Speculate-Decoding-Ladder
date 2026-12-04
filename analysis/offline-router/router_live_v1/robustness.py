#!/usr/bin/env python3
"""How much of the live router's simulated saving survives the timing noise?

Run from the repo root, after load_batch1.py (about three minutes):

    python3 analysis/offline-router/router_live_v1/robustness.py

dtai3 timed every speculative arm twice on every prompt, in separate jobs:
once in a timing cell (t) and once in an acceptance cell (a, which also
records per-step acceptance). train_live_router.py used the a timings. This
script uses the pair as a repeat.

  1 Noise (noise_pairs.csv). Per arm, the ratio a-cell / t-cell decode
    seconds per prompt: its median (a constant offset between the two kinds
    of cell) and its spread (1.4826 x the median absolute deviation of the log
    ratio), and the same for the ratio DFlash k 7 / n-gram k 11, which is what
    a choice between the two arms depends on.

  2 Cross-scoring (robustness.csv). The whole simulation is built twice, once
    from each timing. Policies are chosen on one and scored on the other.
      live router, threshold rule   trained and tuned on timing X (held out
                                    by source document), scored on timing Y
      ceilings (hindsight)          best arm per request, or per window,
                                    picked on X and paid for on Y. Picked and
                                    paid on the same timing they profit from
                                    its noise; across timings they cannot.
    Saving is against plain always DFlash k 7 under the scoring timing.
    The window ceiling across timings is given for the sync scenarios only.

  3 Does a step cost the same late in an answer as early? No run recorded
    per-step time, so this cannot be checked inside a request. Across
    prompts: the slope of log(seconds per step) on log(context tokens), per
    arm, and what that slope implies over one answer's length.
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
import train_live_router as tr  # noqa: E402

K = tr.K


def build(W, src):
    """train_live_router.build() with the seconds per step taken from the a cells or the t cells."""
    d = pd.read_csv(os.path.join(tr.ROOT, "batch1_prompts.csv"))
    d = d[~d.workload.str.startswith("eq_")]
    S = json.load(gzip.open(os.path.join(tr.ROOT, "cache", "steps.json.gz"), "rt"))
    P = []
    for r in d.itertuples():
        st = S[f"{r.workload}|{r.length}|{r.id}"]
        n = st["n"]
        if n < 3 or any(a not in st["arms"] or st["arms"][a]["first_diff"] is not None for a in ("ng5", "ng11", "df7")) or not st["lp"]:
            continue
        off_tok = st["off_decode_s"] / (n - 1)
        an, ad = np.asarray(st["arms"]["ng11"]["acc"]), np.asarray(st["arms"]["df7"]["acc"])
        sec_n = st["arms"]["ng11"]["decode_s"] if src == "a" else r.ng11_decode_s
        sec_d = st["arms"]["df7"]["decode_s"] if src == "a" else r.df7_decode_s
        ps_n, ps_d = sec_n / len(an), sec_d / len(ad)
        need = np.ceil((an + 1) / (K + 1))
        edges = np.arange(1, n, W)
        win = lambda v: np.add.reduceat(v[1:], edges - 1)
        cnt = np.diff(np.r_[edges, n]).astype(float)
        s_ng = win(tr.lay(np.repeat(need / (an + 1), an + 1), n, 1.0))
        s_df = win(tr.lay(np.repeat(1.0 / (ad + 1), ad + 1), n, 1.0))
        prev = lambda v: np.r_[np.nan, v[:-1]]
        nw = len(cnt)
        X = np.column_stack([np.full(nw, np.log(r.prompt_tokens)), 1.0 + np.arange(nw) * W,
                             prev(cnt / s_ng - 1), prev(cnt / s_df - 1)])
        P.append({"wl": r.workload, "doc": r.doc, "X": X, "cnt": cnt, "off_tok": off_tok, "n": n, "ptok": r.prompt_tokens,
                  "t_ng": s_ng * ps_n, "s_ng": s_ng, "t_df": s_df * ps_d, "s_df": s_df, "ps_n": ps_n, "ps_d": ps_d,
                  "over_df": max(ps_d - off_tok, 0.0), "over_ng": max(ps_n - off_tok, 0.0),
                  "pair": {"ng11": (st["arms"]["ng11"]["decode_s"], r.ng11_decode_s), "df7": (st["arms"]["df7"]["decode_s"], r.df7_decode_s)}})
    return P


def spread(x):
    x = np.log(x)
    return 1.4826 * np.median(np.abs(x - np.median(x)))


def main():
    W = 32
    P = {s: build(W, s) for s in ("a", "t")}
    Pa = P["a"]
    docs = np.array([p["doc"] for p in Pa])
    ntok = np.array([p["cnt"].sum() for p in Pa])
    start = np.r_[0, np.cumsum([len(p["cnt"]) for p in Pa])]
    pf = np.array([int(hashlib.md5(x.encode()).hexdigest(), 16) % 5 for x in docs])

    # ---- 1 noise
    rows = []
    ra = {a: np.array([p["pair"][a][0] / p["pair"][a][1] for p in Pa]) for a in ("ng11", "df7")}
    for a, v in ra.items():
        tot = sum(p["pair"][a][0] for p in Pa) / sum(p["pair"][a][1] for p in Pa)
        rows.append({"quantity": f"{a}: a-cell / t-cell decode seconds", "prompts": len(v), "ratio_of_totals": round(tot, 4),
                     "median": round(float(np.median(v)), 4), "spread_pct": round(100 * spread(v), 2),
                     "p5": round(float(np.percentile(v, 5)), 3), "p95": round(float(np.percentile(v, 95)), 3)})
    rel = {s: np.array([p["pair"]["df7"][i] / p["pair"]["ng11"][i] for p in Pa]) for i, s in enumerate(("a", "t"))}
    v = rel["a"] / rel["t"]
    rows.append({"quantity": "(df7 / ng11) in a cells over the same in t cells", "prompts": len(v), "ratio_of_totals": None,
                 "median": round(float(np.median(v)), 4), "spread_pct": round(100 * spread(v), 2),
                 "p5": round(float(np.percentile(v, 5)), 3), "p95": round(float(np.percentile(v, 95)), 3)})
    flip = np.mean((rel["a"] < 1) != (rel["t"] < 1))
    rows.append({"quantity": "prompts whose faster arm (df7 or ng11, whole request) differs between a and t cells",
                 "prompts": len(v), "median": None, "spread_pct": round(100 * float(flip), 2)})
    N = pd.DataFrame(rows)
    N.to_csv(os.path.join(HERE, "noise_pairs.csv"), index=False)
    pd.set_option("display.width", 250, "display.max_colwidth", 90)
    print("1 timing noise between the two cells\n" + N.to_string(index=False))

    # ---- 2 cross-scoring
    out = []
    for name, frac, cost in tr.SCENARIOS:
        pred, rule, T = {}, {}, {}
        for s in ("a", "t"):
            Xa, Xb, Y, own = tr.table(P[s], frac)
            pred[s] = tr.out_of_fold(Xa, Xb, Y, pf[own], [0, 1, 2, 3])
            rule[s] = tr.rule_costs(P[s], frac, cost)[0]
            T[s] = [tr.times(p, frac) for p in P[s]]
        for sel in ("a", "t"):
            for sc in ("a", "t"):
                plain = np.array([p["t_df"].sum() for p in P[sc]])
                res = {"live router": tr.follow(P[sc], pred[sel][0], pred[sel][1], start, frac, cost)[0]}
                t = np.zeros(len(Pa))
                for k in np.unique(pf):
                    j = rule[sel][pf != k].sum(0).argmin()
                    t[pf == k] = rule[sc][pf == k, j]
                res["threshold rule"] = t
                res["per-request ceiling (hindsight)"] = np.array([b.sum(0)[a_.sum(0).argmin()] for a_, b in zip(T[sel], T[sc])])
                if cost == 0:
                    res["window ceiling (hindsight)"] = np.array([b[np.arange(len(b)), a_.argmin(1)].sum() for a_, b in zip(T[sel], T[sc])])
                ud, inv = np.unique(docs, return_inverse=True)
                keys = list(res)
                A = np.zeros((len(ud), len(keys) + 1))
                for j, k in enumerate(keys):
                    np.add.at(A[:, j], inv, res[k])
                np.add.at(A[:, -1], inv, plain)
                B = np.random.default_rng(tr.SEED).multinomial(len(ud), np.full(len(ud), 1 / len(ud)), size=tr.NDRAW) @ A
                for j, k in enumerate(keys):
                    lo, hi = np.percentile(100 * (1 - B[:, j] / B[:, -1]), [2.5, 97.5])
                    out.append({"scenario": name, "policy": k, "chosen_on": sel, "scored_on": sc,
                                "saved_vs_always_df7_pct": round(100 * (1 - res[k].sum() / plain.sum()), 2), "lo": round(lo, 2), "hi": round(hi, 2)})
        print(f"  {name}: done")
    R = pd.DataFrame(out)
    R.to_csv(os.path.join(HERE, "robustness.csv"), index=False)
    R["how"] = R.chosen_on + "->" + R.scored_on
    print("\n2 saving vs always DFlash k 7 (%), chosen on X -> scored on Y\n"
          + R.pivot_table(index=["scenario", "policy"], columns="how", values="saved_vs_always_df7_pct", sort=False).to_string())

    # ---- 3 step cost against context length, across prompts
    ctx = np.log(np.array([p["ptok"] + p["n"] / 2 for p in Pa]))
    print("\n3 slope of log(seconds per step) on log(context tokens), across prompts (a cells)")
    grow = np.median([p["n"] / p["ptok"] for p in Pa])
    for label, y in (("off (per token)", [p["off_tok"] for p in Pa]), ("n-gram k 11", [p["ps_n"] for p in Pa]), ("DFlash k 7", [p["ps_d"] for p in Pa]),
                     ("DFlash step / plain step", [p["ps_d"] / p["off_tok"] for p in Pa]), ("n-gram step / plain step", [p["ps_n"] / p["off_tok"] for p in Pa])):
        b = np.polyfit(ctx, np.log(y), 1)[0]
        print(f"  {label:28s} slope {b:+.3f}   implied change over a median answer (context grows {100 * grow:.1f}%): {100 * b * grow:+.2f}%")


if __name__ == "__main__":
    main()
