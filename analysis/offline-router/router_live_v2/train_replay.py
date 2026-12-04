#!/usr/bin/env python3
"""Live router v2: router_live_v1 retrained with n-gram k 7 taken from the exact replay.

Run from the repo root, after load_batch1.py (about five minutes):

    python3 analysis/offline-router/router_live_v2/train_replay.py

router_live_v1 had no n-gram k 7 run and estimated one from the k 11
recording. results/gh200r_replay/ngram_accept.json.gz (code/ngram_replay.py,
run on DeltaAI; it reproduced the recorded steps of all 2,729 prompts) holds
n-gram k 11's accepted length at every answer position. The first 7 draft
tokens are the same at k 7 and k 11, so k 7's accepted length at a position is
min(k 11's, 7), exactly.

Everything else is router_live_v1/train_live_router.py, unchanged and
imported: this script only replaces how the n-gram arm is laid on the answer.
Within each window n-gram is stepped from the window's first token, as it
would be when the drafter takes over there; a step that runs past the window's
end is charged for the share of its tokens inside the window. Seconds per
n-gram step are still those of the k 11 acceptance cell on that prompt.

Options are train_live_router.py's (--sync-fraction, --lazy-cost, --window,
--skip-report); output goes next to this script unless --out is given.
"""
import gzip
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "router_live_v1"))
import train_live_router as tr  # noqa: E402

REPLAY = os.path.join(os.path.dirname(os.path.dirname(tr.ROOT)), "results", "gh200r_replay", "ngram_accept.json.gz")
K = tr.K


def build(W):
    d = pd.read_csv(os.path.join(tr.ROOT, "batch1_prompts.csv"))
    d = d[~d.workload.str.startswith("eq_")]
    S = json.load(gzip.open(os.path.join(tr.ROOT, "cache", "steps.json.gz"), "rt"))
    R = json.load(gzip.open(REPLAY, "rt"))
    P = []
    for r in d.itertuples():
        key = f"{r.workload}|{r.length}|{r.id}"
        st = S[key]
        n = st["n"]
        if n < 3 or any(a not in st["arms"] or st["arms"][a]["first_diff"] is not None for a in ("ng5", "ng11", "df7")) or not st["lp"]:
            continue
        off_tok = st["off_decode_s"] / (n - 1)
        ad = np.asarray(st["arms"]["df7"]["acc"])
        ps_n = st["arms"]["ng11"]["decode_s"] / len(st["arms"]["ng11"]["acc"])
        ps_d = st["arms"]["df7"]["decode_s"] / len(ad)
        acc = np.minimum(np.asarray(R[key]["n11"]), K)
        edges = np.arange(1, n, W)
        ends = np.r_[edges[1:], n]
        win = lambda v: np.add.reduceat(v[1:], edges - 1)
        cnt = (ends - edges).astype(float)
        s_ng = np.zeros(len(edges))
        for w, (pos, end) in enumerate(zip(edges, ends)):
            while pos < end:
                a = int(acc[pos]) if pos < len(acc) else 0
                s_ng[w] += min(a + 1, end - pos) / (a + 1)
                pos += a + 1
        s_df = win(tr.lay(np.repeat(1.0 / (ad + 1), ad + 1), n, 1.0))
        prev = lambda v: np.r_[np.nan, v[:-1]]
        lp = win(np.array(st["lp"][:n], float)) / cnt
        gp = win(np.clip(np.array(st["gap"][:n], float), 0, 5)) / cnt
        nw = len(cnt)
        X = np.column_stack([np.full(nw, np.log(r.prompt_tokens)), 1.0 + np.arange(nw) * W,
                             prev(cnt / s_ng - 1), prev(cnt / s_df - 1), prev(lp), prev(gp)])
        P.append({"wl": r.workload, "doc": r.doc, "X": X, "cnt": cnt, "off_tok": off_tok,
                  "t_ng": s_ng * ps_n, "s_ng": s_ng, "t_df": s_df * ps_d, "s_df": s_df,
                  "over_df": max(ps_d - off_tok, 0.0), "over_ng": max(ps_n - off_tok, 0.0)})
    return P


if __name__ == "__main__":
    if not os.path.exists(REPLAY):
        sys.exit(f"no {REPLAY}: run code/ngram_replay.py on DeltaAI and pull")
    if "--out" not in sys.argv:
        sys.argv += ["--out", HERE]
    tr.build = build
    tr.main()
    p = os.path.join(sys.argv[sys.argv.index("--out") + 1], "model.json")
    m = json.load(open(p))
    m["name"] = "live router v2 (combined n-gram + DFlash drafter, n-gram from the exact replay)"
    m["training"]["ngram_k7_source"] = "exact: min(n-gram k 11 accepted length, 7) at every position, results/gh200r_replay/ngram_accept.json.gz"
    m["training"]["ngram_replay_sha256"] = tr.sha256_file(REPLAY)
    json.dump(m, open(p, "w"), indent=1)
