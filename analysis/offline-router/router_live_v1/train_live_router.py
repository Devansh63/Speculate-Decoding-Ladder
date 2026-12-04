#!/usr/bin/env python3
"""Train, evaluate and freeze a router for a COMBINED drafter inside vLLM.

Run from the repo root, after analysis/offline-router/load_batch1.py
(needs numpy, pandas, scikit-learn; versions in requirements.txt):

    python3 analysis/offline-router/router_live_v1/train_live_router.py

Why a second router. router_v1 chooses between four arms from the target's
log-probabilities. A drafter inside vLLM 0.33.0 cannot do that: the engine
holds one drafter, one draft length fixed at start-up, and the drafter does
not see the target's logits. This router is trained for what a combined
drafter (a DFlash drafter with the n-gram drafter inside it) can do and see.

  Engine assumed     one draft length, k 7. Each window of W answer tokens the
                     drafter fills its draft rows from n-gram or from DFlash.
  Arms               ng7 (n-gram, draft cut to 7) and df7 (DFlash k 7).
  Features           all free inside the drafter:
    log_prompt_tokens  log of the prompt's token count
    window_start       answer position of the window's first token
    ng_prev            accepted tokens per step n-gram had, or would have had,
                       over the previous window. The n-gram scan is cheap, so
                       the drafter runs it every step and scores its draft
                       against the tokens that were then produced, whichever
                       arm drafted.
    df_prev            accepted tokens per step of DFlash over the previous
                       window. Known only if DFlash drafted that window.
  Optional (--with target log-probabilities row of the card only): prev_logprob
  and prev_gap as in router_v1. They need the engine to hand logits to the
  drafter, which it does not do today.

What is simulated, and the assumptions (all on dtai3 batch-1 recordings):
  DFlash window time   as in ../window_sim.py, plus the n-gram scan on every
                       DFlash step (n-gram's seconds per step minus one plain
                       step, on that prompt).
  n-gram k 7 time      from the n-gram k 11 recording: a step that accepted a
                       tokens is taken to need ceil((a+1)/8) steps at k 7.
                       This is an approximation; code/ngram_replay.py gives
                       the exact figure once it has run.
  Keeping DFlash warm  while n-gram drafts, DFlash must still take in the
                       target's hidden states or it cannot draft later. Its
                       cost is not measured. Two ways to pay, five scenarios:
      sync, fraction f   every n-gram step also pays f of DFlash's extra time
                         per step (DFlash seconds per step minus one plain
                         step). f = 0, 0.5, 1.
      lazy, cost c       n-gram steps pay nothing; each change from n-gram
                         back to DFlash pays c plain steps. c = 1, 2.

Policies scored, all on windows the model did not train on (by source
document, 5 folds; and by task family, train on the others):
  live router          two gradient-boosted regressors, log(window time of
                       the arm / plain time), on the four features
  n-gram signal only   the same without df_prev
  + target log-probabilities   the four features plus prev_logprob, prev_gap
  threshold rule       no model: draft with n-gram when ng_prev >= t, else
                       DFlash; t tuned on the training folds
  always ng7, per-request ceiling, window ceiling (the last two with hindsight)
Each row: time saved against plain always DFlash k 7 (no n-gram scan), 95%
interval from 2,000 bootstrap draws over source documents.

Then it trains on all windows, per scenario, and writes model.pkl, model.json
and requirements.txt next to this script (or under --out).
"""
import argparse
import gzip
import hashlib
import json
import os
import pickle
import platform
import subprocess
import sys

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import window_sim as ws  # noqa: E402  (family(); read, not changed)

ARMS = ["ng7", "df7"]
FEATS = ["log_prompt_tokens", "window_start", "ng_prev", "df_prev"]
EXTRA = ["prev_logprob", "prev_gap"]
K = 7
NDRAW, SEED = 2000, 20261205
PARAMS = dict(max_iter=120, max_depth=5, learning_rate=0.1, random_state=0)
SCENARIOS = [  # name, sync fraction, cost in plain steps of each n-gram -> DFlash change
    ("sync 0", 0.0, 0.0), ("sync 0.5", 0.5, 0.0), ("sync 1", 1.0, 0.0), ("lazy 1", 0.0, 1.0), ("lazy 2", 0.0, 2.0)]
DEFAULT_SCENARIO = "sync 0.5"
TAUS = np.arange(0.0, K + 0.01, 0.25)


def sha256_file(path, gz=False):
    h = hashlib.sha256()
    with (gzip.open(path, "rb") if gz else open(path, "rb")) as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def lay(per_token, n, tail):
    """Per-step quantities spread over answer positions 1..n-1 (position 0 comes out of prefill)."""
    out = np.zeros(n)
    m = min(len(per_token), n - 1)
    out[1:1 + m] = per_token[:m]
    out[1 + m:] = tail
    return out


def build(W):
    """One record per prompt: per-window seconds and step counts of each arm, and the features."""
    d = pd.read_csv(os.path.join(ROOT, "batch1_prompts.csv"))
    d = d[~d.workload.str.startswith("eq_")]
    S = json.load(gzip.open(os.path.join(ROOT, "cache", "steps.json.gz"), "rt"))
    P = []
    for r in d.itertuples():
        st = S[f"{r.workload}|{r.length}|{r.id}"]
        n = st["n"]
        # the prompts of router_v1: every arm it used wrote greedy's tokens
        if n < 3 or any(a not in st["arms"] or st["arms"][a]["first_diff"] is not None for a in ("ng5", "ng11", "df7")) or not st["lp"]:
            continue
        off_tok = st["off_decode_s"] / (n - 1)
        an, ad = np.asarray(st["arms"]["ng11"]["acc"]), np.asarray(st["arms"]["df7"]["acc"])
        ps_n, ps_d = st["arms"]["ng11"]["decode_s"] / len(an), st["arms"]["df7"]["decode_s"] / len(ad)
        need = np.ceil((an + 1) / (K + 1))                           # k 7 steps for one recorded k 11 step
        edges = np.arange(1, n, W)
        win = lambda v: np.add.reduceat(v[1:], edges - 1)
        cnt = np.diff(np.r_[edges, n]).astype(float)
        s_ng = win(lay(np.repeat(need / (an + 1), an + 1), n, 1.0))  # n-gram k 7 steps per window
        s_df = win(lay(np.repeat(1.0 / (ad + 1), ad + 1), n, 1.0))   # DFlash steps per window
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


def times(p, frac):
    """Window seconds [ng7, df7] in the combined drafter, and of plain DFlash."""
    ng = p["t_ng"] + frac * p["over_df"] * p["s_ng"]
    df = p["t_df"] + p["over_ng"] * p["s_df"]            # DFlash steps also run the n-gram scan
    return np.column_stack([ng, df])


def table(P, frac):
    """Two training rows per window: DFlash drafted the previous window (df_prev known) or n-gram did (unknown)."""
    Xa, Xb, Y, own = [], [], [], []
    for i, p in enumerate(P):
        xb = p["X"]
        xa = xb.copy(); xa[:, FEATS.index("df_prev")] = np.nan
        Xa.append(xa); Xb.append(xb); own.append(np.full(len(xb), i))
        Y.append(np.log((times(p, frac) + 1e-6) / (p["cnt"] * p["off_tok"] + 1e-6)[:, None]))
    return np.vstack(Xa), np.vstack(Xb), np.vstack(Y), np.concatenate(own)


def fit(X, Y):
    return [HistGradientBoostingRegressor(**PARAMS).fit(X, Y[:, j]) for j in range(Y.shape[1])]


def out_of_fold(Xa, Xb, Y, fold, cols):
    Za, Zb = np.zeros_like(Y), np.zeros_like(Y)
    for k in np.unique(fold):
        tr, te = fold != k, fold == k
        ms = fit(np.vstack([Xa[tr], Xb[tr]])[:, cols], np.vstack([Y[tr], Y[tr]]))
        for j, m in enumerate(ms):
            Za[te, j], Zb[te, j] = m.predict(Xa[te][:, cols]), m.predict(Xb[te][:, cols])
    return Za, Zb


def follow(P, Za, Zb, start, frac, cost):
    """Per-prompt seconds, n-gram tokens and changes of arm of the policy that follows the predictions."""
    tot, ngt, sw = np.zeros(len(P)), np.zeros(len(P)), np.zeros(len(P))
    for i, p in enumerate(P):
        M, base, pen = times(p, frac), p["cnt"] * p["off_tok"], cost * p["off_tok"]
        za, zb = Za[start[i]:start[i + 1]], Zb[start[i]:start[i + 1]]
        cur = None
        for w in range(len(M)):
            est = np.exp(zb[w] if cur == 1 else za[w]) * base[w]
            new = int(est.argmin())
            if cur == 0 and new == 1:
                if est[1] + pen < est[0]:
                    tot[i] += pen; sw[i] += 1
                else:
                    new = 0
            elif cur == 1 and new == 0:
                sw[i] += 1
            cur = new
            tot[i] += M[w, cur]
            ngt[i] += p["cnt"][w] * (cur == 0)
    return tot, ngt, sw


def rule_costs(P, frac, cost):
    """[prompt, threshold] seconds of: n-gram when ng_prev >= t, else DFlash (DFlash in the first window)."""
    C, G, Sw = (np.zeros((len(P), len(TAUS))) for _ in range(3))
    for i, p in enumerate(P):
        M, pen = times(p, frac), cost * p["off_tok"]
        ngp = np.nan_to_num(p["X"][:, FEATS.index("ng_prev")], nan=-1.0)
        use = ngp[None, :] >= TAUS[:, None]                           # thresholds x windows
        back = (use[:, :-1] & ~use[:, 1:]).sum(1)
        C[i] = np.where(use, M[:, 0], M[:, 1]).sum(1) + pen * back
        G[i] = (use * p["cnt"]).sum(1)
        Sw[i] = (use[:, :-1] != use[:, 1:]).sum(1)
    return C, G, Sw


def ceiling(p, frac, cost):
    M, pen = times(p, frac), cost * p["off_tok"]
    ng, df = M[0]
    for w in range(1, len(M)):
        ng, df = min(ng, df) + M[w, 0], min(df, ng + pen) + M[w, 1]
    return min(ng, df)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", type=int, default=32)
    ap.add_argument("--extra-windows", default="8", help="comma list, scored by source document only")
    ap.add_argument("--sync-fraction", type=float, default=None, help="measured: adds a scenario and makes it the default")
    ap.add_argument("--lazy-cost", type=float, default=None, help="measured: adds a scenario and makes it the default")
    ap.add_argument("--out", default=HERE)
    ap.add_argument("--skip-report", action="store_true")
    a = ap.parse_args()
    for need in ("batch1_prompts.csv", os.path.join("cache", "steps.json.gz")):
        if not os.path.exists(os.path.join(ROOT, need)):
            sys.exit("run analysis/offline-router/load_batch1.py first")
    os.makedirs(a.out, exist_ok=True)
    scen, default, source = list(SCENARIOS), DEFAULT_SCENARIO, "PROVISIONAL: the cost of keeping DFlash warm is not measured"
    if a.sync_fraction is not None:
        default = f"sync {a.sync_fraction:g}"; source = "measured sync fraction"
        scen = [s for s in scen if s[0] != default] + [(default, a.sync_fraction, 0.0)]
    if a.lazy_cost is not None:
        default = f"lazy {a.lazy_cost:g}"; source = "measured catch-up cost"
        scen = [s for s in scen if s[0] != default] + [(default, 0.0, a.lazy_cost)]

    card, frozen, thresholds, info = [], {}, {}, {}
    windows = [a.window] + ([] if a.skip_report else [int(x) for x in a.extra_windows.split(",") if x and int(x) != a.window])
    for W in windows:
        P = build(W)
        docs = np.array([p["doc"] for p in P])
        ntok = np.array([p["cnt"].sum() for p in P])
        start = np.r_[0, np.cumsum([len(p["cnt"]) for p in P])]
        fam = np.array([ws.family(p["wl"]) for p in P])
        fams = sorted(set(fam))
        pf_doc = np.array([int(hashlib.md5(x.encode()).hexdigest(), 16) % 5 for x in docs])
        pf_fam = np.array([fams.index(x) for x in fam])
        main_w = W == a.window
        if main_w:
            info = {"prompts": len(P), "source_documents": int(len(set(docs))), "answer_tokens": int(ntok.sum()),
                    "windows": int(start[-1])}
            print(f"{len(P)} prompts, {len(set(docs))} source documents, {int(ntok.sum())} answer tokens, {start[-1]} windows of {W}")
        plain = np.array([p["t_df"].sum() for p in P])                 # always DFlash k 7, no n-gram scan
        for name, frac, cost in scen:
            Xa, Xb, Y, own = table(P, frac)
            C, G, Sw = rule_costs(P, frac, cost)
            if main_w:
                frozen[name] = fit(np.vstack([Xa, Xb])[:, :len(FEATS)], np.vstack([Y, Y]))
                thresholds[name] = float(TAUS[C.sum(0).argmin()])
            if a.skip_report:
                continue
            res = {}                                                    # (split, policy) -> seconds, n-gram tokens, switches
            T = [times(p, frac).sum(0) for p in P]
            res[("none (hindsight)", "always ng7")] = (np.array([t[0] for t in T]), ntok, 0 * ntok)
            res[("none (hindsight)", "per-request ceiling")] = (np.array([t.min() for t in T]), None, None)
            res[("none (hindsight)", "window ceiling")] = (np.array([ceiling(p, frac, cost) for p in P]), None, None)
            for split, pf in (("source document", pf_doc),) + ((("task family", pf_fam),) if main_w else ()):
                fold = pf[own]
                sets = [("live router", [0, 1, 2, 3]), ("n-gram signal only", [0, 1, 2]),
                        ("+ target log-probabilities", [0, 1, 2, 3, 4, 5])] if main_w else [("live router", [0, 1, 2, 3])]
                for pol, cols in sets:
                    Za, Zb = out_of_fold(Xa, Xb, Y, fold, cols)
                    res[(split, pol)] = follow(P, Za, Zb, start, frac, cost)
                t, g, s = np.zeros(len(P)), np.zeros(len(P)), np.zeros(len(P))
                for k in np.unique(pf):
                    j = C[pf != k].sum(0).argmin()
                    t[pf == k], g[pf == k], s[pf == k] = C[pf == k, j], G[pf == k, j], Sw[pf == k, j]
                res[(split, "threshold rule")] = (t, g, s)
            keys = list(res)
            ud, inv = np.unique(docs, return_inverse=True)
            A = np.zeros((len(ud), len(keys) + 1))
            for j, k in enumerate(keys):
                np.add.at(A[:, j], inv, res[k][0])
            np.add.at(A[:, -1], inv, plain)
            B = np.random.default_rng(SEED).multinomial(len(ud), np.full(len(ud), 1 / len(ud)), size=NDRAW) @ A
            for j, k in enumerate(keys):
                t, g, s = res[k]
                lo, hi = np.percentile(100 * (1 - B[:, j] / B[:, -1]), [2.5, 97.5])
                card.append({"window_tokens": W, "scenario": name, "sync_fraction": frac, "back_to_dflash_cost_steps": cost,
                             "held_out_by": k[0], "policy": k[1],
                             "saved_vs_always_df7_pct": round(100 * (1 - t.sum() / plain.sum()), 2), "lo": round(lo, 2), "hi": round(hi, 2),
                             "ngram_token_share_pct": None if g is None else round(100 * g.sum() / ntok.sum(), 1),
                             "switches_per_1000_tokens": None if s is None else round(1000 * s.sum() / ntok.sum(), 2)})
            print(f"  window {W}, {name}: done")
    if card:
        Cd = pd.DataFrame(card)
        Cd.to_csv(os.path.join(a.out, "report_card.csv"), index=False)
        pd.set_option("display.width", 250, "display.max_rows", 400)
        print(Cd.to_string(index=False))

    blob = pickle.dumps(frozen, protocol=4)
    open(os.path.join(a.out, "model.pkl"), "wb").write(blob)
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    except Exception:
        commit = ""
    meta = {
        "name": "live router v1 (combined n-gram + DFlash drafter)", "window_tokens": a.window, "draft_length": K,
        "arms": ARMS, "features": FEATS,
        "feature_notes": {
            "log_prompt_tokens": "natural log of the prompt's token count",
            "window_start": "answer position of the window's first token (the first window starts at 1)",
            "ng_prev": "window tokens / n-gram steps - 1 over the previous window: accepted tokens per step n-gram had or would have had; None in the first window",
            "df_prev": "the same for DFlash; None in the first window and whenever n-gram drafted the previous window"},
        "target": "log(window seconds of the arm / window seconds of plain decoding), one regressor per arm",
        "model": "sklearn.ensemble.HistGradientBoostingRegressor", "params": PARAMS,
        "scenarios": {n: {"sync_fraction": f, "back_to_dflash_cost_steps": c, "rule_threshold_ng_prev": thresholds[n]} for n, f, c in scen},
        "default_scenario": default, "default_scenario_source": source,
        "rule": "no model needed: draft with n-gram when ng_prev >= rule_threshold_ng_prev, else DFlash; DFlash in the first window",
        "training": dict(info, ngram_k7_source="n-gram k 11 recorded steps, ceil((a+1)/8) steps each (approximation)",
                         batch1_prompts_csv_sha256=sha256_file(os.path.join(ROOT, "batch1_prompts.csv")),
                         steps_json_sha256=sha256_file(os.path.join(ROOT, "cache", "steps.json.gz"), gz=True),
                         repo_commit_at_training=commit),
        "packages": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                     "scikit-learn": sklearn.__version__},
        "model_sha256": hashlib.sha256(blob).hexdigest(),
    }
    json.dump(meta, open(os.path.join(a.out, "model.json"), "w"), indent=1)
    open(os.path.join(a.out, "requirements.txt"), "w").write(
        f"# Python {platform.python_version()}\nnumpy=={np.__version__}\npandas=={pd.__version__}\nscikit-learn=={sklearn.__version__}\n")
    print(f"\nfrozen: {os.path.join(a.out, 'model.pkl')} ({len(blob) / 1024:.0f} KB), scenarios {list(frozen)}, default {default}")


if __name__ == "__main__":
    main()
