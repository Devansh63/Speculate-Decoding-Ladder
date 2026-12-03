#!/usr/bin/env python3
"""Train, evaluate and freeze a window router from dtai3's batch-1 data.

Run from the repo root, after analysis/offline-router/load_batch1.py
(needs numpy, pandas, scikit-learn; versions in requirements.txt):

    python3 analysis/offline-router/router_v1/train_router.py

What it computes. The 32-token window policy of ../window_sim.py, with a
fixed feature list in which every feature is known before its window starts:

    log_prompt_tokens   log of the templated prompt's token count
    window_start        answer position of the window's first token
    prev_logprob        mean log-probability the target gave its own chosen
                        token over the previous window (none in the first)
    prev_gap            mean gap between the target's top two log-probabilities
                        over the previous window, each capped at 5 (none in
                        the first)

  Arms: no speculation, n-gram k 5, n-gram k 11, DFlash k 7. One
  gradient-boosted regressor per speculative arm predicts log(window time of
  the arm / window time of plain decoding); the router picks the smallest.

  Report card (report_card.csv), all on windows the model did not train on:
    split            by source document (5 folds), and by task family (train
                     on the other families)
    switching cost   0, 1 and 2 plain decode steps per change of arm, for the
                     plain policy and for the cost-aware one (stay unless the
                     predicted saving exceeds the cost)
    ablation         the same model without prev_logprob and prev_gap
  Each row: time saved against always DFlash k 7 on the same prompts, with a
  95% interval from 2,000 bootstrap draws over source documents; the same
  against the per-request ceiling; switches per 1,000 tokens.

  Then it trains on all windows and writes model.pkl, model.json (features,
  arms, package versions, hashes of the training data and of the pickle) and
  requirements.txt next to this script (or under --out).

Retraining when new data lands (each is optional, and none changes the
default run):
    --ngram-replay FILE     n-gram accepted length at every answer position
                            (code/ngram_replay.py): n-gram window times are
                            then stepped exactly from each window's start, and
                            the feature ngram_match_at_start is added
    --switch-cost X         the measured catch-up cost in plain steps
                            (code/dtai5_check.py); stored as the router's
                            default and added to the report card
    --load-step-costs CSV   columns arm,concurrency,step_cost: the cost of one
                            speculative step in plain steps at each concurrency
                            (from the dtai4 load cells, concurrency 1 included).
                            Every window is repeated per concurrency with its
                            arm times rescaled, and concurrency becomes a feature
    --window W              window length in answer tokens (default 32)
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
sys.path.insert(0, os.path.dirname(HERE))
import window_sim as ws  # noqa: E402  (the simulation this router comes from; read, not changed)

ARMS = ["ng5", "ng11", "df7"]
NAMES = ["off"] + ARMS
BASE = ["log_prompt_tokens", "window_start", "prev_logprob", "prev_gap"]
NDRAW, SEED = 2000, 20261204
PARAMS = dict(max_iter=120, max_depth=5, learning_rate=0.1, random_state=0)


def sha256_file(path, gz=False):
    h = hashlib.sha256()
    with (gzip.open(path, "rb") if gz else open(path, "rb")) as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def apply_replay(P, keys, W, replay):
    """Replace the recorded n-gram window times by exact stepping from each window's start."""
    R = json.load(gzip.open(replay, "rt") if replay.endswith(".gz") else open(replay))
    S = json.load(gzip.open(os.path.join(os.path.dirname(HERE), "cache", "steps.json.gz"), "rt"))
    missing = [k for k in keys if k not in R]
    if missing:
        sys.exit(f"--ngram-replay lacks {len(missing)} of {len(keys)} prompts (first: {missing[:2]})")
    for p, key in zip(P, keys):
        n = S[key]["n"]
        edges = list(range(1, n, W)) + [n]
        p["ngmatch"] = np.zeros(len(edges) - 1)
        for arm, tag in (("ng5", "n5"), ("ng11", "n11")):
            acc = R[key][tag]
            st = S[key]["arms"][arm]
            per_step = st["decode_s"] / len(st["acc"])
            col = NAMES.index(arm)
            for w in range(len(edges) - 1):
                pos, end, t = edges[w], edges[w + 1], 0.0
                if arm == "ng11":
                    p["ngmatch"][w] = acc[pos] if pos < len(acc) else 0
                while pos < end:
                    a = acc[pos] if pos < len(acc) else 0
                    t += per_step * min(a + 1, end - pos) / (a + 1)
                    pos += a + 1
                p["M"][w, col] = t
    return P


def table(P, W, feats, step_costs=None):
    """One row per window (per concurrency, when step costs are given)."""
    rows = {k: [] for k in ("X", "Y", "own", "doc", "fam", "conc")}
    concs = sorted(step_costs) if step_costs else [1]
    for i, p in enumerate(P):
        nw = len(p["M"])
        prev = lambda v: np.r_[np.nan, v[:-1]]
        cols = {"log_prompt_tokens": np.full(nw, np.log(p["ptok"])), "window_start": 1.0 + np.arange(nw) * W,
                "prev_logprob": prev(p["lp"]), "prev_gap": prev(p["gap"]),
                "ngram_match_at_start": p.get("ngmatch", np.full(nw, np.nan))}
        y1 = np.log((p["M"] + 1e-6) / (p["M"][:, [0]] + 1e-6))
        for c in concs:
            cols["concurrency"] = np.full(nw, float(c))
            y = y1.copy()
            if step_costs:
                for j, arm in enumerate(NAMES[1:], start=1):
                    y[:, j] += np.log(step_costs[c][arm] / step_costs[1][arm])
            rows["X"].append(np.column_stack([cols[f] for f in feats])); rows["Y"].append(y)
            rows["own"].append(np.full(nw, i)); rows["conc"].append(np.full(nw, c))
            rows["doc"].append(np.full(nw, p["doc"], dtype=object)); rows["fam"].append(np.full(nw, ws.family(p["wl"]), dtype=object))
    return {k: (np.vstack(v) if k in ("X", "Y") else np.concatenate(v)) for k, v in rows.items()}


def fit(X, Y):
    return [HistGradientBoostingRegressor(**PARAMS).fit(X, Y[:, j]) for j in range(1, Y.shape[1])]


def out_of_fold(T, fold, cols):
    Z = np.zeros_like(T["Y"])
    for k in np.unique(fold):
        tr, te = fold != k, fold == k
        for j, m in enumerate(fit(T["X"][tr][:, cols], T["Y"][tr]), start=1):
            Z[te, j] = m.predict(T["X"][te][:, cols])
    return Z


def paths(P, T, Z, W, cost, aware):
    """Per-prompt time and switches of the policy that follows predictions Z (concurrency 1 rows)."""
    tot, sw = np.zeros(len(P)), np.zeros(len(P))
    keep = T["conc"] == 1
    own, Zc = T["own"][keep], Z[keep]
    start = np.r_[0, np.cumsum(np.bincount(own, minlength=len(P)))]
    for i, p in enumerate(P):
        z, M, pen = Zc[start[i]:start[i + 1]], p["M"], cost * p["off_tok"]
        if not aware:
            path = z.argmin(1)
        else:
            path = np.empty(len(M), int); cur = z[0].argmin(); path[0] = cur
            for w in range(1, len(M)):
                est = np.exp(z[w]) * M[w, 0]
                new = est.argmin()
                if new != cur and est[new] + pen < est[cur]:
                    cur = new
                path[w] = cur
        n = int((np.diff(path) != 0).sum())
        tot[i], sw[i] = M[np.arange(len(M)), path].sum() + pen * n, n
    return tot, sw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", type=int, default=32)
    ap.add_argument("--ngram-replay", default=None)
    ap.add_argument("--switch-cost", type=float, default=None)
    ap.add_argument("--load-step-costs", default=None)
    ap.add_argument("--out", default=HERE)
    ap.add_argument("--skip-report", action="store_true", help="train and freeze only")
    a = ap.parse_args()
    W = a.window
    root = os.path.dirname(HERE)
    for need in ("batch1_prompts.csv", os.path.join("cache", "steps.json.gz")):
        if not os.path.exists(os.path.join(root, need)):
            sys.exit("run analysis/offline-router/load_batch1.py first")
    os.makedirs(a.out, exist_ok=True)

    P = ws.build(ARMS, W, 1)
    feats = list(BASE)
    if a.ngram_replay:
        # the same prompts, in build()'s order, by key
        d = pd.read_csv(os.path.join(root, "batch1_prompts.csv"))
        d = d[~d.workload.str.startswith("eq_")]
        S = json.load(gzip.open(os.path.join(root, "cache", "steps.json.gz"), "rt"))
        keys = []
        for r in d.itertuples():
            st = S[f"{r.workload}|{r.length}|{r.id}"]
            if st["n"] < 3 or any(x not in st["arms"] or st["arms"][x]["first_diff"] is not None for x in ARMS) or not st["lp"]:
                continue
            keys.append(f"{r.workload}|{r.length}|{r.id}")
        assert len(keys) == len(P)
        P = apply_replay(P, keys, W, a.ngram_replay)
        feats.append("ngram_match_at_start")
    step_costs = None
    if a.load_step_costs:
        sc = pd.read_csv(a.load_step_costs)
        step_costs = {int(c): {r.arm: float(r.step_cost) for r in g.itertuples()} for c, g in sc.groupby("concurrency")}
        if 1 not in step_costs or any(arm not in v for v in step_costs.values() for arm in ARMS):
            sys.exit("--load-step-costs needs a row per arm (ng5, ng11, df7) at every concurrency, concurrency 1 included")
        feats.append("concurrency")
    T = table(P, W, feats, step_costs)
    ntok = np.array([p["cnt"].sum() for p in P])
    docs = np.array([p["doc"] for p in P])
    print(f"{len(P)} prompts, {len(set(docs))} source documents, {int(ntok.sum())} answer tokens, "
          f"{len(T['X'])} training rows, window {W}, features {feats}")

    k7 = NAMES.index("df7")
    cost = {"always df7": np.array([p["M"][:, k7].sum() for p in P]),
            "per-request ceiling": np.array([p["M"].sum(0).min() for p in P])}
    card = []
    if not a.skip_report:
        import hashlib as _h
        fold_doc = np.array([int(_h.md5(x.encode()).hexdigest(), 16) % 5 for x in T["doc"]])
        fams = sorted(set(T["fam"]))
        fold_fam = np.array([fams.index(x) for x in T["fam"]])
        costs = [0.0, 1.0, 2.0] + ([a.switch_cost] if a.switch_cost is not None and a.switch_cost not in (0, 1, 2) else [])
        ablate = [i for i, f in enumerate(feats) if f not in ("prev_logprob", "prev_gap")]
        sw = {}
        for split, fold in (("source document", fold_doc), ("task family", fold_fam)):
            for model, cols in (("router v1", list(range(len(feats)))), ("ablation: no previous-window features", ablate)):
                Z = out_of_fold(T, fold, cols)
                for c in costs:
                    for aware in ((False, True) if c else (False,)):
                        key = (split, model, c, aware)
                        cost[key], s = paths(P, T, Z, W, c, aware)
                        sw[key] = s.sum() / ntok.sum() * 1000
            for c in costs:
                cost[(split, "window ceiling (hindsight)", c, False)] = np.array([ws.dp_path_cost(p["M"], c * p["off_tok"]) for p in P])
        keys = list(cost)
        ud, inv = np.unique(docs, return_inverse=True)
        A = np.zeros((len(ud), len(keys)))
        for j, k in enumerate(keys):
            np.add.at(A[:, j], inv, cost[k])
        B = np.random.default_rng(SEED).multinomial(len(ud), np.full(len(ud), 1 / len(ud)), size=NDRAW) @ A
        col = {k: j for j, k in enumerate(keys)}
        def sv(k, ref):
            s = 100 * (1 - cost[k].sum() / cost[ref].sum())
            lo, hi = np.percentile(100 * (1 - B[:, col[k]] / B[:, col[ref]]), [2.5, 97.5])
            return round(s, 2), round(lo, 2), round(hi, 2)
        for k in keys:
            if not isinstance(k, tuple):
                continue
            split, model, c, aware = k
            s, lo, hi = sv(k, "always df7"); s2, lo2, hi2 = sv(k, "per-request ceiling")
            card.append({"held_out_by": split, "policy": model, "switch_cost_steps": c,
                         "cost_aware": int(aware), "saved_vs_always_df7_pct": s, "lo": lo, "hi": hi,
                         "saved_vs_request_ceiling_pct": s2, "ceil_lo": lo2, "ceil_hi": hi2,
                         "switches_per_1000_tokens": round(sw.get(k, float("nan")), 2)})
        s, lo, hi = sv("per-request ceiling", "always df7")
        card.append({"held_out_by": "none (hindsight)", "policy": "per-request ceiling", "switch_cost_steps": 0, "cost_aware": 0,
                     "saved_vs_always_df7_pct": s, "lo": lo, "hi": hi})
        C = pd.DataFrame(card)
        C.insert(0, "window_tokens", W); C.insert(1, "prompts", len(P)); C.insert(2, "documents", len(ud))
        C.to_csv(os.path.join(a.out, "report_card.csv"), index=False)
        pd.set_option("display.width", 220, "display.max_rows", 200, "display.max_colwidth", 50)
        print(C.drop(columns=["window_tokens", "prompts", "documents"]).to_string(index=False))

    # ---- freeze: train on everything
    models = fit(T["X"], T["Y"])
    blob = pickle.dumps(models, protocol=4)
    open(os.path.join(a.out, "model.pkl"), "wb").write(blob)
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=root).stdout.strip()
    except Exception:
        commit = ""
    meta = {
        "name": "window router v1", "window_tokens": W, "arms": NAMES, "features": feats,
        "feature_notes": {
            "log_prompt_tokens": "natural log of the templated prompt's token count",
            "window_start": "answer position of the window's first token (the first window starts at 1)",
            "prev_logprob": "mean chosen-token log-probability of the target over the previous window; None in the first window",
            "prev_gap": "mean top-two log-probability gap of the target over the previous window, each capped at 5; None in the first window",
            "ngram_match_at_start": "n-gram k 11 accepted length if a step started at the window's first token (exact replay)",
            "concurrency": "requests decoding together"},
        "target": "log(window seconds of the arm / window seconds of plain decoding), one regressor per arm after 'off'",
        "model": "sklearn.ensemble.HistGradientBoostingRegressor", "params": PARAMS,
        "switch_cost_steps": a.switch_cost if a.switch_cost is not None else 1.0,
        "switch_cost_source": ("measured (code/dtai5_check.py)" if a.switch_cost is not None
                               else "PROVISIONAL: 1 plain step, not measured; replace after the dtai5 resume test"),
        "training": {"prompts": len(P), "source_documents": int(len(set(docs))), "answer_tokens": int(ntok.sum()),
                     "rows": int(len(T["X"])), "ngram_source": "exact replay" if a.ngram_replay else "recorded steps",
                     "concurrencies": sorted(step_costs) if step_costs else [1],
                     "batch1_prompts_csv_sha256": sha256_file(os.path.join(root, "batch1_prompts.csv")),
                     "steps_json_sha256": sha256_file(os.path.join(root, "cache", "steps.json.gz"), gz=True),
                     "ngram_replay_sha256": sha256_file(a.ngram_replay, gz=a.ngram_replay.endswith(".gz")) if a.ngram_replay else None,
                     "repo_commit_at_training": commit},
        "packages": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                     "scikit-learn": sklearn.__version__},
        "model_sha256": hashlib.sha256(blob).hexdigest(),
    }
    json.dump(meta, open(os.path.join(a.out, "model.json"), "w"), indent=1)
    open(os.path.join(a.out, "requirements.txt"), "w").write(
        f"# Python {platform.python_version()}\nnumpy=={np.__version__}\npandas=={pd.__version__}\nscikit-learn=={sklearn.__version__}\n")
    print(f"\nfrozen: {os.path.join(a.out, 'model.pkl')} ({len(blob) / 1024:.0f} KB), sha256 {meta['model_sha256'][:16]}..., "
          f"training data {meta['training']['batch1_prompts_csv_sha256'][:12]}... / {meta['training']['steps_json_sha256'][:12]}...")


if __name__ == "__main__":
    main()
