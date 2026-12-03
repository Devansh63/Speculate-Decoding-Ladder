#!/usr/bin/env python3
"""Request-level router, offline, on dtai3's batch-1 prompts (plan step 5).

Run from the repo root, after load_batch1.py (needs numpy, pandas, scikit-learn):

    python3 analysis/offline-router/router_request.py

What it computes. One decision per request: no speculation, n-gram k 5,
n-gram k 11, DFlash k 7 and (in the "with k 15" runs) DFlash k 15.

  Cost of an arm on a prompt: its decode seconds per generated token times
  the off arm's token count, so an arm whose text differs from greedy's (and
  may be longer or shorter) is charged for greedy's answer length. End to
  end adds the arm's own prefill seconds. The same rule is applied to every
  arm; it only changes anything where the text differs (2% of prompts for
  three arms, 51% for DFlash k 15).

  Policies, each scored on prompts from source documents it did not train on
  (5 folds by md5 of the source document):
    length only       lookup: length band -> arm with least training time
    task and length   lookup: (workload, length band) -> arm
    learned           gradient-boosted trees, one per arm, predicting
                      log(arm time / off time); pick the smallest. Features:
                      log prompt tokens, or that plus the workload label
    request type      lookup on (workload, length band, the builder's variant
                      label). UPPER BOUND: a server does not have that label
    probe             NOT available at arrival: run n-gram k 11 for the first
                      32 tokens, then choose from prompt tokens and three
                      signals of those tokens. Simulated; charged for the 32
                      tokens at n-gram's speed, no switching cost
    per-request ceiling   the fastest arm per prompt, chosen with hindsight

  Reported against two baselines (always DFlash k 7, always DFlash k 15):
  time saved, summed over prompts, with a 95% interval from a bootstrap over
  source documents (2,000 draws); the speedup over no speculation; and the
  same saving averaged over workloads with equal weight.

  Leave-one-task-out: train on every other task family, test on the held-out
  one, with no task label among the features.

Writes, next to this script: router_results.csv, workload_breakdown.csv,
leave_one_task_out.csv, workload_mix.csv, k15_scaling_check.csv.
Prompts: all batch-1, thinking-off prompts except the six padding-control
files (eq_*), which exist to test padding, not to train on.
"""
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
ARMS = ["off", "ng5", "ng11", "df7", "df15"]
BANDS = [(1536, "nat"), (4500, "2K"), (11000, "8K"), (23000, "16K"), (10 ** 9, "32K")]
FAMILY = {"codeedit_ai": "codeedit", "twins_real": "chat", "twins_ai": "chat"}
NDRAW, SEED, PROBE = 2000, 20261203, 32


def band(n):
    return next(name for hi, name in BANDS if n < hi)


def load():
    d = pd.read_csv(os.path.join(HERE, "batch1_prompts.csv"))
    d = d[~d.workload.str.startswith("eq_")].reset_index(drop=True)
    d["band"] = d.prompt_tokens.map(band)
    d["fold"] = d.doc.map(lambda s: int(hashlib.md5(s.encode()).hexdigest(), 16) % 5)
    d["family"] = d.workload.map(lambda w: "specbench" if w.startswith("sb_") else FAMILY.get(w, w))
    n = (d.off_gen - 1).clip(lower=0)
    dec, e2e = {}, {}
    for a in ARMS:
        if a == "off":
            dec[a] = d.off_decode_s.values.copy()
        else:
            dec[a] = (d[f"{a}_decode_s"] / (d[f"{a}_gen"] - 1).clip(lower=1) * n).values
        e2e[a] = dec[a] + d[f"{a}_prefill_s"].values
    return d, pd.DataFrame(dec), pd.DataFrame(e2e)


def gbm():
    return HistGradientBoostingRegressor(max_iter=150, max_depth=4, learning_rate=0.08, random_state=0)


def lookup(d, C, arms, keys, tr, te, fallback_keys=None):
    """Pick per test prompt the arm with least total training time for its key."""
    tot = C.iloc[tr][arms]
    overall = tot.sum().idxmin()
    tab = tot.groupby([d[k].values[tr] for k in keys]).sum().idxmin(axis=1).to_dict()
    fb = (tot.groupby([d[k].values[tr] for k in fallback_keys]).sum().idxmin(axis=1).to_dict()
          if fallback_keys else {})
    out = []
    for j in te:
        key = tuple(d[k].values[j] for k in keys)
        key = key[0] if len(keys) == 1 else key
        if key in tab:
            out.append(tab[key]); continue
        fk = tuple(d[k].values[j] for k in fallback_keys) if fallback_keys else None
        fk = fk[0] if fallback_keys and len(fallback_keys) == 1 else fk
        out.append(fb.get(fk, overall))
    return out


def learned(X, C, arms, tr, te):
    y = np.log((C[arms].values + 1e-4) / (C[["off"]].values + 1e-4))
    pred = np.column_stack([gbm().fit(X[tr], y[tr, i]).predict(X[te]) for i in range(len(arms))])
    return [arms[i] for i in pred.argmin(1)]


def probe_cost(d, C):
    """Cost of 'n-gram k 11 for the first 32 tokens, then arm a' for every arm a."""
    n = (d.off_gen - 1).clip(lower=1).values
    f = np.minimum(PROBE, n) / n
    return pd.DataFrame({a: C["ng11"].values * f + C[a].values * (1 - f) for a in C.columns})


def features(d):
    lt = np.log(d.prompt_tokens.values.astype(float))[:, None]
    task = pd.get_dummies(d.workload).values.astype(float)
    pr = d[["probe_ng11_tokens_per_step", "probe_logprob", "probe_gap"]].fillna(0).values
    return {"len": lt, "len+task": np.hstack([lt, task]), "len+probe": np.hstack([lt, pr])}


def policies(d, C, arms, splits):
    """dict name -> per-prompt cost of the policy, everything held out."""
    F = features(d)
    n = len(d)
    pick = {k: np.empty(n, dtype=object) for k in
            ["length only", "task and length", "learned (prompt tokens)", "learned (prompt tokens + task)",
             "request type (upper bound)", "probe, 32 tokens (not at arrival)"]}
    PC = probe_cost(d, C)
    for tr, te in splits:
        pick["length only"][te] = lookup(d, C, arms, ["band"], tr, te)
        pick["task and length"][te] = lookup(d, C, arms, ["workload", "band"], tr, te, ["band"])
        pick["request type (upper bound)"][te] = lookup(d, C, arms, ["workload", "band", "request_type"], tr, te, ["workload", "band"])
        pick["learned (prompt tokens)"][te] = learned(F["len"], C, arms, tr, te)
        pick["learned (prompt tokens + task)"][te] = learned(F["len+task"], C, arms, tr, te)
        pick["probe, 32 tokens (not at arrival)"][te] = learned(F["len+probe"], PC, arms, tr, te)
    cost = {}
    for a in arms:
        cost[f"always {a}"] = C[a].values
    for k, p in pick.items():
        src = PC if k.startswith("probe") else C
        cost[k] = src.values[np.arange(n), [src.columns.get_loc(a) for a in p]]
    cost["per-request ceiling"] = C[arms].values.min(1)
    return cost, pick


def boot(d, cols):
    """cols: dict name -> per-prompt cost. Returns draws: dict name -> totals over 2,000 document resamples."""
    docs, inv = np.unique(d.doc.values, return_inverse=True)
    M = np.zeros((len(docs), len(cols)))
    for j, v in enumerate(cols.values()):
        np.add.at(M[:, j], inv, v)
    rng = np.random.default_rng(SEED)
    counts = rng.multinomial(len(docs), np.full(len(docs), 1 / len(docs)), size=NDRAW)
    T = counts @ M
    return {k: T[:, j] for j, k in enumerate(cols)}


def saved(tot_policy, tot_base):
    return 100 * (1 - tot_policy / tot_base)


def table(d, C, arms, label, metric, splits, base):
    cost, pick = policies(d, C, arms, splits)
    allc = dict(cost)
    for b in ("df7", "df15"):
        allc[f"_base_{b}"] = base[b].values
    allc["_off"] = base["off"].values
    B = boot(d, allc)
    rows = []
    for k, v in cost.items():
        r = {"metric": metric, "arms": label, "policy": k, "speedup_vs_off": base["off"].sum() / v.sum()}
        for b in ("df7", "df15"):
            s = saved(v.sum(), base[b].sum())
            lo, hi = np.percentile(saved(B[k], B[f"_base_{b}"]), [2.5, 97.5])
            r[f"saved_vs_{b}_pct"], r[f"saved_vs_{b}_lo"], r[f"saved_vs_{b}_hi"] = s, lo, hi
            w = d.workload.values
            r[f"saved_vs_{b}_equal_workload_pct"] = np.mean([saved(v[w == x].sum(), base[b].values[w == x].sum()) for x in np.unique(w)])
        ceil = cost["per-request ceiling"].sum()
        gap = base["df7"].sum() - ceil
        r["share_of_ceiling_vs_df7_pct"] = 100 * (base["df7"].sum() - v.sum()) / gap if gap > 0 else np.nan
        rows.append(r)
    return rows, cost, pick


def main():
    if not os.path.exists(os.path.join(HERE, "batch1_prompts.csv")):
        sys.exit("run analysis/offline-router/load_batch1.py first")
    d, DEC, E2E = load()
    folds = [(np.where(d.fold.values != k)[0], np.where(d.fold.values == k)[0]) for k in range(5)]
    print(f"{len(d)} prompts, {d.doc.nunique()} source documents, {d.groupby(['workload', 'length']).ngroups} files, "
          f"fold sizes {[len(te) for _, te in folds]}")
    agree = (d.band == d.length).mean()
    print(f"length band from prompt tokens equals the file's length label on {100 * agree:.1f}% of prompts")

    # ---- the mix every overall number is weighted by
    mix = d.groupby("workload").agg(prompts=("id", "size"), documents=("doc", "nunique"),
                                    off_decode_s=("off_decode_s", "sum"), mean_answer_tokens=("off_gen", "mean"),
                                    hit_cap_pct=("off_hit_cap", lambda s: 100 * s.mean()))
    mix["share_of_off_decode_time_pct"] = 100 * mix.off_decode_s / mix.off_decode_s.sum()
    mix["off_e2e_s"] = (d.off_decode_s + d.off_prefill_s).groupby(d.workload).sum()
    mix["share_of_off_e2e_time_pct"] = 100 * mix.off_e2e_s / mix.off_e2e_s.sum()
    mix.round(2).to_csv(os.path.join(HERE, "workload_mix.csv"))

    # ---- router results
    out, keep = [], {}
    for metric, C in (("decode", DEC), ("end_to_end", E2E)):
        for label, arms in (("without k15", ARMS[:4]), ("with k15", ARMS)):
            rows, cost, pick = table(d, C, arms, label, metric, folds, C)
            out += rows
            keep[(metric, label)] = (cost, pick, C)
    R = pd.DataFrame(out)
    R.round(3).to_csv(os.path.join(HERE, "router_results.csv"), index=False)
    show = R.copy()
    for b in ("df7", "df15"):
        show[f"saved vs always {b}"] = [f"{s:5.1f}% [{lo:5.1f}, {hi:5.1f}]" for s, lo, hi in
                                        zip(show[f"saved_vs_{b}_pct"], show[f"saved_vs_{b}_lo"], show[f"saved_vs_{b}_hi"])]
    pd.set_option("display.width", 250, "display.max_rows", 200, "display.max_colwidth", 60)
    for (m, a), g in show.groupby(["metric", "arms"], sort=False):
        print(f"\n== {m}, {a}")
        print(g[["policy", "speedup_vs_off", "saved vs always df7", "saved vs always df15",
                 "saved_vs_df7_equal_workload_pct", "share_of_ceiling_vs_df7_pct"]].round(2).to_string(index=False))

    # ---- per-workload breakdown, decode time
    wb = []
    for label in ("without k15", "with k15"):
        cost, pick, C = keep[("decode", label)]
        tot7 = C["df7"].sum() - cost["learned (prompt tokens + task)"].sum()
        for w, idx in d.groupby("workload").indices.items():
            r = {"arms": label, "workload": w, "prompts": len(idx), "documents": d.doc.values[idx].size and len(set(d.doc.values[idx])),
                 "share_of_off_decode_time_pct": 100 * C["off"].values[idx].sum() / C["off"].sum()}
            for name, key in (("task_and_length", "task and length"), ("learned", "learned (prompt tokens + task)"),
                              ("ceiling", "per-request ceiling")):
                for b in ("df7", "df15"):
                    r[f"{name}_saved_vs_{b}_pct"] = saved(cost[key][idx].sum(), C[b].values[idx].sum())
            r["learned_share_of_total_seconds_saved_vs_df7_pct"] = 100 * (C["df7"].values[idx].sum() - cost["learned (prompt tokens + task)"][idx].sum()) / tot7
            p = pd.Series(pick["learned (prompt tokens + task)"][idx]).value_counts()
            r["learned_picks"] = " ".join(f"{k}:{v}" for k, v in p.items())
            wb.append(r)
    W = pd.DataFrame(wb)
    W.round(2).to_csv(os.path.join(HERE, "workload_breakdown.csv"), index=False)
    for label, g in W.groupby("arms", sort=False):
        print(f"\n== per workload, decode time, {label} (learned = prompt tokens + task)")
        print(g.drop(columns=["arms"]).sort_values("learned_share_of_total_seconds_saved_vs_df7_pct", ascending=False).round(1).to_string(index=False))

    # ---- leave one task family out, no task label among the features
    fams = sorted(d.family.unique())
    lo_rows = []
    for label, arms in (("without k15", ARMS[:4]), ("with k15", ARMS)):
        F = features(d)
        PC = probe_cost(d, DEC)
        n = len(d)
        cost = {k: np.zeros(n) for k in ("length only", "learned (prompt tokens)", "probe, 32 tokens (not at arrival)")}
        for fam in fams:
            te = np.where(d.family.values == fam)[0]; tr = np.where(d.family.values != fam)[0]
            p = lookup(d, DEC, arms, ["band"], tr, te)
            cost["length only"][te] = DEC.values[te, [DEC.columns.get_loc(a) for a in p]]
            p = learned(F["len"], DEC, arms, tr, te)
            cost["learned (prompt tokens)"][te] = DEC.values[te, [DEC.columns.get_loc(a) for a in p]]
            p = learned(F["len+probe"], PC, arms, tr, te)
            cost["probe, 32 tokens (not at arrival)"][te] = PC.values[te, [PC.columns.get_loc(a) for a in p]]
        cost["per-request ceiling"] = DEC[arms].values.min(1)
        allc = dict(cost); allc["_df7"] = DEC["df7"].values; allc["_df15"] = DEC["df15"].values
        B = boot(d, allc)
        for fam in fams + ["ALL"]:
            idx = np.arange(n) if fam == "ALL" else np.where(d.family.values == fam)[0]
            for k, v in cost.items():
                r = {"arms": label, "held_out_task": fam, "prompts": len(idx), "policy": k}
                for b in ("df7", "df15"):
                    r[f"saved_vs_{b}_pct"] = saved(v[idx].sum(), DEC[b].values[idx].sum())
                    if fam == "ALL":
                        lo, hi = np.percentile(saved(B[k], B[f"_{b}"]), [2.5, 97.5])
                        r[f"saved_vs_{b}_lo"], r[f"saved_vs_{b}_hi"] = lo, hi
                lo_rows.append(r)
    L = pd.DataFrame(lo_rows)
    L.round(2).to_csv(os.path.join(HERE, "leave_one_task_out.csv"), index=False)
    for label, g in L.groupby("arms", sort=False):
        print(f"\n== leave one task family out, decode time, {label}: saved vs always df7 (%)")
        print(g.pivot(index="held_out_task", columns="policy", values="saved_vs_df7_pct").round(1).to_string())
        print(f"   saved vs always df15 (%)")
        print(g.pivot(index="held_out_task", columns="policy", values="saved_vs_df15_pct").round(1).to_string())
        a = g[g.held_out_task == "ALL"]
        for _, r in a.iterrows():
            print(f"   ALL  {r.policy:36s} vs df7 {r.saved_vs_df7_pct:5.1f}% [{r.saved_vs_df7_lo:5.1f}, {r.saved_vs_df7_hi:5.1f}]   vs df15 {r.saved_vs_df15_pct:5.1f}% [{r.saved_vs_df15_lo:5.1f}, {r.saved_vs_df15_hi:5.1f}]")

    # ---- is per-token scaling fair to DFlash k 15 where its text differs?
    sp = os.path.join(HERE, "cache", "steps.json.gz")
    if os.path.exists(sp):
        S = json.load(gzip.open(sp, "rt"))
        rows = []
        for arm in ("df15", "df7", "ng11"):
            pre_t = pre_s = all_t = all_s = n = 0
            same_t = same_s = 0
            for key, st in S.items():
                if key.startswith("eq_"):
                    continue
                a = st["arms"].get(arm)
                if not a:
                    continue
                acc = a["acc"]; fd = a["first_diff"]
                if fd is None:
                    same_t += sum(acc) + len(acc); same_s += len(acc); continue
                if fd < 32:
                    continue
                c = s = 0
                for v in acc:
                    if c + v + 1 > fd:
                        break
                    c += v + 1; s += 1
                if s == 0:
                    continue
                n += 1; pre_t += c; pre_s += s; all_t += sum(acc) + len(acc); all_s += len(acc)
            if n:
                rows.append({"arm": arm, "prompts_diverging_after_token_32": n,
                             "tokens_per_step_before_divergence": pre_t / pre_s,
                             "tokens_per_step_whole_answer_same_prompts": all_t / all_s,
                             "ratio_whole_to_before": (all_t / all_s) / (pre_t / pre_s),
                             "tokens_per_step_prompts_matching_greedy": same_t / same_s if same_s else np.nan})
        K = pd.DataFrame(rows)
        K.round(3).to_csv(os.path.join(HERE, "k15_scaling_check.csv"), index=False)
        print("\n== per-token scaling check: acceptance before the first differing token against the whole answer")
        print(K.round(3).to_string(index=False))
    else:
        print("\n(no cache/steps.json.gz: skipped the k 15 scaling check; run load_batch1.py)")


if __name__ == "__main__":
    main()
