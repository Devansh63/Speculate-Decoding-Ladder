#!/usr/bin/env python3
"""A drafter choice that knows prompt length and load (the workshop paper's
idea 1), trained on what moves acceptance and scored on task families it never
saw; and prediction P8. Run from the repo root after acceptance_study.py and
cost_grid.py:

    python3 analysis/dtai7/router_lengthload.py [--d7 results/gh200d7] [--d3 results/gh200r]

The idea in one line. Each drafter's tokens per step do not change with load
(dtai3's load cells; P7 tests it again), and a decode step's cost does not
depend on the prompt's words, only on its length and on how many requests are
in flight. So the faster drafter for a prompt at load B is the one with the
smaller

    ms_per_step(arm, L, B) / tokens_per_step(arm, prompt)

and a router needs two things: the ratio of the two drafters' tokens per step,
predicted from the prompt alone when it arrives, and the cost grid
(cost_model.json). It picks DFlash when the predicted ratio exceeds
ms_per_step(DFlash) / ms_per_step(n-gram) at the current length and load.

Data (batch 1, greedy):
  dtai7   a cells: both drafters measured (k 7), per prompt
  dtai3   a cells (results/gh200r): DFlash k 7 measured; n-gram k 7 from the
          exact replay (results/gh200r_replay/ngram_accept.json.gz, the
          accepted length at every answer position, k 7 = min(k 11, 7),
          stepped as the engine steps)
  features  prompt_features.csv of both replays (ngram_replay.py,
          ngram_replay_d7.py): numbers computable when the request arrives
Padding tests (eq_*), the mixed file and thinking-mode cells are left out.

Policies, each scored as total decode time over every answer token against
always DFlash k 7, at B = 1, 4, 8, 16 and 32 requests in flight (where the
cost grid reaches; time per token from the cost model, so the B > 1 numbers
are model-based, not measured):
  always_ng       always n-gram k 7
  oracle          the faster drafter for each prompt, with hindsight
  rule_measured   the ratio measured once per task family and length at
                  batch 1 (the family's mean tokens per step), then the cost
                  grid's threshold: needs one batch-1 run of each family
  length_only     the ratio predicted from prompt length alone (a fit on the
                  training families)
  learned         the ratio predicted from the prompt's features and length
                  (gradient-boosted trees), trained without the held-out family
Each family is held out in turn (leave-one-family-out); dtai3's QA rows from
the same LongBench-v2 domain as a held-out fam_lb2 family go out with it when
prompt_meta.csv says which they are.

P8 (registered 24 Dec): in every v cell where the measured decode times of
n-gram k 7 and DFlash k 7 differ by more than 5%, the rule with the same
file's batch-1 ratio and the cost model names the faster one.

Writes under --out: router_policies.csv, router_by_family.csv,
router_validation.csv, router_model.json, predictions_router.txt.
"""
import argparse
import csv
import gzip
import json
import math
import os
import re
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common  # noqa: E402
from common import io  # noqa: E402
import cost_grid  # noqa: E402

FEATURES = ["prompt_tokens", "turns", "last_turn_tokens", "distinct_token_ratio", "rep3_share", "rep5_share",
            "last_turn_quote5_share", "tail_selfdraft_tokens_per_step", "indent_line_share", "code_punct_per_kchar",
            "code_fence_count", "newline_per_kchar", "digit_share", "non_ascii_share", "kw_edit", "kw_quote",
            "kw_summarize", "kw_translate"]
D3_NAME = re.compile(r"gh200r_(.+)_(nat|2K|8K|16K|32K)_([A-Za-z0-9]+)_p([A-Za-z0-9]+)$")
LB2 = {"fam_lb2dial": "Long-dialogue History Understanding", "fam_lb2struct": "Long Structured Data Understanding",
       "fam_lb2icl": "Long In-context Learning"}
LOADS = [1, 4, 8, 16, 32]


def family(wl):
    if wl.startswith("lad_"):
        return "ladder"
    if wl.startswith("fam_"):
        return wl
    if wl.startswith("ext_"):
        return wl[4:]
    if wl.startswith("sb_"):
        return "specbench"
    if wl.startswith("twins_"):
        return "chat"
    if wl.startswith("codeedit"):
        return "codeedit"
    return wl


def chain_tps(acc, n, k=7):
    """Tokens per step of n-gram k stepping along a replayed answer of n tokens."""
    p, steps = 1, 0
    while p < n:
        a = min(acc[p], k) if p < len(acc) else 0
        p += a + 1
        steps += 1
    return (n - 1) / steps if steps else None


def load_features(paths):
    out = {}
    for p in paths:
        if not os.path.isfile(p):
            continue
        for r in csv.DictReader(open(p)):
            out[(r["workload"], r["length"], r["id"])] = {k: float(r[k]) for k in FEATURES if r.get(k) not in (None, "")}
    return out


def load_meta(path):
    out = {}
    if os.path.isfile(path):
        for r in csv.DictReader(open(path)):
            out[r["id"]] = r.get("domain", "")
    return out


def load_d7(root):
    df = common.requests_table(root)
    rows = []
    if df.empty:
        return rows
    a = df[(df["kind"] == "a") & (df["conc"] == 1) & (df["temp"] == 0)]
    for (wl, b, i), g in a.groupby(["wl", "bucket", "id"]):
        t = dict(zip(g["arm"], g["tps"]))
        gen = dict(zip(g["arm"], g["gen"]))
        if t.get("df7") and t.get("ng7"):
            rows.append({"wl": wl, "bucket": b, "L": int(g["L"].iloc[0]), "id": i, "fam": family(wl),
                         "df": t["df7"], "ng": t["ng7"], "gen": gen.get("df7") or 0, "set": "dtai7"})
    return rows


def load_d3(root, replay):
    rows = []
    if not os.path.isdir(root) or not os.path.isfile(replay):
        return rows
    rep = json.load(gzip.open(replay, "rt"))
    import glob
    for d in sorted(glob.glob(os.path.join(root, "gh200r_*"))):
        m = D3_NAME.match(os.path.basename(d))
        if not m:
            continue
        wl, b, cell, piece = m.groups()
        if piece == "smoke" or cell not in ("a", "a2") or wl.startswith("eq_") or wl == "mix":
            continue
        for line in open(os.path.join(d, "results.jsonl")):
            r = json.loads(line)
            if r["rung"] != "dflash" or r["k"] != 7:
                continue
            p = os.path.join(d, r["perreq"] + ".gz")
            if not os.path.isfile(p):
                continue
            for q in json.load(gzip.open(p, "rt")):
                tps = io.tokens_per_step(q)
                x = rep.get(f"{wl}|{b}|{q['id']}")
                if tps is None or not x:
                    continue
                ng = chain_tps(x["n11"], len(x["n11"]))
                if ng is None:
                    continue
                rows.append({"wl": wl, "bucket": b, "L": io.bucket_tokens(b) or q.get("prompt_tokens", 0), "id": q["id"],
                             "fam": family(wl), "df": tps, "ng": ng, "gen": q.get("gen_tokens", 0), "set": "dtai3"})
    return rows


def main():
    import numpy as np
    ap = argparse.ArgumentParser()
    ap.add_argument("--d7", default="results/gh200d7")
    ap.add_argument("--d3", default="results/gh200r")
    ap.add_argument("--d3-replay", default="results/gh200r_replay/ngram_accept.json.gz")
    ap.add_argument("--features", default="results/gh200r_replay/prompt_features.csv,results/gh200d7_replay/prompt_features.csv")
    ap.add_argument("--meta", default="results/gh200d7_replay/prompt_meta.csv")
    ap.add_argument("--cost-model", default=os.path.join(HERE, "out", "cost_model.json"))
    ap.add_argument("--out", default=os.path.join(HERE, "out"))
    ap.add_argument("--min-family", type=int, default=20, help="prompts a family needs to be held out")
    a = ap.parse_args()
    if not os.path.isfile(a.cost_model):
        sys.exit(f"no {a.cost_model}: run cost_grid.py first")
    model = json.load(open(a.cost_model))
    for arm in ("ng7", "df7"):
        if arm not in model["arms"]:
            sys.exit(f"the cost model has no {arm} fit")
    os.makedirs(a.out, exist_ok=True)
    feats = load_features(a.features.split(","))
    meta = load_meta(a.meta)
    data = load_d7(a.d7) + load_d3(a.d3, a.d3_replay)
    if not data:
        sys.exit("no batch-1 rows with both drafters")
    for r in data:
        r["y"] = math.log(r["df"] / r["ng"])
        f = feats.get((r["wl"], r["bucket"], r["id"]))
        r["x"] = [math.log2(max(r["L"], 1))] + [(f or {}).get(k, float("nan")) for k in FEATURES]
        r["has_f"] = f is not None
        r["domain"] = meta.get(r["id"], "")
    fams = defaultdict(int)
    for r in data:
        fams[r["fam"]] += 1
    held = sorted(f for f, n in fams.items() if n >= a.min_family)
    print(f"{len(data)} prompts ({sum(r['set'] == 'dtai7' for r in data)} dtai7, {sum(r['set'] == 'dtai3' for r in data)} dtai3), "
          f"{sum(r['has_f'] for r in data)} with features; families held out in turn: {', '.join(held)}")

    def step_ms(arm, L, B):
        return max(cost_grid.predict(model, arm, L, B), 1e-3)

    def thresh(L, B):
        return math.log(step_ms("df7", L, B) / step_ms("ng7", L, B))

    def fit_predict(train, test, cols):
        from sklearn.ensemble import HistGradientBoostingRegressor
        # Only columns the training set actually varies on: a feature missing for
        # every training prompt (no replay features yet) carries nothing and
        # breaks the binning.
        cols = [j for j in cols if len({r["x"][j] for r in train if r["x"][j] == r["x"][j]}) > 1]
        if not cols:
            ytr = [r["y"] for r in train]
            return np.full(len(test), float(np.mean(ytr)) if ytr else 0.0)
        Xtr = np.array([[r["x"][j] for j in cols] for r in train], dtype=float)
        ytr = np.array([r["y"] for r in train])
        Xte = np.array([[r["x"][j] for j in cols] for r in test], dtype=float)
        if len(train) < 30:
            return np.full(len(test), float(np.mean(ytr)) if len(ytr) else 0.0)
        m = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, random_state=0)
        m.fit(Xtr, ytr)
        return m.predict(Xte)

    pol_rows, fam_rows = [], []
    preds = {}
    for hf in held:
        dom = LB2.get(hf)
        test = [r for r in data if r["fam"] == hf]
        train = [r for r in data if r["fam"] != hf and not (dom and r["domain"] == dom)]
        if not test or not train:
            continue
        p_len = fit_predict(train, test, [0])
        p_all = fit_predict(train, test, list(range(1 + len(FEATURES))))
        fam_mean = defaultdict(list)
        for r in test:
            fam_mean[(r["bucket"])].append(r)
        meas = {b: math.log(np.mean([r["df"] for r in rs]) / np.mean([r["ng"] for r in rs])) for b, rs in fam_mean.items()}
        for r, pl, pa in zip(test, p_len, p_all):
            preds[(r["set"], r["wl"], r["bucket"], r["id"])] = {"length_only": float(pl), "learned": float(pa),
                                                                 "rule_measured": meas[r["bucket"]]}
    # score every held-out prompt under every policy and load
    scored = [r for r in data if (r["set"], r["wl"], r["bucket"], r["id"]) in preds]
    for B in LOADS:
        tot = defaultdict(float)
        per_fam = defaultdict(lambda: defaultdict(float))
        for r in scored:
            if B > 1 and r["L"] > 33000:
                continue
            ms_df = step_ms("df7", r["L"], B) / r["df"]
            ms_ng = step_ms("ng7", r["L"], B) / r["ng"]
            th = thresh(r["L"], B)
            n = max(r["gen"] - 1, 1)
            p = preds[(r["set"], r["wl"], r["bucket"], r["id"])]
            choice = {"always_df": ms_df, "always_ng": ms_ng, "oracle": min(ms_df, ms_ng)}
            for name in ("rule_measured", "length_only", "learned"):
                choice[name] = ms_df if p[name] > th else ms_ng
            for k, v in choice.items():
                tot[k] += n * v
                per_fam[r["fam"]][k] += n * v
        if not tot:
            continue
        for k, v in tot.items():
            pol_rows.append({"B": B, "policy": k, "saving_vs_always_df_pct": 100 * (1 - v / tot["always_df"])})
        for f, d in per_fam.items():
            for k, v in d.items():
                fam_rows.append({"B": B, "held_out": f, "policy": k, "saving_vs_always_df_pct": 100 * (1 - v / d["always_df"])})
    import pandas as pd
    pol = pd.DataFrame(pol_rows)
    pol.to_csv(os.path.join(a.out, "router_policies.csv"), index=False)
    pd.DataFrame(fam_rows).to_csv(os.path.join(a.out, "router_by_family.csv"), index=False)
    if not pol.empty:
        print(pol.pivot(index="policy", columns="B", values="saving_vs_always_df_pct").round(2).to_string())

    # P8 and the validation cells
    df7 = common.requests_table(a.d7)
    vrows, decisive, right = [], 0, 0
    if not df7.empty:
        v = df7[df7["kind"] == "v"]
        b1 = df7[(df7["kind"] == "a") & (df7["conc"] == 1) & (df7["temp"] == 0)]
        for (wl, b, B), g in v.groupby(["wl", "bucket", "conc"]):
            t = {arm: g[g["arm"] == arm]["decode_s"].sum() for arm in ("ng7", "df7")}
            if not all(t.values()):
                continue
            base = b1[(b1["wl"] == wl) & (b1["bucket"] == b)]
            if base.empty:
                continue
            L = int(g["L"].iloc[0])
            ratio = math.log(base[base["arm"] == "df7"]["tps"].mean() / base[base["arm"] == "ng7"]["tps"].mean())
            pred = "df7" if ratio > thresh(L, int(B)) else "ng7"
            meas = min(t, key=t.get)
            gap = abs(t["df7"] - t["ng7"]) / max(t.values())
            dec = gap > 0.05
            decisive += dec
            right += dec and pred == meas
            vrows.append({"workload": wl, "bucket": b, "B": int(B), "measured_faster": meas, "gap_pct": 100 * gap,
                          "decisive": dec, "rule_says": pred, "batch1_log_ratio": ratio,
                          "threshold": thresh(L, int(B)), "agree": pred == meas})
    pd.DataFrame(vrows).to_csv(os.path.join(a.out, "router_validation.csv"), index=False)
    line = (f"P8: {'PASS' if decisive and right == decisive else 'FAIL'}  the rule named the measured faster drafter in "
            f"{right} of {decisive} validation cells where the two differ by more than 5% "
            f"({len(vrows)} cells in all); passes only if all of them")
    open(os.path.join(a.out, "predictions_router.txt"), "w").write(line + "\n")
    json.dump({"features": ["log2_L"] + FEATURES, "loads": LOADS, "held_out": held,
               "prompts": len(data), "scored": len(scored), "cost_model": a.cost_model}, open(os.path.join(a.out, "router_model.json"), "w"), indent=1)
    print(line)


if __name__ == "__main__":
    main()
