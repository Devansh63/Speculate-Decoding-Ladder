#!/usr/bin/env python3
"""What moves acceptance: the dtai7 ladder, depth and window cells, scored
against predictions P1 to P6 registered in paper/claims.md (24 Dec 2026,
before any dtai7 job ran). Run from the repo root once the results are
pushed:

    python3 analysis/dtai7/acceptance_study.py [--root results/gh200d7] [--out analysis/dtai7/out]

Writes, under --out:
  ladder.csv           instruction, depth, bucket, arm: prompts, mean tokens per
                       step with a 95% bootstrap interval over questions, the
                       share of steps that accepted nothing; for the off arm
                       (l cells) the target's mean chosen log-probability and
                       mean top-two gap over its answer
  ladder_paired.csv    each bucket against 2K and against the bucket before it,
                       paired by question (the same 52 questions everywhere)
  depth.csv            start and mid against end, at each bucket, paired
  window.csv           DFlash with a W-token window against the plain head on
                       the same prompts, and the share of the 2K-to-L loss the
                       window recovers (interval by resampling questions)
  natural_window.csv   the same on dtai3's qa, summ and code files (d and w
                       cells), with milliseconds per answer token
  confidence.csv       per bucket: the target's confidence on its own answer,
                       and its correlation with DFlash's tokens per step
  predictions.txt      P1 to P6: the criterion, the numbers, PASS or FAIL

Every comparison pairs prompts by id within one workload file, so content is
held fixed; batch-1, greedy (temperature 0) rows only.
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common  # noqa: E402
from common import io  # noqa: E402


def per_id(df, **sel):
    d = df
    for k, v in sel.items():
        d = d[d[k] == v]
    return dict(zip(d["id"], d["tps"]))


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
    os.makedirs(a.out, exist_ok=True)
    b1 = df[(df["conc"] == 1) & (df["temp"] == 0)].copy()
    b1[["instr", "depth"]] = b1["wl"].apply(lambda w: pd.Series(common.ladder_parts(w)))
    lad = b1[b1["instr"].notna()]
    order = {b: i for i, b in enumerate(common.LADDER_ORDER)}

    # ---- ladder.csv
    rows = []
    for (instr, depth, bucket, arm, kind), g in lad.groupby(["instr", "depth", "bucket", "arm", "kind"]):
        if kind not in ("a", "l"):
            continue
        r = {"instr": instr, "depth": depth, "bucket": bucket, "L": int(g["L"].iloc[0]), "arm": arm, "n": len(g)}
        if arm == "off":
            r["lp_mean"] = g["lp_mean"].mean()
            r["gap_mean"] = g["gap_mean"].mean()
            r["answer_tokens"] = g["gen"].mean()
        else:
            m, lo, hi = common.boot_mean_ci(g["tps"].tolist())
            r.update({"tps": m, "tps_lo": lo, "tps_hi": hi, "zero_share": g["zero_share"].mean(),
                      "answer_tokens": g["gen"].mean()})
        rows.append(r)
    ladder = pd.DataFrame(rows)
    if not ladder.empty:
        ladder = ladder.sort_values(["instr", "depth", "arm", "L"])
    ladder.to_csv(os.path.join(a.out, "ladder.csv"), index=False)

    # ---- ladder_paired.csv
    acells = lad[lad["kind"] == "a"]
    rows = []
    for (instr, depth, arm), g in acells.groupby(["instr", "depth", "arm"]):
        bs = sorted(g["bucket"].unique(), key=lambda b: order.get(b, 99))
        vals = {b: per_id(g, bucket=b) for b in bs}
        for i, b in enumerate(bs):
            for ref, kind in (("2K", "vs_2K"), (bs[i - 1] if i else None, "vs_previous")):
                if ref is None or ref == b or ref not in vals:
                    continue
                d = io.paired(vals[ref], vals[b])
                m, lo, hi = common.boot_mean_ci(d)
                rows.append({"instr": instr, "depth": depth, "arm": arm, "bucket": b, "ref": ref, "kind": kind,
                             "n": len(d), "diff": m, "lo": lo, "hi": hi})
    paired = pd.DataFrame(rows)
    paired.to_csv(os.path.join(a.out, "ladder_paired.csv"), index=False)

    # ---- depth.csv
    rows = []
    for (instr, bucket, arm), g in acells.groupby(["instr", "bucket", "arm"]):
        end = per_id(g, depth="end")
        for other in ("start", "mid"):
            o = per_id(g, depth=other)
            d = io.paired(end, o)
            if not d:
                continue
            m, lo, hi = common.boot_mean_ci(d)
            rows.append({"instr": instr, "bucket": bucket, "L": int(g["L"].iloc[0]), "arm": arm,
                         "comparison": f"{other}-end", "n": len(d), "diff": m, "lo": lo, "hi": hi,
                         "end_mean": float(np.mean(list(end.values()))) if end else float("nan")})
    depth = pd.DataFrame(rows)
    depth.to_csv(os.path.join(a.out, "depth.csv"), index=False)

    # ---- window.csv
    full = lad[(lad["kind"] == "a") & (lad["arm"] == "df7")]
    wins = lad[lad["kind"] == "w"]
    rows = []
    for (instr, depth_, bucket, W), g in wins.groupby(["instr", "depth", "bucket", "window"]):
        f = per_id(full, instr=instr, depth=depth_, bucket=bucket)
        f2 = per_id(full, instr=instr, depth=depth_, bucket="2K")
        w = dict(zip(g["id"], g["tps"]))
        ids = [i for i in w if i in f and i in f2 and w[i] is not None and f[i] is not None and f2[i] is not None]
        if not ids:
            continue
        d = [w[i] - f[i] for i in ids]
        m, lo, hi = common.boot_mean_ci(d)

        def rec(s):
            drop = np.mean([f2[i] - f[i] for i in s])
            return float(np.mean([w[i] - f[i] for i in s]) / drop) if drop > 0 else float("nan")
        rv, rlo, rhi = common.boot_stat_ci(ids, rec)
        rows.append({"instr": instr, "depth": depth_, "bucket": bucket, "L": int(g["L"].iloc[0]), "window": int(W),
                     "n": len(ids), "full": float(np.mean([f[i] for i in ids])),
                     "windowed": float(np.mean([w[i] for i in ids])), "full_2K": float(np.mean([f2[i] for i in ids])),
                     "diff": m, "lo": lo, "hi": hi, "recovery": rv, "recovery_lo": rlo, "recovery_hi": rhi})
    window = pd.DataFrame(rows)
    window.to_csv(os.path.join(a.out, "window.csv"), index=False)

    # ---- natural_window.csv
    nat = b1[b1["src"] == "router"]
    rows = []
    for (wl, bucket), g in nat.groupby(["wl", "bucket"]):
        d0 = g[(g["kind"] == "d") & (g["arm"] == "df7")]
        if d0.empty:
            continue
        f = dict(zip(d0["id"], d0["tps"]))
        fm = dict(zip(d0["id"], d0["ms_token"]))
        for W, gw in g[g["kind"] == "w"].groupby("window"):
            w = dict(zip(gw["id"], gw["tps"]))
            wm = dict(zip(gw["id"], gw["ms_token"]))
            d = io.paired(f, w)
            m, lo, hi = common.boot_mean_ci(d)
            ids = [i for i in wm if i in fm and wm[i] and fm[i]]
            rows.append({"workload": wl, "bucket": bucket, "window": int(W), "n": len(d), "full_tps": np.mean(list(f.values())),
                         "window_tps": np.mean(list(w.values())), "diff": m, "lo": lo, "hi": hi,
                         "ms_token_ratio": (np.mean([wm[i] for i in ids]) / np.mean([fm[i] for i in ids])) if ids else float("nan")})
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "natural_window.csv"), index=False)

    # ---- confidence.csv
    rows = []
    offl = lad[(lad["kind"] == "l") & (lad["arm"] == "off")]
    for (instr, depth_, bucket), g in offl.groupby(["instr", "depth", "bucket"]):
        dfv = per_id(full, instr=instr, depth=depth_, bucket=bucket)
        lp = dict(zip(g["id"], g["lp_mean"]))
        ids = [i for i in lp if i in dfv and lp[i] is not None and dfv[i] is not None]
        corr = float(np.corrcoef([lp[i] for i in ids], [dfv[i] for i in ids])[0, 1]) if len(ids) > 2 else float("nan")
        rows.append({"instr": instr, "depth": depth_, "bucket": bucket, "L": int(g["L"].iloc[0]), "n": len(g),
                     "lp_mean": g["lp_mean"].mean(), "gap_mean": g["gap_mean"].mean(), "corr_lp_df7_tps": corr})
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "confidence.csv"), index=False)

    # ---- predictions
    lines = []

    def verdict(name, ok, text):
        lines.append(f"{name}: {'PASS' if ok else 'FAIL'}  {text}")

    def pv(instr, depth_, arm, b, ref="2K"):
        x = paired[(paired["instr"] == instr) & (paired["depth"] == depth_) & (paired["arm"] == arm)
                   & (paired["bucket"] == b) & (paired["ref"] == ref)] if not paired.empty else paired
        return x.iloc[0] if len(x) else None

    def mean_diff(instr, depth_, arm, b, ref):
        g = acells[(acells["instr"] == instr) & (acells["depth"] == depth_) & (acells["arm"] == arm)]
        d = io.paired(per_id(g, bucket=ref), per_id(g, bucket=b))
        return float(np.mean(d)) if d else float("nan")

    for instr in ("explain", "quote"):
        x = pv(instr, "end", "df7", "32K")
        ok = x is not None and x["hi"] < 0
        verdict(f"P1 ({instr})", ok, "DFlash k 7 tokens per step, 32K minus 2K, depth end: "
                + (f"{x['diff']:.3f} [{x['lo']:.3f}, {x['hi']:.3f}], n {x['n']}" if x is not None else "no data")
                + "; passes if the interval is wholly below 0")
    for instr in ("explain", "quote"):
        d31 = mean_diff(instr, "end", "df7", "3K", "1K")
        d63 = mean_diff(instr, "end", "df7", "6K", "3K")
        ok = d31 == d31 and d63 == d63 and abs(d31) < abs(d63)
        verdict(f"P2 ({instr})", ok, f"depth end, |3K - 1K| = {abs(d31):.3f} against |6K - 3K| = {abs(d63):.3f}; "
                "passes if the first is smaller")

    def recov(instr, depth_, b, W):
        x = window[(window["instr"] == instr) & (window["depth"] == depth_) & (window["bucket"] == b)
                   & (window["window"] == W)] if not window.empty else window
        return x.iloc[0] if len(x) else None
    for instr in ("explain", "quote"):
        x = recov(instr, "end", "32K", 3072)
        ok = x is not None and x["recovery"] == x["recovery"] and x["recovery"] >= 0.5
        verdict(f"P3 ({instr})", ok, "32K, depth end, window 3072: recovers "
                + (f"{x['recovery']:.2f} [{x['recovery_lo']:.2f}, {x['recovery_hi']:.2f}] of the 2K-to-32K loss"
                   if x is not None else "no data") + "; passes at 0.5 or more (no loss to recover fails)")
    for instr in ("explain", "quote"):
        s, e = recov(instr, "start", "32K", 1024), recov(instr, "end", "32K", 1024)
        ok = (s is not None and e is not None and s["recovery"] == s["recovery"] and e["recovery"] == e["recovery"]
              and s["recovery"] < e["recovery"])
        verdict(f"P4 ({instr})", ok, "32K, window 1024, recovery at depth start "
                + (f"{s['recovery']:.2f} against depth end {e['recovery']:.2f}" if s is not None and e is not None else "no data")
                + "; passes if start recovers less")
    for instr in ("explain", "quote"):
        x = depth[(depth["instr"] == instr) & (depth["bucket"] == "32K") & (depth["arm"] == "ng7")
                  & (depth["comparison"] == "start-end")] if not depth.empty else depth
        if len(x):
            x = x.iloc[0]
            ok = (x["lo"] <= 0 <= x["hi"]) or abs(x["diff"]) < 0.05 * x["end_mean"]
            txt = f"{x['diff']:.3f} [{x['lo']:.3f}, {x['hi']:.3f}] against end {x['end_mean']:.3f}"
        else:
            ok, txt = False, "no data"
        verdict(f"P5 ({instr})", ok, "n-gram k 7 tokens per step at 32K, start minus end: " + txt
                + "; passes if the interval holds 0 or the difference is under 5% of end")
    # P6 from the raw per-step lists
    same = tot = 0
    allc = io.cells(a.root)
    for c in allc:
        if c.kind != "w" or not c.wl.startswith("lad_") or int(c.cell[1:]) < c.L + 1024:
            continue
        acell = [x for x in allc if x.kind == "a" and x.wl == c.wl and x.bucket == c.bucket]
        if not acell or "df7" not in acell[0].arms():
            continue
        base = {q["id"]: io.steps_acc(q) for q in acell[0].requests(acell[0].arms()["df7"]) or []}
        r = c.arms().get(f"df7w{int(c.cell[1:])}")
        for q in (c.requests(r) or []) if r else []:
            if q["id"] in base and base[q["id"]] is not None:
                tot += 1
                same += int(io.steps_acc(q) == base[q["id"]])
    verdict("P6", tot > 0 and same / tot >= 0.98, f"window 4096 at 1K and 2K: per-step acceptance identical to the "
            f"plain head on {same} of {tot} prompts; passes at 98% or more")
    open(os.path.join(a.out, "predictions.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwrote {a.out}/: ladder.csv ladder_paired.csv depth.csv window.csv natural_window.csv confidence.csv predictions.txt")


if __name__ == "__main__":
    main()
