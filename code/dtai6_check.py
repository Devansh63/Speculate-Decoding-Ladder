#!/usr/bin/env python3
"""Read one piece of the combined-drafter forced-mode test (dtai6).

    python3 code/dtai6_check.py --results $LADDER_ROOT/results --wl codeedit --b 8K --piece fmce8

Reads the directories dtai6_job.sh wrote:
    gh200d6_<wl>_<b>_inproc_p<piece>            off, ng (stock n-gram k 7), df (stock DFlash k 7)
    gh200d6_<wl>_<b>_combined_<mode>_p<piece>   pass, cdf, cng, router
and prints, for the arms that are there:

  1. One line per arm: prompts, tokens, decode seconds, speed against off,
     steps, accepted tokens per step, seconds per step.
  2. Output check: every arm's tokens against the off arm's, prompt by
     prompt. Speculative decoding at temperature 0 must write the same
     tokens; a difference is listed with the first position that differs.
  3. Did the drafter do what the mode says: the drafter's own counts
     (combined_drafter.jsonl) against the mode, and accepted tokens per
     prompt of cng against ng and of cdf against pass (same drafts, so the
     same acceptance, step for step).
  4. The costs the simulation assumed:
       sync fraction   (cng seconds per step - ng seconds per step) /
                       (pass seconds per step - off seconds per token),
                       per prompt. 0 means keeping DFlash warm is free, 1
                       means it costs a whole DFlash drafting pass.
       scan cost       cdf seconds per step / pass seconds per step - 1
  5. The router: decode seconds against pass (always DFlash k 7) and against
     the faster of pass and ng per prompt, with a 95% interval from 2,000
     bootstrap draws over prompts.

Per-prompt figures use prompts that every arm in the comparison finished
with the same tokens. All timings are the harness's decode_s (first token to
last token). Nothing here is compared with dtai3: those cells ran the engine
in a background process.

Exit status: 0 if the piece can be read; 1 if an arm wrote different tokens
or a drafter's counts contradict its mode.
"""
import argparse
import glob
import gzip
import json
import os
import sys

import numpy as np

ARMS = [("off", "inproc", "off"), ("ng", "inproc", "ngram_gpu"), ("df", "inproc", "dflash"),
        ("pass", "combined_passthrough", "dflash"), ("cdf", "combined_dflash", "dflash"),
        ("cng", "combined_ngram", "dflash"), ("router", "combined_router", "dflash")]


def load_arm(d, rung):
    """(results row, {prompt id: per-request record}) of the newest run of a rung in a directory, or None."""
    p = os.path.join(d, "results.jsonl")
    if not os.path.exists(p):
        return None
    rows = [json.loads(x) for x in open(p) if x.strip()]
    rows = [r for r in rows if r.get("rung") == rung]
    if not rows:
        return None
    row = rows[-1]
    files = sorted(glob.glob(os.path.join(d, f"perreq_{row['run_id']}_j*.json*")), key=os.path.getmtime)
    if not files:
        return row, {}
    f = files[-1]
    with (gzip.open(f, "rt") if f.endswith(".gz") else open(f)) as fh:
        reqs = json.load(fh)
    return row, {q["id"]: q for q in reqs}


def acc_of(q):
    return (q.get("spec_decode_metrics") or {}).get("per_step_accepted") or []


def boot(num, den, draws=2000, seed=20261204):
    """100 * (1 - sum(num) / sum(den)) and its 95% interval over prompts."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    if len(num) == 0 or den.sum() == 0:
        return None
    idx = np.random.default_rng(seed).integers(0, len(num), size=(draws, len(num)))
    b = 100 * (1 - num[idx].sum(1) / den[idx].sum(1))
    return 100 * (1 - num.sum() / den.sum()), *np.percentile(b, [2.5, 97.5])


def fmt(x, nd=2, unit=""):
    return "n/a" if x is None else f"{x:.{nd}f}{unit}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--wl", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--piece", required=True)
    a = ap.parse_args()
    A, drafter = {}, {}
    for arm, tag, rung in ARMS:
        d = os.path.join(a.results, f"gh200d6_{a.wl}_{a.b}_{tag}_p{a.piece}")
        got = load_arm(d, rung)
        if got:
            A[arm] = got
        rec = os.path.join(d, "combined_drafter.jsonl")
        if os.path.exists(rec) and tag != "inproc":
            lines = [json.loads(x) for x in open(rec) if x.strip()]
            if lines:
                drafter[arm] = lines[-1]
    if not A:
        sys.exit(f"nothing found for {a.wl} {a.b} piece {a.piece} under {a.results}")
    bad = []
    print(f"dtai6 piece {a.piece}: {a.wl} {a.b}   arms found: {' '.join(A)}   missing: "
          f"{' '.join(x[0] for x in ARMS if x[0] not in A and x[0] != 'df') or 'none'}")

    # 1. per arm
    off = A.get("off")
    off_s = sum(q["timing"]["decode_s"] for q in off[1].values()) if off else None
    print("\n1. arms")
    print(f"  {'arm':7} {'prompts':>7} {'tokens':>8} {'decode s':>9} {'x off':>6} {'steps':>7} {'acc/step':>8} {'ms/step':>8}")
    for arm in A:
        row, R = A[arm]
        s = sum(q["timing"]["decode_s"] for q in R.values())
        tok = sum(q["gen_tokens"] for q in R.values())
        steps = sum(len(acc_of(q)) for q in R.values())
        acc = sum(sum(acc_of(q)) for q in R.values())
        same = off and set(R) == set(off[1])
        print(f"  {arm:7} {len(R):7d} {tok:8d} {s:9.2f} {fmt(off_s / s if same and s else None):>6} {steps or '':>7} "
              f"{fmt(acc / steps if steps else None):>8} {fmt(1000 * s / steps if steps else None):>8}")

    # 2. the same tokens as off
    print("\n2. output against the off arm")
    good = {}
    if not off:
        print("  no off arm: cannot check")
    for arm in A:
        if arm == "off" or not off:
            continue
        R = A[arm][1]
        diff = []
        for i, q in R.items():
            g = off[1].get(i)
            if g is None:
                continue
            x, y = q["token_ids"], g["token_ids"]
            if x != y:
                first = next((j for j, (u, v) in enumerate(zip(x, y)) if u != v), min(len(x), len(y)))
                diff.append((i, first, len(x), len(y)))
        good[arm] = {i for i in R if i in off[1]} - {d[0] for d in diff}
        print(f"  {arm:7} {len(good[arm])} of {len(R)} prompts identical" + ("" if not diff else f"   {len(diff)} DIFFER"))
        for i, first, lx, ly in diff[:5]:
            print(f"            {i}: first difference at token {first} (lengths {lx} and {ly})")
        if diff:
            bad.append(f"{arm} wrote different tokens on {len(diff)} prompts")

    # 3. did the drafter do what the mode says
    print("\n3. the drafter's own counts (they include the harness's warm-up prompts)")
    for arm in ("pass", "cdf", "cng", "router"):
        rec = drafter.get(arm)
        if arm not in A and rec is None:
            continue
        if rec is None or "drafter" not in rec:
            print(f"  {arm:7} no drafter record"); bad.append(f"{arm}: no drafter record"); continue
        d = rec["drafter"]; st = d["steps"]; c = d.get("counts") or {}
        line = f"  {arm:7} mode {d['mode']}: steps {st['all']}, drafting pass skipped {st['dflash_pass_skipped']}, passed through {st['passed_through']}"
        if c:
            line += (f"; n-gram rows {c['rows_ngram']:.0f} ({fmt(c['accepted_per_step_ngram'])} acc/step), "
                     f"DFlash rows {c['rows_dflash']:.0f} ({fmt(c['accepted_per_step_dflash'])} acc/step)")
        if arm == "router" and c:
            line += f"; windows n-gram {c['windows_ngram']:.0f} DFlash {c['windows_dflash']:.0f}, changes {c['changes']:.0f}, tau {d.get('tau')}"
        print(line)
        want = {"pass": st["all"] == 0, "cdf": st["all"] > 0 and st["dflash_pass_skipped"] == 0 and c.get("rows_ngram") == 0,
                "cng": st["all"] > 0 and st["dflash_pass_skipped"] == st["all"] and c.get("rows_dflash") == 0,
                "router": st["all"] > 0}[arm]
        if not want:
            print("            THESE COUNTS DO NOT FIT THE MODE"); bad.append(f"{arm}: counts do not fit the mode")
    for x, y, what in (("cng", "ng", "n-gram drafts"), ("cdf", "pass", "DFlash drafts")):
        if x in A and y in A:
            ids = [i for i in A[x][1] if i in A[y][1] and A[x][1][i]["token_ids"] == A[y][1][i]["token_ids"]]
            same = sum(1 for i in ids if acc_of(A[x][1][i]) == acc_of(A[y][1][i]))
            sx = sum(sum(acc_of(A[x][1][i])) for i in ids); sy = sum(sum(acc_of(A[y][1][i])) for i in ids)
            print(f"  {x} against {y} ({what}): accepted lengths identical step for step on {same} of {len(ids)} prompts; "
                  f"accepted tokens {sx} and {sy}")

    # 4. the costs the simulation assumed
    print("\n4. costs")

    def per_step(arm, i):
        q = A[arm][1][i]; n = len(acc_of(q))
        return q["timing"]["decode_s"] / n if n else None

    if all(k in A for k in ("cng", "ng", "pass", "off")):
        ids = sorted(good.get("cng", set()) & good.get("ng", set()) & good.get("pass", set()))
        num, den = [], []
        for i in ids:
            g = off[1][i]; off_tok = g["timing"]["decode_s"] / max(g["gen_tokens"] - 1, 1)
            c, n, p = per_step("cng", i), per_step("ng", i), per_step("pass", i)
            if None in (c, n, p):
                continue
            num.append(c - n); den.append(p - off_tok)
        if num and sum(den) > 0:
            f = sum(num) / sum(den)
            rng = np.random.default_rng(20261204); ix = rng.integers(0, len(num), size=(2000, len(num)))
            N, D = np.asarray(num), np.asarray(den)
            lo, hi = np.percentile(N[ix].sum(1) / D[ix].sum(1), [2.5, 97.5])
            print(f"  sync fraction: {f:.2f} [{lo:.2f}, {hi:.2f}] over {len(num)} prompts "
                  f"(extra per n-gram step {1000 * np.mean(num):.2f} ms; DFlash's extra per step {1000 * np.mean(den):.2f} ms)")
            print(f"    retrain with:  python3 analysis/offline-router/router_live_v2/train_replay.py "
                  f"--sync-fraction {max(f, 0):.2f} --out analysis/offline-router/router_live_v3")
        else:
            print("  sync fraction: not enough prompts")
    else:
        print("  sync fraction: needs arms cng, ng, pass and off")
    if "cdf" in A and "pass" in A:
        ids = sorted(good.get("cdf", set()) & good.get("pass", set()))
        x = [per_step("cdf", i) for i in ids]; y = [per_step("pass", i) for i in ids]
        k = [j for j in range(len(ids)) if x[j] and y[j]]
        if k:
            r = boot([y[j] for j in k], [x[j] for j in k])      # 1 - pass/cdf; turn into cdf/pass - 1 below
            ratio = sum(x[j] for j in k) / sum(y[j] for j in k) - 1
            print(f"  scan cost: DFlash steps are {100 * ratio:+.1f}% slower with the n-gram scan and scoring beside them "
                  f"({len(k)} prompts; share of cdf's step {fmt(r[0], 1, '%')} [{fmt(r[1], 1)}, {fmt(r[2], 1)}])")
    if "df" in A and "pass" in A:
        ids = sorted(set(A["df"][1]) & set(A["pass"][1]))
        sd = sum(A["df"][1][i]["timing"]["decode_s"] for i in ids); sp = sum(A["pass"][1][i]["timing"]["decode_s"] for i in ids)
        print(f"  launcher: pass takes {100 * (sp / sd - 1):+.1f}% against stock DFlash k 7 ({len(ids)} prompts)")

    # 5. the router
    print("\n5. the router")
    if "router" in A and "pass" in A:
        ids = sorted(good.get("router", set()) & good.get("pass", set()))
        tr_ = [A["router"][1][i]["timing"]["decode_s"] for i in ids]
        tp = [A["pass"][1][i]["timing"]["decode_s"] for i in ids]
        r = boot(tr_, tp)
        if r:
            print(f"  against always DFlash k 7 (pass): saves {r[0]:.1f}% [{r[1]:.1f}, {r[2]:.1f}] of decode time, {len(ids)} prompts")
        if "ng" in A:
            ids2 = [i for i in ids if i in good.get("ng", set())]
            best = [min(A["pass"][1][i]["timing"]["decode_s"], A["ng"][1][i]["timing"]["decode_s"]) for i in ids2]
            r2 = boot([A["router"][1][i]["timing"]["decode_s"] for i in ids2], best)
            r3 = boot(best, [A["pass"][1][i]["timing"]["decode_s"] for i in ids2])
            if r2 and r3:
                print(f"  picking the faster of pass and ng per prompt, with hindsight, saves {r3[0]:.1f}% [{r3[1]:.1f}, {r3[2]:.1f}]; "
                      f"the router against that: {r2[0]:.1f}% [{r2[1]:.1f}, {r2[2]:.1f}]")
        print("  one run per arm on one workload: read the interval, not the point.")
    else:
        print("  needs arms router and pass")

    print()
    if bad:
        print("PROBLEMS: " + "; ".join(bad)); sys.exit(1)
    print("no problems found in what was read.")


if __name__ == "__main__":
    main()
