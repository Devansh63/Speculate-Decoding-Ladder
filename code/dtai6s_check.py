#!/usr/bin/env python3
"""Read one piece of the per-step drafter's GPU test (dtai6s).

    python3 code/dtai6s_check.py --results $LADDER_ROOT/results --wl codeedit --b 8K --piece fmce8

Reads the directories dtai6s_job.sh and dtai6_job.sh write (they share them):
    gh200d6_<wl>_<b>_inproc_p<piece>            off, ng (stock n-gram k 7)
    gh200d6_<wl>_<b>_combined_<mode>_p<piece>   pass (DFlash k 7 alone), step, and router if it ran
and prints, for the arms that are there:

  1. One line per arm: prompts, tokens, decode seconds, speed against off,
     steps, accepted tokens per step, seconds per step.
  2. Output check: the tokens of every arm against the off arm's, prompt by
     prompt. A difference is listed with the first position that differs.
  3. The per-step drafter's own counts: steps, how many rows chose each
     drafter, accepted tokens per step of each, changes of drafter. DFlash's
     drafting pass must never be skipped in this mode.
  4. The result: decode seconds of step against pass (always DFlash k 7),
     against ng, against the faster of pass and ng per prompt (hindsight),
     and against the window router if that arm is there. 95% intervals from
     2,000 bootstrap draws over prompts.
  5. What a step costs: seconds per step of step against pass. The per-step
     drafter runs DFlash's pass and the n-gram scan every step, so this is
     the price the simulation charged as f = 1.

Per-prompt figures use prompts that every arm in the comparison finished with
the same tokens. Timings are the harness's decode_s. Nothing here is compared
with dtai3: those cells ran the engine in a background process.

Exit status: 0 if the piece can be read; 1 if an arm wrote different tokens or
the drafter's counts contradict the mode.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dtai6_check import acc_of, boot, fmt, load_arm  # noqa: E402

ARMS = [("off", "inproc", "off"), ("ng", "inproc", "ngram_gpu"), ("pass", "combined_passthrough", "dflash"),
        ("router", "combined_router", "dflash"), ("step", "combined_step", "dflash")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--wl", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--piece", required=True)
    a = ap.parse_args()
    A, rec = {}, None
    for arm, tag, rung in ARMS:
        d = os.path.join(a.results, f"gh200d6_{a.wl}_{a.b}_{tag}_p{a.piece}")
        got = load_arm(d, rung)
        if got:
            A[arm] = got
        p = os.path.join(d, "combined_drafter.jsonl")
        if arm == "step" and os.path.exists(p):
            lines = [json.loads(x) for x in open(p) if x.strip()]
            rec = lines[-1] if lines else None
    if not A:
        sys.exit(f"nothing found for {a.wl} {a.b} piece {a.piece} under {a.results}")
    bad = []
    print(f"dtai6s piece {a.piece}: {a.wl} {a.b}   arms found: {' '.join(A)}   missing: "
          f"{' '.join(x[0] for x in ARMS if x[0] not in A and x[0] != 'router') or 'none'}")

    off = A.get("off")
    off_s = sum(q["timing"]["decode_s"] for q in off[1].values()) if off else None
    print("\n1. arms")
    print(f"  {'arm':7} {'prompts':>7} {'tokens':>8} {'decode s':>9} {'x off':>6} {'steps':>7} {'acc/step':>8} {'ms/step':>8}")
    for arm in A:
        R = A[arm][1]
        s = sum(q["timing"]["decode_s"] for q in R.values())
        tok = sum(q["gen_tokens"] for q in R.values())
        steps = sum(len(acc_of(q)) for q in R.values())
        acc = sum(sum(acc_of(q)) for q in R.values())
        same = off and set(R) == set(off[1])
        print(f"  {arm:7} {len(R):7d} {tok:8d} {s:9.2f} {fmt(off_s / s if same and s else None):>6} {steps or '':>7} "
              f"{fmt(acc / steps if steps else None):>8} {fmt(1000 * s / steps if steps else None):>8}")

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
            if g is not None and q["token_ids"] != g["token_ids"]:
                x, y = q["token_ids"], g["token_ids"]
                first = next((j for j, (u, v) in enumerate(zip(x, y)) if u != v), min(len(x), len(y)))
                diff.append((i, first, len(x), len(y)))
        good[arm] = {i for i in R if i in off[1]} - {d[0] for d in diff}
        print(f"  {arm:7} {len(good[arm])} of {len(R)} prompts identical" + ("" if not diff else f"   {len(diff)} DIFFER"))
        for i, first, lx, ly in diff[:5]:
            print(f"            {i}: first difference at token {first} (lengths {lx} and {ly})")
        if diff:
            bad.append(f"{arm} wrote different tokens on {len(diff)} prompts")

    print("\n3. the per-step drafter's own counts (they include the harness's warm-up prompts)")
    if "step" in A or rec is not None:
        if rec is None or "drafter" not in rec:
            print("  no drafter record"); bad.append("step: no drafter record")
        else:
            d = rec["drafter"]; st = d["steps"]; c = d.get("counts") or {}
            print(f"  settings {rec.get('settings')}")
            print(f"  steps {st['all']}, drafting pass skipped {st['dflash_pass_skipped']}, passed through {st['passed_through']}")
            if c:
                tot = (c.get("rows_chose_ngram") or 0) + (c.get("rows_chose_dflash") or 0)
                print(f"  rows that chose n-gram {c.get('rows_chose_ngram', 0):.0f} of {tot:.0f}"
                      f" ({fmt(100 * c.get('rows_chose_ngram', 0) / tot if tot else None, 1, '%')}); changes of drafter {c.get('changes', 0):.0f}")
                print(f"  accepted tokens per step: n-gram {fmt(c.get('accepted_per_step_ngram'))}, DFlash {fmt(c.get('accepted_per_step_dflash'))}; "
                      f"n-gram drafts scored {c.get('ngram_drafts_scored', 0):.0f}, mean score {fmt(c.get('ngram_score_mean'))}")
            ok = (rec.get("settings") or {}).get("mode") == "step" and st["all"] > 0 and st["dflash_pass_skipped"] == 0
            if not ok:
                print("            THESE COUNTS DO NOT FIT THE MODE"); bad.append("step: counts do not fit the mode")
    else:
        print("  no step arm yet")

    print("\n4. the per-step rule")
    t = lambda arm, ids: [A[arm][1][i]["timing"]["decode_s"] for i in ids]
    if "step" in A and "pass" in A:
        ids = sorted(good.get("step", set()) & good.get("pass", set()))
        r = boot(t("step", ids), t("pass", ids))
        if r:
            sp = sum(t("pass", ids)) / sum(t("step", ids))
            print(f"  against always DFlash k 7 (pass): saves {r[0]:.1f}% [{r[1]:.1f}, {r[2]:.1f}] of decode time "
                  f"({sp:.2f}x as fast), {len(ids)} prompts")
        if "ng" in A:
            ids2 = [i for i in ids if i in good.get("ng", set())]
            r1 = boot(t("step", ids2), t("ng", ids2))
            best = [min(x, y) for x, y in zip(t("pass", ids2), t("ng", ids2))]
            r2 = boot(best, t("pass", ids2)); r3 = boot(t("step", ids2), best)
            if r1 and r2 and r3:
                print(f"  against always n-gram k 7 (ng): saves {r1[0]:.1f}% [{r1[1]:.1f}, {r1[2]:.1f}], {len(ids2)} prompts")
                print(f"  the faster of pass and ng per prompt, with hindsight, saves {r2[0]:.1f}% [{r2[1]:.1f}, {r2[2]:.1f}] against pass; "
                      f"the per-step rule against that: {r3[0]:.1f}% [{r3[1]:.1f}, {r3[2]:.1f}]")
        if "router" in A:
            ids3 = [i for i in ids if i in good.get("router", set())]
            r4 = boot(t("step", ids3), t("router", ids3))
            if r4:
                print(f"  against the 32-token window rule (router): saves {r4[0]:.1f}% [{r4[1]:.1f}, {r4[2]:.1f}], {len(ids3)} prompts")
        print("  simulated for this rule, all workloads pooled: 7.2% [5.6, 8.9] (analysis/drafter-designs/step_sim.csv); "
              "code edits 37.6%, QA 0.5%.")
        print("  one run per arm on one workload: read the interval, not the point.")
    else:
        print("  needs arms step and pass")

    print("\n5. what a step costs")
    if "step" in A and "pass" in A:
        ids = sorted(good.get("step", set()) & good.get("pass", set()))
        ps = lambda arm, i: A[arm][1][i]["timing"]["decode_s"] / max(len(acc_of(A[arm][1][i])), 1)
        x = np.array([ps("step", i) for i in ids]); y = np.array([ps("pass", i) for i in ids])
        if len(ids) and y.sum() > 0:
            print(f"  a per-step drafter step takes {100 * (x.sum() / y.sum() - 1):+.1f}% against a DFlash step "
                  f"({1000 * x.mean():.2f} ms against {1000 * y.mean():.2f} ms, {len(ids)} prompts): the n-gram scan, the scoring and the selection")
    else:
        print("  needs arms step and pass")

    print()
    if bad:
        print("PROBLEMS: " + "; ".join(bad)); sys.exit(1)
    print("no problems found in what was read.")


if __name__ == "__main__":
    main()
