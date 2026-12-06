#!/usr/bin/env python3
"""Read one piece of the per-step drafter's GPU test (dtai6s).

    python3 code/dtai6s_check.py --results $LADDER_ROOT/results --wl codeedit --b 8K --piece fmce8

Reads the directories dtai6s_job.sh and dtai6_job.sh write (they share them):
    gh200d6_<wl>_<b>_inproc_p<piece>            off, ng (stock n-gram k 7)
    gh200d6_<wl>_<b>_combined_<mode>_p<piece>   pass (DFlash k 7 alone), step, step2, and router if it ran
step is the per-step rule (n-gram when its last draft had a token confirmed);
step2 moves to n-gram only after two such drafts in a row.
and prints, for the arms that are there:

  1. One line per arm: prompts, tokens, decode seconds, speed against off,
     steps, accepted tokens per step, seconds per step.
  2. Output check: the tokens of every arm against the off arm's, prompt by
     prompt. A difference is listed with the first position that differs.
  3. For each step arm, the drafter's own counts: steps, how many rows chose each
     drafter, accepted tokens per step of each, changes of drafter. DFlash's
     drafting pass must never be skipped in this mode.
  4. The result, for each step arm: decode seconds against pass (always DFlash k 7),
     against ng, against the faster of pass and ng per prompt (hindsight),
     and against the window router if that arm is there; then step2 against
     step. 95% intervals from 2,000 bootstrap draws over prompts.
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
        ("router", "combined_router", "dflash"), ("step", "combined_step", "dflash"),
        ("step2", "combined_step2", "dflash")]
STEPS = ("step", "step2")
SIM = {"step": "7.2% [5.6, 8.9] pooled (step_sim.csv); code edits 37.6%, QA 0.5%",
       "step2": "7.6% pooled, 15.0% on copy-heavy and 0.2% on DFlash-friendly workloads (rule_variants.csv)"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--wl", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--piece", required=True)
    a = ap.parse_args()
    A, recs = {}, {}
    for arm, tag, rung in ARMS:
        d = os.path.join(a.results, f"gh200d6_{a.wl}_{a.b}_{tag}_p{a.piece}")
        got = load_arm(d, rung)
        if got:
            A[arm] = got
        p = os.path.join(d, "combined_drafter.jsonl")
        if arm in STEPS and os.path.exists(p):
            lines = [json.loads(x) for x in open(p) if x.strip()]
            if lines:
                recs[arm] = lines[-1]
    if not A:
        sys.exit(f"nothing found for {a.wl} {a.b} piece {a.piece} under {a.results}")
    bad = []
    print(f"dtai6s piece {a.piece}: {a.wl} {a.b}   arms found: {' '.join(A)}   missing: "
          f"{' '.join(x[0] for x in ARMS if x[0] not in A and x[0] not in ('router', 'step2')) or 'none'}")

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
    if not any(x in A or x in recs for x in STEPS):
        print("  no step arm yet")
    for arm in STEPS:
        if arm not in A and arm not in recs:
            continue
        rec = recs.get(arm)
        if rec is None or "drafter" not in rec:
            print(f"  {arm:6} no drafter record"); bad.append(f"{arm}: no drafter record"); continue
        d = rec["drafter"]; st = d["steps"]; c = d.get("counts") or {}
        se = rec.get("settings") or {}
        print(f"  {arm:6} settings {se}")
        print(f"         steps {st['all']}, drafting pass skipped {st['dflash_pass_skipped']}, passed through {st['passed_through']}")
        if c:
            tot = (c.get("rows_chose_ngram") or 0) + (c.get("rows_chose_dflash") or 0)
            print(f"         rows that chose n-gram {c.get('rows_chose_ngram', 0):.0f} of {tot:.0f}"
                  f" ({fmt(100 * c.get('rows_chose_ngram', 0) / tot if tot else None, 1, '%')}); changes of drafter {c.get('changes', 0):.0f}")
            print(f"         accepted tokens per step: n-gram {fmt(c.get('accepted_per_step_ngram'))}, DFlash {fmt(c.get('accepted_per_step_dflash'))}; "
                  f"n-gram drafts scored {c.get('ngram_drafts_scored', 0):.0f}, mean score {fmt(c.get('ngram_score_mean'))}")
        ok = (se.get("mode") == "step" and bool(se.get("two")) == (arm == "step2")
              and st["all"] > 0 and st["dflash_pass_skipped"] == 0)
        if not ok:
            print("            THESE COUNTS OR SETTINGS DO NOT FIT THE ARM"); bad.append(f"{arm}: counts or settings do not fit the arm")

    print("\n4. the per-step rules")
    t = lambda arm, ids: [A[arm][1][i]["timing"]["decode_s"] for i in ids]
    shown = False
    for arm in STEPS:
        if arm not in A or "pass" not in A:
            continue
        shown = True
        ids = sorted(good.get(arm, set()) & good.get("pass", set()))
        r = boot(t(arm, ids), t("pass", ids))
        if r:
            sp = sum(t("pass", ids)) / sum(t(arm, ids))
            print(f"  {arm} against always DFlash k 7 (pass): saves {r[0]:.1f}% [{r[1]:.1f}, {r[2]:.1f}] of decode time "
                  f"({sp:.2f}x as fast), {len(ids)} prompts")
        if "ng" in A:
            ids2 = [i for i in ids if i in good.get("ng", set())]
            r1 = boot(t(arm, ids2), t("ng", ids2))
            best = [min(x, y) for x, y in zip(t("pass", ids2), t("ng", ids2))]
            r2 = boot(best, t("pass", ids2)); r3 = boot(t(arm, ids2), best)
            if r1 and r2 and r3:
                print(f"    against always n-gram k 7 (ng): saves {r1[0]:.1f}% [{r1[1]:.1f}, {r1[2]:.1f}], {len(ids2)} prompts")
                print(f"    the faster of pass and ng per prompt, with hindsight, saves {r2[0]:.1f}% [{r2[1]:.1f}, {r2[2]:.1f}] against pass; "
                      f"{arm} against that: {r3[0]:.1f}% [{r3[1]:.1f}, {r3[2]:.1f}]")
        if "router" in A:
            ids3 = [i for i in ids if i in good.get("router", set())]
            r4 = boot(t(arm, ids3), t("router", ids3))
            if r4:
                print(f"    against the 32-token window rule (router): saves {r4[0]:.1f}% [{r4[1]:.1f}, {r4[2]:.1f}], {len(ids3)} prompts")
        print(f"    simulated for this rule: {SIM[arm]}.")
    if "step" in A and "step2" in A:
        ids = sorted(good.get("step", set()) & good.get("step2", set()))
        r5 = boot(t("step2", ids), t("step", ids))
        if r5:
            print(f"  step2 against step: saves {r5[0]:.1f}% [{r5[1]:.1f}, {r5[2]:.1f}], {len(ids)} prompts")
    print("  one run per arm on one workload: read the interval, not the point." if shown else "  needs arms pass and step or step2")

    print("\n5. what a step costs")
    shown = False
    for arm in STEPS:
        if arm not in A or "pass" not in A:
            continue
        ids = sorted(good.get(arm, set()) & good.get("pass", set()))
        ps = lambda arm_, i: A[arm_][1][i]["timing"]["decode_s"] / max(len(acc_of(A[arm_][1][i])), 1)
        x = np.array([ps(arm, i) for i in ids]); y = np.array([ps("pass", i) for i in ids])
        if len(ids) and y.sum() > 0:
            shown = True
            print(f"  a {arm} step takes {100 * (x.sum() / y.sum() - 1):+.1f}% against a DFlash step "
                  f"({1000 * x.mean():.2f} ms against {1000 * y.mean():.2f} ms, {len(ids)} prompts): the n-gram scan, the scoring and the selection")
    if not shown:
        print("  needs arms pass and step or step2")

    print()
    if bad:
        print("PROBLEMS: " + "; ".join(bad)); sys.exit(1)
    print("no problems found in what was read.")


if __name__ == "__main__":
    main()
