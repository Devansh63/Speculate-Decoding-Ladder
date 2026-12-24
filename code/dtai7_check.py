#!/usr/bin/env python3
"""Read the dtai7 results and say what can be trusted. Run it before using any
number from them.

    python3 code/dtai7_check.py                       # $LADDER_ROOT/results on DeltaAI
    python3 code/dtai7_check.py --root results/gh200d7   # the pushed copies

What it checks (PROBLEM lines make it exit 1; NOTE lines do not):
  per row     harness v5d, chat format; one per-request record per prompt; the
              settings the cell asked for (concurrency, temperature, the window
              copy for w cells, per-step acceptance on every speculative arm,
              log-probabilities on the l cell)
  per cell    every arm the cell type runs is there; a rerun's duplicate row
              is noted (the last one is used)
  greedy text at batch 1, the speculative arms' answers against the off arm's
              (t cell, else l): DFlash k 7 and n-gram k 7 kept greedy's text
              on 98.0 to 98.1% of dtai3's prompts, so a cell under 90% is a
              PROBLEM; the l cell's text against the t cell's (asking for
              log-probabilities must not change the answer)
  the window control   a w cell whose window covers the whole prompt and the
              longest answer (w4096 at 1K and 2K) must accept exactly as the
              unmodified head in the a cell, step for step, on at least 95% of
              prompts (registered prediction P6 asks for 98%); otherwise the
              copy changed more than its window
  load cells  how many requests were in flight (peak and time-weighted mean,
              from the engine's per-request timestamps) against the label

and prints, for the ladder, both drafters' tokens per step at every length.
Standard library only; reads perreq_*.json or perreq_*.json.gz.
"""
import argparse
import os
import re
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dtai7_io as io  # noqa: E402

SPEC = {"ng7", "df7"}


def expected(c):
    k = c.kind
    if k == "l" or k == "t":
        return {"off"}
    if k == "a":
        return {"ng7", "df7"}
    if k == "d":
        return {"df7"}
    if k == "w":
        return {f"df7w{int(c.cell[1:])}"}
    if k == "c":
        x = c.cell[-1]
        return {{"o": "off", "n": "ng7", "d": "df7", "w": "df7w3072"}[x]}
    if k in ("v", "s"):
        return {"off", "ng7", "df7"}
    return set()


def conc_of(c):
    m = re.fullmatch(r"[cv](\d+)[ondw]?", c.cell)
    return int(m.group(1)) if m else 1


def temp_of(c):
    return int(c.cell[1:]) / 10 if c.kind == "s" else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=None, help="results directory (default $LADDER_ROOT/results, else results/gh200d7)")
    ap.add_argument("--min-greedy", type=float, default=0.90)
    a = ap.parse_args()
    root = a.root or (os.path.join(os.environ["LADDER_ROOT"], "results") if os.environ.get("LADDER_ROOT")
                      else "results/gh200d7")
    cs = io.cells(root)
    if not cs:
        sys.exit(f"no gh200d7_* directories under {root}")
    probs, notes = [], []

    def P(m):
        probs.append(m)

    def N(m):
        notes.append(m)

    by_file = defaultdict(list)
    for c in cs:
        by_file[(c.wl, c.bucket)].append(c)
        if c.kind is None:
            P(f"{c}: unknown cell type"); continue
        arms = c.arms()
        if c.bad:
            P(f"{c}: {len(c.bad)} row(s) in results.jsonl are not harness rows (left out)")
        if c.dup:
            N(f"{c}: {len(c.dup)} arm(s) ran twice (a rerun); the last row of each is used")
        missing = expected(c) - set(arms)
        if missing:
            P(f"{c}: missing arm(s) {sorted(missing)} (has {sorted(arms)})")
        extra = set(arms) - expected(c)
        if extra:
            P(f"{c}: unexpected arm(s) {sorted(extra)}")
        for arm, r in arms.items():
            tag = f"{c} {arm}"
            if not str(r.get("harness", "")).startswith("v5d"):
                P(f"{tag}: harness {r.get('harness')}, not v5d")
            if r.get("prompt_format") != "chat":
                P(f"{tag}: prompt format {r.get('prompt_format')}")
            reqs = c.requests(r)
            if reqs is None:
                P(f"{tag}: per-request file {r.get('perreq')} missing"); continue
            if len(reqs) != r["limit"]:
                P(f"{tag}: {len(reqs)} per-request records for limit {r['limit']}")
            if r.get("max_num_seqs") != conc_of(c):
                P(f"{tag}: max_num_seqs {r.get('max_num_seqs')}, the cell is {conc_of(c)}")
            if abs((r.get("temperature") or 0.0) - temp_of(c)) > 1e-9:
                P(f"{tag}: temperature {r.get('temperature')}, the cell is {temp_of(c)}")
            if arm != "off":
                if r.get("per_request_spec") != "detailed" or r.get("per_request_spec_seen") != r["limit"]:
                    P(f"{tag}: per-step acceptance on {r.get('per_request_spec_seen')} of {r['limit']} prompts")
                if r.get("k") != 7:
                    P(f"{tag}: k {r.get('k')}, the dtai7 arms are k 7")
            if c.kind == "l" and r.get("logprobs_seen") != r["limit"]:
                P(f"{tag}: log-probabilities on {r.get('logprobs_seen')} of {r['limit']} prompts")
            if c.kind == "w" and io.window_of(r) != int(c.cell[1:]):
                P(f"{tag}: draft {r.get('draft')} is not the window-{c.cell[1:]} copy")
            if c.kind != "w" and arm.startswith("df") and io.window_of(r) and not c.cell.endswith("w"):
                P(f"{tag}: draft {r.get('draft')} is a window copy in a cell that should use the plain head")
            hit_cap = sum(1 for q in reqs if q.get("finish_reason") == "length")
            if c.kind not in ("c",) and hit_cap > 0.2 * len(reqs):
                N(f"{tag}: {hit_cap} of {len(reqs)} answers hit the token cap")

    # greedy text at batch 1, and the window control
    for (wl, b), group in sorted(by_file.items()):
        ref = None
        for kind in ("t", "l"):
            for c in group:
                if c.kind == kind and "off" in c.arms():
                    reqs = c.requests(c.arms()["off"])
                    if reqs:
                        ref = (c, {q["id"]: q.get("token_ids") for q in reqs})
                        break
            if ref:
                break
        if not ref:
            continue
        rc, rt = ref
        for c in group:
            if c.kind == "l" and rc.kind == "t" and "off" in c.arms():
                lt = {q["id"]: q.get("token_ids") for q in c.requests(c.arms()["off"]) or []}
                same = sum(1 for i in lt if i in rt and lt[i] == rt[i])
                if same < len(lt):
                    N(f"{wl} {b}: the l cell's text equals the t cell's on {same} of {len(lt)} prompts")
            if c.kind not in ("a", "d", "w"):
                continue
            for arm, r in c.arms().items():
                reqs = c.requests(r) or []
                comp = [q for q in reqs if q["id"] in rt and q.get("token_ids") is not None and rt[q["id"]] is not None]
                if not comp:
                    continue
                same = sum(1 for q in comp if q["token_ids"] == rt[q["id"]])
                share = same / len(comp)
                msg = f"{c} {arm}: greedy text kept on {same} of {len(comp)} prompts ({100 * share:.1f}%)"
                if share < a.min_greedy:
                    P(msg)
                elif share < 0.98:
                    N(msg)
        acells = [c for c in group if c.kind == "a" and "df7" in c.arms()]
        for c in group:
            if c.kind != "w" or not acells:
                continue
            W = int(c.cell[1:])
            if W < c.L + 1024:
                continue
            base = {q["id"]: io.steps_acc(q) for q in acells[0].requests(acells[0].arms()["df7"]) or []}
            arm = f"df7w{W}"
            if arm not in c.arms():
                continue
            got = {q["id"]: io.steps_acc(q) for q in c.requests(c.arms()[arm]) or []}
            both = [i for i in got if i in base and got[i] is not None and base[i] is not None]
            same = sum(1 for i in both if got[i] == base[i])
            share = same / len(both) if both else 0.0
            msg = (f"{c}: window control, per-step acceptance identical to the plain head on {same} of "
                   f"{len(both)} prompts ({100 * share:.1f}%)")
            (P if share < 0.95 else N)(msg)

    # load cells: requests in flight
    for c in cs:
        if c.kind not in ("c", "v"):
            continue
        B = conc_of(c)
        for arm, r in sorted(c.arms().items()):
            peak, avg = io.achieved_concurrency(c.requests(r))
            if peak is None:
                N(f"{c} {arm}: no per-request timestamps; requests in flight unknown")
                continue
            n = r["limit"]
            line = f"{c} {arm}: in flight peak {peak}, mean {avg:.1f} (label {B}, {n} prompts)"
            if peak < min(B, n):
                P(line + ": never reached the label")
            else:
                N(line)

    # the ladder at a glance
    table = defaultdict(dict)
    for c in cs:
        if c.kind != "a" or not c.wl.startswith("lad_"):
            continue
        for arm in ("ng7", "df7"):
            r = c.arms().get(arm)
            if r:
                v = io.mean([io.tokens_per_step(q) for q in c.requests(r) or []])
                if v is not None:
                    table[(c.wl, arm)][c.bucket] = v
    if table:
        bs = sorted({b for d in table.values() for b in d}, key=io.bucket_tokens)
        print("tokens per step at batch 1 (ladder, a cells)")
        print(f"{'workload':20s} {'arm':4s} " + " ".join(f"{b:>6s}" for b in bs))
        for (wl, arm), d in sorted(table.items()):
            print(f"{wl:20s} {arm:4s} " + " ".join(f"{d[b]:6.2f}" if b in d else f"{'-':>6s}" for b in bs))
        print()

    for m in notes:
        print("NOTE   ", m)
    for m in probs:
        print("PROBLEM", m)
    print(f"\n{len(cs)} result directories, {len(probs)} problem(s), {len(notes)} note(s)")
    sys.exit(1 if probs else 0)


if __name__ == "__main__":
    main()
