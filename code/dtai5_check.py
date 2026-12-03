#!/usr/bin/env python3
"""Read the DFlash resume test (dtai5): does a drafter switched on at answer
position N accept as much as it does in an uninterrupted run?

Run from the repo root, after push_dtai5.sh (or on DeltaAI before pushing):

    python3 code/dtai5_check.py                         # reads results/gh200d5
    python3 code/dtai5_check.py --new $LADDER_ROOT/results --csv analysis/offline-router/resume_test.csv

What it computes, per results directory gh200d5_<workload>_<length>_rs_p<piece>
and per prefix length N. "Stored" is dtai3 in results/gh200r: the off arm of
the timing cell (the greedy answer) and the acceptance cell's per-step counts
(the uninterrupted run).

  Check     the off arm, resumed at N, writes the stored answer's tokens from
            N on. Reported as prompts matching over the first 64 tokens and
            over everything generated. If this fails for many prompts the
            forced prefix does not reproduce the uninterrupted state and the
            rows below it mean less.
  Usable    a (prompt, N) pair is used for an arm when the resumed arm, the
            resumed off arm and the stored uninterrupted arm all still write
            greedy's tokens through position N + 64.
  Accepted tokens in the first 1, 2, 4 and 8 steps after N, resumed against
            uninterrupted. The uninterrupted run's steps are the recorded ones
            from the first step that starts at or after position N + 1 (the
            resumed run's first token comes out of prefill, so its first step
            starts there too). Mean of resumed minus uninterrupted, with a 95%
            interval from 2,000 bootstrap draws over prompts.
  Steps to produce the next 64 tokens, resumed against uninterrupted, and the
            catch-up cost that difference implies in plain decode steps: extra
            steps times the arm's own step cost (its seconds per step over the
            off arm's seconds per token, both from the stored cells). This is
            the switching-cost parameter of analysis/offline-router/window_sim.py.
  Start-up  the resumed arm's prefill seconds minus the resumed off arm's on
            the same request, in plain decode steps: what building the
            drafter's own state for the whole context costs.

n-gram k 5 is the control: it keeps no state, so its row is the noise of the
comparison itself (step boundaries differ between a resumed and a stored run).
Read the DFlash row against it. Writes nothing unless --csv is given.
"""
import argparse
import csv
import glob
import gzip
import json
import os
import random
import re
import sys

NAME = re.compile(r"gh200d5_(.+)_(nat|2K|8K|16K|32K)_rs_p([A-Za-z0-9]+)$")
SPAN = 64


def load_json(path):
    for p in (path, path + ".gz"):
        if os.path.exists(p):
            with (gzip.open(p, "rt") if p.endswith(".gz") else open(p)) as f:
                return json.load(f)
    return None


def rows_of(d):
    p = os.path.join(d, "results.jsonl")
    return [json.loads(x) for x in open(p) if x.strip()] if os.path.exists(p) else []


def arm_of(r):
    return "off" if r["rung"] == "off" else ("ng" if r["rung"].startswith("ngram") else "df") + str(r["k"])


def stored_cell(repo, wl, b, kinds, arm):
    """id -> request of one arm from dtai3's cells of the given kinds."""
    out = {}
    for kind in kinds:
        for d in sorted(glob.glob(os.path.join(repo, "results", "gh200r", f"gh200r_{wl}_{b}_{kind}_p*"))):
            if d.endswith("_psmoke"):
                continue
            for r in rows_of(d):
                if arm_of(r) == arm:
                    for q in load_json(os.path.join(d, r["perreq"])) or []:
                        out[q["id"]] = q
    return out


def first_diff(a, b):
    n = min(len(a), len(b))
    return next((i for i in range(n) if a[i] != b[i]), n)


def steps_from(acc, start_pos, lay_from=1):
    """The recorded steps of an uninterrupted run from the first step starting at or after start_pos."""
    pos = lay_from
    for j, a in enumerate(acc):
        if pos >= start_pos:
            return acc[j:]
        pos += a + 1
    return []


def steps_for_tokens(acc, need):
    """Steps (fractional in the last one) to produce `need` tokens; None if the run is too short."""
    got = 0
    for j, a in enumerate(acc):
        if got + a + 1 >= need:
            return j + (need - got) / (a + 1)
        got += a + 1
    return None


def mean_ci(v, draws=2000, seed=20261204):
    if not v:
        return None, None, None
    m = sum(v) / len(v)
    rng = random.Random(seed)
    b = sorted(sum(rng.choice(v) for _ in v) / len(v) for _ in range(draws))
    return m, b[int(0.025 * draws)], b[int(0.975 * draws) - 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", default=None, help="directory holding gh200d5_* (default results/gh200d5)")
    ap.add_argument("--repo", default=".", help="repo root, for the stored dtai3 cells")
    ap.add_argument("--csv", default=None, help="write the summary table here")
    a = ap.parse_args()
    new = a.new or os.path.join(a.repo, "results", "gh200d5")
    dirs = sorted(d for d in glob.glob(os.path.join(new, "gh200d5_*")) if os.path.isdir(d))
    if not dirs:
        sys.exit(f"no gh200d5_* directories under {new}")
    problems, table = [], []
    for d in dirs:
        base = os.path.basename(d)
        m = NAME.match(base)
        if not m:
            problems.append(f"{base}: name not understood"); continue
        wl, b, piece = m.groups()
        rows = rows_of(d)
        got = sorted(arm_of(r) for r in rows)
        print(f"\n{base}")
        if got != ["df7", "ng5", "off"]:
            problems.append(f"{base}: arms {got}, expected off, ng5, df7")
            print(f"  PROBLEM: arms {got}"); continue
        run = {}
        for r in rows:
            q = load_json(os.path.join(d, r.get("perreq", "")))
            if q is None:
                problems.append(f"{base} {arm_of(r)}: per-request file missing"); continue
            if not r.get("resume") or r["resume"]["requests"] != len(q):
                problems.append(f"{base} {arm_of(r)}: not a resume row, or request count differs")
            if r["resolved"].get("prefix_caching"):
                problems.append(f"{base} {arm_of(r)}: prefix caching was on")
            run[arm_of(r)] = {x["id"]: x for x in q}
        if len(run) != 3:
            continue
        greedy = stored_cell(a.repo, wl, b, ("t", "t0", "t1"), "off")
        if not greedy:
            problems.append(f"{base}: no stored off arm for {wl} {b}"); continue
        stored = {arm: stored_cell(a.repo, wl, b, ("a", "a1", "a2"), arm) for arm in ("ng5", "df7")}
        ns = sorted({q["resume_n"] for q in run["off"].values()})
        for n in ns:
            ids = [i for i, q in run["off"].items() if q["resume_n"] == n]
            # ---- the check: resumed greedy goes on writing the stored answer
            ok64 = okall = 0
            off_ok = {}
            for i in ids:
                q = run["off"][i]; g = greedy.get(q["base_id"])
                if g is None:
                    problems.append(f"{base}: {q['base_id']} not in the stored off arm"); continue
                ref = g["token_ids"][n:n + len(q["token_ids"])]
                fd = first_diff(q["token_ids"], ref)
                off_ok[i] = fd
                ok64 += fd >= min(SPAN, len(ref)); okall += fd == min(len(q["token_ids"]), len(ref))
            print(f"  N={n}: {len(ids)} requests. Resumed off arm writes the stored answer: "
                  f"{ok64}/{len(ids)} over the next {SPAN} tokens, {okall}/{len(ids)} over all it generated")
            if ok64 < 0.9 * len(ids):
                problems.append(f"{base} N={n}: the resumed off arm leaves the stored answer within {SPAN} tokens on "
                                f"{len(ids) - ok64} of {len(ids)} prompts")
            for arm in ("ng5", "df7"):
                acc_cell = stored[arm]
                d_first = {k: [] for k in (1, 2, 4, 8)}
                r_first = {k: [] for k in (1, 2, 4, 8)}; u_first = {k: [] for k in (1, 2, 4, 8)}
                extra, cost, startup, used = [], [], [], 0
                for i in ids:
                    q = run[arm].get(i)
                    if q is None or off_ok.get(i, 0) < SPAN:
                        continue
                    bid = q["base_id"]; g = greedy[bid]["token_ids"]
                    u = acc_cell.get(bid)
                    sm = q.get("spec_decode_metrics") or {}
                    if u is None or not sm.get("per_step_accepted"):
                        continue
                    if first_diff(q["token_ids"], g[n:]) < SPAN:               # resumed arm left greedy's text
                        continue
                    if first_diff(u["token_ids"], g) < n + SPAN:               # stored arm left greedy's text
                        continue
                    r_acc = sm["per_step_accepted"]
                    u_acc = steps_from((u.get("spec_decode_metrics") or {}).get("per_step_accepted") or [], n + 1)
                    if len(r_acc) < 1 or len(u_acc) < 1:
                        continue
                    used += 1
                    for k in (1, 2, 4, 8):
                        if len(r_acc) >= k and len(u_acc) >= k:
                            rs, us = sum(x + 1 for x in r_acc[:k]), sum(x + 1 for x in u_acc[:k])
                            r_first[k].append(rs); u_first[k].append(us); d_first[k].append(rs - us)
                    sr, su = steps_for_tokens(r_acc, SPAN - 1), steps_for_tokens(u_acc, SPAN - 1)
                    off_tok = greedy[bid]["timing"]["decode_s"] / max(len(g) - 1, 1)
                    ua = (u.get("spec_decode_metrics") or {}).get("per_step_accepted") or []
                    step_cost = (u["timing"]["decode_s"] / len(ua)) / off_tok if ua and off_tok else None
                    if sr is not None and su is not None and step_cost:
                        extra.append(sr - su); cost.append((sr - su) * step_cost)
                    po, pa = run["off"][i]["timing"].get("prefill_s"), q["timing"].get("prefill_s")
                    if po and pa and off_tok:
                        startup.append((pa - po) / off_tok)
                line = {"workload": wl, "length": b, "piece": piece, "n": n, "arm": arm, "requests": len(ids),
                        "off_matches_64": ok64, "usable": used}
                txt = [f"    {arm:4s} usable {used:3d}"]
                for k in (1, 2, 4, 8):
                    md, lo, hi = mean_ci(d_first[k])
                    if md is None:
                        continue
                    mr, mu = sum(r_first[k]) / len(r_first[k]), sum(u_first[k]) / len(u_first[k])
                    line.update({f"tokens_first{k}_resumed": round(mr, 3), f"tokens_first{k}_uninterrupted": round(mu, 3),
                                 f"tokens_first{k}_diff": round(md, 3), f"tokens_first{k}_lo": round(lo, 3),
                                 f"tokens_first{k}_hi": round(hi, 3)})
                    txt.append(f"first {k}: {mr:5.2f} vs {mu:5.2f} ({md:+.2f} [{lo:+.2f}, {hi:+.2f}])")
                mc, lo, hi = mean_ci(cost)
                if mc is not None:
                    me = sum(extra) / len(extra)
                    line.update({"extra_steps_for_64_tokens": round(me, 3), "catch_up_plain_steps": round(mc, 3),
                                 "catch_up_lo": round(lo, 3), "catch_up_hi": round(hi, 3)})
                    txt.append(f"catch-up {mc:+.2f} plain steps [{lo:+.2f}, {hi:+.2f}]")
                ms, lo, hi = mean_ci(startup)
                if ms is not None:
                    line.update({"startup_prefill_plain_steps": round(ms, 3), "startup_lo": round(lo, 3), "startup_hi": round(hi, 3)})
                    txt.append(f"start-up {ms:+.2f} plain steps [{lo:+.2f}, {hi:+.2f}]")
                print("  ".join(txt))
                if used < 5:
                    problems.append(f"{base} N={n} {arm}: only {used} usable prompts")
                table.append(line)
    if a.csv and table:
        keys = []
        for t in table:
            keys += [k for k in t if k not in keys]
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(table)
        print(f"\nwrote {a.csv}")
    print("\nfirst k: tokens produced by the first k steps after N, resumed vs uninterrupted (difference [95% interval]).")
    print("catch-up: extra steps to produce the next 64 tokens, times the arm's step cost. start-up: prefill over the off arm's.")
    if problems:
        print(f"\n{len(problems)} PROBLEM(S):")
        for p in problems:
            print("  " + p)
        sys.exit(1)
    print("\nno problems found.")


if __name__ == "__main__":
    main()
