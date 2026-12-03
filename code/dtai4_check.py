#!/usr/bin/env python3
"""Check dtai4 results before anyone trusts them.

Run from the repo root, after push_dtai4.sh (or on DeltaAI before pushing,
with --new pointing at $LADDER_ROOT/results):

    python3 code/dtai4_check.py                       # reads results/gh200d4
    python3 code/dtai4_check.py --new $LADDER_ROOT/results

What it computes, per results directory gh200d4_<workload>_<length>_<cell>_p<piece>:

  every cell   one row per arm, every request present, engine timing on every
               request; the compile cache the cell ran on (setup.jsonl)
  kc, kr       (step 1) is the off arm token-for-token the stored off arm
               (dtai3's t cell in results/gh200r for kc; the 18 Nov repeat cell
               in results/gh200 for kr)? Only then is the setup comparable.
               Then: on how many prompts does DFlash k 15 write the off arm's
               tokens, and is that the stored k 15 output or a different one?
               Off-arm decode time per token against the stored run.
  a15, t15     (step 7) DFlash k 15 against dtai3's stored off arm per prompt
  c<N>n c<N>d  (step 2) tokens per second per arm against the off arm of the
               same concurrency, and accepted tokens per step

It reads per-request files as .json or .json.gz. It writes nothing.
"""
import argparse
import glob
import gzip
import json
import os
import re
import sys

NAME = re.compile(r"gh200d4_(.+)_(nat|2K|8K|16K|32K)_([A-Za-z0-9]+)_p([A-Za-z0-9]+)$")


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


def perreq(d, r):
    q = load_json(os.path.join(d, r.get("perreq", "")))
    return {x["id"]: x for x in q} if q else None


def stored(repo, pattern, arm, only_t=True):
    """id -> request, from the stored cells matching pattern, for one arm."""
    out = {}
    for d in sorted(glob.glob(os.path.join(repo, pattern))):
        # batch-1, thinking-off timing cells only (t, t0, t1, t2, tn): a thinking
        # cell (tT*) holds the same prompt ids with a different output.
        if "psmoke" in d or (only_t and not re.search(r"_(t|t0|t1|t2|tn)_p[A-Za-z0-9]+$", d)):
            continue
        for r in rows_of(d):
            if arm_of(r) == arm:
                out.update(perreq(d, r) or {})
    return out


def tpt(q):
    t = q.get("timing", {}).get("decode_s")
    return t / (q["gen_tokens"] - 1) if t and q["gen_tokens"] > 1 else None


def same(a, b, ids):
    return sum(1 for i in ids if a[i].get("token_ids") == b[i].get("token_ids"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", default=None, help="directory holding gh200d4_* (default results/gh200d4)")
    ap.add_argument("--repo", default=".", help="repo root, for the stored dtai3 and dtai2 cells")
    a = ap.parse_args()
    new = a.new or os.path.join(a.repo, "results", "gh200d4")
    dirs = sorted(d for d in glob.glob(os.path.join(new, "gh200d4_*")) if os.path.isdir(d))
    if not dirs:
        sys.exit(f"no gh200d4_* directories under {new}")
    problems = []
    load = {}
    for d in dirs:
        base = os.path.basename(d)
        m = NAME.match(base)
        if not m:
            problems.append(f"{base}: name not understood"); continue
        wl, b, cell, piece = m.groups()
        rows = rows_of(d)
        sp = os.path.join(d, "setup.jsonl")
        setup = [json.loads(x) for x in open(sp) if x.strip()][-1] if os.path.exists(sp) else {}
        cache = f"{setup.get('cache_label', '?')}/{setup.get('cache_mode', '?')}"
        want = {"kc": ["off", "df15"], "kr": ["off", "df15"], "a15": ["df15"], "t15": ["df15"]}.get(cell)
        if want is None:
            mm = re.fullmatch(r"c(\d+)([nd])", cell)
            want = (["off", "ng5", "ng11"] if mm.group(2) == "n" else ["df4", "df7", "df15"]) if mm else []
        got = [arm_of(r) for r in rows]
        print(f"\n{base}   cache {cache}   host {str(setup.get('host', '?')).split('.')[0]}   job {setup.get('job', '?')}")
        if sorted(got) != sorted(want):
            problems.append(f"{base}: arms {got}, expected {want}")
            print(f"  PROBLEM: arms {got}, expected {want}")
        req = {}
        for r in rows:
            q = perreq(d, r)
            arm = arm_of(r)
            if q is None:
                problems.append(f"{base} {arm}: per-request file {r.get('perreq')} missing"); continue
            if len(q) != r["limit"] or r.get("per_request_engine_timing") != r["limit"]:
                problems.append(f"{base} {arm}: {len(q)} requests, {r.get('per_request_engine_timing')} timed, limit {r['limit']}")
            if not r["resolved"].get("use_v2_model_runner"):
                problems.append(f"{base} {arm}: not on Model Runner V2")
            req[arm] = q
        if cell in ("kc", "kr") and "off" in req and "df15" in req:
            if cell == "kc":
                ref_off = stored(a.repo, f"results/gh200r/gh200r_{wl}_{b}_t*", "off")
                ref_k15 = stored(a.repo, f"results/gh200r/gh200r_{wl}_{b}_t*", "df15")
            else:
                ref_off = stored(a.repo, f"results/gh200/gh200v2_t{wl}_{b}_p*rep", "off", only_t=False)
                ref_k15 = stored(a.repo, f"results/gh200/gh200v2_t{wl}_{b}_p*rep", "df15", only_t=False)
            ids = [i for i in req["off"] if i in req["df15"]]
            n = len(ids)
            shared = [i for i in ids if i in ref_off]
            if not shared:
                problems.append(f"{base}: no stored off arm with these prompt ids; cannot anchor")
                print("  PROBLEM: no stored off arm for these prompts")
            else:
                s_off = same(req["off"], ref_off, shared)
                print(f"  off arm equals the stored off arm:        {s_off}/{len(shared)}"
                      + ("" if s_off == len(shared) else "   <-- the setup itself differs; do not compare further"))
                if s_off != len(shared):
                    problems.append(f"{base}: off arm differs from the stored off arm on {len(shared) - s_off} prompts")
                r1 = [tpt(req["off"][i]) for i in shared]; r0 = [tpt(ref_off[i]) for i in shared]
                pairs = [(x, y) for x, y in zip(r1, r0) if x and y]
                if pairs:
                    ratio = sorted(x / y for x, y in pairs)[len(pairs) // 2]
                    print(f"  off decode time per token, this run / stored (median over prompts): {ratio:.3f}")
            k = same(req["df15"], req["off"], ids)
            print(f"  DFlash k 15 writes this run's off tokens: {k}/{n}  ({100 * k / n:.0f}%)")
            sh = [i for i in ids if i in ref_k15]
            if sh:
                print(f"  DFlash k 15 equals the stored k 15 output: {same(req['df15'], ref_k15, sh)}/{len(sh)}")
            verdict = "LOSSLESS here" if k == n else "near-lossless here" if k >= 0.98 * n else "NOT lossless here"
            print(f"  -> k 15 is {verdict} (cache {cache})")
        if cell in ("a15", "t15") and "df15" in req:
            ref_off = stored(a.repo, f"results/gh200r/gh200r_{wl}_{b}_t*", "off")
            ids = [i for i in req["df15"] if i in ref_off]
            if not ids:
                problems.append(f"{base}: no stored off arm for these prompts")
            else:
                k = same(req["df15"], ref_off, ids)
                print(f"  DFlash k 15 writes the stored off tokens: {k}/{len(ids)}  ({100 * k / len(ids):.0f}%)")
                if cell == "a15":
                    miss = sum(1 for i in ids if not (req["df15"][i].get("spec_decode_metrics") or {}).get("per_step_accepted"))
                    if miss:
                        problems.append(f"{base}: {miss} requests without per-step acceptance")
        mm = re.fullmatch(r"c(\d+)([nd])", cell)
        if mm:
            for r in rows:
                load.setdefault((wl, b, int(mm.group(1))), {})[arm_of(r)] = r
    if load:
        print("\nLoad cells: generated tokens per second against the off arm at the same concurrency")
        print(f"{'workload':10s} {'len':4s} {'conc':>4s} {'off tok/s':>9s} " + " ".join(f"{x:>6s}" for x in ("ng5", "ng11", "df4", "df7", "df15")) + "   accepted tokens per step (ng5 ng11 df4 df7 df15)")
        for (wl, b, c), arms in sorted(load.items()):
            off = arms.get("off")
            thr = lambda r: r["gen_tokens"] / r["elapsed_s"]
            cols = [f"{thr(arms[x]) / thr(off):6.2f}" if off and x in arms else "     -" for x in ("ng5", "ng11", "df4", "df7", "df15")]
            mal = [f"{arms[x]['spec'].get('mean_accepted_length', 0):.2f}" if x in arms else "-" for x in ("ng5", "ng11", "df4", "df7", "df15")]
            offs = f"{thr(off):9.1f}" if off else "        -"
            print(f"{wl:10s} {b:4s} {c:4d} {offs} " + " ".join(cols) + "   " + " ".join(mal))
            if not off:
                problems.append(f"{wl} {b} c{c}: no off arm yet (the n half), ratios not available")
    print()
    if problems:
        print(f"{len(problems)} PROBLEM(S):")
        for p in problems:
            print("  " + p)
        sys.exit(1)
    print("no problems found.")


if __name__ == "__main__":
    main()
