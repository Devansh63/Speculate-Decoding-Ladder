#!/usr/bin/env python3
"""Build the two tables every script in this folder reads.

Run from the repo root (about a minute; reads results/gh200r):

    python3 analysis/offline-router/load_batch1.py

What it computes, from dtai3's batch-1, thinking-off cells only (the smoke
piece and the thinking cells are left out):

  analysis/offline-router/batch1_prompts.csv   one row per prompt:
      workload, length, id, source document, request type (the builder's
      variant label, where an id carries one), templated prompt tokens, and
      for the off arm and each of n-gram k 5, k 11, DFlash k 7, k 15 (timing
      cells): decode seconds, prefill seconds, generated tokens, whether the
      arm wrote the off arm's tokens, and the first position where it did not.
      Also three signals from the first 32 answer tokens, for the probe
      router: n-gram k 11 accepted tokens per step, the target's mean
      log-probability and mean top-two gap.

  analysis/offline-router/cache/steps.json.gz   (not committed) per prompt:
      per-step accepted counts for each arm (acceptance cells), the off
      arm's per-position chosen log-probability and top-two gap (logprob
      cells), and the timings above. window_sim.py reads it.

Source document: the id with its builder prefix and variant removed, so one
document cut to several lengths, or put under several instructions, is one
document everywhere (folds and the bootstrap split on it).
"""
import csv
import glob
import gzip
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ARMS = ["ng5", "ng11", "df7", "df15"]
NAME = re.compile(r"gh200r_(.+)_(nat|2K|8K|16K|32K)_([A-Za-z0-9]+)_p([A-Za-z0-9]+)$")


def arm_of(r):
    return "off" if r["rung"] == "off" else ("ng" if r["rung"].startswith("ngram") else "df") + str(r["k"])


def source_doc(i):
    s = re.sub(r":ai:.*$", "", i)
    s = re.sub(r":twin$", "", s)
    p = s.split(":")
    if p[0].startswith("swe"):
        return "swe:" + p[1]
    if p[0] in ("sb", "wc", "wc1", "ic"):
        return s
    return p[0] if len(p) == 1 else p[1]


def request_type(i):
    """The builder's variant label, if the id ends in one (RAG-quote, synth, AI code edits)."""
    p = i.split(":")
    last = p[-1]
    if len(p) > 2 and not re.fullmatch(r"[0-9a-f]{16,}", last) and not last.isdigit() and last != "twin":
        return last
    return "-"


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "results/gh200r"
    P = {}      # (wl, b, id) -> record
    for d in sorted(glob.glob(os.path.join(root, "gh200r_*"))):
        m = NAME.match(os.path.basename(d))
        if not m:
            continue
        wl, b, cell, piece = m.groups()
        if piece == "smoke" or "T" in cell or cell.startswith("c"):
            continue
        kind = "t" if cell in ("t", "t0", "t1", "t2", "tn") else "a" if cell in ("a", "a1", "a2") else "l" if cell == "l" else None
        if kind is None:
            continue
        for line in open(os.path.join(d, "results.jsonl")):
            r = json.loads(line)
            arm = arm_of(r)
            with gzip.open(os.path.join(d, r["perreq"] + ".gz"), "rt") as f:
                reqs = json.load(f)
            for q in reqs:
                rec = P.setdefault((wl, b, q["id"]), {"t": {}, "a": {}})
                t = q.get("timing", {})
                if kind == "t":
                    rec["t"][arm] = {"decode_s": t.get("decode_s"), "prefill_s": t.get("prefill_s"),
                                     "gen": q["gen_tokens"], "tok": q["token_ids"],
                                     "finish": q.get("finish_reason")}
                    if arm == "off":
                        rec["prompt_tokens"] = q["prompt_tokens"]
                elif kind == "a":
                    sm = q.get("spec_decode_metrics") or {}
                    rec["a"][arm] = {"acc": sm.get("per_step_accepted"), "decode_s": t.get("decode_s"),
                                     "gen": q["gen_tokens"]}
                else:
                    lp = q.get("logprobs") or {}
                    rec["lp"] = [x if x is not None else 0.0 for x in lp.get("chosen", [])]
                    rec["gap"] = [round(x[0] - x[1], 4) if len(x) > 1 else 9.0 for x in lp.get("top_lps", [])]
    rows, steps = [], {}
    for (wl, b, i), rec in sorted(P.items()):
        t = rec["t"]
        if "off" not in t or any(a not in t for a in ARMS):
            continue
        off = t["off"]
        row = {"workload": wl, "length": b, "id": i, "doc": source_doc(i), "request_type": request_type(i),
               "prompt_tokens": rec["prompt_tokens"], "off_decode_s": off["decode_s"],
               "off_prefill_s": off["prefill_s"], "off_gen": off["gen"],
               "off_hit_cap": int(off["finish"] == "length")}
        st = {"n": off["gen"], "off_decode_s": off["decode_s"], "arms": {}, "lp": rec.get("lp"), "gap": rec.get("gap")}
        for a in ARMS:
            x = t[a]
            n = min(len(x["tok"]), len(off["tok"]))
            fd = next((j for j in range(n) if x["tok"][j] != off["tok"][j]), None)
            if fd is None and len(x["tok"]) != len(off["tok"]):
                fd = n
            row.update({f"{a}_decode_s": x["decode_s"], f"{a}_prefill_s": x["prefill_s"], f"{a}_gen": x["gen"],
                        f"{a}_same": int(fd is None), f"{a}_first_diff": "" if fd is None else fd})
            ac = rec["a"].get(a)
            if ac and ac["acc"]:
                st["arms"][a] = {"acc": ac["acc"], "decode_s": ac["decode_s"], "gen": ac["gen"], "first_diff": fd}
        # first-32-token signals for the probe router
        ng = st["arms"].get("ng11")
        acc32 = ""
        if ng:
            c = s = 0
            for v in ng["acc"]:
                if c >= 32:
                    break
                c += v + 1; s += 1
            acc32 = round(c / s, 4) if s else ""
        lp, gap = rec.get("lp") or [], rec.get("gap") or []
        row["probe_ng11_tokens_per_step"] = acc32
        row["probe_logprob"] = round(sum(lp[:32]) / len(lp[:32]), 4) if lp else ""
        row["probe_gap"] = round(sum(gap[:32]) / len(gap[:32]), 4) if gap else ""
        rows.append(row)
        steps[f"{wl}|{b}|{i}"] = st
    out = os.path.join(HERE, "batch1_prompts.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    os.makedirs(os.path.join(HERE, "cache"), exist_ok=True)
    with gzip.open(os.path.join(HERE, "cache", "steps.json.gz"), "wt") as f:
        json.dump(steps, f)
    docs = len({r["doc"] for r in rows})
    print(f"{len(rows)} prompts, {docs} source documents, {len({(r['workload'], r['length']) for r in rows})} workload-length files -> {out}")


if __name__ == "__main__":
    main()
