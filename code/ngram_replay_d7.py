#!/usr/bin/env python3
"""The exact n-gram replay of ngram_replay.py, run over the dtai7 cells, so
every dtai7 prompt gets n-gram's accepted length at every answer position and
the prompt features, the same as dtai3's prompts. CPU only; a new file:
ngram_replay.py is unchanged and its functions are imported, so the proposer
and the features are one piece of code.

Run on DeltaAI, from the repo root, with the venv's python (it has the
tokenizer library):

    $LADDER_VENV/bin/python3 code/ngram_replay_d7.py

It reads the dtai7 result directories ($LADDER_ROOT/results/gh200d7_*), the
workload files each one names (data/dtai7 or data/router, from the cell's
setup.jsonl), and the Qwen3-8B tokenizer. For every workload file with a
greedy batch-1 off arm (the t cell, else the l cell) it rebuilds the prompts,
checks each one's token count against the recorded one (and stops if any
differs), replays n-gram over the off arm's answer, and checks the replay
against the measured n-gram k 7 arm of the same file's a cell, step by step.
It writes numbers only, never token ids or text, under
results/gh200d7_replay/:

    ngram_accept.json.gz   "<workload>|<bucket>|<id>" -> {"n7": [...], "n11": [...]}
                           (entry p: tokens accepted if an n-gram step started at
                           answer position p; n7 = min(n11, 7))
    prompt_features.csv    ngram_replay.py's features, one row per prompt
    prompt_meta.csv        workload, bucket, id, domain, construction of every
                           replayed prompt, and of every row of dtai3's qa and
                           ragquote files (their LongBench-v2 domain), so a
                           router held out on a fam_lb2 family can drop dtai3
                           rows from the same domain
    replay_validation.csv  per file: prompts rebuilt, lengths matched, and how
                           many prompts' measured k 7 steps the replay reproduces

Exits 1 if under 99% of the checked prompts reproduce, as ngram_replay.py does.
"""
import argparse
import csv
import gzip
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import dtai7_io as io  # noqa: E402
import ngram_replay as NR  # noqa: E402


def reference(group):
    """The greedy batch-1 off arm of a file: the t cell's, else the l cell's."""
    for kind in ("t", "l"):
        for c in group:
            if c.kind != kind:
                continue
            r = c.arms().get("off")
            if r and (r.get("temperature") or 0) == 0 and r.get("max_num_seqs") == 1:
                reqs = c.requests(r)
                if reqs:
                    return c, r, {q["id"]: q for q in reqs}
    return None


def measured_ng7(group):
    out = {}
    for c in group:
        if c.kind == "a" and "ng7" in c.arms():
            for q in c.requests(c.arms()["ng7"]) or []:
                out[q["id"]] = q
    return out


def main():
    root = os.environ.get("LADDER_ROOT", "")
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(root, "results") if root else "results/gh200d7")
    ap.add_argument("--d7", default=os.environ.get("LADDER_D7") or os.path.join(root, "data", "dtai7"))
    ap.add_argument("--router", default=os.environ.get("LADDER_ROUTER") or os.path.join(root, "data", "router"))
    ap.add_argument("--tokenizer", default=os.path.join(os.environ.get("LADDER_HF", ""), NR.SNAPSHOT))
    ap.add_argument("--out", default="results/gh200d7_replay")
    ap.add_argument("--only", default="", help="comma separated workload/bucket, e.g. lad_explain_end/8K")
    a = ap.parse_args()
    cs = io.cells(a.results)
    if not cs:
        sys.exit(f"no gh200d7_* directories under {a.results}")
    groups = {}
    for c in cs:
        groups.setdefault((c.src, c.wl, c.bucket), []).append(c)
    only = {tuple(x.split("/")) for x in a.only.split(",") if x}
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer, trust_remote_code=True)
    if not getattr(tok, "chat_template", None):
        sys.exit(f"the tokenizer at {a.tokenizer} has no chat template")
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    accept, feats, val, bad = {}, [], [], 0
    meta = []
    for (src, wl, b), group in sorted(groups.items()):
        if only and (wl, b) not in only:
            continue
        ref = reference(group)
        if not ref:
            continue
        rc, row, off = ref
        f = os.path.join(a.d7 if src == "d7" else a.router, wl, b + ".jsonl")
        v = {"src": src, "workload": wl, "bucket": b, "reference_cell": rc.cell, "prompts": 0,
             "prompt_tokens_match": 0, "ng7_checked": 0, "ng7_match": 0, "ng7_end_only": 0,
             "ng7_mismatch": 0, "ng7_first_mismatch": ""}
        if not os.path.isfile(f):
            v["note"] = "workload file missing"; val.append(v); bad += 1
            print(f"{wl}/{b}: MISSING {f}"); continue
        prompts = NR.read_rows(f, row["limit"])
        info = {}
        for line in open(f, encoding="utf-8"):
            if line.strip():
                d = json.loads(line)
                info[d.get("_id")] = d
        if [i for i, _ in prompts] != [q for q in off]:
            v["note"] = "ids differ from the stored run"; val.append(v); bad += 1
            print(f"{wl}/{b}: the file's first {row['limit']} ids are not the stored run's"); continue
        lo, hi = row.get("prompt_lookup_min", 3), row.get("prompt_lookup_max", 5)
        meas = measured_ng7(group)
        for rid, msgs in prompts:
            text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            ids = list(tok(text, add_special_tokens=False)["input_ids"])
            q = off[rid]
            v["prompts"] += 1
            if len(ids) != q["prompt_tokens"]:
                bad += 1
                if bad <= 5:
                    print(f"  {wl}/{b} {rid}: rebuilt {len(ids)} tokens, recorded {q['prompt_tokens']}")
                continue
            v["prompt_tokens_match"] += 1
            ans = q["token_ids"]
            acc = NR.accepted_lengths(ids, ans, lo, hi)
            accept[f"{wl}|{b}|{rid}"] = {"n7": [min(x, 7) for x in acc], "n11": acc}
            m = meas.get(rid)
            rec = io.steps_acc(m) if m else None
            if rec:
                rt = m["token_ids"]
                upto = next((j for j in range(min(len(rt), len(ans))) if rt[j] != ans[j]), min(len(rt), len(ans)))
                res, step = NR.validate(acc, rec, len(ans), 7, upto)
                v["ng7_checked"] += 1
                v[{"match": "ng7_match", "end": "ng7_end_only", "mismatch": "ng7_mismatch"}[res]] += 1
                if res == "mismatch" and not v["ng7_first_mismatch"]:
                    v["ng7_first_mismatch"] = f"{rid} step {step}"
            last = msgs[-1].get("content", "") if isinstance(msgs[-1].get("content", ""), str) else ""
            last_ids = list(tok(last, add_special_tokens=False)["input_ids"]) if last else []
            fr = {"workload": wl, "length": b, "id": rid, "turns": len(msgs)}
            fr.update(NR.token_features(ids, last_ids))
            fr.update(NR.text_features(text, last))
            feats.append(fr)
            d = info.get(rid, {})
            meta.append({"set": "dtai7", "workload": wl, "length": b, "id": rid, "domain": d.get("domain", ""),
                         "construction": d.get("construction", ""), "base_id": d.get("base_id", "")})
        val.append(v)
        print(f"{wl}/{b}: {v['prompt_tokens_match']}/{v['prompts']} prompt lengths match; n-gram k 7 "
              f"{v['ng7_match']}+{v['ng7_end_only']} end-only of {v['ng7_checked']} reproduce   [{time.time() - t0:.0f} s]",
              flush=True)
    keys = []
    for v in val:
        keys += [k for k in v if k not in keys]
    with open(os.path.join(a.out, "replay_validation.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(val)
    if bad:
        print(f"STOP: {bad} prompt(s) or file(s) do not match the stored run. Only replay_validation.csv was written.")
        sys.exit(1)
    if not accept:
        sys.exit("nothing to replay: no greedy batch-1 off arm in any dtai7 cell")
    with gzip.open(os.path.join(a.out, "ngram_accept.json.gz"), "wt") as fh:
        json.dump(accept, fh, separators=(",", ":"))
    for wl in ("qa", "ragquote"):           # dtai3's LongBench-v2 rows: their domains
        dd = os.path.join(a.router, wl)
        if not os.path.isdir(dd):
            continue
        for fn in sorted(os.listdir(dd)):
            if fn.endswith(".jsonl"):
                for line in open(os.path.join(dd, fn), encoding="utf-8"):
                    if line.strip():
                        d = json.loads(line)
                        meta.append({"set": "dtai3", "workload": wl, "length": fn[:-6], "id": d.get("_id", ""),
                                     "domain": d.get("domain", ""), "construction": d.get("construction", ""),
                                     "base_id": d.get("base_id", "")})
    with open(os.path.join(a.out, "prompt_meta.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["set", "workload", "length", "id", "domain", "construction", "base_id"])
        w.writeheader()
        w.writerows(meta)
    with open(os.path.join(a.out, "prompt_features.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(feats[0].keys()))
        w.writeheader()
        w.writerows(feats)
    c = sum(v["ng7_checked"] for v in val)
    g = sum(v["ng7_match"] + v["ng7_end_only"] for v in val)
    print(f"wrote {a.out}: {len(accept)} prompts; measured n-gram k 7 steps reproduced on {g} of {c} prompts")
    if c and g / c < 0.99:
        print("VALIDATION FAILED: under 99% reproduce. Read replay_validation.csv before using the output.")
        sys.exit(1)
    print("validation passed." if c else "no measured n-gram k 7 arm to validate against (nothing checked).")


if __name__ == "__main__":
    main()
