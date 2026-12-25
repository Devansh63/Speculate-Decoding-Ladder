#!/usr/bin/env python3
"""Offline test of build_dtai7_workloads.py: builds every group into a
temporary directory and checks the properties the analysis relies on.

    QWEN_TOK=<dir with the Qwen3-8B tokenizer.json> python3 code/test_build_dtai7.py
    QWEN_TOK=... HOTPOT=<parquet or rows .json> python3 code/test_build_dtai7.py   # no network

Without HOTPOT it reads HotpotQA as the builder would (the parquet file from
Hugging Face if pyarrow imports, else the dataset viewer API). The LongBench
families are built from small stand-ins made here (random words), so those
checks are about the code paths, not the real files. Skips (exit 0) without a
tokenizer.

Ladder checks, on 8 questions (the first 8 of the 52 the full build picks):
  - all 48 files, the same ids in the same order in each
  - every prompt within 2 tokens of its bucket, and its recorded token count
    is what the tokenizer gives now
  - the two gold paragraphs are the same text in every prompt of a question
  - at depth end, the filler of a shorter prompt is a prefix of a longer
    one's, and the tokens after the gold block do not change with length
  - at depth start, the gold block starts at the same token everywhere
  - the recorded gold offsets point at the gold block
And on the full ladder, where dtai7_ladder.sha256 is next to this file and a
full build's directory is given as FULL_D7: every file's sha256 matches.
"""
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def standins(tmp):
    rng = random.Random(1)
    words = ("the of and to in a is that for it as was with be by on not this are or from at which but have an "
             "they you were there one all we their can has more when will if no out so said what up its about").split()

    def text(n):
        return " ".join(rng.choice(words) for _ in range(n))
    doms = ["Single-Document QA", "Multi-Document QA", "Long In-context Learning",
            "Long-dialogue History Understanding", "Code Repository Understanding", "Long Structured Data Understanding"]
    v2 = [{"_id": f"v2_{i:04d}", "domain": doms[i % 6], "sub_domain": "x", "question": "Which?", "choice_A": "a",
           "choice_B": "b", "choice_C": "c", "choice_D": "d",
           "context": (("def f%d():\n    return %d\n" % (i, i)) * 3000) if doms[i % 6].startswith("Code")
           else text(rng.choice([3000, 12000, 30000]))} for i in range(420)]
    json.dump(v2, open(os.path.join(tmp, "v2.json"), "w"))
    z = zipfile.ZipFile(os.path.join(tmp, "lb.zip"), "w")
    for ds, n, lens in (("qmsum", 60, [3000, 9000, 14000]), ("multi_news", 60, [1500, 3500])):
        z.writestr(f"data/{ds}.jsonl", "\n".join(json.dumps({"_id": f"{ds}{i}", "input": "What was decided?",
                   "context": text(rng.choice(lens)), "language": "en"}) for i in range(n)))
    z.close()


def main():
    tokdir = os.environ.get("QWEN_TOK", "")
    if not os.path.isfile(os.path.join(tokdir, "tokenizer.json")):
        print("skip: set QWEN_TOK to a directory with the Qwen3-8B tokenizer")
        return
    import build_dtai7_workloads as B
    import build_router_workloads as R
    fails = []

    def check(name, ok, detail=""):
        print(("  ok    " if ok else "  FAIL  ") + name + ("" if ok else f"   [{detail}]"))
        if not ok:
            fails.append(name)

    tmp = tempfile.mkdtemp(prefix="d7build.")
    try:
        standins(tmp)
        out = os.path.join(tmp, "d7")
        cmd = [sys.executable, os.path.join(HERE, "build_dtai7_workloads.py"), "--tokenizer", tokdir, "--out", out,
               "--rows", "8", "--min-rows", "3", "--zip", os.path.join(tmp, "lb.zip"), "--v2", os.path.join(tmp, "v2.json"),
               "--cache", os.environ.get("HOTPOT_CACHE", os.path.join(tmp, "cache"))]
        if os.environ.get("HOTPOT"):
            cmd += ["--hotpot", os.environ["HOTPOT"]]
        p = subprocess.run(cmd, capture_output=True, text=True)
        check("the builder runs", p.returncode == 0, (p.stdout + p.stderr)[-1500:])
        if p.returncode:
            return
        tok = R.Tok(tokdir)

        def load(wl, b):
            return [json.loads(x) for x in open(os.path.join(out, wl, b + ".jsonl"))]
        files = [(f"lad_{i}_{d}", b) for i in B.INSTRUCTIONS for d in ("end", "start") for b in B.LADDER_BUCKETS]
        files += [(f"lad_{i}_mid", b) for i in B.INSTRUCTIONS for b in B.MID_BUCKETS]
        have = [f for f in files if os.path.isfile(os.path.join(out, f[0], f[1] + ".jsonl"))]
        check("all 48 ladder files written", len(have) == 48 == len(files), f"{len(have)} of {len(files)}")
        ref = [r["_id"] for r in load("lad_explain_end", "2K")]
        check("8 rows each, the same ids in the same order", len(ref) == 8 and all(
            [r["_id"] for r in load(*f)] == ref for f in have))
        off = []
        for wl, b in have:
            for r in load(wl, b):
                n = tok.n(r["context"])
                if abs(r["prompt_tokens"] - B.LADDER_BUCKETS[b]) > 2 or n != r["prompt_tokens"]:
                    off.append((wl, b, r["_id"], r["prompt_tokens"], n))
        check("every prompt within 2 tokens of its bucket, and recounted exactly", not off, off[:3])
        start1 = load("lad_explain_start", "1K")
        gold = {}
        for r in start1:
            body = r["context"][len("The following are passages.\n\n"):]
            parts = body.split("\n\nTitle: ")
            gold[r["_id"]] = parts[0] + "\n\nTitle: " + parts[1]
        miss = [(wl, b, r["_id"]) for wl, b in have for r in load(wl, b) if gold[r["_id"]] not in r["context"]]
        check("the gold paragraphs are the same text in every prompt", not miss, miss[:3])
        bad_off = []
        for wl, b in have:
            for r in load(wl, b):
                a = r["context"].index(gold[r["_id"]])
                if abs(tok.n(r["context"][:a]) - r["gold_start_tok"]) > 0 or r["tail_after_gold_tok"] != r["prompt_tokens"] - r["gold_end_tok"]:
                    bad_off.append((wl, b, r["_id"]))
        check("recorded gold offsets point at the gold block", not bad_off, bad_off[:3])
        for instr in B.INSTRUCTIONS:
            bs = list(B.LADDER_BUCKETS)
            rows = {b: load(f"lad_{instr}_end", b) for b in bs}
            tails = {i: {rows[b][i]["tail_after_gold_tok"] for b in bs} for i in range(8)}
            check(f"{instr}, depth end: the tail after the gold block is the same at every length",
                  all(len(v) == 1 for v in tails.values()), tails)
            nest = 0
            for i in range(8):
                g = gold[ref[i]]
                fills = [rows[b][i]["context"][len("The following are passages.\n\n"):].split(g)[0] for b in bs]
                nest += all(fills[k + 1].startswith(fills[k][:-20]) for k in range(len(fills) - 1))
            check(f"{instr}, depth end: shorter filler is a prefix of longer filler", nest == 8, f"{nest} of 8")
            srows = {b: load(f"lad_{instr}_start", b) for b in bs}
            check(f"{instr}, depth start: the gold block starts at the same token everywhere",
                  all(len({srows[b][i]["gold_start_tok"] for b in bs}) == 1 for i in range(8)))
        # families, extensions and the cost grid from the stand-ins
        lb2 = os.path.join(out, "fam_lb2dial", "8K.jsonl")
        check("an LB2 family file, natural cut, its domain recorded", os.path.isfile(lb2) and all(
            json.loads(x)["domain"] == "Long-dialogue History Understanding" and json.loads(x)["construction"] == "natural"
            for x in open(lb2)))
        qm = os.path.join(out, "fam_qmsum", "4K.jsonl")
        check("qmsum at 4K within 2 tokens of the bucket", os.path.isfile(qm) and all(
            abs(json.loads(x)["prompt_tokens"] - 4096) <= 2 for x in open(qm)))
        check("multi_news at 8K not written (too few long documents)",
              not os.path.isfile(os.path.join(out, "fam_mnews", "8K.jsonl")))
        check("ext and cg files carry their workload and bucket", all(
            json.loads(open(os.path.join(out, wl, b + ".jsonl")).readline())["workload"] == wl and
            json.loads(open(os.path.join(out, wl, b + ".jsonl")).readline())["bucket"] == b
            for wl, b in (("ext_qa", "24K"), ("ext_summ", "4K"), ("ext_code", "24K"), ("cg", "32K"))))
        check("cg holds 130 rows", sum(1 for _ in open(os.path.join(out, "cg", "8K.jsonl"))) == 130)
        man = json.load(open(os.path.join(out, "manifest.json")))
        check("the manifest records HotpotQA's sha256 and every file", "sha256" in man["sources"].get("hotpotqa", {})
              and len(man["files"]) >= 48)
        full = os.environ.get("FULL_D7")
        sums = os.path.join(HERE, "dtai7_ladder.sha256")
        if full and os.path.isfile(sums):
            p = subprocess.run(["sha256sum", "-c", "--quiet", sums], cwd=full, capture_output=True, text=True)
            check("the full ladder in FULL_D7 matches dtai7_ladder.sha256", p.returncode == 0, p.stdout[-500:])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("\nall passed" if not fails else f"\n{len(fails)} failed")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
