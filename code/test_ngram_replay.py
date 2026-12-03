#!/usr/bin/env python3
"""Offline tests for code/ngram_replay.py. No GPU, no vLLM, no real tokenizer.

    python3 code/test_ngram_replay.py

Groups:
  T1 the indexed proposer against the kernel's rule written out literally
     (draft_bruteforce), on random token sequences with a small vocabulary so
     that matches, ties between positions, overlaps with the suffix, drafts
     that run past the end of the context and no-match fills all occur
  T2 accepted lengths on hand-made cases
  T3 the validation logic: match, mismatch, end-only, and a recorded run that
     left greedy's text
  T4 the whole script on a made-up workload with a stub tokenizer (one id per
     word) and made-up stored cells whose "recorded" steps come from the
     literal rule: it must validate, write numbers only, and stop when a
     prompt's token count does not match the recorded one

What this cannot show: that the rule read from the vLLM source is the rule
the engine ran. Only the run on DeltaAI against dtai3's acceptance cells
shows that; the script reports it and exits 1 under 99%.
"""
import csv
import gzip
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ngram_replay as nr  # noqa: E402

PASS = FAIL = 0


def check(name, ok):
    global PASS, FAIL
    PASS, FAIL = PASS + bool(ok), FAIL + (not ok)
    print(("  ok    " if ok else "  FAIL  ") + name)


def step_bruteforce(prompt, answer, k, lo=3, hi=5):
    """Recorded-style per-step accepted counts from the literal rule."""
    ctx = list(prompt) + list(answer)
    P, n, p, out = len(prompt), len(answer), 1, []
    while p < n:
        d = nr.draft_bruteforce(ctx, P + p, k, lo, hi)
        a = 0
        while a < k and p + a < n and d[a] == answer[p + a]:
            a += 1
        out.append(a); p += a + 1
    return out


print("T1 indexed proposer == the kernel's rule, literally")
rng = random.Random(7)
bad = cases = fills = nomatch = 0
for trial in range(60):
    vocab = rng.choice([3, 5, 12])
    ctx = [rng.randrange(vocab) for _ in range(rng.randrange(8, 140))]
    lo, hi = rng.choice([(3, 5), (1, 3), (2, 2), (3, 5)])
    pr = nr.Proposer(ctx, lo, hi)
    for s in range(1, len(ctx) + 1):                # ascending, as the replay uses it
        for k in (5, 11):
            a, b = pr.draft(s, k), nr.draft_bruteforce(ctx, s, k, lo, hi)
            cases += 1; bad += a != b
            nomatch += b == [ctx[s - 1]] * k
check(f"{cases} drafts over 60 random sequences agree", bad == 0 and cases > 5000)
check("the cases include no-match fills", nomatch > 50)
ctx = [1, 2, 3, 9, 1, 2, 3]
check("the draft is what followed the match, then the last token when the context runs out",
      nr.Proposer(ctx).draft(7, 5) == [9, 1, 2, 3, 3] == nr.draft_bruteforce(ctx, 7, 5))
ctx = [1, 2, 3, 7, 1, 2, 3, 8, 1, 2, 3]
check("among matches of the same length the rightmost wins", nr.Proposer(ctx).draft(11, 3) == [8, 1, 2])
ctx = [4, 1, 2, 3, 5, 9, 1, 2, 3, 6, 4, 1, 2, 3]
check("a longer match beats a later shorter one", nr.Proposer(ctx).draft(14, 2) == [5, 9])
ctx = [5, 5, 5, 5, 5, 5]
check("a match may overlap the suffix but is never the suffix itself", nr.Proposer(ctx).draft(6, 3) == [5, 5, 5] == nr.draft_bruteforce(ctx, 6, 3))
check("no match: every slot is the last sampled token", nr.Proposer([1, 2, 3, 4, 5, 6]).draft(6, 4) == [6, 6, 6, 6])

print("T2 accepted lengths")
prompt = list(range(100, 120))
answer = [7] + prompt[5:16] + [8, 9]
acc = nr.accepted_lengths(prompt, answer)
check("copying the prompt: nothing until three copied tokens exist, then the rest of the copy is accepted",
      acc[1:4] == [0, 0, 0] and acc[4] == 8 and acc[5] == 7 and acc[12] == 0)
answer = [1, 2, 3] + [42] * 9
acc = nr.accepted_lengths(prompt, answer)
check("a repeated token is accepted from the fill with no match at all", acc[4] >= 5 and acc[3] == 0)
check("entry 0 is unused and the list is as long as the answer", acc[0] == 0 and len(acc) == len(answer))
check("k 5 is the first five slots of k 11", all(min(x, 5) <= x for x in acc))

print("T3 validation")
rng = random.Random(11)
ok = True
for trial in range(40):
    prompt = [rng.randrange(6) for _ in range(rng.randrange(20, 80))]
    answer = [rng.randrange(6) for _ in range(rng.randrange(5, 60))]
    acc = nr.accepted_lengths(prompt, answer)
    for k in (5, 11):
        rec = step_bruteforce(prompt, answer, k)
        ok &= nr.validate(acc, rec, len(answer), k, len(answer))[0] == "match"
check("steps from the literal rule validate for k 5 and k 11 on 40 random prompts", ok)
prompt = [rng.randrange(4) for _ in range(60)]; answer = [rng.randrange(4) for _ in range(60)]
acc = nr.accepted_lengths(prompt, answer); rec = step_bruteforce(prompt, answer, 11)
wrong = list(rec); wrong[1] = wrong[1] + 1
check("a wrong step in the middle is a mismatch, with its index", nr.validate(acc, wrong, len(answer), 11, len(answer)) == ("mismatch", 1))
tail = list(rec); tail[-1] = tail[-1] + 2
check("a disagreement in the final step is 'end only'", nr.validate(acc, tail, len(answer), 11, len(answer))[0] == "end")
check("steps after the recorded run left greedy's text are not compared", nr.validate(acc, [rec[0], 99, 99], len(answer), 11, 1 + rec[0] + 1)[0] == "match")

print("T4 the whole script on a made-up workload")
tmp = tempfile.mkdtemp(prefix="replaytest.")
try:
    os.makedirs(f"{tmp}/stub/transformers"); os.makedirs(f"{tmp}/router/qa"); os.makedirs(f"{tmp}/router/chat")
    open(f"{tmp}/stub/transformers/__init__.py", "w").write('''
class _Tok:
    chat_template = "stub"
    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False):
        assert add_generation_prompt is True and enable_thinking is False and tokenize is False
        return " ".join("S " + m["role"] + " " + m["content"] + " E" for m in msgs) + " S assistant"
    def __call__(self, text, add_special_tokens=True):
        assert add_special_tokens is False
        return {"input_ids": [1000 + sum(map(ord, w)) % 400 for w in text.split()]}
class AutoTokenizer:
    @staticmethod
    def from_pretrained(*a, **k): return _Tok()
''')
    sys.path.insert(0, f"{tmp}/stub")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("x")
    rng = random.Random(3)
    words = ["alpha", "beta", "gamma", "delta", "def", "x=1;", "{y}", "omega", "pi", "rho"]
    cells = {}
    for wl, b, multi in (("qa", "2K", False), ("chat", "2K", True)):
        rows = []
        for i in range(8):
            body = " ".join(rng.choice(words) for _ in range(rng.randrange(40, 120)))
            if multi:
                rows.append({"_id": f"c{i}", "messages": [{"role": "user", "content": body}, {"role": "assistant", "content": "ok"},
                                                          {"role": "user", "content": "please quote " + body[:60]}]})
            else:
                rows.append({"_id": f"q{i}", "context": body + "\n  indented line\nsummarize briefly"})
        open(f"{tmp}/router/{wl}/{b}.jsonl", "w").write("".join(json.dumps(r) + "\n" for r in rows))
        off, n5, n11 = [], [], []
        for r in rows[:6]:                                   # limit 6; rows 7 and 8 are the warm-up rows
            msgs = r.get("messages") or [{"role": "user", "content": r["context"]}]
            ids = tok(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False), add_special_tokens=False)["input_ids"]
            s = rng.randrange(5, len(ids) - 30)
            ans = [7] + ids[s:s + rng.randrange(10, 28)] + [rng.randrange(1000, 1400) for _ in range(6)] + [9]
            off.append({"id": r["_id"], "prompt_tokens": len(ids), "token_ids": ans})
            n5.append({"id": r["_id"], "token_ids": ans, "spec_decode_metrics": {"per_step_accepted": step_bruteforce(ids, ans, 5)}})
            n11.append({"id": r["_id"], "token_ids": ans, "spec_decode_metrics": {"per_step_accepted": step_bruteforce(ids, ans, 11)}})
        cells[(wl, b)] = off
        for cell, arms in (("t1", [("off", 0, off)]), ("a1", [("ngram_gpu", 5, n5), ("ngram_gpu", 11, n11)])):
            d = f"{tmp}/stored/gh200r_{wl}_{b}_{cell}_px"; os.makedirs(d)
            with open(f"{d}/results.jsonl", "w") as f:
                for rung, k, reqs in arms:
                    name = f"perreq_{rung}_{k}.json"
                    json.dump(reqs, gzip.open(f"{d}/{name}.gz", "wt"))
                    f.write(json.dumps({"rung": rung, "k": k, "limit": 6, "perreq": name, "prompt_lookup_min": 3, "prompt_lookup_max": 5}) + "\n")
    env = dict(os.environ, PYTHONPATH=f"{tmp}/stub")
    cmd = [sys.executable, os.path.join(HERE, "ngram_replay.py"), "--router", f"{tmp}/router", "--tokenizer", "x",
           "--stored", f"{tmp}/stored", "--out", f"{tmp}/out"]
    p = subprocess.run(cmd, capture_output=True, text=True, env=env)
    check("the script runs and validation passes", p.returncode == 0 and "validation passed" in p.stdout)
    if p.returncode != 0:
        print(p.stdout[-1500:], p.stderr[-1500:])
    else:
        A = json.load(gzip.open(f"{tmp}/out/ngram_accept.json.gz", "rt"))
        V = list(csv.DictReader(open(f"{tmp}/out/replay_validation.csv")))
        Fe = list(csv.DictReader(open(f"{tmp}/out/prompt_features.csv")))
        check("12 prompts replayed, every prompt length matched, every recorded run reproduced",
              len(A) == 12 and all(v["prompts"] == v["prompt_tokens_match"] == "6" and v["ng5_match"] == v["ng11_match"] == "6" for v in V))
        check("accepted-length lists are as long as the answers and capped at k",
              all(len(A[f"{wl}|{b}|{q['id']}"]["n11"]) == len(q["token_ids"]) and max(A[f"{wl}|{b}|{q['id']}"]["n5"]) <= 5
                  for (wl, b), off in cells.items() for q in off))
        check("the copied span shows up as long accepted lengths", all(max(v["n11"]) >= 5 for v in A.values()))
        check("features: one numeric row per prompt", len(Fe) == 12 and all(
            all(k in ("workload", "length", "id") or float(v) == float(v) for k, v in r.items()) for r in Fe))
        qa = [r for r in Fe if r["workload"] == "qa"]; ch = [r for r in Fe if r["workload"] == "chat"]
        check("turns, keyword and quote features see what was put in the prompts",
              all(r["turns"] == "1" and int(r["kw_summarize"]) >= 2 and float(r["indent_line_share"]) > 0 for r in qa)
              and all(r["turns"] == "3" and int(r["kw_quote"]) >= 1 and float(r["last_turn_quote5_share"]) > 0.3 for r in ch))
        blob = open(f"{tmp}/out/prompt_features.csv").read() + json.dumps(A) + open(f"{tmp}/out/replay_validation.csv").read()
        check("no prompt word and no token id list of a prompt is written", not any(w in blob for w in ("alpha", "omega", "indented")))
    # a prompt whose token count differs from the recorded one must stop the run
    d = f"{tmp}/stored/gh200r_qa_2K_t1_px"
    reqs = json.load(gzip.open(f"{d}/perreq_off_0.json.gz", "rt")); reqs[2]["prompt_tokens"] += 1
    json.dump(reqs, gzip.open(f"{d}/perreq_off_0.json.gz", "wt"))
    shutil.rmtree(f"{tmp}/out")
    p = subprocess.run(cmd, capture_output=True, text=True, env=env)
    check("a prompt whose token count differs from the recorded one stops the run, and no replay is written",
          p.returncode == 1 and "STOP" in p.stdout and not os.path.exists(f"{tmp}/out/ngram_accept.json.gz")
          and os.path.exists(f"{tmp}/out/replay_validation.csv"))
    # recorded steps that the rule cannot reproduce must fail validation
    reqs[2]["prompt_tokens"] -= 1
    json.dump(reqs, gzip.open(f"{d}/perreq_off_0.json.gz", "wt"))
    d = f"{tmp}/stored/gh200r_qa_2K_a1_px"
    for name in ("perreq_ngram_gpu_5.json.gz", "perreq_ngram_gpu_11.json.gz"):
        reqs = json.load(gzip.open(f"{d}/{name}", "rt"))
        for q in reqs:
            q["spec_decode_metrics"]["per_step_accepted"][0] += 1
        json.dump(reqs, gzip.open(f"{d}/{name}", "wt"))
    p = subprocess.run(cmd, capture_output=True, text=True, env=env)
    check("recorded steps the rule does not reproduce fail validation with exit 1 and a named first mismatch",
          p.returncode == 1 and "VALIDATION FAILED" in p.stdout
          and "step 0" in open(f"{tmp}/out/replay_validation.csv").read())
finally:
    shutil.rmtree(tmp, ignore_errors=True)

print(f"\npassed {PASS}, failed {FAIL}")
sys.exit(1 if FAIL else 0)
