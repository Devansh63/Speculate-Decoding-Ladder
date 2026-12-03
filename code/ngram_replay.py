#!/usr/bin/env python3
"""Exact replay of vLLM 0.33.0's GPU n-gram proposer over dtai3's batch-1
prompts, and per-prompt features computed from the prompt alone. CPU only.

Run on DeltaAI, from the repo root, with the venv's python (it has the
tokenizer library); minutes on a login node:

    $LADDER_VENV/bin/python3 code/ngram_replay.py

It reads: the workload files under $LADDER_ROOT/data/router (LADDER_ROUTER
overrides), the Qwen3-8B tokenizer under $LADDER_HF, and dtai3's stored
cells in results/gh200r. It writes numbers only, under results/gh200r_replay/:

    ngram_accept.json.gz     "<workload>|<length>|<id>" -> {"n5": [...], "n11": [...]}
                             entry p of a list is how many drafted tokens the
                             target would accept if an n-gram step started at
                             answer position p (entry 0 is unused: the first
                             answer token comes out of prefill)
    prompt_features.csv      one row per prompt, numeric, keyed by workload,
                             length and id
    replay_validation.csv    per file: prompts rebuilt, prompt lengths that
                             match the recorded ones, and how many prompts'
                             recorded per-step acceptance the replay reproduces

Prompt token ids decode back to the prompt text, and WildChat and SWE-agent
text must not enter the repository. This script never writes token ids or
text: only accepted lengths and counts.

What it computes, and from what.

1. The prompt, as harness v5d built it (code/run_benchmark.v5d.py,
   build_prompts with --prompt-style context and chat_inputs): the row's
   "messages", or one user message holding the row's "context"; the
   tokenizer's own chat template with add_generation_prompt=True and
   enable_thinking=False, rendered to text, then tokenized with
   add_special_tokens=False. The first <limit> rows of each file, <limit>
   and the ids taken from the stored off arm. Every rebuilt prompt's token
   count is checked against the recorded prompt_tokens, and the script STOPS
   if any differs: a different count means a different prompt.

2. The proposer, read from the v0.33.0 tag (commit 4ba787ec),
   vllm/v1/worker/gpu/spec_decode/ngram/speculator.py, which is the n-gram
   speculator on Model Runner V2 for both "ngram" and "ngram_gpu":
     - the context is every token so far, prompt and answer; its last n
       tokens are the suffix, for n from prompt_lookup_min to prompt_lookup_max;
     - a match is an earlier start position pos <= len - n - 1 whose n tokens
       equal the suffix (so at least one token follows the match; it may
       overlap the suffix but is never the suffix itself);
     - the longest n wins, and among matches of that n the rightmost
       (the kernel packs n * (L + 1) + pos + 1 and takes the maximum);
     - the draft is the k tokens after the match; a slot past the end of the
       context is filled with the last sampled token; with no match every
       slot is the last sampled token. Filled slots are verified like any
       other draft, so a run of one repeated token can be "accepted" with no
       match at all.
   The harness ran prompt_lookup_min 3 and prompt_lookup_max 5 (its
   defaults; read back from each stored row here). The k 5 draft is the
   first five slots of the k 11 draft.
   Accepted length at position p: the number of leading draft tokens equal
   to the greedy answer's tokens from p (greedy verification accepts a draft
   token exactly when it is the target's own choice). Not read from vLLM's
   rejection sampler line by line: step 3 is the test of it.

3. Validation against the acceptance cells. Starting at answer position 1
   and stepping accepted + 1 tokens at a time, the replay must reproduce
   spec_decode_metrics.per_step_accepted of the recorded n-gram k 5 and k 11
   runs, for as long as the recorded run wrote greedy's tokens. A prompt
   "matches" when every such step agrees; a disagreement only in the final
   step, whose draft runs past the end of the answer, is counted apart
   ("end only"), because what the target would have written after its stop
   token is not recorded. The script exits 1 if fewer than 99% of prompts
   match including end-only, and still writes the validation table so the
   mismatches can be read.

4. Features of the prompt alone (prompt_features.csv), each computable when
   the request arrives:
     prompt_tokens, turns, last_turn_tokens
     rep3_share, rep5_share       share of the prompt's 3- and 5-gram
                                  positions whose n-gram already occurred
                                  earlier in the prompt
     distinct_token_ratio         distinct tokens over tokens
     tail_selfdraft_tokens_per_step   the proposer run over the last 256
                                  prompt tokens as if they were being
                                  generated: tokens per step, k 11
     last_turn_quote5_share       share of the last message's 5-grams that
                                  occur earlier in the prompt
     indent_line_share, code_punct_per_kchar, code_fence_count,
     newline_per_kchar, digit_share, non_ascii_share   from the prompt text
     kw_edit, kw_quote, kw_summarize, kw_translate     counts of instruction
                                  words in the last message
   How much of the answer was copied is a label and is not here.
"""
import argparse
import csv
import glob
import gzip
import json
import os
import re
import sys
import time

NAME = re.compile(r"gh200r_(.+)_(nat|2K|8K|16K|32K)_([A-Za-z0-9]+)_p([A-Za-z0-9]+)$")
SNAPSHOT = "models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218"
K_MAX = 11


# ---------------------------------------------------------------- the proposer
class Proposer:
    """vLLM 0.33.0 NgramGPUSpeculator, one request, replayed position by position.

    ctx is the full token list (prompt + the whole greedy answer). advance(s)
    makes the index hold every n-gram start <= s - n - 1, which is what the
    kernel may match when the context is ctx[:s]."""

    def __init__(self, ctx, min_n=3, max_n=5):
        self.ctx, self.min_n, self.max_n = ctx, min_n, max_n
        self.idx = {n: {} for n in range(min_n, max_n + 1)}
        self.filled = {n: 0 for n in range(min_n, max_n + 1)}      # starts < filled[n] are indexed

    def advance(self, s):
        ctx = self.ctx
        for n in range(self.min_n, self.max_n + 1):
            upto = s - n                                           # starts 0 .. s-n-1
            lo = self.filled[n]
            if upto <= lo:
                continue
            if upto - lo > 64:                                     # bulk, at C speed; later starts overwrite earlier
                self.idx[n].update(zip(zip(*[ctx[lo + j:upto + j] for j in range(n)]), range(lo, upto)))
            else:
                d = self.idx[n]
                for pos in range(lo, upto):
                    d[tuple(ctx[pos:pos + n])] = pos
            self.filled[n] = upto

    def draft(self, s, k=K_MAX):
        """The k draft tokens proposed when the context is ctx[:s]."""
        ctx = self.ctx
        self.advance(s)
        last = ctx[s - 1]
        for n in range(self.max_n, self.min_n - 1, -1):
            if s < n:
                continue
            pos = self.idx[n].get(tuple(ctx[s - n:s]))
            if pos is not None:
                start = pos + n
                avail = s - start
                return [ctx[start + i] if i < avail else last for i in range(k)]
        return [last] * k


def draft_bruteforce(ctx, s, k, min_n=3, max_n=5):
    """The kernel's rule written out literally; for tests only."""
    best = None
    for n in range(min_n, max_n + 1):
        if s < n:
            continue
        suf = ctx[s - n:s]
        for pos in range(0, s - n):                                # pos <= s - n - 1
            if ctx[pos:pos + n] == suf:
                cand = (n, pos)
                if best is None or cand > best:
                    best = cand
    last = ctx[s - 1]
    if best is None:
        return [last] * k
    start = best[1] + best[0]
    return [ctx[start + i] if i < s - start else last for i in range(k)]


def accepted_lengths(prompt, answer, min_n=3, max_n=5, k=K_MAX):
    """acc[p] for p = 1 .. len(answer)-1: leading draft tokens equal to the answer from p."""
    ctx = list(prompt) + list(answer)
    P, n = len(prompt), len(answer)
    pr = Proposer(ctx, min_n, max_n)
    acc = [0] * n
    for p in range(1, n):
        d = pr.draft(P + p, k)
        a = 0
        while a < k and p + a < n and d[a] == answer[p + a]:
            a += 1
        acc[p] = a
    return acc


def validate(acc, recorded, n, k, upto):
    """Step along the replay from position 1 and compare with the recorded steps.

    upto: answer positions below this are greedy's text in the recorded run.
    Returns 'match', 'end' (only a final step whose draft runs past the answer
    disagrees) or 'mismatch', and the step index of the first disagreement."""
    p = 1
    for j, r in enumerate(recorded):
        if p >= n or p >= upto:
            return "match", None
        a = min(acc[p], k)
        if a != r:
            return ("end" if p + k >= min(n, upto) else "mismatch"), j
        p += a + 1
    return "match", None


# ---------------------------------------------------------------- prompts
def read_rows(path, limit):
    """build_prompts of harness v5d with --prompt-style context: messages rows as they are,
    context rows as one user message; rows without a context are skipped."""
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if len(out) >= limit:
                break
            if not line.strip():
                continue
            d = json.loads(line)
            if isinstance(d.get("messages"), list) and d["messages"]:
                out.append((d.get("_id", f"idx{len(out)}"), d["messages"]))
                continue
            ctx = d.get("context", "")
            if not ctx:
                continue
            out.append((d.get("_id", f"idx{len(out)}"), [{"role": "user", "content": ctx}]))
    return out


def text_features(text, last):
    n = max(len(text), 1)
    lines = text.split("\n")
    low = last.lower()
    return {
        "indent_line_share": round(sum(1 for x in lines if x[:2] == "  " or x[:1] == "\t") / max(len(lines), 1), 4),
        "code_punct_per_kchar": round(1000 * sum(text.count(c) for c in "{}();=") / n, 3),
        "code_fence_count": text.count("```"),
        "newline_per_kchar": round(1000 * text.count("\n") / n, 3),
        "digit_share": round(sum(c.isdigit() for c in text) / n, 4),
        "non_ascii_share": round(sum(ord(c) > 127 for c in text) / n, 4),
        "kw_edit": sum(low.count(w) for w in ("edit", "rewrite", "refactor", "modify", "fix", "change")),
        "kw_quote": sum(low.count(w) for w in ("quote", "verbatim", "copy", "extract", "exact")),
        "kw_summarize": sum(low.count(w) for w in ("summar", "brief", "short")),
        "kw_translate": low.count("translat"),
    }


def token_features(ids, last_ids):
    P = len(ids)
    out = {"prompt_tokens": P, "last_turn_tokens": len(last_ids),
           "distinct_token_ratio": round(len(set(ids)) / max(P, 1), 4)}
    grams5_before_last = None
    for n in (3, 5):
        seen, rep = set(), 0
        cut = max(P - len(last_ids) - 8, 0)
        for i, g in enumerate(zip(*[ids[j:P - n + 1 + j] for j in range(n)])):
            if n == 5 and i == cut:
                grams5_before_last = set(seen)
            if g in seen:
                rep += 1
            else:
                seen.add(g)
        out[f"rep{n}_share"] = round(rep / max(P - n + 1, 1), 4)
        if n == 5 and grams5_before_last is None:
            grams5_before_last = seen
    lg = list(zip(*[last_ids[j:len(last_ids) - 4 + j] for j in range(5)])) if len(last_ids) >= 5 else []
    out["last_turn_quote5_share"] = round(sum(1 for g in lg if g in grams5_before_last) / len(lg), 4) if lg else 0.0
    # the proposer over the prompt's own tail, as if it were being generated
    tail = min(256, max(P - 8, 0))
    if tail >= 16:
        pr = Proposer(ids)
        p, steps, end = P - tail, 0, P
        while p < end:
            d = pr.draft(p, K_MAX)
            a = 0
            while a < K_MAX and p + a < end and d[a] == ids[p + a]:
                a += 1
            p += a + 1; steps += 1
        out["tail_selfdraft_tokens_per_step"] = round(tail / steps, 4)
    else:
        out["tail_selfdraft_tokens_per_step"] = 1.0
    return out


# ---------------------------------------------------------------- stored cells
def arm_of(r):
    return "off" if r["rung"] == "off" else ("ng" if r["rung"].startswith("ngram") else "df") + str(r["k"])


def stored(root):
    """(workload, length) -> {'off': (row, {id: req}), 'ng5': ..., 'ng11': ...} from batch-1, thinking-off cells."""
    out = {}
    for d in sorted(glob.glob(os.path.join(root, "gh200r_*"))):
        m = NAME.match(os.path.basename(d))
        if not m:
            continue
        wl, b, cell, piece = m.groups()
        if piece == "smoke":
            continue
        want = {"t": ("off",), "t0": ("off",), "t1": ("off",), "a": ("ng5", "ng11"), "a1": ("ng5", "ng11")}.get(cell)
        if not want:
            continue
        for line in open(os.path.join(d, "results.jsonl")):
            r = json.loads(line)
            if arm_of(r) not in want:
                continue
            with gzip.open(os.path.join(d, r["perreq"] + ".gz"), "rt") as f:
                out.setdefault((wl, b), {})[arm_of(r)] = (r, {q["id"]: q for q in json.load(f)})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--router", default=os.environ.get("LADDER_ROUTER") or os.path.join(os.environ.get("LADDER_ROOT", ""), "data", "router"))
    ap.add_argument("--tokenizer", default=os.path.join(os.environ.get("LADDER_HF", ""), SNAPSHOT))
    ap.add_argument("--stored", default="results/gh200r")
    ap.add_argument("--out", default="results/gh200r_replay")
    ap.add_argument("--only", default="", help="comma separated workload/length, e.g. qa/2K,agent/16K")
    a = ap.parse_args()
    if not os.path.isdir(a.router):
        sys.exit(f"no workload directory at {a.router} (source deltaai_env.sh, or pass --router)")
    cells = stored(a.stored)
    if not cells:
        sys.exit(f"no stored dtai3 cells under {a.stored}; run from the repo root")
    only = {tuple(x.split("/")) for x in a.only.split(",") if x}
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer, trust_remote_code=True)
    if not getattr(tok, "chat_template", None):
        sys.exit(f"the tokenizer at {a.tokenizer} has no chat template")
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    accept, feats, val = {}, [], []
    bad_len = 0
    for (wl, b), arms in sorted(cells.items()):
        if only and (wl, b) not in only:
            continue
        if "off" not in arms:
            continue
        row, off = arms["off"]
        f = os.path.join(a.router, wl, b + ".jsonl")
        v = {"workload": wl, "length": b, "prompts": 0, "prompt_tokens_match": 0}
        if not os.path.isfile(f):
            v["note"] = "workload file missing"; val.append(v); print(f"{wl}/{b}: MISSING {f}"); bad_len += 1; continue
        prompts = read_rows(f, row["limit"])
        if [i for i, _ in prompts] != list(off):
            v["note"] = "ids differ from the stored run"; val.append(v)
            print(f"{wl}/{b}: the file's first {row['limit']} ids are not the stored run's ids"); bad_len += 1; continue
        lo_n, hi_n = row.get("prompt_lookup_min", 3), row.get("prompt_lookup_max", 5)
        stats = {k: {"match": 0, "end": 0, "mismatch": 0, "checked": 0} for k in ("ng5", "ng11")}
        first_bad = {}
        for rid, msgs in prompts:
            text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            ids = list(tok(text, add_special_tokens=False)["input_ids"])
            q = off[rid]
            v["prompts"] += 1
            if len(ids) != q["prompt_tokens"]:
                bad_len += 1
                if bad_len <= 5:
                    print(f"  {wl}/{b} {rid}: rebuilt {len(ids)} tokens, recorded {q['prompt_tokens']}")
                continue
            v["prompt_tokens_match"] += 1
            ans = q["token_ids"]
            acc = accepted_lengths(ids, ans, lo_n, hi_n)
            accept[f"{wl}|{b}|{rid}"] = {"n5": [min(x, 5) for x in acc], "n11": acc}
            for arm, k in (("ng5", 5), ("ng11", 11)):
                if arm not in arms or rid not in arms[arm][1]:
                    continue
                rq = arms[arm][1][rid]
                rec = (rq.get("spec_decode_metrics") or {}).get("per_step_accepted")
                if not rec:
                    continue
                rt = rq["token_ids"]
                upto = next((j for j in range(min(len(rt), len(ans))) if rt[j] != ans[j]), min(len(rt), len(ans)))
                res, step = validate(acc, rec, len(ans), k, upto)
                stats[arm]["checked"] += 1; stats[arm][res] += 1
                if res == "mismatch" and arm not in first_bad:
                    first_bad[arm] = f"{rid} step {step}"
            last = msgs[-1].get("content", "") if isinstance(msgs[-1].get("content", ""), str) else ""
            last_ids = list(tok(last, add_special_tokens=False)["input_ids"]) if last else []
            fr = {"workload": wl, "length": b, "id": rid, "turns": len(msgs)}
            fr.update(token_features(ids, last_ids)); fr.update(text_features(text, last))
            feats.append(fr)
        for arm in ("ng5", "ng11"):
            s = stats[arm]
            v.update({f"{arm}_checked": s["checked"], f"{arm}_match": s["match"], f"{arm}_end_only": s["end"],
                      f"{arm}_mismatch": s["mismatch"], f"{arm}_first_mismatch": first_bad.get(arm, "")})
        val.append(v)
        print(f"{wl}/{b}: {v['prompt_tokens_match']}/{v['prompts']} prompt lengths match; "
              + "; ".join(f"{arm} {stats[arm]['match']}+{stats[arm]['end']} end-only of {stats[arm]['checked']} reproduce"
                          for arm in ("ng5", "ng11")) + f"   [{time.time() - t0:.0f} s]", flush=True)
    keys = []
    for v in val:
        keys += [k for k in v if k not in keys]
    with open(os.path.join(a.out, "replay_validation.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(val)
    tot = sum(v["prompts"] for v in val); ok = sum(v["prompt_tokens_match"] for v in val)
    print(f"\nprompts rebuilt: {tot}; prompt token counts equal to the recorded ones: {ok}")
    if bad_len:
        print(f"STOP: {bad_len} prompt(s) or file(s) do not match the stored run. Nothing but replay_validation.csv was written.")
        sys.exit(1)
    with gzip.open(os.path.join(a.out, "ngram_accept.json.gz"), "wt") as f:
        json.dump(accept, f, separators=(",", ":"))
    with open(os.path.join(a.out, "prompt_features.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(feats[0].keys())); w.writeheader(); w.writerows(feats)
    rate = {}
    for arm in ("ng5", "ng11"):
        c = sum(v.get(f"{arm}_checked", 0) for v in val)
        g = sum(v.get(f"{arm}_match", 0) + v.get(f"{arm}_end_only", 0) for v in val)
        m = sum(v.get(f"{arm}_match", 0) for v in val)
        rate[arm] = g / c if c else 0.0
        print(f"{arm}: recorded per-step acceptance reproduced on {m} of {c} prompts exactly, {g} counting end-only ({100 * rate[arm]:.1f}%)")
    print(f"wrote {a.out}/ngram_accept.json.gz ({len(accept)} prompts), prompt_features.csv, replay_validation.csv in {time.time() - t0:.0f} s")
    if min(rate.values()) < 0.99:
        print("VALIDATION FAILED: under 99% of prompts reproduce. Read replay_validation.csv (first_mismatch columns) before using the output.")
        sys.exit(1)
    print("validation passed.")


if __name__ == "__main__":
    main()
