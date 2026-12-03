# dtai3 complete: what the chat-format data says (2 Dec 2026)

All 272 pieces (303 cells, 705 arm rows) finished on GH200 by 2 Dec, none
failed or timed out; every cell has a row per arm, chat format, full
per-request acceptance and logprobs. Scripts: `code/dtai3_speedups.py`,
`code/dtai3_first_look.py` (run from `results/gh200r`). Lossless arms only
(n-gram k 5, k 11, DFlash k 7 match greedy on 99.5% or more of prompts;
DFlash k 15 on 51%, so it is left out). Labels are stable: the same prompt and
arm timed in two runs differs by a median 0.2%, and the faster family agrees
on 99.8% of 993 prompts.

## 1. The crossover holds in chat format, and depends on the task

Batch 1, speedup over no speculation (decode time):

| Workload | 2K | 8K | 16K | 32K |
|---|---|---|---|---|
| QA (LongBench v2) | **D 2.69** / N 1.31 | **D 2.11** / N 1.34 | **D 1.81** / N 1.40 | D 1.39 / N 1.39 (tie) |
| RAG-quote | **D 2.62** / N 1.44 | **D 2.06** / N 1.50 | D 1.58 / N 1.55 | D 1.28 / **N 1.60** |
| Code completion | **D 2.91** / N 1.48 | **D 2.48** / N 1.74 | **D 1.77** / N 1.52 | D 1.31 / **N 2.09** |
| Agent traces (SWE-agent) | | **D 2.49** / N 2.23 | D 2.06 / **N 3.16** | D 1.60 / **N 5.33** |
| Code edits (InstructCoder) | D 4.69 / **N 4.85** | D 2.00 / **N 5.05** | D 1.57 / **N 4.25** | |
| Multi-doc QA | **D 1.92** / N 1.24 | D 1.15 / **N 1.31** | D 0.85 / **N 1.40** | D 0.80 / **N 1.30** |
| Summarisation | **D 2.10** / N 1.19 | **D 1.54** / N 1.17 | **D 1.28** / N 1.20 | **D 1.15** / N 1.11 |
| Few-shot | **D 1.68** / N 1.02 | **D 1.37** / N 1.01 | **D 1.18** / N 1.01 | **D 1.08** / N 1.04 |
| WildChat | **D 2.29** / N 1.21 | **D 2.28** / N 1.56 | | |

D = DFlash k 7, N = the better n-gram arm (k 5 or k 11). DFlash falls with
context in every task; n-gram holds or rises where the answer copies the
prompt. Where the crossover lands depends on how much the answer copies:
already at 2K to 8K for code edits and multi-doc QA, 16K for agent traces,
32K for code and RAG-quote; not before 32K for QA (in the raw-format runs
n-gram won QA at 32K); never for summarisation, few-shot and chat.

Under load (QA), speculation's gain shrinks with concurrency and DFlash's
lead goes with it: DFlash k 7 2.36x at 2K and 4 requests, 1.60x at 32
requests; at 32K all arms about 1.14 to 1.20x at 2 to 8 requests.

## 2. What a router can gain

Fastest arm per prompt, against each workload's best single arm: code edits
21.8%, multi-doc QA 17.2%, AI-written copy-level prompts 15.4%, AI code edits
14.9%, code 12.3%, agent traces 10.7%, RAG-quote 10.7%; about 0 to 1.5% for
QA, chat, summarisation, few-shot, Spec-Bench. Over all workloads: 7.0% over
each workload's best single arm, 10.5% over DFlash k 7 everywhere.

The instruction moves the winner on the same documents (RAG-quote): extract
n-gram 50%, DFlash 50%; quote 23% / 77%; explain 4% / 96%; brief, no
speculation fastest on 57% (answers of a few tokens).

Choosing per 32-token window instead of per prompt adds 3.8% (switching cost
ignored): AI code edits 9%, code 7%, code edits 5%, agent and RAG-quote 4%.
Next-step acceptance follows the previous step's (Spearman +0.77 n-gram,
+0.31 DFlash) more than the target's confidence (+0.22, +0.13).

## 3. Method checks

- Padding: real padding and DeepSeek-written padding give the same winners
  (few-shot 100% DFlash for both; multi-doc QA within a few points);
  repeated-sentence padding, SPEED-Bench's method, shifts them (few-shot 82%
  DFlash and 12% no speculation; multi-doc QA DFlash 8% against 30%).
- AI-written chat requests behave like the real WildChat requests they copy
  (both 100% DFlash, no per-prompt gain).

## 4. Added later on 2 Dec: simple routers, padding speedups, Spec-Bench, thinking mode

Scripts: `code/dtai3_router_cv.py`, `code/dtai3_method_checks.py` (run from
`results/gh200r`).

Simple routers, 5-fold cross-validation grouped by source document, on the
2,658 batch-1 prompts where n-gram k 5 and 11 and DFlash k 7 all wrote the
off arm's text. Against always using DFlash k 7: a router keyed on workload
and length is 7.0% faster (66% of the possible gain); adding request type
gives 8.4% (80%); the per-prompt best is 10.5% on this set. Not the same
comparison as section 2's 7.0%, which is the per-prompt best against each
workload's best single arm.

Padding at 8K, decode speedup on prompts with greedy's text (n-gram k 5 /
DFlash k 7): few-shot natural 1.02 / 1.37, real padding 1.02 / 1.37,
DeepSeek padding 1.02 / 1.32, repeated sentences 1.02 / 1.13; multi-doc QA
natural 1.30 / 1.15, real 1.35 / 1.19, DeepSeek 1.19 / 0.95, repeated 1.23 /
0.94. Multi-doc QA answers are 5 to 8 tokens, so those labels are noisy.

Twins (n-gram k 5 / DFlash k 7): real 1.18 / 2.16, AI-written 1.15 / 2.05.

Spec-Bench, 78 prompts compared per category (n-gram k 5 / DFlash k 7):
multi-turn 1.09 / 2.37, translation 1.01 / 2.14, summarisation 1.15 / 1.90,
QA 1.10 / 2.06, math 1.19 / 3.94, RAG 1.12 / 2.24. DFlash fastest on every
prompt.

Thinking mode, QA, 25 prompts per length, 2,048-token cap. Only 62 to 70% of
thinking runs keep greedy's text (n-gram k 5 33/50, k 11 31/50, DFlash k 7
35/50, DFlash k 15 0/50), so these are tokens per second over all prompts:

| QA | n-gram k 5 | n-gram k 11 | DFlash k 7 | DFlash k 15 | answer |
|----|-----------:|------------:|-----------:|------------:|-------:|
| 2K normal   | 1.29 | 1.31 | 2.69 | -    | 581 |
| 2K thinking | 1.26 | 1.28 | 2.11 | 2.28 | 1,316 |
| 8K normal   | 1.32 | 1.34 | 2.11 | -    | 598 |
| 8K thinking | 1.29 | 1.32 | 1.73 | 1.96 | 1,271 |

Normal rows are decode time on matching prompts; on the thinking rows'
matching subset DFlash k 7 gives 2.09 and 1.69, so the measures agree.
Thinking doubles answer length and cuts DFlash k 7's gain by about a fifth;
n-gram barely moves. DFlash still wins QA.

## 5. Earlier jobs against dtai3 (added 2 Dec, night)

Script: `code/past_vs_dtai3.py` (run from the repo root). Earlier rows:
`results/a40` (47), `results/a40_c10` (4), `results/a100` (15),
`results/gh200` (549, dtai2). Compared with dtai3, never pooled.

- Raw against chat on the same 525 prompts (QA at 2K, 8K, 32K; code,
  summarisation, few-shot, multi-doc QA at 2K and 8K), batch 1: n-gram k 5 was
  fastest on most prompts in 2 of 11 cells in raw format (QA 32K 80%,
  multi-doc QA 8K 76%) and in none in chat. Raw answers ran to 256 tokens;
  where the real answer is short, n-gram k 5 gave 1.53 to 2.76x in raw format
  against 1.02 to 1.30x in chat (few-shot, multi-doc QA). Raw overstated
  n-gram. n-gram k 11 changed greedy's text on 36 to 90% of raw prompts.
- End to end (prefill included), chat, n-gram k 5 / DFlash k 7: QA 32K 1.25 /
  1.26 against 1.36 / 1.39 decode-only; multi-doc QA 8K 1.02 / 1.02 (prefill
  is 89% of a plain request with a 6-token answer).
- QA at batch 1, whole run, n-gram k 5 / DFlash k 7 at 2K, 8K, 32K: A40 1.15 /
  1.86, 1.14 / 1.26, 1.08 / 0.83; A100 1.06 / 1.79 (5 prompts), 1.08 / 1.11,
  0.97 / 0.64; GH200 raw 1.21 / 1.91, 1.25 / 1.46, 1.17 / 1.08; GH200 chat
  1.29 / 2.61, 1.29 / 1.97, 1.25 / 1.26.
- Load: DFlash k 4 passes k 7 at 32 requests on QA 2K in raw (1.21 against
  1.16) and chat (1.66 against 1.60), and on chat code (1.79 against 1.71) and
  summarisation (1.43 against 1.33). dtai3's load cells cover code,
  summarisation, few-shot and multi-doc QA at 2K and 8K as well as QA; under
  load few-shot and multi-doc QA gain nothing (0.94 to 1.04x).
- Sahil's repeats (`gh200v2_t*_*rep`): DFlash k 15 equal to the off arm's
  output on 100% of prompts in his four runs, 26 to 64% in Devansh's runs of
  the same pieces; n-gram k 11 the same share in both; speedups within 2.5%.

## Not yet analysed

The mixed-length batches beyond the table, 16K under load, the offline
n-gram replay for step-level labels, and a trained router (none trained yet;
this is the data).
