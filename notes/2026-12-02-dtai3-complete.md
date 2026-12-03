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

## Not yet analysed

Thinking mode (`tT`, `aT`, `lT`), the mixed-length batches beyond the table,
16K under load, and a trained router (none trained yet; this is the data).
