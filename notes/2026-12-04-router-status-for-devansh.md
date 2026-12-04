# Router status: what is trained, what is built for vLLM, what is left (4 Dec 2026)

For Devansh. One page on everything done on the router since the dtai3
cells, with where each number comes from. Nothing below ran on a GPU except
the dtai3 recordings themselves and three jobs that are still queued.

## In short

- **A router is trained and frozen for a drafter of our own inside vLLM
  0.33.0.** It chooses n-gram or DFlash (both k 7) every 32 answer tokens. In
  simulation on dtai3 batch 1 it saves 4.0% to 6.6% of decode time against
  always DFlash k 7, on documents it did not train on.
- **The drafter that would run it is written and tested against stubs
  only.** It runs the simple threshold rule, not the trained model, so the
  number to expect from it is about 4%, not 6.6%.
- **The gain is a batch-1 gain.** DFlash's drafting pass is skipped for the
  whole batch or not at all, so on a busy server the saving shrinks.
- **Nothing is proven on a GPU yet.** The first GPU test (dtai6) is written
  and not submitted. I would not promise a live number for 8 Dec; the
  simulated result plus the source check is the result that is safe to
  report.

## 1. What was trained

All on dtai3 batch-1 recordings: 2,319 prompts, 1,306 source documents,
832,434 answer tokens, 27,057 windows of 32 tokens. Savings are decode time
against always DFlash k 7, with a 95% interval from 2,000 bootstrap draws
over source documents.

| Router | Arms and inputs | Saving, held-out documents | Saving, held-out task family | Can the engine run it? |
|---|---|---|---|---|
| `router_v1` | n-gram k 5 and 11, DFlash k 7 and 15; target log-probabilities | 8.9% [7.0, 10.9] | 7.7% [5.9, 9.7] | No: one drafter, one k, no logits in the drafter |
| `router_live_v2` | n-gram k 7, DFlash k 7; accepted lengths of the previous window | 4.0% to 6.6% (table below) | 2.9% to 5.7% | Yes, in a combined drafter |

Sources: `analysis/offline-router/router_v1/report_card.csv`,
`analysis/offline-router/router_live_v2/report_card.csv`.

`router_live_v2` by what it costs to keep DFlash ready while n-gram drafts
(the "sync fraction": 0 is free, 1 is a full DFlash drafting pass per step).
That cost is not measured yet.

| Sync fraction | Trained router | Threshold rule | Best possible per window, with hindsight |
|---|---|---|---|
| 0 | 6.6% [4.8, 8.4] | 4.2% [2.5, 6.0] | 9.9% [8.1, 11.7] |
| 0.5 | 5.0% [3.4, 6.7] | 3.3% [1.7, 4.9] | 8.3% [6.6, 10.1] |
| 1 | 4.0% [2.5, 5.7] | 2.5% [1.0, 4.0] | 7.1% [5.5, 8.8] |

Other things the report card shows:

- Target log-probabilities add nothing on top of accepted lengths (6.7%
  against 6.6% at sync 0).
- The router uses n-gram for about a quarter of tokens and changes arm about
  2.8 times per 1,000 tokens.
- Windows of 8 tokens give 7.3% at sync 0.

### How the n-gram k 7 arm was obtained

There is no n-gram k 7 recording. `code/ngram_replay.py` replays the n-gram
drafter on the CPU and gives its accepted length at every answer position;
k 7 is then min(k 11, 7) exactly. It ran on the DeltaAI login node (133 s),
rebuilt all 2,729 prompts to their recorded token counts and reproduced every
prompt's recorded steps (`results/gh200r_replay/replay_validation.csv`).

### Is the simulation solid enough

`analysis/offline-router/router_live_v1/robustness.py` treats dtai3's
acceptance cells and timing cells as two measurements of the same arm.

- Per-prompt timing differs by 0.24% (n-gram k 11) and 0.30% (DFlash k 7)
  between the two.
- The faster arm over a whole request changes for 0.17% of prompts.
- Choosing on one measurement and scoring on the other moves the saving by
  at most 0.1 point (`robustness.csv`).

So timing noise is not what limits the result. What limits it: it is batch 1
only, it assumes each arm's seconds per step are constant within a prompt,
and the sync fraction is unmeasured.

## 2. The vLLM side

### What the source says (vLLM v0.33.0, Model Runner V2)

Full detail with file and line: `notes/2026-12-04-combined-drafter-source-check.md`.

- The engine holds one drafter and one draft length. A drafter of our own
  can be swapped in without editing vLLM, if the engine runs in-process
  (`VLLM_ENABLE_V1_MULTIPROCESSING=0`).
- vLLM's built-in plug-in for custom drafters does not work on Model Runner
  V2.
- DFlash already has a "store the context, skip drafting" path, with no
  attention layers in it. So keeping DFlash ready looks cheap (sync fraction
  near 0), but that is a reading of code.
- "Skip DFlash for a while and catch up later" is not possible: the hidden
  states DFlash needs exist only in the step that made them. **So the resume
  test (dtai5) no longer measures this drafter's switching cost.** It still
  shows whether DFlash started mid-answer accepts normally.
- The drafting pass is skipped per batch, not per request. This is why the
  gain is a batch-1 gain.
- Every baseline must be rerun in-process. dtai3's timings used the
  background-process engine and are not a fair baseline for the new drafter.

### What is written

| File | What it is | Tested how |
|---|---|---|
| `code/combined_drafter.py` | DFlash with the n-gram drafter inside; DFlash is called every step, with zero draft tokens when n-gram drafts | 58 stub checks, `python3 code/test_combined_drafter.py` |
| `code/run_combined.py` | Starts the harness with that drafter; modes `passthrough`, `dflash`, `ngram`, `router` | same |
| `code/dtai6_job.sh`, `submit_dtai6.sh`, `dtai6_check.py` | The first GPU test and its reader | 37 offline checks, `bash code/test_dtai6.sh` |

The drafter runs the threshold rule: DFlash in the first window, then n-gram
for a window when n-gram's accepted tokens per draft over the previous window
were at least the threshold. It measures that number slightly differently
from training (at the steps the engine takes, not along n-gram's own chain).
`analysis/offline-router/router_live_v2/LIVE_MEASURE_CHECK.md` rechecks the
rule with the drafter's measure: 4.0% [2.3, 5.7] at sync 0 against 4.2%, and
a threshold of 2.75 fits better than the 2.5 in `model.json`. The dtai6 job
uses 2.75.

## 3. Jobs: queued, and not yet submitted

| Job | State | What it gives | Does it feed a retrain? |
|---|---|---|---|
| dtai5 resume test, jobs 3724332 to 3724334 (ssashi) | Queued, pending on priority at last check | Whether DFlash switched on mid-answer accepts as it does from the start | No, after the source check |
| dtai6 forced-mode test, 2 pieces (code edits 8K, QA 2K), about 15 min each | **Not submitted.** `bash code/submit_dtai6.sh` prints the plan | Whether the combined drafter runs at all; whether output is unchanged; the sync fraction; the cost of the n-gram scan; a first router saving | Yes: the sync fraction |
| dtai4 load cells (yours) | Running or queued on your side | Step costs at concurrency 8 and 32 | Optional; see below |

Each dtai6 piece runs six arms, all in-process: off, stock n-gram k 7, and
the launcher in modes passthrough, dflash, ngram and router.
`dtai6_check.py` prints the sync fraction and the exact retrain command.

### Retraining

When dtai6 gives a sync fraction `f`:

    python3 analysis/offline-router/router_live_v2/train_replay.py --sync-fraction f --out analysis/offline-router/router_live_v3

It takes about five minutes on a laptop and needs
`analysis/offline-router/load_batch1.py` to have been run first.

A retrain on the load cells is possible in principle but I would not do it:
no script builds that input yet, and the drafter cannot collect a gain under
load anyway (the per-batch skip).

## 4. What I would put in the report

- The simulated router result with its intervals (section 1), stated as
  batch 1 and simulation.
- The source check: what the engine allows, and why the gain is bounded
  (section 2).
- The robustness check as the reason the simulation can be trusted on
  timing.
- A live number only if dtai6 runs clean before the deadline. An arm that
  fails is still a finding about the engine.

## 5. Commits, newest first

| Commit | What |
|---|---|
| `9e9ac01` | dtai6 job, submit and check scripts |
| `eb9748d` | The rule checked against the drafter's own measure |
| `a946aee` | Combined drafter, launcher, stub tests |
| `498c080` | Source check note |
| `3c16d8f` | `router_live_v2`, retrained on the exact replay |
| `9457945` | Replay results from DeltaAI |
| `25d6944` | Robustness of the simulated saving |
| `de24355` | `router_live_v1` |
| `0a57e1f`, `092c872` | Replay script; `router_v1` frozen with its report card |

All new files; nothing of yours was edited, renamed or resubmitted. LOG.md
has an entry for each step.
