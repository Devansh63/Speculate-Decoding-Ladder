# Groundwork for training the router (4 Dec 2026)

Three pieces: a GPU test of the one unmeasured assumption in the window
simulations, an exact n-gram replay with prompt-only features, and a first
frozen router. This note evaluates each, lists what was built, and gives
the DeltaAI commands. **Nothing here has run on DeltaAI or on a GPU.**

The dtai4 jobs queued on 3 Dec are not affected: every file below is new,
and no file those jobs read (`dtai4_job.sh`, `router_cell.sh`,
`run_benchmark.v5d.py`, `submit_dtai4.sh`) was changed. A `git pull` in the
DeltaAI clone is safe while they wait.

## Evaluation of the three pieces

### 1. DFlash resume test: do it, queue it today. About 0.4 GPU-hours.

Worth doing before 8 Dec. Both window simulations, ours
(`analysis/offline-router/window_sim.py`) and the independent one, charge a
switch between 0 and 2 plain decode steps without any measurement behind
that range. This is the only run that turns the range into a number, and it
is small enough to backfill.

What it measures, exactly: a drafter that starts at answer position N with
no history of its own. The engine sees "chat prompt plus the first N tokens
of the stored greedy answer" as its prompt, so DFlash builds its state for
the whole context in the prefill pass and drafts from there. That is the
situation of a router turning DFlash on for the first time at position N. It
is an upper bound on the catch-up of a router that had DFlash on earlier in
the same answer and only has the skipped tokens to make up.

What could make it fail:

- **The resumed off arm may not write the stored answer.** A prefix that was
  decoded token by token and the same prefix run through prefill are not
  guaranteed to give bit-identical states, and 2.7% of greedy positions have
  a top-two gap of 0.125 or less (3 Dec review). The check script compares
  only the next 64 tokens, uses a prompt only where the resumed arm, the
  resumed off arm and the stored run all still write greedy's tokens, and
  reports a problem if under 90% of prompts pass. If many fail, that is
  itself a finding: a mid-answer restart changes the text.
- **The comparison is not position for position.** A resumed run's steps
  start at N + 1; the stored run's steps start wherever its previous step
  ended. The n-gram arm is the control for this: n-gram keeps no state, so
  whatever difference its row shows is the noise of the method. Read the
  DFlash row against it.
- **Few long answers on agent traces.** 22 of 50 answers reach N + 64 at
  N = 32, 9 at N = 128, 3 at N = 512 (dropped). Agent is in as the second
  copy-heavy workload; its intervals will be wide.
- **The queue.** If the three pieces are not back by 6 Dec the report keeps
  the 0-to-2-step sensitivity rows, which is what it has now.

What was changed from the brief:

- One process per arm, every N in it (9 model loads, not 27). Load and
  warm-up cost 1.15 minutes per arm in dtai3, more than the generation here.
- 256 new tokens per request, not to the 1,024 cap: the comparison needs the
  first 8 steps and the next 64 tokens.
- Prefix caching off, so a prompt at N = 128 is not a cache hit of the same
  prompt at N = 32. dtai3's QA cells ran with it on; this changes prefill
  work, not the text, and the off-arm check would show it if it did.
- Besides acceptance, the check reports a start-up cost: the resumed arm's
  prefill seconds minus the resumed off arm's on the same request, in plain
  decode steps. That is the part of the catch-up that is paid before the
  first draft.
- The estimate is 24 minutes of GPU time (planner, from the stored answers),
  about 0.4 GPU-hours, not 0.3.

### 2. Exact n-gram replay: run it, it takes minutes, but do not hold the report for it.

Worth running because it is cheap and its two outputs feed real questions:
the per-position n-gram labels for a retrained router, and prompt-only
features to retest whether a request-level router can generalise across
tasks. The 3 Dec result (0.1% with a task family held out) used prompt
length alone, because no other prompt feature existed. That retest belongs
in the report if the replay validates in time.

It will not change a headline number. The window ceilings depend on
per-window totals, and n-gram's recorded totals are measurements of the
same text.

What could make it fail:

- **The rule read from the source may not be the whole rule.** The matching
  rule was read from the v0.33.0 tag (below). The acceptance rule was taken
  as the standard greedy one, not read line by line from the rejection
  sampler. The validation against the acceptance cells is the test, and it
  could not be run offline: no prompt text exists outside DeltaAI.
- **End of answer.** A final step whose draft runs past the stop token can
  be recorded with more accepted tokens than the answer has left. Those are
  counted apart ("end only") and do not fail the run.
- **The workload files may have changed since dtai3 ran.** Then prompt
  token counts differ and the script stops before writing a replay.

What was changed from the brief: only `data/router` is read (every dtai3
batch-1 file is there; `data/tasks` holds the raw-format files of dtai2).
Token ids and text never leave the process.

### 3. Freeze a first router: done.

Worth doing: it fixes the feature list and the evaluation before new data
arrives, so a retrained router can be compared with this one row for row.
The risk is treating a frozen file as a result. It is a simulation of a
policy the engine cannot run yet, and its card says so.

## What was built

| Commit | Files | What |
|---|---|---|
| `772abc4` | `code/run_benchmark.v5e.py`, `dtai5_job.sh`, `submit_dtai5.sh`, `push_dtai5.sh`, `dtai5_check.py`, `test_dtai5.sh` | the resume test |
| `092c872` | `analysis/offline-router/router_v1/` | the frozen router, its report card, loader, tests |
| `0a57e1f` | `code/ngram_replay.py`, `code/test_ngram_replay.py` | the replay and prompt features |

Offline tests, all passing: `test_dtai5.sh` 41, `test_router.py` 20,
`test_ngram_replay.py` 24; `test_dtai4.sh` (55) and `test_dtai3.sh` (47, 3
skipped without the tokenizer) still pass.

## Frozen router v1: report card

Source: `analysis/offline-router/router_v1/train_router.py`,
`report_card.csv`. Full card: `analysis/offline-router/router_v1/REPORT_CARD.md`.

Every 32 answer tokens it chooses between no speculation, n-gram k 5,
n-gram k 11 and DFlash k 7 from four features known before the window
starts: log prompt tokens, the window's start position, and the previous
window's mean chosen-token log-probability and mean top-two gap. Trained on
2,319 prompts, 1,306 source documents, 27,057 windows. Time saved against
always DFlash k 7, simulated, 95% interval over source documents:

| Held out by | Policy | Cost 0 | Cost 1, cost-aware | Cost 2, cost-aware |
|---|---|---|---|---|
| source document | router v1 | 8.9% [7.0, 10.9] | 8.6% [6.7, 10.7] | 8.5% [6.6, 10.5] |
| source document | without the two previous-window features | 4.0% [2.1, 6.1] | 4.3% [2.5, 6.3] | 4.7% [2.9, 6.6] |
| task family | router v1 | 7.7% [5.9, 9.7] | 7.3% [5.5, 9.3] | 6.9% [5.1, 8.8] |
| task family | without the two previous-window features | -1.0% [-2.6, 0.8] | -0.6% [-2.2, 1.2] | 0.1% [-1.5, 2.0] |

Per-request ceiling on the same prompts: 10.5% [8.8, 12.4]. Cost is plain
decode steps per change of arm. The ablation agrees with the independent
implementation's -2.3%: without the previous window's features there is no
gain on a held-out task family.

## The n-gram proposer, as read from vLLM 0.33.0

`vllm/v1/worker/gpu/spec_decode/ngram/speculator.py` at tag v0.33.0 (commit
`4ba787ec`), the speculator Model Runner V2 builds for both `ngram` and
`ngram_gpu`:

- The context is every token so far, prompt and answer. For n from
  `prompt_lookup_min` to `prompt_lookup_max` (3 to 5 in every dtai3 row), the
  suffix is the last n tokens.
- A match is an earlier start position `pos <= len - n - 1` whose n tokens
  equal the suffix. At least one token follows the match. It may overlap the
  suffix; it is never the suffix itself.
- The longest n wins; among matches of that length, the rightmost.
- The draft is the k tokens after the match. A slot past the end of the
  context is filled with the last sampled token. With no match, every slot
  is the last sampled token.
- Filled slots are verified like any other draft. So n-gram can have tokens
  "accepted" with no match at all, wherever the answer repeats one token.
  This is why n-gram's acceptance is not zero on text that copies nothing.

## Commands on DeltaAI, in order

```bash
ssh dagraw2@dtai-login.delta.ncsa.illinois.edu
cd /work/nvme/bikd/dagraw2/Speculative_Ladder/repo/code
git pull
export LADDER_VENV=/work/nvme/bikd/ssashi/Speculative_Ladder/vllm033_gh200
export PROJ=bikd ACCOUNT=bikd-dtai-gh && source deltaai_env.sh
```

### A. Resume test (GPU, 3 jobs, about 0.4 GPU-hours)

```bash
bash test_dtai5.sh
bash submit_dtai5.sh
bash submit_dtai5.sh GO=1
```

Expected from the test: `passed 41, failed 0, skipped 0`, with a first line
saying a stub tokenizer is in use. Expected plan (computed here from the
stored dtai3 answers):

```text
piece    workload   len  prefixes     requests      worst expect  status
rsce8    codeedit   8K   32 128 512   28/19/16         13    7.9  ok, walltime 00:20:00
rsag16   agent      16K  32 128       22/9             11    6.1  ok, walltime 00:20:00
rsqa2    qa         2K   32 128 512   50/50/22         19   10.9  ok, walltime 00:30:00

3 pieces, about 24 min of GPU time expected (each piece asks for 1 GPU).
```

Job names are `dtai5-<workload>_<length>-p<piece>`, logs
`$LADDER_ROOT/logs/dtai5-<piece>-<job>.out`, results
`$LADDER_ROOT/results/gh200d5_<workload>_<length>_rs_p<piece>`. Status:

```bash
squeue -u $USER -o "%.10i %.30j %.9T %.10M %.10l %R" | grep -E 'JOBID|dtai5'
tail -4 $LADDER_ROOT/logs/dtai5-rsqa2-*.out
```

A finished piece ends `arms run: 3   failed: 0   rows: 3` and `done.`. Then
check and push:

```bash
cd /work/nvme/bikd/dagraw2/Speculative_Ladder/repo
$LADDER_VENV/bin/python3 code/dtai5_check.py --new $LADDER_ROOT/results --csv analysis/offline-router/resume_test.csv
cd code && bash push_dtai5.sh "results: dtai5 resume test <job ids>"
cd .. && git add analysis/offline-router/resume_test.csv && git commit -m "dtai5: resume test summary" && git push
```

What to check before trusting it, in this order:

1. **The off-arm line of each N.** "Resumed off arm writes the stored
   answer: X/Y over the next 64 tokens". X should be near Y. If the script
   prints a `PROBLEM` here (under 90%), the forced prefix does not reproduce
   the uninterrupted state: stop, and report that instead.
2. **`usable`** for each arm: at least 5 or the row is flagged. Expect about
   20 to 50 on QA and code edits, fewer on agent.
3. **The n-gram k 5 row.** Its differences and its catch-up should sit near
   zero. Its interval is the noise floor.
4. **The DFlash k 7 row, against that.** "first 1/2/4/8" are tokens produced
   by the first steps after N, resumed against uninterrupted. "catch-up" is
   the extra steps needed for the next 64 tokens times DFlash's step cost,
   in plain decode steps: the switching-cost parameter. "start-up" is the
   extra prefill.
5. In the log: `prefix_caching` must be off (the check flags it otherwise),
   and each arm's `resume:` line should give the request counts in the plan.

Then put the number in: catch-up plus start-up, as one figure X in plain
steps, into the router and the report card (laptop or login node):

```bash
python3 analysis/offline-router/load_batch1.py
python3 analysis/offline-router/router_v1/train_router.py --switch-cost X --out analysis/offline-router/router_v2
```

If a piece fails: `HELD` in the plan names a missing file (the workload, or
the stored dtai3 answers under `results/gh200r`: `git pull`). `INCOMPLETE`
or a timeout: read the last 40 lines of the log, move the piece's results
directory aside (a half-written piece is refused, never appended to), and
run `bash submit_dtai5.sh ONLY=<piece> GO=1` again. `ABORT: prompts too
long` cannot happen at these lengths; if it does, the workload file is not
the one dtai3 ran.

### B. n-gram replay (CPU, login node, a few minutes, 0 GPU-hours)

```bash
cd /work/nvme/bikd/dagraw2/Speculative_Ladder/repo
$LADDER_VENV/bin/python3 code/test_ngram_replay.py
$LADDER_VENV/bin/python3 code/ngram_replay.py
```

The test should end `passed 24, failed 0`. The run prints one line per file
(54 files) and takes about 3 to 10 minutes: the replay and features cost
0.05 seconds for a 32K prompt (timed here on synthetic tokens), so the time
is tokenizing about 2,700 prompts twice. It is single-threaded and needs
no GPU, so the login node is the place for it; no batch script is provided
because DeltaAI's CPU-only partition was not checked. `--only qa/2K` runs
one file first if you want to see it work in seconds. Expected last lines:

```text
prompts rebuilt: 2729; prompt token counts equal to the recorded ones: 2729
ng5: recorded per-step acceptance reproduced on ... of 2729 prompts exactly, ... counting end-only (...%)
ng11: ...
wrote results/gh200r_replay/ngram_accept.json.gz (2729 prompts), prompt_features.csv, replay_validation.csv in ... s
validation passed.
```

What to check before trusting it:

1. **2729 of 2729 prompt token counts.** Anything less and the script stops
   (`STOP:`), prints the first five differing prompts, and writes only
   `replay_validation.csv`. Then the workload files are not the ones dtai3
   read, or the tokenizer snapshot differs; fix that, do not relax the check.
2. **The two reproduction lines.** The script exits 1 under 99% including
   end-only. Open `replay_validation.csv`: the `*_first_mismatch` columns
   name a prompt and a step for each file. A mismatch at the same step
   pattern everywhere means the rule is wrong (most likely candidates: how a
   stop token ends a step, or the acceptance of filled slots); scattered
   single prompts mean near-tie divergences already known.
3. **Before pushing: numbers only.** `zcat results/gh200r_replay/ngram_accept.json.gz | head -c 300`
   should show keys and small integers (0 to 11), and `head -3
   results/gh200r_replay/prompt_features.csv` only numeric columns after the
   id. No file there holds text or token ids.

Push the three files and retrain:

```bash
git add results/gh200r_replay && git commit -m "n-gram replay: per-position accepted lengths, prompt features, validation" && git push
python3 analysis/offline-router/load_batch1.py
python3 analysis/offline-router/router_v1/train_router.py --ngram-replay results/gh200r_replay/ngram_accept.json.gz --out analysis/offline-router/router_v2
```

### C. When the dtai4 load cells are pushed

`train_router.py --load-step-costs step_costs.csv` takes a CSV with columns
`arm,concurrency,step_cost` (arms `ng5`, `ng11`, `df7`; concurrency 1
included): the cost of one speculative step in plain steps, which is
accepted tokens per step over the per-token decode speedup in each load
cell. No script here builds that CSV yet, because the cells do not exist
yet; `code/dtai4_check.py` prints both ingredients.

## Untested, and the main risks

- **Nothing ran on a GPU.** Harness v5e's resume path ran against a stub
  engine and a stub tokenizer (one id per word). Whether vLLM 0.33.0 accepts
  a token-id prompt that ends inside the assistant turn and continues it is
  untested; the mechanism is the one harness v5d already uses for chat
  prompts, with more tokens.
- **Per-request sampling was avoided on purpose.** All N share one
  `max_tokens` of 256, so nothing depends on vLLM taking a list of sampling
  parameters.
- **The replay was never run on a real prompt.** Its proposer agrees with
  the rule written out literally on 8,058 random drafts
  (`test_ngram_replay.py`), which tests the indexing, not the rule.
- **The replay's prompt rebuild re-implements `build_prompts` and
  `chat_inputs`** in `ngram_replay.py` instead of importing the harness,
  because the harness imports vLLM at load. The token-count check and the
  step validation are what catch a difference.
- **The retraining options ran only on synthetic inputs** (`test_router.py`):
  a replay file made from the recorded steps, made-up step costs.
- **The router's two key features need the engine to expose per-token
  log-probabilities for every arm.** In dtai3 they came from a separate
  off-arm run with `--logprobs 5`, which itself cost 3.2% of decode time
  (3 Dec review, logprob cell against timing cell).
- **Main risk for the report:** quoting the frozen router's 8.9% as a
  speedup. It is a simulated saving against always DFlash k 7 at batch 1,
  without DFlash k 15 among the options, and always DFlash k 15 is itself
  11% faster than k 7 on per-token time.
