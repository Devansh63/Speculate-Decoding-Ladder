# Work log

A record of what we ran, what broke, and how it was fixed.

**Newest first.** The common read of this file is "where are we now", so the
latest entry is at the top. Entries stay internally chronological. If you are
starting from scratch rather than catching up, read the replay block below,
then jump to the bottom and come forward.

For **what we learned**, see the dated notes in `notes/`, the claim register
in `paper/claims.md`, and the full grid in `paper/results-table.md`. This file
is the record of *activity*, including the parts that did not work.

Four conventions, because each has bitten us:

- A Slurm state of `COMPLETED` means the shell script finished its loop, not
  that the measurements succeeded. Job 22685764 is `COMPLETED` and produced
  nothing. **Always check that `results.jsonl` grew before believing a job
  worked.**
- `sbatch` snapshots the batch script at submit time but **not** the files it
  calls at run time. Editing the harness after submitting changes what a
  queued job will do.
- **`BUCKET` is case sensitive**: `2K`, `8K`, `32K`.
- **Analyse `results.jsonl` per record, not through `summarize.py`.** Every
  record carries `env.slurm_job` and `env.host`. `summarize.py` keys on
  `(bucket, conc, rung, k)` and silently keeps one record per key, so two jobs
  measuring the same cell are rendered as one row. This cost three wrong
  write-ups on 11 Oct.

---

## Replaying a cell from scratch

Paths assume `PROJ=/projects/bikd/$USER/Speculative_Ladder` and the shared
tree at `/projects/bikd/dagraw2/Speculative_Ladder`.

```bash
module load cray-python/3.12.12
SHARED=/projects/bikd/dagraw2/Speculative_Ladder
cd $SHARED/ladder/scripts

# LADDER_VENV is MANDATORY: without it the script prefers $HOME/vllm_env,
# which has no A100 kernels. LADDER_OUT keeps your results out of someone
# else's results.jsonl.
sbatch --export=ALL,LADDER_VENV=$SHARED/vllm_env_multiarch,\
LADDER_OUT=/projects/bikd/$USER/Speculative_Ladder/results/a40,\
BUCKET=2K,LIMIT=50,CONC=1 phase0.sh

squeue -u $USER
sacct -j <jobid> --format=JobID,State,Elapsed,ExitCode -X
```

Read results per record, which is the only way to see which job produced what:

```bash
python3 - <<'PY'
import json
for l in open('results/a40/results.jsonl'):
    r = json.loads(l); e = r['env']
    print(e['slurm_job'], e['host'].split('.')[0], e['gpu'],
          r['rung'], 'k=%s'%r['k'], r['bucket'],
          'c=%s'%r['max_num_seqs'], 'n=%s'%r['limit'],
          round(r['throughput_tok_s'],2))
PY
```

**A repeat gets its own `LADDER_OUT`.** Per-request filenames encode bucket,
rung, k and concurrency but not the run, so a second run into the same
directory overwrites the first.

---

## 25 Dec 2026: dtai7 finished on the code side; still nothing submitted

- **The ladder builder no longer needs pyarrow.**
  - vLLM does not depend on pyarrow, so the venv may lack it. Without it, `build_dtai7_workloads.py` reads HotpotQA's rows through Hugging Face's dataset viewer API (75 requests, cached as JSON). `--hotpot-via` picks the route.
  - Both routes gave the same 48 ladder files byte for byte.
  - Their hashes are in `code/dtai7_ladder.sha256`, so the DeltaAI build can be checked against the offline one (the command is in the plan note).
- **New tests:**
  - `code/test_build_dtai7.py` (19 checks, real tokenizer and HotpotQA, LongBench stand-ins), which the builder's docstring already named.
  - `analysis/dtai7/README.md`.
  - `--min-rows` on the builder, for tests.
- **Test runs:**
  - `test_dtai7.sh`: 83 pass with the real tokenizer and the real v0.33.0 DFlash source.
  - `analysis/dtai7/test_analysis.py`: all pass.
  - `test_dtai4.sh` (55) and `test_dtai3.sh` (47, 3 skipped) still pass: nothing earlier changed.
- **Next, on DeltaAI:**
  1. Build the workloads and check the hashes.
  2. `bash code/test_dtai7.sh`.
  3. `bash submit_dtai7.sh STEP=smoke GO=1`, then `dtai7_check.py`.

## 24 Dec 2026: dtai7 job set written and tested offline; nothing submitted

For the workshop paper: what moves DFlash's acceptance (length with content
fixed, answer-passage depth, a drafter-window test) and a drafter choice keyed
on length and load. Plan, steps and commands: `notes/2026-12-24-dtai7-plan.md`.
Predictions P1 to P8 registered in `paper/claims.md` before any job.

- **New files, nothing existing changed** (RULES section 6):
  - `code/`: `build_dtai7_workloads.py`, `make_dflash_window.py`,
    `dtai7_cell.sh` (router_cell.sh plus any `<n>K` bucket, `SAMPLE_T` and k 7
    defaults), `dtai7_job.sh`, `dtai7_plan.py`, `submit_dtai7.sh`,
    `push_dtai7.sh`, `dtai7_io.py`, `dtai7_check.py`, `ngram_replay_d7.py`,
    `test_dtai7.sh`
  - `analysis/dtai7/`: `common.py`, `acceptance_study.py`, `cost_grid.py`,
    `router_lengthload.py`, `test_analysis.py`
- **Read from the vLLM v0.33.0 source, not assumed.** The DFlash head takes a
  sliding window from its own config (`qwen3_dflash.py` lines 96 to 156:
  `dflash_config.use_swa` and `swa_window_size`), and the speculator handles a
  windowed head (`dflash/speculator.py` lines 273 and 721). So the window test
  is a copy of the head with one config change, no engine edit.
  `make_dflash_window.py --verify` runs the installed vLLM's own resolver on it.
- **Tests, offline only:**
  - `bash code/test_dtai7.sh`: 81 pass with `QWEN_TOK` and `VLLM_DFLASH_SRC`
    set (the real tokenizer and the real v0.33.0 `qwen3_dflash.py`); 69 pass
    and 2 skip without them.
  - `python3 analysis/dtai7/test_analysis.py`: 29 pass on synthetic results
    built to pass P1 to P8, and P3 fails as it should on data built to fail it.
  - The ladder builder, on the real tokenizer and HotpotQA: all 48 files
    within 1 token of target, the same ids everywhere, filler nested on 52 of
    52 questions.
- **Dead end:** the temperature knob was first called `TEMP`, and the test
  machine already had `TEMP=/tmp`, which the cell script then refused as a
  temperature. Many systems set `TEMP` to a scratch directory, so it is
  `SAMPLE_T` now, with a test that a `TEMP` in the environment is ignored.
- **Cost (planner estimate):**
  - About 30 GPU-hours expected for all steps, about 80 worst case.
  - The floor from dtai3 (2.5 GPU-minutes per arm run, about 710 runs) agrees.
  - It comes from Devansh's allocation.
- **Not yet done:** `analysis/dtai7/README.md`; the dtai4 jobs of 3 Dec
  (3717776 to 3717799) are still to be checked and pushed.

## 8 Dec 2026: correction to the 6 Dec entry, scan cost in milliseconds

The 6 Dec entry below says the n-gram scan makes DFlash steps 14.2% and 15.9%
slower "(1.57 and 1.36 ms a step)". The percentages are right. The
milliseconds are not the scan cost. Both come from one line of
`code/dtai6_check.py` on codeedit 8K (job 3729767, piece fmce8), which prints
the sync fraction: 1.36 ms is the extra time per n-gram step and 1.57 ms is
DFlash's own extra time per step. Neither is a scan figure, and neither is
from qa.

The scan cost in milliseconds is the gap between cdf and pass in the same
check's ms-per-step table (arithmetic on that table, not printed by the
check): 8.72 less 7.58 is 1.14 ms on codeedit 8K, and 8.46 less 7.29 is
1.17 ms on qa 2K (job 3729768, piece fmqa2). One run per arm, 30 prompts each.

Nothing else in the 6 Dec entry changes. The poster and the figures do not
quote the millisecond figures.

---

## 6 Dec 2026: dtai6 and dtai5 finished; router retrained at the measured cost; figures and poster draft

Jobs 3729767 (dtai6, codeedit 8K, piece fmce8), 3729768 (dtai6, qa 2K, piece
fmqa2) and 3724334 (dtai5, qa 2K) all completed with exit code 0. Numbers
below are from `code/dtai6_check.py` and `code/dtai5_check.py` run on DeltaAI
against `$LADDER_ROOT/results`; the result directories stay there.

- **Output.** Every arm (ng, pass, cdf, cng, router) wrote the off arm's
  tokens on 30 of 30 prompts in both workloads. cng against ng and cdf against
  pass accepted identical lengths step for step.
- **Decode seconds, codeedit 8K:** off 77.65, ng 18.57, pass 38.48, cdf 44.28,
  cng 22.43, router 20.73. The router saves 46.1% [30.6, 54.7] against pass
  and is 11.6% slower than stock ng.
- **Decode seconds, qa 2K:** off 99.00, ng 75.29, pass 37.03, cdf 43.00,
  cng 91.94, router 42.42. The router is 14.5% [10.3, 19.0] slower than pass
  and slightly faster than cdf, so the loss is the scan, not the choices.
- **Both workloads summed (arithmetic on the lines above, not printed by the
  check):** router 63.15 s, pass 75.51 s, ng 93.86 s, so 16.4% less than
  always DFlash and 32.7% less than always n-gram. One run per arm.
- **Costs.** Sync fraction 0.86 [0.81, 0.95] on codeedit and 0.97 [0.88, 1.11]
  on qa. The n-gram scan beside DFlash makes DFlash steps 14.2% and 15.9%
  slower (1.57 and 1.36 ms a step). The window simulation does not charge
  this scan cost, so its pooled saving is not a net figure.
- **dtai5 with qa.** agent 16K and codeedit 8K as before. On qa 2K the resumed
  off arm leaves the stored answer within 64 tokens on 16 of 50, 14 of 50 and
  6 of 22 prompts (N 32, 128, 512); the check reports these as 3 problems.
  This is plain decoding, so not a drafter fault; the cause is not confirmed.
  On the prompts that stay on the stored answer both drafters accept as many
  tokens resumed as uninterrupted.
- **Retrain.** `python3 analysis/offline-router/router_live_v2/train_replay.py
  --sync-fraction 0.9 --out analysis/offline-router/router_live_v3`, 0.9 being
  the midpoint of the two readings. From `router_live_v3/report_card.csv`,
  windows of 32 tokens, held out by source document: trained router 4.26%
  [2.67, 5.90], threshold rule 2.64% [1.14, 4.21], window ceiling 7.35%
  [5.70, 9.01]. The earlier scenarios are reproduced unchanged.
- **Figures and poster.** `paper/figures/make_figures.py` writes the four
  figures; `paper/poster/build_poster.py` fills the course template and lists
  the source of each number in its header. Layout checked in a LibreOffice
  render only.

## 5 Dec 2026 (afternoon): the two-in-a-row rule added to the per-step drafter and to dtai6s; not submitted

**Why.** `analysis/drafter-designs/rule_variants.csv` (c215027): moving to
n-gram only after two drafts in a row had a token confirmed saves 7.59% against
7.19% for the plain rule (f 1), changes drafter 27.2 times per 1,000 tokens
against 54.9, and is +0.17% on DFlash-friendly workloads where the plain rule
is -1.06%. Rerun here, `rule_variants.py` gives the committed CSV exactly. Its
header says the five rules were compared on all prompts, not held out.

**Changed.** These files were written this morning (afd30a2) and no job has
run from them, so they are extended in place; defaults are what afd30a2 did.

- `code/step_drafter.py`, `run_step.py`: the general rule of
  `rule_variants.py`. `--step-t` (confirmed tokens to move to n-gram),
  `--step-stay` (to stay; default the same as t), `--step-two` (two drafts in a
  row). With no option the behaviour is unchanged.
- `code/dtai6s_job.sh`, `submit_dtai6s.sh`: a second arm, `step2`
  (`--step-two`), in its own directory `..._combined_step2_p<piece>`. Default
  arms are now `off ng pass step step2`.
- `code/dtai6s_check.py`: reads both arms, checks each record's settings
  against its arm, and compares step2 with step.

**Tested offline only.** `test_step_drafter.py` 45 checks (each rule variant
against a scalar reference step by step; two in a row changes drafter less on
chance matches and moves one step later on a copied span). `test_dtai6s.sh` 41
checks. `test_combined_drafter.py` and `test_dtai6.sh` still pass. Nothing ran
on a GPU.

## 5 Dec 2026 (later): the per-step rule written as a drafter mode, with its GPU job (dtai6s); not submitted

**Why.** `analysis/drafter-designs` simulates a rule that chooses the drafter
every step on the GPU and never skips DFlash's drafting pass: 7.2% [5.6, 8.9]
of decode time against always DFlash k 7 (`step_sim.csv`, row `lag-1 rule, t
held out`, f 1), against 4.0% for the 32-token window router at the same cost
(`router_live_v2/report_card.csv`, sync 1). Rerun here, `step_sim.py` gives a
`step_sim.csv` identical to the committed one.

**Written, all new files; nothing existing changed.**

- `code/step_drafter.py`: the rule, on top of `combined_drafter.py`'s classes.
  N-gram drafts a step when its draft at the previous step had at least `t`
  leading tokens confirmed (t 1). DFlash's pass runs every step; the choice is
  one `torch.where` per row. No zero-token call to DFlash and no CPU read-back,
  the two parts of mode `router` least certain to work in the engine.
- `code/run_step.py`: its launcher (`--step-t`), built from `run_combined.py`'s
  own functions and guards.
- `code/dtai6s_job.sh`, `submit_dtai6s.sh`, `dtai6s_check.py`: dtai6's job with
  one more arm, `step`. Default arms `off ng pass step`, 30 prompts, walltime
  00:25:00, the same two pieces and the same result directories as dtai6, so
  finished arms are shared. If a dtai6 job of the piece is queued under the
  same user, only `step` is submitted, so two jobs never write one directory.

**Tested offline only.** `python3 code/test_step_drafter.py`: 33 checks (the
rule against a scalar reference step by step, one and two requests; copied and
fresh spans; DFlash called every step and never with zero tokens; slot reuse;
the launcher). `bash code/test_dtai6s.sh`: 38 checks, and it runs
`test_dtai6.sh` first (37, all pass). `test_combined_drafter.py` still passes.

**Not tested.** Anything in vLLM or on a GPU. Not submitted.

**What to expect from the job** (simulation, `step_sim.csv` by workload): code
edits 37.6% saved against DFlash k 7, QA 0.5%. Chat and Spec-Bench lose 0.5 to
8.6% in simulation; neither is in these two pieces.

## 5 Dec 2026: per-step drafter designs simulated; Sahil's 4 Dec work checked

**Checked** (no files of Sahil's changed). The replay reproduces every recorded
n-gram k 5 and k 11 step on all 2,729 prompts while the run wrote greedy's
tokens (an independent walk over the acceptance cells: 0 disagreements).
`router_live_v2` retrained from scratch gives a `report_card.csv` identical to
the committed one. Offline tests all pass: replay 24, combined drafter all,
dtai5 41, dtai6 37 (these two need torch), router_v1 20, router_live_v1 16
(these need scikit-learn 1.8.0, as pinned). The vLLM v0.33.0 lines cited in
`notes/2026-12-04-combined-drafter-source-check.md` say what the note says.
Two small corrections to `notes/2026-12-04-router-status-for-devansh.md`: the
two timing measurements of an arm differ by 0.2% per prompt at the median and
0.5% on average (not 0.24% and 0.30%); and k 11 steps cost about 1% more than
k 5 steps, so pricing k 7 at k 11's step time slightly overcharges n-gram.

**New: `analysis/drafter-designs/`.** `step_sim.py` prices drafters that choose
per step, per row, on the GPU. A one-parameter rule (n-gram when the previous
step's n-gram draft had at least one token confirmed) saves 7.2% (5.6 to 8.9)
against always DFlash k 7 with DFlash's drafting pass still running, against
6.6% for `router_live_v2`'s trained router with the pass skipped. Since it needs
no CPU read-back and works row by row, it is not limited to batch 1. With the
pass skipped when the CPU sees the choice two steps late: 7.7%. Upper bounds:
14.7% per step with the pass running, 13.3% verifying both drafts each step.
Table, per-workload numbers and limits in the folder's README.

**Next.** Add the per-step rule as a mode of the combined drafter and run it in
dtai6 beside the window rule.

## 4 Dec 2026 (late night): job scripts for the combined drafter's first GPU test (dtai6); not submitted

Four new files, tested offline only (`bash code/test_dtai6.sh`, 37 checks,
stub engine). Nothing was submitted.

- `code/dtai6_job.sh`: one workload, batch 1, dtai3's timing-cell settings,
  six arms each in its own process and all with the engine in-process: off,
  stock n-gram k 7, and the launcher in modes passthrough, dflash, ngram and
  router (threshold 2.75). Results go to `gh200d6_*`; a rerun skips arms that
  finished.
- `code/submit_dtai6.sh`: two pieces, code edits 8K and QA 2K, 30 prompts,
  30 minutes each. Plan only without `GO=1`.
- `code/dtai6_check.py`: reads a piece. Output of every arm against off,
  the drafter's counts against its mode, the sync fraction (with the retrain
  command), the scan cost, and the router's saving.

The stub engine does not build a drafter, so these tests show the plumbing
only. Whether the combined drafter runs at all is what the job is for.

## 4 Dec 2026 (night, later): the rule checked against the drafter's own measure

`analysis/offline-router/router_live_v2/live_measure_check.py` recomputes the
threshold rule's saving with `ng_prev` as `code/combined_drafter.py` measures
it (n-gram drafts scored at the steps the engine takes). Result in
`LIVE_MEASURE_CHECK.md` next to it: at sync 0 the rule saves 4.0% [2.3, 5.7]
against 4.2% [2.5, 6.0] with the measure it was tuned on. The drafter's
measure reads higher after a DFlash window, so run the launcher with
`--combined-tau 2.75` for sync 0 (model.json has 2.5). Two steps of lag cost
nothing measurable. The script's training-measure rows equal the report
card's threshold-rule rows, which checks it against the trainer.

## 4 Dec 2026 (night): combined drafter and its launcher written; not run on a GPU

After the source check (`notes/2026-12-04-combined-drafter-source-check.md`),
three new files. Nothing existing was changed and nothing was submitted.

- `code/combined_drafter.py`: a DFlash drafter with the GPU n-gram drafter
  inside it. DFlash is called every step, with zero draft tokens when n-gram
  drafts, so it stays in step. Modes: `passthrough`, `dflash`, `ngram`,
  `router` (the threshold rule of `router_live_v2`).
- `code/run_combined.py`: starts the harness with that drafter. Puts the
  engine in-process, replaces the function that builds the drafter, keeps the
  token history on the GPU. Refuses an outdir without "combined" in its name,
  and exits 1 if no combined drafter was built.
- `code/test_combined_drafter.py`: 58 checks against stubs, all pass
  (`python3 code/test_combined_drafter.py`).

Untested, needs a GPU: everything that touches vLLM, and all timing. Known
gap that needs no GPU: the rule's `ng_prev` is measured here at the steps the
engine takes, not along n-gram's own chain as in training, so the threshold
(2.5, scenario `sync 0`) has not been checked against this way of measuring.

- Dead end: the first plan was to detect a reused request slot from its token
  count. The request state's `add_request` is ordinary Python, so the drafter
  wraps it and is told directly.

## 4 Dec 2026 (evening): n-gram replay run on DeltaAI; live router retrained

`code/ngram_replay.py` ran on the DeltaAI login node from Sahil's clone
(`/work/nvme/bikd/ssashi/Speculative_Ladder/repo`, with `LADDER_ROUTER`
pointed at the workload files under dagraw2's `data/router`), 133 s. All 2,729
prompts rebuilt to their recorded token counts and every prompt's recorded
n-gram steps reproduced (`results/gh200r_replay/replay_validation.csv`). The
live router was retrained with exact n-gram k 7
(`analysis/offline-router/router_live_v2/`): 4.0% to 6.6% on held-out
documents, against 3.2% to 5.7% from the estimate.

- dagraw2's `repo` directory on DeltaAI is owner-only; his `data`, `results`
  and `logs` are group-readable. A teammate works from their own clone.
- DeltaAI logs in with the NCSA username (`ssashi`, not the NetID) and NCSA
  password plus Duo; with keys in the agent, add
  `-o PubkeyAuthentication=no` or the server disconnects first.

## 4 Dec 2026 (later): a router trained for a combined drafter

Read vLLM v0.33.0's model runner: it holds one drafter and one draft length,
and DFlash has a path that takes in hidden states without drafting. So a
drafter of our own (DFlash with n-gram inside) could change draft source
inside a request. `router_v1` does not fit that drafter (four arms, needs the
target's log-probabilities), so a second router was trained for it:
`analysis/offline-router/router_live_v1/` (two arms at k 7, features the
drafter has for free). Simulated saving against always DFlash k 7 on held-out
documents: 3.2% to 5.7%, depending on the unmeasured cost of keeping DFlash
warm (`train_live_router.py`, `report_card.csv`). The drafter itself is not
written. Nothing ran on a GPU.

- Dead end: one test expected a window-ceiling value worked out wrongly by
  hand (1.5, the true cheapest path is 2.0); the code was right, the test was
  corrected.

## 4 Dec 2026: router groundwork built; nothing run on a GPU

- Three pieces, all new files, evaluated in
  `notes/2026-12-04-router-groundwork.md`. The dtai4 jobs queued on 3 Dec
  (3717776 to 3717799) read none of them and no file they read was changed.
- **dtai5, the DFlash resume test** (commit `772abc4`): harness
  `code/run_benchmark.v5e.py` (v5d plus `--resume-answers`, `--resume-n`),
  `dtai5_job.sh`, `submit_dtai5.sh`, `push_dtai5.sh`, `dtai5_check.py`,
  `test_dtai5.sh`. Not submitted. To queue:
  `bash submit_dtai5.sh` then `bash submit_dtai5.sh GO=1` (3 jobs).
- **Frozen window router v1** (commit `092c872`):
  `analysis/offline-router/router_v1/`. Trained and scored with
  `python3 analysis/offline-router/router_v1/train_router.py`. Simulated
  saving against always DFlash k 7: 8.9% held out by source document, 7.7%
  held out by task family, 4.0% and -1.0% without the previous window's two
  features (`report_card.csv`).
- **n-gram replay** (commit `0a57e1f`): `code/ngram_replay.py`,
  `code/test_ngram_replay.py`. Not run on real prompts: they exist only on
  DeltaAI. To run: `$LADDER_VENV/bin/python3 code/ngram_replay.py` from the
  repo root.
- Offline tests run on a laptop: `bash code/test_dtai5.sh` (41 pass),
  `python3 analysis/offline-router/router_v1/test_router.py` (20 pass),
  `python3 code/test_ngram_replay.py` (24 pass); `test_dtai4.sh` (55) and
  `test_dtai3.sh` (47, 3 skipped) still pass.
- Estimate that was wrong: the resume test was budgeted at 0.3 GPU-hours.
  The planner, from the stored dtai3 answers, gives 24 minutes of GPU time,
  about 0.4 GPU-hours, after putting every prefix length in one process per
  arm (9 model loads instead of 27).
- Decision: the resume test sends all prefix lengths with one 256-token cap
  and prefix caching off. Reason: load and warm-up cost more than the
  generation, the comparison needs only the first 8 steps and the next 64
  tokens, and with caching on a prompt at N = 128 would reuse the prefill of
  the same prompt at N = 32.
- Read from the vLLM v0.33.0 source, not assumed: the n-gram proposer fills
  draft slots it cannot fill from a match with the last sampled token, and
  fills every slot that way when nothing matches. Those slots are verified
  like any draft, so n-gram can be "accepted" with no match where the answer
  repeats a token.

## 3 Dec 2026: plan to 8 Dec, dtai4 job scripts, offline router analysis

- No entry was written on the day; this one records it.
- `notes/2026-12-03-plan-to-dec8.md`: the plan and its evaluation. Step 1
  became six pieces (chat QA 2K and the raw 18 Nov repeat cell, under three
  compile caches) and step 7 one run per file.
- `code/dtai4_job.sh`, `submit_dtai4.sh`, `push_dtai4.sh`, `dtai4_check.py`,
  `test_dtai4.sh` (commit `1f9be57`); commands in
  `notes/2026-12-03-dtai4-jobs.md`. Queued the same day as jobs 3717776 to
  3717799 (steps 1 and 2).
- `analysis/offline-router/` (commits `6d73da9`, `15ca4b7`, `23070c3`):
  `python3 analysis/offline-router/load_batch1.py`, `router_request.py`,
  `window_sim.py`. Results in its `README.md`.
- Dead end, small: commit `6d73da9` went out with eight uncorrected figures
  in the README because a correction script failed and the push ran anyway;
  `15ca4b7` fixed them 10 minutes later. Cause: commands chained so that a
  failed step did not stop the push.
- Estimates that were wrong: step 1 was planned at 0.1 GPU-hours and came to
  about 0.5 once it became six pieces; step 7 was planned at 4 GPU-hours and
  is about 2 as one run per file.

---

## 2 Dec 2026 (night): earlier jobs set against dtai3

- Every earlier result set (`results/a40`, `a40_c10`, `a100`, `gh200`) compared
  with dtai3, never pooled: raw against chat on the same 525 prompts, QA by
  GPU, load in both formats, Sahil's repeats, and end-to-end speedups with
  prefill. Numbers in `notes/2026-12-02-dtai3-complete.md` section 5.
- New script: `code/past_vs_dtai3.py`.
- Correction: dtai3's load cells are not QA only; they also cover code,
  summarisation, few-shot and multi-doc QA at 2K and 8K.

## 2 Dec 2026 (later): dtai3 full analysis written up

- Thinking-mode cells analysed, plus padding speedups, Spec-Bench and
  cross-validated simple routers; numbers added to
  `notes/2026-12-02-dtai3-complete.md` section 4.
- New scripts: `code/dtai3_router_cv.py`, `code/dtai3_method_checks.py`.
- A longer report with charts is in a doc in Devansh's Claude account; the
  note above is the record in the repo.

## 2 Dec 2026: dtai3 complete

All 271 queued pieces plus the smoke piece finished (303 cells, 705 arm rows),
none failed or timed out; pushed `5779d75`. Audit: every cell has a row per
arm, chat format, full per-request acceptance and logprobs; no planned cell is
missing. Headline results in `notes/2026-12-02-dtai3-complete.md`: the
crossover holds in chat format and its position depends on how much the answer
copies (2K to 8K for code edits and multi-doc QA, 16K agent traces, 32K code
and RAG-quote, not before 32K for QA); a per-prompt router could be 7.0%
faster than each workload's best single arm (10.5% than DFlash k 7
everywhere), concentrated in code edits, multi-doc QA, code, agent and
RAG-quote; repeated-sentence padding distorts winners, real and LLM padding
agree. Scripts: `code/dtai3_speedups.py`, `code/dtai3_first_look.py`.

## 29 Nov 2026 (evening): 157 of 271 dtai3 pieces done; 25 limits too tight

**State at 20:40.** 157 pieces finished, 114 waiting, none failed or timed
out; 12.2 GPU-hours used; ghx4 jobs ahead of ours fell from 729 to 493 in 23
hours. Tiers 0 and 1: 61 of 95 and 90 of 109 done; tier 2: 6 of 45; tier 3: 0
of 22. Results pushed (`0218906`): 172 cell directories, every one with a row
per arm, chat format, full per-request acceptance and logprobs.

**Same tokens as the off arm**, over every workload and length with an off
run: n-gram k 5 1,419 of 1,422 prompts, n-gram k 11 1,416 of 1,422, DFlash
k 7 1,840 of 1,850, **DFlash k 15 948 of 1,850 (51%)**, and 0 of 25 at 32K for
both QA and summarisation.

**Answer lengths** were guessed for the planner; measured means (tokens):
code 672 (guessed 300), WildChat 802 (550), Spec-Bench QA 296 (150); others
at or under the guess (agent 139, mdqa 7, fewshot 39). `OUT` in
`submit_dtai3.sh` now holds the measured values. With them, pieces ran at a
median 0.94 and at most 1.54 times the expected time, so `RETIME` now uses
1.7 times plus 1.5. Code pieces had come within 88% of their 15-minute
limits. 25 waiting pieces had limits below 1.69 times their corrected
expected time (qa2s1 qa2s3 qa8s1 qa8s4 code32as1 summ2as1 chat2s1 chat2s3 chat8ts1 chat8as2 cea2s1 cea2s3 cea8s1 cea8s3 cea8s4 cea16ts2 cea16as1 twRs1 twRs2 twRs3 twRs4 twAs1 twAs2 twAs3 twAs4); they are cancelled and resubmitted at their planned
limits, then retimed. About 18.6 GPU-hours expected for what is left.

## 28 Nov 2026 (evening): first 35 dtai3 pieces checked; DFlash k=15 is not lossless

**State at 21:00.** 35 pieces finished (every one a 20-minute piece; no
30-minute piece had started), 166 waiting, none failed. Tier 2's first
submission was refused ("Resource temporarily unavailable", sbatch's retries
used up), so `submit_dtai3.sh` now paces submissions (`PACE`, default 0.5 s)
and skips pieces already queued or finished; tiers 0, 2 and 3 then went in.
Results pushed (`57b0123`).

**Checks on the 35 pieces** (results/gh200r):
- Workload manifest against an independent build: all 39 files that do not
  depend on download shards or on DeepSeek are byte-identical.
- Every cell has one row per arm, chat format, `per_request_spec_seen` and
  `logprobs_seen` equal to the prompt count.
- Natural stops: agent and padding-test 100%, RAG-quote about 95%, MT-bench
  92%, code edits 68 to 98%, WildChat 36 to 62% (long answers reach 1,024).
- Same tokens as greedy (off arm, or the majority where off has not run yet):
  the off arm with and without logprobs, 190 of 190 prompts; n-gram k 5 and
  DFlash k 7, all but a few long WildChat answers that drift after 300 to 970
  tokens; n-gram k 11 likewise (in the raw-format dtai2 runs it diverged).
  **DFlash k 15 is not**: 3 of 50 WildChat 2K prompts identical, 24 of 78
  MT-bench, 24 of 62 RAG-quote 2K, about 80% of code and agent prompts, often
  within the first 10 to 90 tokens and sometimes at the first token. Every
  run used the same DFlash snapshot (`9b41424b`) and the same attention
  backend (FlashAttention 3, in the logs), so it is neither. Consequence: k 15
  rows time a different text, and its step labels align to greedy only up to
  the first divergence, which is computable per prompt.
- Time: every piece took 1.8 to 8.1 minutes against 20; actual over expected
  at most 1.35. So `submit_dtai3.sh RETIME=1` lowers waiting batch-1 pieces'
  limits to the expected time times 1.5 plus 1.5 (10, 15 or 20 minutes for
  218 of them); load and thinking pieces keep theirs until one has run.
  `dtai3_job.sh` now skips, on a rerun, a cell that already has a row per arm.

## 28 Nov 2026 (later): dtai3 re-planned into 272 pieces of 30 minutes or less

**Why.** 84 of the 103 queued pieces had 1-hour limits, ghx4 had 5,195 jobs
waiting, and the feeder's route (ghx4-interactive) bills twice. On 18 Nov the
30-minute pieces were the ones backfill started. The feeder was stopped
(`touch ~/STOP_FEEDER`) and its one move (3689743) put back on ghx4.

**What changed.** `submit_dtai3.sh` now plans from measured numbers (dtai2
per-request prefill and decode per arm and length, dtai2 load cells, the smoke
piece's 45 to 130 s per-arm load) at the worst case, and splits pieces until
each fits 27 minutes; `dtai3_job.sh` gained the half cells it splits into
(`t1` `t2` `t0` `tn` `a1` `a2` `c<N>n` `c<N>d`, and the thinking ones), whose
parts together run exactly the whole cell's arms. 272 pieces, 125 at 20
minutes and 147 at 30, about 31.5 GPU-hours expected (the old model said 41).
`test_dtai3.sh` 64 of 64 with the tokenizer, `test_dtai2.sh` 116 of 116.

**Next.** Cancel the waiting 1-hour pieces, resubmit by tier (1, 0, 2, 3), no
feeder.

## 28 Nov 2026 (night): dtai3 smoke passed; all 103 pieces queued

**Setup on DeltaAI.** Devansh has no venv of his own there; every dtai2 job
ran on Sahil's (`/work/nvme/bikd/ssashi/Speculative_Ladder/vllm033_gh200`), so
dtai3 uses it too (`export LADDER_VENV=...` before `deltaai_env.sh`). The
workload build ran in a separate `buildenv` under `$LADDER_ROOT`, which needed
`jinja2` added (transformers applies chat templates with it and does not
install it). `PROJ=... ACCOUNT=... source deltaai_env.sh` drops `ACCOUNT`
when the source returns; export both first. `test_dtai3.sh` 59 of 59 on the
login node with the real tokenizer. DeepSeek step: 404 requests, all ok
after one top-up (the first run stopped at HTTP 402, insufficient balance).

**Smoke piece, job 3689701** (QA 2K, 4 prompts, cells `t a l`, all exit 0).
Every row `finished_stop` 4 of 4: in chat format every answer ended on its
own, about 580 tokens each. `per_request_spec_seen` 4 in every `a` row, and
`logprobs_seen` 4 in the `l` row, so logprobs work on vLLM 0.33.0 with Model
Runner V2. DFlash k=15 wrote 2,340 tokens against 2,330 for every other arm:
it changed at least one output, the dtai2 divergence again (question to
Sahil in HANDOFF).

**Queued.** Tiers 1, 0, 2 and 3, in that order, jobs 3689743 to 3689845 on
Devansh's allocation; `dtai3_feeder.sh` in tmux session `build` moves them
through ghx4-interactive one at a time, first 3689743 (`ragquote` 2K).

## 28 Nov 2026: dtai3 third check; a logprob cell and Spec-Bench added

**Why.** Before queueing, a line-by-line check, and a look at what recent
drafter-routing work trains on (note section 1b). SpecRouter (NeurIPS 2026)
and WhiFlash (EMNLP 2026 Findings) both route per draft-verify step, because
the best drafter changes inside one answer; that is a likely reason our
per-prompt router found no signal. A step-level router needs the target's
confidence at each position, which no row carried.

**Added.** Harness v5d `--logprobs N` (off arm only; v5d had produced no row,
so it was changed in place, version `v5d-2026-11-28`); the `l` and `lT` cells
(the off arm with top-5 logprobs at every generated position) beside every
acceptance cell; Spec-Bench's six categories as `sb_*` workloads (translation
and math were in no dtai3 workload). 104 pieces, about 41 GPU-hours by the
rough model, which overestimates (33% at 2K against the dtai2 off arms).

**Fixed.** `mix` paired a 2K and a 32K prompt of the same document in 23 of
52 rows (now each document once); `gen_router_ai.py` left deepseek-flash's
thinking mode on, now the default per DeepSeek's docs (reasoning would have
spent `max_tokens`; now `"thinking": {"type": "disabled"}`); `push_dtai3.sh`
now gzips per-request files. Five pieces that needed 2 hours were split.

**Checked.** `test_dtai3.sh` 59 of 59 with the real tokenizer, `test_dtai2.sh`
116 of 116, `gen_router_ai.py` pilot against a mock that rejects thinking on
(10 of 10), rebuilt `mix` and `sb_*` audited.

**Next.** On DeltaAI: build, smoke piece (now `t a l`), then tiers. Note that
pieces moved by the feeder are charged at twice the rate.

## 25 Nov 2026: router data job set (dtai3) built, not submitted

**Why.** The 24 Nov reports found that every prompt measured so far was sent
as raw text without the chat template (Qwen3-8B never ends its answer: 0 of
525 no-speculation outputs hold an end-of-text token), that 16K was never
measured and tasks never above 8K, and that per-prompt routing is not
learnable from the current prompts because no task varies its instruction.
This job set collects the data a router needs: chat format, 2K to 32K, load,
and request types where copying varies.

**What was added** (nothing existing edited): harness v5d (`--prompt-format
chat`, `--thinking`, multi-turn rows), `build_router_workloads.py`,
`gen_router_ai.py` (DeepSeek-written prompts; key from the environment only),
`router_cell.sh`, `dtai3_job.sh`, `submit_dtai3.sh` (tiers S, 0 to 3, 93
pieces; about 34 GPU-hours by a rough model), `dtai3_feeder.sh`, `push_dtai3.sh`,
`test_dtai3.sh`. Full design, costs and commands:
`notes/2026-11-25-router-data-jobs.md`.

**Checked offline.** The builder ran on the real sources; the first rows of
the QA and 2K/8K task files reproduce the raw runs' prompts exactly.
`test_dtai3.sh` passes 53 of 53 with the real tokenizer; `test_dtai2.sh` still
passes 116 of 116. The DeepSeek step was tested against a local mock of the
API only.

**Second check, same day (commit after 7e816c1).** Six problems found and
fixed before any job ran: duplicate ids in `mix`; the length cut dropping one
of the item's own passages in 13 of 27 multi-doc QA 32K rows and in 27 of 104
padding-test rows; 4 repositories shared between 32K `code` and 32K `qa`;
acceptance labels for k 5 and 7 approximated from the k 11 and 15 arms, the
ones that diverge from greedy (the `a` cell now measures all four arms); the
DeepSeek key able to reach jobs through `--export=ALL` (now `env -u`), and the
estimate run with the system python; four pieces over 1 hour (now split).
A rebuild audits clean; details in section 9 of the note.

**Next.** Build the workloads on DeltaAI, run the smoke piece (`TIERS=S`), read
its log against the note's checklist, then tier 0.

## 18 Nov 2026: task-type pieces, 30-minute limits, and a cost model

**What ran.** The eight task-type pieces (`PIECESET=task`, jobs 3627816 to
3627823) were submitted at 17:31 and sat behind about 2,700 jobs. Cutting
their limits from 1 hour to 30 minutes (`scontrol update JobId=<id>
TimeLimit=00:30:00`; users can lower a waiting job's limit, not raise it) let
the backfill scheduler fit two of them into gaps in ghx4-interactive: 2K code
completion (3627816, 8 min 9 s) and 2K summarization (3627817, 10 min 13 s).
Measured 1-hour pieces had taken 7 to 15 minutes, so 30 minutes leaves about
twice the margin. The other six, and Sahil's copies (3628697 to 3628700), are
still waiting; the feeder in tmux session `feeder` moves them one at a time.
Pushed as commit 3906586 with `push_dtai2.sh`.

**What they show.** DFlash beats n-gram by 67 to 70% at 2K on code completion
(2.79x vs 1.68x), summarization (1.91x vs 1.12x) and QA alike. The diverging
pair (n-gram k=11, DFlash k=15) gives identical outputs on all 50 prompts of
both tasks, as on QA.

**Cost model.** `code/cost_model.py` (new) backs a per-step cost R out of
every batch-1 QA arm, fits one constant per drafter, and tests it on the task
and output-length arms it never saw: R = 1.25 (DFlash), 1.02 (n-gram), flat
with length; held-out error 1.2% mean, 3.6% worst. Write-up in
`notes/2026-11-18-cost-model.md`; claim updates (C7, C9, C12, C13 on the
GH200) at the end of `paper/claims.md`. `notes/2026-11-18-gh200-results.md`
regenerated with the task section.

**Checkpoint 2** was built from these numbers. Its 8K task numbers are a
projection (2K results scaled by the QA length effect), labelled as such.

**Next.** Push the remaining task pieces as they finish and rerun both
scripts. Add a code-editing workload (InstructCoder), the copy-heavy case
most likely to flip the winner (owner: Devansh). Bootstrap intervals.

## 16 Nov 2026 (evening): first GH200 jobs, a stuck queue, and dtai2 in 1 h pieces

Devansh, on DeltaAI with Sahil's venv (`/work/nvme/bikd/ssashi/Speculative_Ladder/vllm033_gh200`),
models from `/work/nvme/bikd/dagraw2/Speculative_Ladder/hf/hub`, and the
workloads copied from `/projects` to `/work/nvme/bikd/dagraw2/Speculative_Ladder/data/longbench_v2`
(sha256 equal to the originals: 2K `3faddda8...`, 8K `ba1a7534...`, 32K `5704c985...`).

**Jobs, all on `ghx4`, account `bikd-dtai-gh`.**

| job | what | walltime | outcome |
|---|---|---|---|
| 3612174 | smoke on harness v5c, 2K, 5 prompts, off / ngram_gpu 5 / dflash 7 | 1 h | COMPLETED 7:01. Smoke gate passes; 15 of 15 requests carry engine timing |
| 3612175 | the same smoke, submitted twice by a paste | 1 h | cancelled while pending, never ran |
| 3612400 | `c1-2K` cells `k0 pre` | 1 h | COMPLETED 10:08, all checks of section 8.5 that apply pass (below) |
| 3612403 | `profile` | 4 h, then 2 h | cancelled after 13 h pending |
| 3612438 | `c1-2K` cells `core loopA acc rep` | 10 h, then 6 h | pending 13 h |
| 3612461 to 3612465 | `c1-8K c1-32K conc-2K conc-8K conc-32K` | 12 to 16 h, then 6 to 9 h | pending 13 h |
| 3614889 | `profile` cells `t64 t512` | 1 h | started 18:03 (51 min after submitting), COMPLETED 10:29; 3 + 3 arms, none failed |
| 3614890 | `profile` cells `nsys2K nsys32K` | 1 h | started 18:04, COMPLETED 7:34; 2 + 3 arms, five `.nsys-rep` files in `gh200v2_nsys/nsys/` |

**What the first two jobs showed.**

- GH200 off arm at 2K, c=1: 1.55 s per prompt against 7.86 on the A40, a factor of 0.199.
  Engine start is about 3 minutes per arm.
- `k0` (DFlash k=7 under the schedule `1-1024:0`): vLLM 0.33.0 accepts it. The schedule reads
  back as `[[1, 1024, 0]]`, the engine counts 0 drafts, and all 50 outputs are identical to the
  off arm's by sha1. Carrying the idle drafter costs +3.1% (79.7 s against 77.4 s), above the
  0.03 to 0.8% spread of repeated arms.
- `pre` (one output token): 3.2 to 3.3 s for 50 prompts on every arm, about 4% of the off run.
- `speculator_class` is `DFlashSpeculator` (5 layers, full attention, no causal flags set).
- Every row: Model Runner V2, one async state, no warm-up prompt measured, engine timing on all
  requests.

**The queue.** At 17:08, 2747 jobs were waiting on `ghx4` (148 of 150 nodes allocated, 2 in
the `ncsa_test` reservation) and ours ranked 1057th of 1857 by priority (fairshare 1497, age
about 280). No per-user limit is set on the association or the QOS. `sshare` lists four users on
`bikd-dtai-gh` (dagraw2, ntalati, ssashi, yichaoy2): the 100 hours `accounts` shows may be one
pool for all four, not 100 each. Not yet confirmed.

**Pieces.** Nothing asking for 2 h or more started in 13 hours; both 1 h jobs started within 20
minutes. `dtai2_bundle.sh` and `submit_dtai2.sh` now take `PIECE`, `ONLY_NGRAM_GPU`,
`ONLY_DFLASH` and `WALL_H` (see "pieces" in `dtai2_bundle.sh`), and `dtai2_pieces.sh` submits the
remaining c1 and conc cells as 46 pieces of 1 h, each under 40 minutes at the 2K factor. Each
piece runs its own off arm; results go to `gh200v2_*_p<tag>`. Offline tests: 103 pass.

nsys is found on the compute nodes at `/opt/nvidia/hpc_sdk/Linux_aarch64/25.5/compilers/bin/nsys` (Nsight Systems 2025.3.1) with no module loaded. At 23:55 the six whole-bundle jobs were estimated to start 18 Nov 12:44.

Next: since 3614889 and 3614890 started within an hour, first a trial of three pieces
(`ONLY_PIECES="c1-32K:prek0 c1-2K:coreD2 conc-32K:c2"`: the 32K factor, both filters, the largest
piece), then cancel 3612438 and 3612461 to 3612465 and submit the other 43 with `SKIP_PIECES` set to
the same three. Results are pushed with `push_dtai2.sh` (first push 9d46c9b). The analysis scripts must read `gh200v2_*` and `gh200v2_*_p*` together.

---

## 16 Nov 2026: dtai2 revised after an outside review (not submitted)

No jobs run, no GPU hours spent. An adversarial read-only review of commit
`44e5a02` (repository, vLLM at tag `v0.33.0`, NCSA's DeltaAI pages) returned
"run with changes". Findings and what changed:
`notes/2026-11-16-dtai2-proposed-jobs.md`, section 10.

**Found:** harness v5 reads `RequestOutput.metrics` under field names vLLM
0.33.0 does not have, so it reports no per-request timing although the engine
records it; v5 warms up on the first two measured prompts with prefix caching
on, so their timed prefill is a cache hit; the three jobs of each kind shared
one results directory, which makes `ksweep.sh`'s row count fail in each
(reproduced with stubs: both exit 1); `SEED`, `TEMP`, `PLMIN`, `PLMAX` in the
submitting shell reached every cell; the `k0` cell does not measure "upkeep
alone"; the claim that no speculative arm was ever repeated is false (ten
were, across jobs, within 0.03 to 0.8%); the 32K fit identifies P and t_d
only with help from the engine logs, and not R_draft or c.

**Changed:** new `code/run_benchmark.v5c.py` (a variant of v5b: engine timing
under the tag's names, warm-up on two prompts that are not measured, abort on
an unreadable schedule or on drafts under an all-zero schedule), used by every
dtai2 cell; `dtai2_bundle.sh` (bucket in every results directory, wider
`unset` list, domain cells measure the file less its two warm-up prompts);
`nsys_v5.py` (profiles the harness named in `LADDER_NSYS_HARNESS`);
`submit_dtai2.sh` (engine start from `SMOKE_LOG`, stricter smoke gate, 4 h
floor for the profile job, prompt counts plus two); `test_dtai2.sh` (74
checks, all pass; the two mutations that had slipped through now fail).
`run_benchmark.v5b.py` is kept and no longer used. Untouched: `ksweep.sh`,
`run_benchmark.v5.py`, `make_domains.py`, `deltaai_env.sh`.

**Cost, restated (RULES section 7):** 73.8 GPU-hours at A40 speed with
3 minutes of engine start per arm, of which engine start is 13.8; about 88
at 6 minutes. Still a ceiling from per-arm arithmetic, not a floor from a
job that ran. Whose allocation: not decided.

**Before anything is submitted:** the smoke job validated v5, so rerun it on
v5c, then submit in the order of the note's section 7.

```bash
LADDER_RUN=$PWD/run_benchmark.v5c.py bash submit_ksweep.sh PART=ghx4 BUCKETS=2K LIMIT=5 K_NGRAM=5 K_DFLASH=7 GO=1
bash submit_dtai2.sh SMOKE=<dir> SMOKE_LOG=<log> BUNDLES=c1-2K CELLS="k0 pre" GO=1
```

**Not verified:** anything on DeltaAI, including that the all-zero schedule
runs and that the timing fields are non-zero in a real row.

---

## 16 Nov 2026: proposed DeltaAI job set, dtai2 (not submitted)

No jobs run, no GPU hours spent. Ten proposed DeltaAI jobs, to be submitted
only after Sahil's smoke job passes. Full rationale, the evidence behind each
cell, the vLLM 0.33.0 source it relies on, cost, and a verification checklist:
`notes/2026-11-16-dtai2-proposed-jobs.md`.

**New:** `code/dtai2_bundle.sh` (one job runs several k-sweep cells for one
purpose on one GH200), `code/submit_dtai2.sh` (checks, cost estimate, smoke
gate, submits only with `GO=1`), `code/run_benchmark.v5b.py` (a variant of
harness v5, which is untouched: `--k-schedule` for vLLM's
`num_speculative_tokens_per_batch_size`, and a record of the DFlash
checkpoint's config; only the `k0` cell uses it), `code/merge_domains.py`
(one domain-balanced file per bucket from `make_domains.py`'s output),
`code/nsys_v5.py` (harness v5 under Nsight Systems), `code/test_dtai2.sh`
(offline tests, stubs only: 63 checks, all pass). Unchanged: `ksweep.sh`,
`run_benchmark.v5.py`, `make_domains.py`, `deltaai_env.sh`.

**The jobs:** `c1-2K`, `c1-8K`, `c1-32K` (full k sweep, prefill-only cell,
per-prompt timing at every k, per-request acceptance at DFlash k 2, 4, 7, 15,
a DFlash k=0 cell that keeps the drafter current without drafting, a repeat);
`conc-2K`, `conc-8K`, `conc-32K` (one prompt set per bucket at every
concurrency, 128 / 128 / 48 prompts, with prefill cells); `dom-2K`, `dom-8K`,
`dom-32K` (LongBench v2 domains, balanced); `profile` (output length 64 and
512 at 32K, nsys at 2K and 32K).

**Why, in one line each** (details in the note): the filed ratios mix prefill
with decode, so measure prefill directly; DFlash's per-step cost at 32K grows
far faster with context than its own reads, so split upkeep from drafting and
profile it; DFlash accepts more at early positions when it drafts more (job
22569403), so measure acceptance at each k; the filed cells are mostly prose
QA, so add domains; the filed concurrency cells were about three rounds long;
no speculative arm has ever been repeated; no filed row has per-request
timing.

**Decided:** run every job once first. The second per-prompt timing pass
(`loopB`, for an oracle free of noise bias) is defined but off; the note says
when to add it. Results go to `results/gh200v2_*`, which nothing else writes.

**Cost, stated before running (RULES section 7):** about 72 GPU-hours at
A40 speed as a ceiling, domain jobs priced at the largest possible file. No
GH200 timing exists; `submit_dtai2.sh` rescales the estimate from the smoke
job's off row once it exists, and requests walltimes from the ceiling.

**Command, once the smoke job has passed:**

```bash
bash submit_dtai2.sh SMOKE=<smoke results dir> BUNDLES="c1-2K profile" GO=1
```

**Not verified:** anything on DeltaAI; whether vLLM 0.33.0 accepts an
all-zero k schedule for DFlash at runtime; which module provides `nsys`; the
per-domain document counts.

---

## 15 Nov 2026: DeltaAI bring-up scripts (plan items E19 to E21)

No jobs run, no GPU hours spent. Access to DeltaAI is confirmed, 100 hours
each, which answers the open question from 2 Nov: the hours are on GH200
nodes, which are ARM.

**New:** `code/build_deltaai.sh` (the pinned commit, torch and triton, built
for aarch64 and `sm_90` into a project-owned venv; a variant of
`rebuild_multiarch.sh`, which is untouched), `code/deltaai_env.sh` (sourced;
exports the `LADDER_*` paths and lists what is missing), `env/deltaai.md`.

**Changed:** `code/ksweep.sh` reads the allowed compute capabilities from
`LADDER_CAPS` (default `80 86`, so Delta behaviour is the same), loads the
modules a venv records in `ladder_modules`, and tags a GH200. It had never
run, so this is not an edit to a script that produced a result.
`code/submit_ksweep.sh` takes `PART=ghx4` and passes the account, 16 cores,
64 GB and a log path under `LADDER_ROOT`. `code/push_ksweep.sh` follows
`LADDER_ROOT`.

**Checked from the package indexes:** aarch64 wheels exist for torch
2.13.0+cu130, triton 3.7.1 and tokenspeed-triton 3.8.10.post20260920.

**Later the same day: DeltaAI moves to vLLM 0.33.0 on Model Runner V2.** The
plan was always to use V2 there, and the old pin cannot give both rungs one
runner. New: `code/install_deltaai.sh` (the PyPI aarch64 wheel plus torch
2.14.0+cu130; minutes, no compile) and `code/run_benchmark.v5.py` (requires
the V2 flag, records the resolved runner, aborts on a V1 fallback).
`ksweep.sh` and `submit_ksweep.sh` switch on `LADDER_MRV2=1`, which
`deltaai_env.sh` sets: harness v5, rungs `ngram_gpu dflash`, no sync off arm.
`ksweep_table.py` now refuses a ratio across vLLM versions or runners.
`build_deltaai.sh` is kept as the source-build fallback. Reasons and what was
read from the `v0.33.0` source are in `env/deltaai.md`. Not verified: which
CUDA build of torch the PyPI wheel expects.

**Not run:** the install or the build, on any machine. Unknowns are listed at the top of
`build_deltaai.sh`: the module that provides `nvcc`, whether every runtime
dependency has an aarch64 wheel, and whether vLLM's CMake builds with the
Cray gcc on ARM.

---

## 12 Nov 2026: outside evaluation recorded, harness v4, the k-sweep scripts

No jobs run, no GPU hours spent.

**An adversarial evaluation of the project** ("is there a paper here"), done
on 11 Nov from the brief and checked against primary sources, is recorded in
`notes/2026-11-12-independent-evaluation-and-k-sweep.md`. Verdict: not a
paper as it stands, a strong course project, a workshop measurement note
after the queued controls. Three new threats went into `paper/threats.md`
(19 to 21). Nothing was added to `paper/related-work.md`, because the sources
were read through a summarising fetch and not opened by eye.

**Two numbers recomputed from `results/a40/results.jsonl`, no GPU:**

- Weighted by time instead of by averaging ratios, the best fixed rung on a
  uniform 2K/8K/32K mix is n-gram (1.112x), not DFlash (1.060x), and best per
  bucket is 1.247x: 12.1% over best fixed, where the brief had 6.3%. With no
  n-gram at all, gating DFlash off at 32K is 1.193x against 1.059x.
- DFlash's best k is 7, the largest tested, at 2K, 8K and 32K. Within the
  filed sweeps adaptive k has nothing to adapt to. k = 11 and 15 at
  concurrency 1 are the open cells.

```bash
python3 code/ksweep_table.py results/a40 --assume-pin-defaults --exclude-job 22569403
```

**New under `code/`, all variants, no original edited:** `run_benchmark.v4.py`
(async state requested and recorded, rung `ngram_gpu`, `--domain`,
`--per-request-spec`), `make_domains.py`, `ksweep.sh`, `submit_ksweep.sh`,
`ksweep_table.py`, `push_ksweep.sh`. v4 was made from v3 by asserted string
replacement, each anchor required to match exactly once.

**`RULES.md` section 4** now carries the async-scheduling rule agreed on
2 Nov.

**Tested, and not.** Everything was exercised on a laptop against a stub
`vllm` module: the full arm loop, run ids, both guards, the per-request
files, the incomplete-job exit, the submitter's dry run, the table. Nothing
has run on Delta. The option names (`async_scheduling`,
`per_request_spec_decode_metrics`, method `ngram_gpu`,
`CompletionOutput.spec_decode_metrics`) were read from the vLLM source at
`bf13ecc2f`, not observed in a run. First job must be a `LIMIT=5` smoke.

**Cost estimate for the record, so it can be scored later:** default
all-domain grid, 18 arms per job, three jobs, floor 9.2 GPU hours wall and
4.6 charged on A40. Built from 7.9, 9.3 and 17.2 seconds per prompt (the
filed off arms) plus an assumed 3 minutes of load per arm.

---

## 2 Nov 2026 — literature settled, two assumptions withdrawn, plan rewritten

No jobs run, no GPU hours spent. Three documents' worth of reading, recorded in
`notes/2026-11-02-NEW-FINDINGS-adaptive-speculation.md` and summarised in
`notes/findings.md` under 2 Nov.

- 48-paper survey on adaptive draft length (theory, learned and bandit
  policies, confidence stopping, dynamic trees, serving engines, long context)
  and a seven-source check on multi-drafter switching (MetaSD, HedgeSpec,
  BanditSpec, H-Spec, SpecDiff-2, SpecInfer, vLLM #49112), with BanditSpec and
  the vLLM source at bf13ecc2f read in full.
- Direction fixed: a joint policy over rung and draft length with off as an
  action. The novelty statement is now six scoped clauses with the closest
  prior work named per clause (note, section 2).
- Withdrawn: the 1 Nov assumption that rung switching inside a request must be
  one-way (keep-warm makes DFlash resumable), and the mechanism the 8 Oct note
  attached to `R_draft` growing with context (the head never re-runs over the
  context; the measurement stands, the cause needs a profile).
- Found: prefix caching plus skipped drafter steps is vLLM issue #47930, and
  every filed run has prefix caching on. The caching-off control moves to the
  front of the queue.
- TODO gains a "NEW FINDINGS" section with the phase 1 and 2 queue.

## 13 Oct 2026 — Block 0 closed, harness v3, and the determinism floor

Nine commits: `710f4f4` through `c409802`. The day's result is C21 — at fixed
configuration the engine is bit-deterministic, which refutes C10's strong form
and makes every speculative divergence attributable to speculation. Everything
else here is the machinery that made that measurable.

### Getting files onto Delta

Every script below was written off-cluster and arrived the same way. Recorded
because it is the step a replay needs first and it is not obvious.

```bash
# from the laptop
ssh dagraw2@login.delta.ncsa.illinois.edu mkdir -p /projects/bikd/dagraw2/incoming
scp *.sh *.py MANIFEST.md5 \
  dagraw2@login.delta.ncsa.illinois.edu:/projects/bikd/dagraw2/incoming/

# on Delta
cd /projects/bikd/dagraw2/Speculative_Ladder/repo/new-research-path
cp /projects/bikd/dagraw2/incoming/* .
md5sum -c MANIFEST.md5        # eight OK lines, or do not run the file
```

**Do not stage to `/tmp`.** `/tmp` is local to each login node. Copying to
`dt-login01`'s `/tmp` and then working from `dt-login02` loses the files.
`/projects/bikd/dagraw2/incoming` is shared.

`MANIFEST.md5` travels with the scripts and is checked on arrival. A truncated
scp is silent otherwise.

### Block 0: five tasks, all closed

Driven by `new-research-path/run_block0.sh`, which deliberately has no
"do everything" target — steps 2–4 produce output a person has to read, and
steps 1 and 5 change the repo.

```bash
cd /projects/bikd/dagraw2/Speculative_Ladder/repo/new-research-path
bash run_block0.sh check        # checksums + all four data paths reachable
bash run_block0.sh analyse      # steps 2,3,4 -- READ ONLY
bash run_block0.sh push-dry     # step 1 dry run
DRYRUN=0 bash b0_01_push_a100.sh
WRITE=1 bash b0_05_attribution_audit.sh
```

1. **`results/a100` pushed** (`8a188f2`) — 15 rows, 9 per-request files, six
   gzipped logs. Job 22713396's log is included deliberately: `COMPLETED`, exit
   `0:0`, 28:42 elapsed, **zero rows**, repeated
   `cudaErrorNoKernelImageForDevice`. It is the cleanest example of the first
   convention at the top of this file. Three separate review disagreements had
   traced to this data living only in Sahil's tree.
2. **Frozen prediction scored** (`c65cf36`) — **two** of four cells within 5%,
   median absolute error 6.18%, all four errors optimistic. The pass/fail
   pattern splits **by rung**: n-gram 2/2 within tolerance, DFlash 0/2. Does
   not pass; formally ambiguous on failure, and the ambiguity is recorded
   rather than resolved.
3. **The 32K n-gram τ gap resolved** — 1.390 on A40 against 1.345 on A100. A
   `token_ids` diff shows **21 of 25 sequences differ between the machines**,
   per-token hazard 0.89%. Neither figure is wrong; τ is to be reported per
   machine. 8 of the 21 diverge within the first 16 tokens, so divergence is
   front-loaded — prefill numerics most likely differ and the first token
   follows.
4. **C19 corrected** (`c65cf36`, `notes/2026-10-13-c19-correction.md`) — see
   below.
5. **Attribution exception logged** (`59d8e2d`) — full-history audit found
   **zero** commits attributed to an AI or bot and no trailers in any commit
   body. 56 older commits use the author's GitHub noreply or gmail address,
   both of which display as the author, so the standing constraint was never
   violated. History is not rewritten.

### C19: the pooled comparison was invalid, the figure stands

The original note reported DFlash costing ~2.4 GiB of KV pool and flagged an
unexplained within-rung drift that made the magnitude doubtful. A
re-derivation pooling all 52 arms across 11 jobs gave a 6.1 GiB spread against
a 2.6 GiB difference — apparently not separable.

**That pooled comparison mixes a 48 GB A40 with a 40 GB A100**, so most of the
"spread" is the difference between two cards. Paired within `(job, bucket,
concurrency)` across 17 pairs:

```bash
python3 new-research-path/b0_04_kv_extract.py \
  /projects/bikd/dagraw2/Speculative_Ladder/logs/phase0-*.out
```

DFlash costs **+2.42 to +2.54 GiB** at every concurrency up to 12, on both
machines and all three buckets; n-gram costs 0.00–0.03. The drift cancels:
job 22713173 at c=1/2/4 gives paired differences 2.47 / 2.38 / 2.51, because
vLLM profiles peak memory with the configured `max_num_seqs` and that shifts
every arm in a job together.

**New:** the single c=32 pair shows DFlash costing **+4.01 GiB**, a 63% rise
over the same job's c=1. One observation, but the direction is what the
mechanism predicts — the head's weights are a fixed charge, its own KV scales
with resident sequences. Consequence: admissible concurrency cannot be
projected from the c=1 pool, so every high-batch estimate including the H200
figure is an upper bound.

Reframing: not a tax and not a third cost axis. **The drafter's weights are
charged to the KV pool.** n-gram has no checkpoint and costs nothing, which is
the control that confirms it. What is publishable is the consequence — a
trained head surrenders roughly a fifth of the long-context concurrency
ceiling, worse on the smaller card (−24% on the 40 GB A100 against −21% on the
48 GB A40).

### Harness v3, by anchor-based patch

Three patchers in `new-research-path/`, each locating every edit by a unique
anchor taken from the file itself, asserting it matches **exactly once**, and
refusing to write anything if any anchor is missing or ambiguous.

```bash
S=/projects/bikd/dagraw2/Speculative_Ladder/ladder/scripts
python3 new-research-path/b1_01_patch_harness_v3.py   $S/run_benchmark.py  --write
python3 new-research-path/b1_02_patch_check_lossless.py $S/check_lossless.py --write
python3 new-research-path/b1_03_patch_phase0.py       $S/phase0.sh         --write
python3 -m py_compile $S/run_benchmark.v3.py $S/check_lossless.v3.py
bash -n $S/phase0.v3.sh
```

**Why patchers and not replacement files.** Re-typing a 338-line file into a
tool call is how content gets silently corrupted. A failed anchor is a loud
stop naming the edit that failed, never a partial patch. The originals are
never modified; each produces a `.v3` file beside it.

Every v3 default reproduces v2 byte-for-byte, so re-running an existing cell
under v3 reproduces the v2 row with more recorded alongside it. The `.v3`
files are committed as **candidates** (`55cd0b9`, `10aaab6`) and are **not yet
swapped in** — `run_benchmark.py`, `check_lossless.py` and `phase0.sh` on disk
are still v2, and the replay block at the top of this file is correct as
written until the swap.

What v3 adds: the job id in the per-request file name; the speculative method
read back off the engine config and asserted against `--rung`; the engine's
resolved `max_num_seqs` and prefix-caching state recorded; and flags for
temperature and the n-gram lookup window, which were hardcoded at
`run_benchmark.py:242` and `:115–116`.

**Settled a long-running mystery.** `request_timing()` already asks for
`first_token_time`, `last_token_time` and `finished_time` (lines 188–198) and
this build populates none of them, while `timing_seen` only counts requests
carrying `latency_s`. So `per_request_timing` is *structurally* always 0 while
`rec["timing"]` is still a truthy dict holding `arrival_time` alone. That is
why checking the dict's presence and checking the row's counter disagree.

### The `_j<jobid>` fix failed the first time — the day's most useful lesson

Per-request files were overwriting each other when a cell ran twice. v3 added
`_j<SLURM_JOB_ID>` to the file name.

**Job 22875382 proved that insufficient.** `ARMS="off:0" REPEAT=2` runs the
same cell twice *inside one job*, so both runs share the job id and the second
still overwrote the first — one surviving file where there should have been
two. The collision moved from "same cell, different jobs" to "same cell, same
job, different repeat".

The working version picks the **first free name** rather than a computed one:
`_j<job>`, then `_j<job>_r2`, `_r3`. Nothing can overwrite anything, whatever
the caller does or how often it is re-run. The row also records `perreq`,
naming its own file, so the join is explicit rather than reconstructed from a
pattern.

`check_lossless.v3.py` treats **job plus repeat** as the realization id. Using
the job alone collapses the realizations back into one dict entry — the same
bug one layer up.

### `check_lossless.py`'s name pattern could not match `_nopc`

```python
r"_n(?P<n>\d+)_s(?P<s>\d+)(?:_c(?P<c>\d+))?\.json$"
```

It requires `.json` immediately after the optional `_c<n>`. But
`run_benchmark.py:220` appends `_nopc` to `run_id` under
`--no-prefix-caching`, so such a file can never match, and line 80 just
`continue`s past it. **Verified: zero `_nopc` files exist, so nothing was
lost** — the prefix-caching control has simply never been run. The first time
anyone ran it, the files would have been skipped in silence.

v3's pattern accepts tag suffixes and an optional trailing `_j<job>_r<n>`,
**warns loudly** listing any file it could not parse, and separates the
same-config control from the cross-concurrency comparison. Validated on
`results/a40`: 38 files, 0 warnings, every existing number unchanged, only the
new labels and the hazard column added.

### `phase0.v3.sh`: three knobs, two guards

`MAXTOK` (was hardcoded 256), `ARMS` as `rung:k` pairs, `REPEAT`, plus
`TEMP` / `PLMIN` / `PLMAX` / `LOOP` for v3-only axes. Defaults reproduce the
same nine runs in the same order.

Both guards refuse **up front**, not per arm, because `run()` ends in
`|| echo FAILED` — an argparse rejection would be swallowed as a failed arm
and the job would hold a GPU for its full walltime producing nothing, exactly
as 22713396 did.

- `REPEAT>1` against the v2 harness: refused. v2 has no job id in the file
  name, so run 2 would overwrite run 1 and the repeat would buy nothing.
- Any v3-only flag against v2: refused. The check greps the harness for
  `HARNESS_VERSION = "v3`, not the filename.

### The C10 control, and C21

```bash
V3=$S/run_benchmark.v3.py
sbatch --export=ALL,BUCKET=2K,LIMIT=50,CONC=1,ARMS="off:0",REPEAT=2,\
LADDER_RUN=$V3,LADDER_OUT=/projects/bikd/dagraw2/Speculative_Ladder/results/a40_c10 \
  $S/phase0.v3.sh
```

Jobs **22875382** (gpub015, 17:54) and **22876140** (gpub036, 16:13). Three
surviving realizations across two nodes.

**150 of 150 sequences bit-identical. Per-token hazard 0.000%.** Zero events in
12,800 token positions bounds the true hazard at about 0.023% (rule of three).

The engine resolved `prefix_caching: True` — confirmed off the engine config,
where all 47 earlier rows read `null` meaning only "flag not passed". The
method assertion also worked, allowing `spec_method: None` for rung `off`.

Timing: 32.5698 and 32.5696 on gpub015, 32.5703 and 32.5644 on gpub036 — a
**0.018%** spread across two nodes. Note the A100 duplicate-pair ratio spreads
were 0.05–0.23%, which is larger, so those were not pure node variance and
something there is unaccounted for.

Full reasoning in C21, `paper/claims.md`. **The gap that remains:** only the
*baseline* has been shown reproducible. No speculative arm has been run twice
at one configuration, so part of its divergence could be its own instability.
One job closes it — `ARMS="ngram:5 dflash:7" REPEAT=2` at 2K c=1, ~30 min.

### Accuracy, and the concurrency threat retired

```bash
source /projects/bikd/dagraw2/Speculative_Ladder/vllm_env_multiarch/bin/activate
python3 new-research-path/b2_01_score_accuracy.py \
  /projects/bikd/dagraw2/Speculative_Ladder/results/a40 --by-domain
python3 new-research-path/b2_02_achieved_concurrency.py \
  /projects/bikd/dagraw2/Speculative_Ladder/logs/phase0-*.out
```

**Accuracy is invariant.** At 8K, nine arms score identically (34.7%, n=49).
Every difference elsewhere is one prompt, and the baseline differs from itself
by one prompt across concurrency. Four of five domain-bucket cells perfectly
flat. Extraction leans on confident patterns: 84.7% start with the letter,
7.9% match "answer is X", 3.9% the loosest, 3.5% unparseable and never scored
as wrong. C22.

**Every arm reached its requested concurrency** — 54 arms checked against the
engine's own `Running: N reqs`. `phase0.sh`'s warning never fired, because no
bucket was asked for more than its capacity table allows. But sustained means
run below peak (c=32 → mean 23.5) and **job 22569403 ran unlabelled at up to
77 concurrent**, so `--exclude-job 22569403` belongs in any mixed-concurrency
analysis.

### Three mistakes, recorded

- **"A c=32 row cannot have run at 32"** — wrong. That applied 32K
  per-sequence KV arithmetic to a 2K cell, where `phase0.sh`'s own table says
  ~70 fit.
- **"The `_nopc` controls were silently skipped"** — wrong tense. Zero such
  files exist; the bug was latent.
- **A `--write` placed after a diff never runs when stdout is piped into
  `head`.** This bit three times before all three patchers were reordered to
  write first. Same SIGPIPE class as the `awk | ... || echo` bug in
  `b0_05_attribution_audit.sh`, which printed two contradictory lines about the
  attribution chain and is now fixed by capturing into a variable.

### Costs, measured

A 2K n=50 `off` arm is **393s of generation**, and two arms plus two model
loads came to 17:54 — about **9 minutes per arm on an A40**, not the ~6
estimated from A100 timings. A three-arm 8K job is 30–45 minutes. Earlier
per-cell estimates derived from A100 wall clocks are roughly 1.5× low.

---

## 11 Oct 2026 — decision tree committed; analysis tools; subsets

Still before any record from 22802261 or 22802262 was read.

- `notes/2026-10-11-a100-decision-tree.md`: how each outcome of the A100
  test is read, fixed in advance; the plan to the 20 Oct review under
  wall-clock rather than hours; measurement stops end of 17 Oct.
- **`SEED` is inert.** `run_benchmark.py` passes it only to `SamplingParams`
  and reads the first `LIMIT` lines of the bucket file, so the planned
  `SEED=5678` repeat would have re-measured the same prompts. Struck. Found by
  reading the script, not inferring it (RULES section 13).
- **Intervals come from disjoint prompt subsets, paired by document.**
  `code/make_subsets.py` cuts the 2K ordering into blocks of 50 documents;
  a subset's 2K and 8K files are the block, and its 32K file is the first 25
  documents of the block that reach 32K, taken from the shared 32K file. So
  the context axis stays a within-document comparison inside every subset
  (subset 0 pairs 22 of 25; the new ones pair 25 of 25). Directories
  `sub1..sub4` under `/projects/bikd/$USER/Speculative_Ladder/data/`, each
  holding the file under the canonical name so `phase0.sh`'s
  `$DATA/longbench_v2_${BUCKET}.jsonl` resolves. Refuses to write on any
  `_id` overlap with subset 0 or another subset. Extensible: more subsets
  later, nothing redone. **Slicing by line position per bucket would have
  broken the pairing**, and re-slicing after the jobs ran would have meant
  re-running them; caught in review before any job was submitted.
- **`SEED` inert closes an objection to C10**: with `temperature=0` and the
  seed unconsumed there is no sampling randomness in the pipeline, so every
  measured token-id divergence is engine nondeterminism. Register, "C10
  strengthened".
- Subset jobs carry `--exclude=gpub073`; `analyze.py` reports the hosts
  behind every spread and the within-host range, so node variance in the
  subset interval is decomposable from the records.
- **`summarize.py` now groups by job** and announces every cell measured in
  more than one job; speedups are within-job. Open item 1 closed. Verified on
  `results/a40`: nine cells listed as repeated, which is the replication that
  the old table hid.
- **`code/analyze.py`**: per-record table with job, host, GPU and subset;
  `--predict BUCKET:RUNG:K=VALUE` scores a frozen prediction per cell with
  signed errors and scores the 32K ordering separately; spreads across jobs,
  labelled as prompt-subset intervals or same-prompt noise. Checked against
  the register: 32K DFlash k=7 0.8260 / 0.8259, n-gram 1.0782 / 1.0775.
- The 2K, 8K and 32K cells share documents (all 25 of 32K's ids are in 2K's
  first 50); recorded in `paper/threats.md`.

Commands for the subsets, login node:

```bash
module load cray-python/3.12.12
cd /projects/bikd/dagraw2/Speculative_Ladder/repo && git pull
python3 code/make_subsets.py --check    # the plan, nothing written
python3 code/make_subsets.py            # writes sub1..sub4 for 2K, 8K, 32K
SHARED=/projects/bikd/dagraw2/Speculative_Ladder
D=/projects/bikd/$USER/Speculative_Ladder
for s in 1 2 3 4; do ls -l $D/data/sub$s/; done        # three canonical names per directory
sacctmgr show assoc user=$USER format=user,partition,maxjobs,maxsubmit   # can twelve queue?
cd $SHARED/ladder/scripts
# If twelve cannot queue at once, loop over buckets outermost (one bucket's
# four subsets per batch) so each batch is internally comparable.
for s in 1 2 3 4; do
  for b in 2K:50 8K:50 32K:25; do
    B=${b%%:*}; N=${b##*:}; mkdir -p $D/results/a40_sub$s
    sbatch --exclude=gpub073 --export=ALL,LADDER_VENV=$SHARED/vllm_env_multiarch,LADDER_DATA=$D/data/sub$s,LADDER_OUT=$D/results/a40_sub$s,BUCKET=$B,LIMIT=$N,CONC=1 phase0.sh
  done
done
python3 $SHARED/repo/code/analyze.py $D/results/a40_sub1 $D/results/a40_sub2 ...   # after they land
```

---

## 11 Oct 2026 (later) — spec sheets checked; the A40 ridge point was wrong

The second review withdrew C17's bandwidth mechanism on the strength of two
ridge points it marked unverified. Checked against NVIDIA's own datasheets
(no GPU, login-node work only):

| GPU | dense bf16 | bandwidth | ridge | source |
|---|---|---|---|---|
| A40 | 149.7 TFLOPS | 696 GB/s | **~215** | A40 datasheet, Mar22 (299.4 is the sparse figure) |
| A100-SXM4-40GB | 312 TFLOPS | 1,555 GB/s | ~201 | A100 datasheet, Jun21 r4, 40GB SXM column |
| H200 SXM | ~989 TFLOPS | 4.8 TB/s | ~206 | nvidia.com/h200: 1,979 TFLOPS "with sparsity", halved |

**The A40's 107 was wrong.** The 27 Sep compute memo took 74.8 TFLOPS by
halving 149.7 on the belief that it was the sparse figure. It is the dense
one. What followed:

1. **New claim C18: plain decode is bandwidth-bound at batch 1.** A100/A40
   `off` throughput 72.8/33.0 = 2.21x against a bandwidth ratio of 2.23x and a
   compute ratio of 2.08x. Both machines reach ~78% of peak bandwidth on the
   target's weights. First spec-sheet number checked against a measurement.
2. **C17's mechanism stays unexplained, with an elimination argument.** At
   batch 1 every pass in a decode step runs at about 8 to 16 FLOP/byte,
   far below every ridge here, so roofline predicts `R` identical on all
   three GPUs. The measured +5.4% is therefore non-roofline. The review's
   "roofline predicts more gain on A100" is withdrawn along with the 107.
3. **There is no compute-to-bandwidth ratio axis across A40 / A100 / H200.**
   All three sit at 201 to 215. C4 and C17 are restated as transfer across a
   **bandwidth** axis (0.70 to 4.8 TB/s, ~7x). The proposal's stated reason
   for holding out the A40 traces to the halved figure. The Drive compute
   memo still carries it and is outside this repository; `HANDOFF.md`'s Drive
   table now warns.

Swept per RULES section 8: `HANDOFF.md` (2.7, 4.2, open item 4, Drive table),
`paper/results-table.md`, `env/gpu-support.md`, a further banner on
`notes/2026-10-11-hardware-transfer.md`, and inline markers in this file.
`notes/PROJECT-BRIEF-for-review.md` keeps its 107 as a dated snapshot.
`paper/claims-corrections-2026-10-11b.md` deleted: it was folded into the
register in 597d4e3.

---

## 11 Oct 2026 (late) — second review, and four claims withdrawn

A second independent review, briefed only from `HANDOFF.md` and the
repository, produced four objections, all backed by arithmetic. **All four
accepted**, and three concern entries written earlier the same day. Full text
in `paper/claims-corrections-2026-10-11b.md`, folded into `paper/claims.md`.
None needed a GPU: a memory budget, a counterfactual on two measured numbers,
and a ratio of two spec-sheet figures.

1. **The capacity confound is withdrawn.** A concurrency-1 32K cell needs
   ~24 GB — 16.4 weights + 4.9 target KV + 1.9 drafter + 0.7 drafter KV —
   against the A100's 40 GB. No capacity pressure exists at the concurrency
   the prediction is made at, so the clause was an escape hatch that had never
   been checked. Withdrawn **before** any A100 cell at full n was read: jobs
   22802261 (8K) and 22802262 (32K) were submitted and unread. 8K is still
   weighted higher, on a better basis — the 1.054 factor was fitted at 2K and
   `R`'s composition changes with context.
2. **C13 is wrong as stated.** Cost alone does not flip the ranking: 2K
   acceptance with 32K cost leaves DFlash at 1.44x, ahead of n-gram's 1.08x.
   Acceptance alone roughly does: 32K acceptance with 2K cost gives 1.07x, a
   tie. Both channels are needed; acceptance dominates.
3. **C17's mechanism is withdrawn.** "Speculation reclaims wasted memory
   bandwidth and a faster machine wastes less" contradicts the ridge points:
   A100 ~201 FLOP/byte against A40 ~107, so naive roofline predicts
   speculation should gain *more* on A100, and it gained less. Observation
   stands, mechanism unexplained. Candidate hypothesis recorded — fixed
   per-step overheads are a larger fraction of a faster GPU's step time.
   **The spec sheets are now a prerequisite for any mechanism claim.**
   **[Superseded 11 Oct (later): the A40's ridge point is ~215, not ~107, so
   this roofline argument is withdrawn too. Mechanism still unexplained; see
   the newer entry.]**
4. **C8's two realizations share one prompt set** — same 25 prompts, same
   seed. They bound node and run-to-run variance, not prompt-sample variance.
   Closing it needs a 32K concurrency-1 cell on a different prompt subset,
   ~1 GPU-hour.

Swept every file that repeated a withdrawn claim, per RULES section 8:
`HANDOFF.md` (eight sites), `paper/results-table.md` (four),
`paper/conclusions.md`, `TODO.md` and this file. Dated notes under `notes/`
keep their bodies and carry superseded banners, because rewriting a dated note
destroys the record of what was believed when.

Also added, not yet submitted: `code/c10_control.sh` and `code/c10_control.py`
— the same-config control C10 needs.

---

## 11 Oct 2026 — first A100 data, and tau transfers

### A smoke test answered the central question

Sahil ran the quickstart smoke test on 8 Oct: 2K, concurrency 1, `LIMIT=5`,
`vllm_env_multiarch`, three jobs, ~20 minutes each.

| job | GPU | node |
|---|---|---|
| 22757102 | A40 | gpub067 |
| 22757105 | A40 | gpub085 |
| **22757104** | **A100-SXM4-40GB** | **gpua045** |

**The project's first A100 measurements**, produced by a run intended only to
prove a teammate's pipeline worked.

```bash
sacct -j 22757102,22757104,22757105 \
  --format=JobID,Partition%14,NodeList%12,State,Elapsed,ExitCode -X
python3 $SHARED/ladder/scripts/summarize.py \
  /projects/bikd/ssashi/Speculative_Ladder/results/a100
```

**tau transfers; R does not.**

| | A40 | A100 | change |
|---|---|---|---|
| DFlash tau_cond | 2.594 | 2.572 | **-0.8%** |
| n-gram tau_cond | 2.533 | 2.525 | **-0.3%** |
| DFlash R | 1.358 | 1.433 | **+5.5%** |
| n-gram R | 1.075 | 1.132 | **+5.3%** |
| DFlash speedup k=7 | 1.89x | 1.79x | -5.3% |
| n-gram speedup k=5 | 1.14x | 1.06x | -7.0% |
| `off` throughput | 33.0 | 72.8 | A100 2.21x faster |

Acceptance agrees to under one percent across two different GPUs. The cost
ratio rises 5.5%, **and by the same amount for both rungs** — rungs that
differ 4x in drafting cost and 7x in coverage. That is the signature of a
machine property rather than a drafter property, and it is the split the whole
study assumes. Until now it was an assumption.

Direction is right too: the A100 is 2.21x faster at plain decoding and
speculation pays *less* there. Speculation reclaims wasted memory bandwidth,
and a faster machine wastes less. **Spec sheets not yet verified**, so that is
a direction rather than arithmetic. **[Superseded 11 Oct (late): the mechanism
is withdrawn. The A100's ridge point is *higher* than the A40's, so roofline
predicts speculation should gain more there. See the latest entry.]**
**[And that reason is itself withdrawn, 11 Oct (later): the A40's ridge
point is ~215, not ~107. Spec-sheet entry, top of this file.]**

Write-up in `notes/2026-10-11-hardware-transfer.md`; new claims C16 (tau
invariant) and C17 (R scales by one factor, rung-independent).

### The node-variance question answered itself, for free

22757102 and 22757105 ran the identical configuration on two different A40
nodes:

| | gpub067 | gpub085 |
|---|---|---|
| `off` | 32.95 | 32.94 |
| n-gram speedup | 1.1375 | 1.1372 |
| DFlash speedup | 1.8668 | 1.8934 |

Baselines agree to **0.03%**. Four A40 nodes have now been measured and three
agree tightly, so **gpub073 is an outlier, not typical spread** — and the
variance study we were about to buy GPU hours for is unnecessary.

### The prediction, frozen

With a second platform and a rung-independent factor, C4 becomes constructible:
fit on A40, apply the factor, predict A100. Recorded in `paper/claims.md`
under "Frozen prediction, 11 Oct 2026", **before any A100 cell at full n was
run** (rule 4).

| cell | predicted A100 R | predicted speedup |
|---|---|---|
| 8K DFlash k=7 | 1.627 | **1.20x** |
| 8K n-gram k=5 | 1.181 | **1.09x** |
| 32K DFlash k=7 | 1.861 | **0.78x** |
| 32K n-gram k=5 | 1.360 | **1.02x** |

The inversion is predicted to survive on A100 and widen slightly. 2K is in
sample and does not count. Pass is every cell within 5% and the 32K ordering
holding; fail is median absolute relative error above 10%, or 32K not
inverting.

**Pre-registered confound**, recorded so it cannot be used as an excuse later:
the A100-SXM4 has 40 GB against the A40's 48, so the 32K concurrency ceiling
is lower and that cell may sit in a different memory regime. A large 32K miss
may be capacity rather than model. **Judge the prediction on 8K.**
**[Withdrawn 11 Oct (late): a concurrency-1 32K cell needs ~24 GB against the
A100's 40 GB, so the clause was never physically possible. See the latest
entry.]**

Wrote `code/submit_a100_predict.sh` to run the test — a login-node wrapper
that calls the verified `phase0.sh` twice rather than reimplementing anything,
and that enforces `LADDER_VENV`, a per-user `LADDER_OUT`, and the per-bucket
prompt counts the prediction was derived from (50 at 8K, 25 at 32K). About
1.5 GPU-hours on Sahil's allocation, which has ~8.5 left.

### Three things I got wrong about Sahil's jobs

Worth recording because the pattern is the same each time.

I predicted his results would be missing because he had not set `LADDER_OUT`,
and that `records found: 0` in the shared tree would be that failure. He had
set it. Zero records in *our* tree was the correct behaviour. Checking the
clock properly: his logs are stamped Delta local time, so 14:21 there is 19:21
UTC, and the quickstart that made those variables mandatory was pushed at
18:56 UTC — he ran it **25 minutes after it landed** and followed it exactly.

I also assumed I would need him to grant read access to his tree. The
directories are `drwxrws---+` under `delta_bikd`, so it was readable already.

And I recommended spending the last four GPU hours on a node-variance study
that his smoke test had already settled.

### Cost

22757472 took 01:01:22 and 22757473 took 00:58:58 — **2.0 GPU-hours against
my estimate of 1.1.** Third time a per-arm extrapolation has underestimated by
roughly 2x. Quote the nearest whole job that actually ran, and call it a floor.

`accounts` reports **4 hours remaining of 10 deposited**. `sreport` reports
159 CPU-hours for dagraw2 and 24 for ssashi; dividing by an assumed 16 cores
per GPU gives ~9.9 and ~1.5 GPU-hour equivalents, which does not reconcile
with 6 charged. The divisor is an assumption. **Treat 4 as operative.**

### The n-gram sweep, same day

**Measured n-gram's R_draft for the first time.** It had been *assumed* near
zero because prompt lookup runs no forward pass, and that assumption was
load-bearing in the explanation of the inversion.

```bash
cp kprobe_32k.sh kprobe_ngram.sh
sed -i 's|^#SBATCH --job-name=kprobe32k|#SBATCH --job-name=kprobengram|' kprobe_ngram.sh
sed -i 's|^run ngram 5  ""|# n-gram moved into the k loop below|' kprobe_ngram.sh
sed -i 's|^  run dflash "\$K" "--draft \$DRAFT"|  run ngram "$K" ""|' kprobe_ngram.sh
grep -n 'job-name\|^run \|run ngram\|run dflash' kprobe_ngram.sh   # verify

sbatch --time=01:30:00 --export=ALL,LADDER_VENV=$V,LADDER_OUT=$P/results/a40_ngramk,BUCKET=32K,LIMIT=25,CONC=1,KLIST="1 2 7" kprobe_ngram.sh   # 22757472
sbatch --time=01:00:00 --export=ALL,LADDER_VENV=$V,LADDER_OUT=$P/results/a40_ngramk,BUCKET=2K,LIMIT=50,CONC=1,KLIST="1 2 7" kprobe_ngram.sh    # 22757473
```

**The assumption was wrong.** Fitting `R(k) = (1 + R_draft) + c*k`:

| bucket | rung | R_draft | c |
|---|---|---|---|
| 2K | n-gram | **0.071** | 0.0030 |
| 2K | DFlash | 0.296 | 0.0092 |
| 32K | n-gram | **0.139** | 0.0068, not resolved |
| 32K | DFlash | 0.662 | 0.0148 |

n-gram's drafting cost is small but real, and **grows with context at nearly
DFlash's relative rate** — 1.96x against 2.24x. Prompt lookup has to *search
the prompt*, and a 32K prompt is sixteen times more text to scan. Both
drafters pay a context tax; one pays it as a forward pass, the other as a
string search, and the difference is a constant factor of four to five.

**So the inversion is driven by the absolute gap, not the scaling.** DFlash's
penalty exceeds n-gram's by 0.225 at 2K and 0.523 at 32K. Claims C12, C13.
**[Corrected 11 Oct (late): C12 stands, C13 was wrong as stated — cost alone
does not flip the ranking. See the latest entry.]**

**n-gram's acceptance is context-invariant** — tau_cond 1.670 at both buckets
at k=1, first-position acceptance 0.670 at both, D = -0.000 / -0.008 / -0.007.
Coverage *rises*, 0.121 to 0.195 at k=7. Claims C14, C15.

Acceptance by position at 32K, the clearest picture of why DFlash cannot
compete there:

```
dflash k=7   0.296, 0.087, 0.038, 0.017, 0.010, 0.007, 0.004
ngram  k=7   0.541, 0.382, 0.304, 0.256, 0.219, 0.193, 0.177
```

**First successful out-of-sample prediction.** The 2K fit gives
`R(5) = 1.086`; job 22598608 measured **1.083**, ten days earlier with k=5
excluded from the fit.

Write-up in `notes/2026-10-11-ngram-drafter-cost.md`.

### The 32K baselines, and a correction

The n-gram sweep re-measured the 32K baseline at 13.5 tok/s against the 14.9
and 14.8 in C11. My first reading was "32K variance is 9%", my second "an
occasional excursion". Both were written from `summarize.py` output. Reading
the records overturns both.

| | job 22713173, gpub019 | job 22714602, gpub047 |
|---|---|---|
| `off` c1 | 14.90 | 14.83 |
| `ngram` k=5 c1 | 16.07 | 15.98 |
| `dflash` k=7 c1 | 12.31 | 12.25 |
| **n-gram speedup** | **1.0785** | **1.0776** |
| **DFlash speedup** | **0.8262** | **0.8260** |

**The inversion has been replicated since 7 Oct**, ratios agreeing to 0.08%
and 0.02%. It was never a single run. `summarize.py` collapsed the duplicate
keys and printed one row, and the register copied that reading forward for
four days.

Ratios are the stable quantity: 0.08% across nodes, against 8.8% for absolute
throughput on gpub073. Both explanations for that node are refuted from the
logs — the `off` arm got 173,056 tokens in all three jobs, identical, and zero
preempt or recompute lines anywhere. That also clears the separate worry that
the 32K concurrency-4 cells were preempted.

**C15 demoted**: 1.14x against 1.18x is a 4% cross-job claim whose
long-context half is gpub073. Say "n-gram's speedup does not degrade with
context". Write-up in `notes/2026-10-11-noise-floor.md`, third version.

## 8 Oct 2026 — drafter cost isolated, A100 unblocked, teammate unblocked

**The rebuild finished.** Verified by counting cubins:

| arch | before | after |
|---|---|---|
| sm_80 (A100) | 20 | **71** |
| sm_86 (A40) | 40 | **51** |
| sm_90 (H200) | — | **82** |

```bash
# diag_a100.sh hardcodes ~/vllm_env and ignores LADDER_VENV, so a variant
# was produced with sed rather than editing the original.
sbatch diag_a100_multiarch.sh                                      # 22754950
```

**All four steps passed** in 11m06s, including step 4 — the compiled,
CUDA-graph configuration that lost all nine arms on 22685764. **The A100
blocker is resolved and needs no `enforce_eager` workaround.**

The log shows `import vllm._C` raising `ModuleNotFoundError`. That is a defect
in the probe, not the build: this vLLM ships stable-ABI extensions named
`_C_stable_libtorch`, `_moe_C_stable_libtorch` and `_vllm_fa2_C`. The probe
fails identically on the A40.

**Unplanned finding: eager and compiled disagree under greedy decoding.** Same
prompt, same seed, `temperature=0.0`:

```
EAGER OK:    ' Paris. The capital of Italy is Rome. The capital of Spain is Madrid.'
COMPILED OK: ' Paris. The capital of Italy is Rome. The capital of Germany is Berlin.'
```

A cleaner instance of the 5 Oct result: no speculation, no batching
difference, nothing but eager versus compiled.

**C9 confirmed: R decomposes.**

| bucket | R(1) | R(2) | R(7) | R_draft | c |
|---|---|---|---|---|---|
| 2K  | 1.305 | 1.322 | 1.360 | **0.296** | 0.0092 |
| 8K  | 1.450 | 1.487 | 1.544 | **0.434** | 0.0157 |
| 32K | 1.677 | 1.704 | 1.766 | **0.662** | 0.0148 |

Fixed drafting cost grows 2.24x from 2K to 32K; marginal verification cost per
token is flat. Drafting is 82 / 80 / 86 percent of DFlash's overhead.
`notes/2026-10-08-drafter-cost-scaling.md`.

*Footnote:* first-position acceptance varies with k (0.570 / 0.589 / 0.601 at
2K for k = 1 / 2 / 7), so it is not independent of k.

**The paired bootstrap is settled, and mixed.** `timing` holds only
`arrival_time`, and there are no per-request draft or accept counts, so
speedup and tau intervals require repeated whole runs. But `token_ids` *is*
per-prompt, so the losslessness quantities can be bootstrapped from data on
disk, for free, paired over prompts.

### Teammate access, and the seven-second failures

POSIX ACL precedence: when a **named user entry** matches, it is used and
group entries are never consulted. The tree carried `user:ssashi:r-x`, so his
`delta_bikd` membership and `group::rwx` were both irrelevant — read and
execute, no write, everywhere. `phase0.sh` line 10 hardcodes
`#SBATCH --output=.../logs/phase0-%j.out` and an `#SBATCH` directive cannot
take a variable, so Slurm could not create his output file and the job died at
launch with **no log written**. **Confirmed 11 Oct** when his jobs wrote 59 KB
logs.

```bash
setfacl -R -m u:ssashi:rwX -m d:u:ssashi:rwX "$P/logs" "$P/.vllm_cache"
chmod -R g+rX,g-w "$P/vllm_env_multiarch"    # 4m07s, ~100k files
```

`logs/` because Slurm must write there; `.vllm_cache` because the multiarch
build must write ~4 minutes of compiled kernels. `results/` deliberately not
granted. The venv chmod set the ACL mask to `r-x`, clamping `group::rwx`, so
nobody can modify the binary the hardware axis depends on.

**Two traps found reading `phase0.sh` properly for the first time.** The venv
fallback chain means **any A100 job without `LADDER_VENV` reproduces
22685764**. And the architecture guard is `case "$CAP" in 80|86)`, written when
the build had only those two, so it now wrongly aborts H200 jobs the multiarch
venv could run.

### KV cache varies by arm within a job

22685911's arms got 173,056 / 173,104 / 136,160 / 160,336 / 160,032 / 125,456
tokens — a 28% spread, the small ones being speculative arms reserving drafter
memory. Looked like a preemption risk at 32K concurrency 4. **Checked 11 Oct:
zero preempt lines. Not an issue.** The `Maximum concurrency` figure vLLM
prints is computed for a full `max_model_len` request in every log, so it is a
worst-case ceiling, not what got scheduled.

## 7 Oct 2026 — the k sweep refutes a prediction

**32K landed, and the ranking inverted.** DFlash 0.83x, n-gram 1.08x at
concurrency 1, against 1.86x and 1.16x at 2K.
`notes/2026-10-06-32k-inversion.md`.

**Predicted k=1 would rescue DFlash at 32K, and was wrong.** Predicted 1.17x,
measured **0.76x** — the worst cell in the sweep. We had fitted
`R = 1 + k*c` to a single point by *assuming* the intercept was 1; the true
32K fit is `R(k) = 1.662 + 0.0148k`. A large fixed cost does not shrink when k
shrinks. `notes/2026-10-07-k-sweep-refutation.md`.

**Also retracted:** "context does to k what load does to k". Optimal k
**rises** with context.

> **Corrected 11 Oct 2026.** This entry previously ended "and **shrinks** with
> load". The load half has no valid data: its only evidence is 22569403, the
> uncontrolled 30 Sep run recorded below as speedups-void, and no controlled k
> sweep exists at any concurrency above 1 at any bucket. The load axis is
> **unmeasured**, not established. See `paper/claims.md`, C6.

```bash
sbatch --export=ALL,BUCKET=32K,LIMIT=25,CONC=1,KLIST="1 2 7 15" \
       kprobe_32k.sh                                               # 22714602
sbatch --export=ALL,BUCKET=2K,LIMIT=25,CONC=1,KLIST="1 2 7" kprobe_32k.sh  # 22737716
sbatch --export=ALL,BUCKET=8K,LIMIT=25,CONC=1,KLIST="1 2 7" kprobe_32k.sh  # 22737717
```

22714602 also re-measured the full 32K concurrency-1 row, which is what made
the 11 Oct replication check possible.

**Started the vLLM rebuild**, zero GPU hours, in tmux:

```bash
tmux new -s build
bash rebuild_multiarch.sh          # then Ctrl-b then d to detach
```

Same commit `bf13ecc2f`, `TORCH_CUDA_ARCH_LIST="8.0;8.6;9.0"`, into a **new**
venv — the old one produced every existing measurement.

*Build failure:* `ModuleNotFoundError: No module named 'setuptools_rust'`,
because the script looked for `requirements/build.txt` and
`requirements/build` is a **directory**. Fix:

```bash
pip install -r requirements/build/cuda.txt -r requirements/build/rust.txt
```

*Operational note:* tmux survives an SSH drop, but Delta login nodes are
round-robin, so reattach **on the same login node**. Four hours, 432 object
files, 451 FlashAttention-3 `.cu` sources, `ninja -j 4`.

## 6 Oct 2026 — 8K decays, A100 collapses

**8K completed** (22685911, 63 min). The rungs decay in *opposite* directions:
D at k=5 is DFlash 0.219, n-gram 0.044, and n-gram's coverage *rises* 0.132 to
0.161. `notes/2026-10-06-8k-context-decay.md`.

**A100 lost all nine arms** (22685764) to
`cudaErrorNoKernelImageForDevice`. Seventeen minutes billed, nothing written.
Three wrong diagnoses before bisection worked:

```bash
sbatch diag_a100.sh                                                # 22713175
```

Four layers cheapest-first under `CUDA_LAUNCH_BLOCKING=1`: plain torch, then
vLLM's `rms_norm` custom op, then eager generation, then compiled. The
blocking launches matter — the original traceback pointed at `output.fill_(0)`
and `.contiguous()`, which is what an async CUDA error looks like at a sync
point.

Step 1 passed, step 2 failed in 3m35s: **vLLM's extension does not execute on
sm_80.** Confirmed by counting cubins — sm_86 40, sm_80 20:

```bash
find $VD -name '*.so' -exec sh -c 'echo "== $1"; cuobjdump --list-elf "$1"' _ {} \;
```

`env/a100-sm80-failure.md`, `env/gpu-support.md`.

**Submitted 32K** (22713173), grid 1/2/4, limit 25.

**Set up team access** with `share_with_team.sh`, which copies the venv into
project space with paths rewritten and runs `chgrp -R` *after* `cp -a` — the
original did it before, so new files inherited the wrong group. Group
corrected from `grp_202` to `delta_bikd`. Sahil's jobs still failed in seven
seconds; diagnosed 8 Oct, confirmed 11 Oct.

**Cerebras.** `sdk.cerebras.ai` is the CSL kernel SDK for the Wafer-Scale
Engine, not an inference API — no models, no endpoints, no decoding
parameters. Its value is as a *prediction target*: wafer-scale keeps weights
in on-chip SRAM, so the ridge point sits an order of magnitude below a GPU's
and our R model predicts speculation is worthless there even at batch 1.
Discussion section, not experiment plan. Specs need verifying first.

## 5 Oct 2026 — losslessness, and harness v2

**Harness v2** (`HARNESS_VERSION = "v2-2026-10-05"`), additive and guarded:
full output token ids; per-request timing; a prefix-caching switch; and
**`env.host` and `env.slurm_job` in every record** — which is what made the
11 Oct replication check possible four days later.

**Investigated losslessness.** Version 1 of `check_lossless.py` compared
*generation lengths*, which is useless because every generation hits the
256-token cap. Rewrote it to compare token ids and — the part that mattered —
to run the baseline against *itself* first as a control.

The control settled it: `off` against itself at different concurrency, no
speculation anywhere, agrees on only **12.7%** of sequences; speculative arms
agree with the baseline on **19.0%**. Per-token divergence 0.80% against
0.65%. **Speculation perturbs the output less than the engine perturbs
itself.** `notes/2026-10-05-losslessness-and-engine-nondeterminism.md`.

```bash
sbatch --export=ALL,BUCKET=8K,LIMIT=25,CONC="1 8" phase0.sh        # 22685911
sbatch --partition=gpuA100x4 --export=ALL,BUCKET=2K,LIMIT=25 \
       phase0.sh                                                   # 22685764
```

## 1 Oct 2026 — first valid measurement, and the coverage correction

```bash
sbatch --export=ALL,BUCKET=2K,LIMIT=25,CONC="1 8 32" phase0.sh    # 22598608
```

**The result that set up the project:** tau is flat across load (DFlash 2.543,
2.507, 2.470) while speedup collapses (1.86x, 1.49x, 1.03x). All the variation
lives in R.

**Found a bug in how we read vLLM's numbers.** n-gram proposes a draft on only
13.2% of decode steps, but the reported acceptance rate is conditional on a
draft existing — so it overstates delivery by more than 2x. Added a third
term:

```
Speedup ~= [cov * tau_cond + (1 - cov)] / R
```

Corrected, n-gram's R is 1.082, *below* DFlash's 1.360, which is what the
hardware predicts. `summarize.py` now reconstructs coverage from the counters.

## 30 Sep 2026 — environment, and six jobs that failed in five seconds

**Built the environment.** Qwen3-8B and the DFlash head downloaded to
`/work/nvme/bikd/$USER/Speculative_Ladder/hf/hub`, LongBench-v2 bucketed into
2K / 8K / 32K, vLLM built from source at `bf13ecc2f` into `~/vllm_env`.

**Verified the runner pin by reading the source**, not by trusting a flag:

```bash
export VLLM_USE_V2_MODEL_RUNNER=0
```

With the V2 runner, n-gram silently falls back to the stable runner while
DFlash stays on V2, so the rungs would run on different code paths.

**Six jobs failed in ~5 seconds**, all `ModuleNotFoundError: No module named
'vllm'`: the scripts ran `module load cray-python` but never activated the
venv. Fixed by adding `source "$VENV/bin/activate"`.

**First real run** (22569403). All prompts at once. *Nothing crashed, which is
worse* — vLLM batched as wide as memory allowed and every rung lost to no
speculation (0.86x, 0.78x, 0.71x) while acceptance looked healthy. The run
measured vLLM's batching decision. Fixed with explicit `max_num_seqs` as
`CONC`. Speedups void, acceptance usable, kept as the saturation end of the
load axis.

---

## Job index

| Job | Date | GPU / node | Cell | State | Outcome |
|---|---|---|---|---|---|
| 22757473 | 8 Oct | A40 | 2K n-gram k sweep | COMPLETED 00:58:58 | n-gram R_draft = 0.071 |
| 22757472 | 8 Oct | A40 gpub073 | 32K n-gram k sweep | COMPLETED 01:01:22 | R_draft ~0.139; the slow node |
| 22757105 | 8 Oct | A40 gpub085 | 2K smoke, n=5 (ssashi) | COMPLETED 00:20:07 | **A40 replication pair** |
| 22757104 | 8 Oct | **A100 gpua045** | 2K smoke, n=5 (ssashi) | COMPLETED 00:19:54 | **first A100 data** |
| 22757102 | 8 Oct | A40 gpub067 | 2K smoke, n=5 (ssashi) | COMPLETED 00:20:07 | **A40 replication pair** |
| 22754950 | 8 Oct | A100 | diagnostic, multiarch venv | COMPLETED 00:11:06 | **all 4 steps pass** |
| 22737717 | 7 Oct | A40 | 8K k sweep | COMPLETED 00:42:01 | R_draft = 0.434 |
| 22737716 | 7 Oct | A40 | 2K k sweep | COMPLETED 00:32:42 | R_draft = 0.296 |
| 22714602 | 6-7 Oct | A40 gpub047 | 32K k sweep | COMPLETED 01:07:08 | refuted k=1; **replicates the inversion** |
| 22713396 | 6 Oct | A100 | 8K (ssashi) | PENDING | should have been cancelled |
| 22713194 | 6 Oct | A40 | ? (ssashi) | FAILED 00:00:07 | ACL: no write for Slurm output |
| 22713193 | 6 Oct | A100 | ? (ssashi) | FAILED 00:00:07 | ACL: no write for Slurm output |
| 22713175 | 6 Oct | A100 | diagnostic | COMPLETED 00:03:35 | **answered the A100 failure** |
| 22713173 | 6 Oct | A40 gpub019 | 32K | COMPLETED 01:16:07 | **the inversion** |
| 22685911 | 5 Oct | A40 | 8K | COMPLETED 01:03:12 | opposite-direction decay |
| 22685764 | 6 Oct | A100 | 2K | COMPLETED 00:17:03 | **all 9 arms failed**, nothing written |
| 22598608 | 1 Oct | A40 | 2K concurrency sweep | COMPLETED 00:52:39 | first valid measurement |
| 22569403 | 30 Sep | A40 | 2K, uncontrolled | COMPLETED | speedups void, acceptance usable |
| (six jobs) | 30 Sep | A40 | — | FAILED ~00:00:05 | `ModuleNotFoundError: vllm` |

```bash
sacct -S 2026-09-30 -u $USER -X \
  --format=JobID,JobName%20,Partition,NodeList%12,State,Elapsed,End
```

---

## Decision register

| Decision | Why | Date |
|---|---|---|
| Pin `VLLM_USE_V2_MODEL_RUNNER=0`, refuse to start without it | n-gram silently falls back to the stable runner while DFlash stays on V2 | 30 Sep |
| Control concurrency explicitly rather than letting vLLM batch freely | Otherwise speedup measures the batching choice, not the rung | 1 Oct |
| Keep the uncontrolled 30 Sep run in the results | It is the right-hand end of the load axis, not a mistake | 1 Oct |
| Shrink the concurrency grid per context bucket | vLLM accepts an impossible `max_num_seqs` and quietly schedules fewer | 5 Oct |
| Read the GPU from `nvidia-smi` at run time, not from the partition flag | A mislabelled result is harder to notice than a failed job | 5 Oct |
| Keep prefix caching on | It is what a real server does, and it cancels out of within-bucket ratios | 5 Oct |
| Store full token ids, not just a hash | A hash cannot distinguish one flipped token from a different answer | 5 Oct |
| Do **not** switch A100 to `TRITON_ATTN` to make it run | Mixing backends would put the difference into R, the quantity being measured | 6 Oct |
| Rebuild the **same commit** with three architectures, into a **new** venv | A rebuild in place would replace the binary behind every existing measurement | 7 Oct |
| Run A100 cells compiled, not with `enforce_eager` | 22754950 step 4 passes, so there is no reason to accept a code-path difference | 8 Oct |
| Make the shared venv read-only to the group | The hardware axis rests on "same binary" | 8 Oct |
| Write on `logs/` and `.vllm_cache` for teammates, **not** `results/` | Slurm must write a log and vLLM a cache; two writers on one `results.jsonl` can corrupt it | 8 Oct |
| `LADDER_VENV` is mandatory on every job | The fallbacks are single-architecture builds | 8 Oct |
| Build script **variants** rather than editing originals | `kprobe_ngram.sh`, `diag_a100_multiarch.sh` — existing results stay reproducible from the script that made them | 11 Oct |
| Every repeat gets its own `LADDER_OUT` | Per-request filenames do not encode the run | 11 Oct |
| **Report ratios, never absolute throughput across jobs** | Ratios agree to 0.03–0.08% across nodes; absolute throughput to 8.8% | 11 Oct |
| **Analyse per record, split by `env.slurm_job`** | `summarize.py` collapses duplicate keys and hid a replication for four days | 11 Oct |
| Repeats desirable but **not blocking** | C8 has two independent realizations agreeing to 0.1% | 11 Oct |
| **Freeze the A100 prediction before measuring it** | Rule 4. A prediction tested after the fact is not a prediction | 11 Oct |
| Submit the A100 test with a wrapper, not a new batch script | `submit_a100_predict.sh` calls the verified `phase0.sh` twice rather than reimplementing the harness | 11 Oct |
| **Pre-commit the response to the A100 test** as a decision tree, before its records are read | So the reading of each outcome is fixed in advance, not fitted. `notes/2026-10-11-a100-decision-tree.md` | 11 Oct |
| **Intervals from disjoint prompt subsets**, five per bucket, each its own job and directory; same-prompt repeats do not count | Per-request timing is unavailable; independent samples were available all along in the unused prompt dimension. `SEED` is inert under greedy | 11 Oct |
| **Measurement stops end of 17 Oct**; the last three days before the review are the write-up | The deliverable is a document | 11 Oct |
| **H200 fit waits for the subset intervals** and freezes a predicted range, not a point | Two parameters on two machines has zero residual, so a point fit would carry no uncertainty and a miss would be uninterpretable | 11 Oct |

---

## Dead ends, and what they cost

| What was believed | Why it was wrong | Cost |
|---|---|---|
| A100 is supported, because `cuobjdump` lists sm_80 | `ls $VD/*.so` is not recursive and missed the FlashAttention extension. Worse: sm_80 *was* listed and the kernels still did not run. A listing is not proof of execution | one failed A100 job, ~17 min billed |
| The A100 failure is compile-cache poisoning from the A40 runs | Hashes are disjoint across GPUs, and the A100 run logged nine saves and zero loads | ~20 min of analysis |
| The failure is in FlashAttention, per the traceback | `output.fill_(0)` is the profiling shortcut that skips attention. The error was sticky. CUDA errors surface where they are noticed | wrong path twice |
| Sahil could not read the venv because its group was `grp_202` | `grp_202` is his *primary* group | a `chgrp` over 100k files |
| Sahil *could* write to the tree, because `group::rwx` and he is in `delta_bikd` | POSIX uses a matching **named user** ACL entry and ignores group entirely | two days of his jobs failing, hunting a log that was never created |
| `same length` would distinguish a token flip from a different answer | Every generation hits the 256-token cap | one useless diagnostic |
| k=1 would rescue DFlash at 32K | Fitted `R = 1 + k*c` to a single point by assuming the intercept. The real intercept is 1.662 | one wrong prediction, caught by the sweep that tested it |
| Optimal k shrinks with context, as it does with load | It **rises** with context. The load half was never measured in a valid cell — 22569403 is void | one retracted claim, one unmeasured claim |
| `requirements/build.txt` holds the build dependencies | `requirements/build` is a directory | one failed build start |
| Per-request timing would give us a paired bootstrap | `timing` carries only `arrival_time`; no per-request draft counts | one harness revision |
| `import vllm._C` tests whether the extension loads | This build ships stable-ABI extensions with different names | a false alarm on a good log |
| `phase0.sh` derives its paths from `$USER` | `grep USER phase0.sh` returns nothing | one hypothesis, refuted for free |
| `BUCKET=2k` works | The dataset filename is case sensitive | a wrong command in this file for a day |
| n-gram drafts for free, because it runs no forward pass | Prompt lookup must scan the prompt: R_draft 0.071 at 2K, 0.139 at 32K | two GPU-hours, well spent |
| Run-to-run variance is under 1% everywhere, from one 2K-derived replication | A third 32K realization came in 8.8% low on absolute throughput | nearly bought contaminated repeats |
| 32K is irreproducible to ~10% | C11 already held two realizations agreeing to 0.67% | one wrong note |
| The 32K inversion is a single unreplicated run, and its within-job status cannot be established from stored data | `env.slurm_job` and `env.host` are in every record since 5 Oct. **It had been replicated for four days** | three wrong write-ups in one day, and a near-miss on spending the last hours re-measuring it |
| The harness should record node and job id | It already does | one wrong recommendation |
| Sahil's results are missing because he did not set `LADDER_OUT` | He set it. Zero records in *our* tree was correct behaviour | one wrong diagnosis |
| Sahil must grant read access to his results tree | `drwxrws---+` under `delta_bikd`, readable already | — |
| Per-arm cost extrapolation estimates a job's runtime | Wrong by ~2x three times running | repeated bad planning |
| The A40's ridge point is ~107, half the H200's, so it is the held-out platform on the ratio axis | The 27 Sep memo halved NVIDIA's dense bf16 figure (149.7) believing it was the sparse one. The real ridge is ~215; A40, A100 and H200 all sit at 201 to 215 | the proposal's platform rationale, one withdrawn mechanism argument, and a review built on it; caught by reading the datasheet |
| The triton question (`tokenspeed-triton-3.8.10` displacing `triton-3.7.1`) was still open | It was answered in conversation on 11 Oct — both venvs carry the same triton, torch and vLLM commit — and simply never written down | one step for the next reader, and an open item that looked live for a day. **A question answered in conversation is not answered**: `RULES.md` section 8 routes an environment fact to `env/gpu-support.md`, and skipping that is how a resolved question stays open |

**The pattern in most of these:** a conclusion drawn from a proxy — a file
listing, a directory name, a traceback line, a group name, a module name, a
mode string, a single point with an assumed intercept, a variance measured at
one operating point, **a summary table standing in for the records** — instead
of testing the thing itself. The fix that works is bisection, cheapest layer
first, as in `diag_a100.sh`.

Three corollaries earned the hard way: **read the script, do not infer it**;
**one observation is not a distribution**; and **a derived summary is a proxy
for the data, and the most seductive kind, because it looks like the
measurement rather than like a clue.**

---

## Budget

Sub-allocation: 10 GPU-hours per student, more available on request.
`accounts` reports **4 hours remaining of 10** as of 11 Oct, which is the
operative number. `sreport` reports 159 CPU-hours for dagraw2 and 24 for
ssashi; divided by an assumed 16 cores per GPU that is ~9.9 and ~1.5
GPU-hour equivalents, which does not reconcile with 6 charged. The divisor is
an assumption. **Do not trust the table below to better than a couple of
hours.**

| Spent on | Elapsed | GPU-h (A100 at assumed 2x) |
|---|---|---|
| 30 Sep first run and six failures | not recorded | ~2 (est.) |
| 22598608, 2K concurrency sweep | 00:52:39 | 0.88 |
| 22685911, 8K sweep | 01:03:12 | 1.05 |
| 22685764, A100 2K, produced nothing | 00:17:03 | 0.57 |
| 22713175, A100 diagnostic | 00:03:35 | 0.12 |
| 22713173, 32K | 01:16:07 | 1.27 |
| 22714602, 32K k probe (4 values) | 01:07:08 | 1.12 |
| 22737716, 2K k probe (3 values) | 00:32:42 | 0.55 |
| 22737717, 8K k probe (3 values) | 00:42:01 | 0.70 |
| 22754950, A100 diagnostic | 00:11:06 | 0.37 |
| 22757472, 32K n-gram k probe | 01:01:22 | 1.02 |
| 22757473, 2K n-gram k probe | 00:58:58 | 0.98 |
| vLLM multi-architecture rebuild | ~4 h wall | **0** — login node |

Sahil has spent ~1.5 of his own 10 GPU-hours (jobs 22757102/104/105), so
**his allocation is the project's main remaining GPU resource** and the A100
axis is assigned to it.

---

## Open items

- **Run `submit_a100_predict.sh`** — the two A100 cells that test the frozen
  prediction. ~1.5 GPU-hours on Sahil's allocation. This is the highest-value
  GPU time available to the project.
- **Fix `summarize.py` to group by `env.slurm_job`**, or at minimum warn on
  duplicate keys. The current behaviour hid a replication for four days.
- **Re-run the A40/A100 2K comparison at n=50.** The current pair is n=5, so
  the first-position acceptance wobble (0.641 vs 0.610) cannot be separated
  from sampling noise, and a real cross-GPU numerics effect would matter.
- **Reconcile the budget** against `sreport`; confirm or kill the 2x A100
  assumption.
- ~~**Triton divergence between the two venvs.**~~ **Resolved 11 Oct.** Both
  venvs carry triton `3.7.1` and tokenspeed-triton `3.8.10.post20260920`, torch
  `2.13.0+cu130` and the same vLLM commit; the compiled architecture set is the
  only difference, so the "same binary" premise behind C16 and C17 holds. This
  was established in conversation earlier the same day and left open here until
  now, which is the section 8 violation recorded in the dead-ends table.
  `env/gpu-support.md` now documents it.
- ~~**Verify the A100 and A40 spec sheets.**~~ **Done 11 Oct (later).**
  A100 ~201 holds; A40 is ~215, not ~107; H200 ~206. Register, "Spec-sheet
  check".
- **Bootstrap the agreement result.** No longer free: the same-config control
  has to be run first, because the token ids for the existing pairs were
  overwritten. `code/c10_control.sh` (~0.32 GPU-hours) then
  `code/c10_control.py` (free). The claim most in need of an interval.
- **gpub073.** One slow node, ratio moving as a bandwidth-limited machine
  would. One line in the limitations unless it recurs.
- **n-gram at 8K was never swept**, so the middle R_draft point is missing.
- **n-gram beyond k=7** never tried; speedup still rising at k=7 everywhere.
- **Why both drafter costs are sublinear in context** — a 16x prompt gives a
  2x cost in both rungs, unexplained. A fourth bucket would help.
- **The architecture guard allows only 80 and 86**, so it aborts H200 jobs the
  multiarch build could run.
- **Professor not yet told about the scope change:** approved for a hardware
  comparison, delivering a context-axis inversion *and* a hardware transfer.
- **Prefix-caching-off control not run.**
- **Quality evaluation not run** — free, login node.
- **Eager-vs-compiled divergence** (8 Oct) not yet folded into the losslessness
  note.

---

## 2 Nov 2026 (later): citation check, record corrections, and a session handoff

Three things landed after `bda744b`, none of them a measurement.

**An independent citation check** of the same day's NEW FINDINGS note, in
`notes/2026-11-02-verification-of-new-findings.md`. Three claims in its section
1 are wrong or unverifiable; its sections 3 and 4, which come from reading vLLM
at `bf13ecc2f`, stand and supersede earlier assumptions about what the engine
can do. Both notes are read together; neither replaces the other.

**The record was corrected where a wrong citation would have outlived the
session.** `paper/related-work.md` grew from 2.7 KB to 12 KB: six anchored
fixes to existing rows, including two real defects (TurboSpec listed as a
separate work when it is SmartSpec's arXiv entry under a second title, and
AdaSpec and SpecServe counted as two papers when they are one arXiv id), plus a
dated verification section carrying the eight works that must be cited, the
surviving claim as a conjunction, and the items still needing a human. Threat 18
records the failure mode: the survey found titles correctly and then paraphrased
contents from snippets, which is HANDOFF section 9 applied to the literature
instead of to the measurements. The rule now is that nothing enters
related-work unless its full text was opened and the entry carries an id plus a
verification status.

**`SESSION-BOOTSTRAP.md`** was added at the repo root. It is a one-page-plus
handoff for starting a fresh assistant session: the standing constraints, the
project, the operating rules, the cost model, the measured results, where the
literature leaves us, a reading order, the phase plan, and a list of things not
to do. Every path it names was checked to exist. Paste it as the first message
of a new session.

Companion documents now live as files in the course folder rather than as share
links, which a new session cannot read: the full project briefing, the
literature review, the script explainer and the midpoint deck study guide.
