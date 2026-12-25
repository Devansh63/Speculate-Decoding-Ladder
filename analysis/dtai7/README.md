# analysis/dtai7

Analysis of the dtai7 job set: what moves DFlash's acceptance, the step-cost grid, and a drafter choice keyed on prompt length and load.

- Design, steps and commands: `notes/2026-12-24-dtai7-plan.md`.
- Predictions P1 to P8, registered before any job ran: the end of `paper/claims.md`.

These scripts score the predictions with the criteria written there. Nothing here has seen real dtai7 data yet. They are tested on synthetic results only (`test_analysis.py`).

## Before anything here

1. **Push the results.** On DeltaAI, run `bash code/push_dtai7.sh "results: dtai7 step <X>"`. They land in `results/gh200d7/`.
2. **Check them.** Run `python3 code/dtai7_check.py --root results/gh200d7`. It must report 0 problems, or the problems must be understood, before any number below is used.
   - It checks every arm is present and the settings are the ones each cell asked for.
   - It checks greedy output is kept at batch 1, and the window control matches the plain head step for step.
   - It reports how many requests were really in flight.
3. **Replay n-gram** (for the router; on DeltaAI, from the repo root): `$LADDER_VENV/bin/python3 code/ngram_replay_d7.py`. It writes `results/gh200d7_replay/`:
   - n-gram's accepted length at every answer position;
   - the prompt features;
   - `prompt_meta.csv`, each prompt's LongBench-v2 domain, for holding families out cleanly.

   It stops if under 99% of the measured n-gram steps reproduce.

## The scripts, in order

All are run from the repo root and write to `analysis/dtai7/out/` (`--out` to change it).

| Script | Reads | Writes | Scores |
|---|---|---|---|
| `acceptance_study.py` | the ladder's `l`, `a` and `w` cells, and the `d` and `w` cells on dtai3's files | `ladder.csv`, `ladder_paired.csv`, `depth.csv`, `window.csv`, `natural_window.csv`, `confidence.csv`, `predictions.txt` | P1 to P6 |
| `cost_grid.py` | the `c` cells (steps C, C2, CR) | `cost_table.csv`, `cost_model.json`, `load_acceptance.csv`, `predictions_cost.txt` | P7 |
| `router_lengthload.py` | the dtai7 `a` and `v` cells, dtai3's `a` cells with its n-gram replay, both replays' features, `cost_model.json` | `router_policies.csv`, `router_by_family.csv`, `router_validation.csv`, `router_model.json`, `predictions_router.txt` | P8 |

`common.py` turns the result directories into one table, one row per (cell, arm, prompt). `code/dtai7_io.py` reads the directories. Both are used by everything above.

## What the numbers mean

- **Tokens per step.** Accepted draft tokens plus one, per decode step: the speedup's numerator. The first answer token comes from prefill and is not a step.
- **Paired.** Every comparison between lengths, depths or windows pairs prompts by question id within one instruction. The ladder holds the same 52 questions, with the same gold text, in every file. Intervals are 95% bootstrap over questions.
- **Recovery** (`window.csv`). How much of DFlash's loss between 2K and this length the window wins back: (windowed minus full) over (full at 2K minus full here). It is undefined, and counts as a fail for P3 and P4, where nothing was lost.
- **Step cost** (`cost_table.csv`). A request's decode seconds over its decode steps, the median over the cell's requests. Under load this includes the steps where other requests' prefill shared the batch, as in serving. R is the arm's step cost over the off arm's at the same length and load. `cost_model.json` fits `c0 + c1 B + c2 L' + c3 B L'` (L' = prompt tokens / 10,000) per arm and gives each cell's error when it is left out.
- **The router** (`router_lengthload.py`). The faster drafter at load B has the smaller step cost over tokens per step. Tokens per step do not move with load (P7 tests that), so a router needs only:
  - the ratio of the two drafters' tokens per step, predicted from the prompt;
  - the cost grid.

  Policies are scored as total decode time against always using DFlash k 7, holding each task family out in turn. At B > 1 the times come from the cost model, so they are model-based. P8 checks the rule against measured validation cells.

## Tests

```bash
python3 analysis/dtai7/test_analysis.py         # synthetic results built to pass P1 to P8, and a set built to fail P3
bash code/test_dtai7.sh                         # the job scripts (QWEN_TOK and VLLM_DFLASH_SRC add more groups)
QWEN_TOK=<tokenizer dir> python3 code/test_build_dtai7.py   # the workload builder
```
