# The threshold rule with ng_prev as the combined drafter measures it

Source: `live_measure_check.py`, which writes `live_measure_check.csv` and
`live_measure_agreement.csv` (both next to this file). Same data and time
model as `REPORT_CARD.md`: dtai3 batch-1 recordings, the exact n-gram replay,
2,319 prompts, 1,306 source documents, 832,434 answer tokens. A simulation;
nothing was run on a GPU.

## In short

- The rule still works with the drafter's own measure, and loses a little:
  at sync 0 it saves 4.0% [2.3, 5.7] against 4.2% [2.5, 6.0] with the measure
  it was tuned on.
- The drafter's measure reads higher after a DFlash window, so the thresholds
  in `model.json` are a little low for it. Use `--combined-tau 2.75` with
  `code/run_combined.py` for scenario sync 0 (model.json has 2.5).
- The choice reaching the CPU two steps late costs nothing measurable.

## Why the measure differs

The rule was tuned on accepted tokens per step along n-gram's own chain of
steps. `code/combined_drafter.py` scores an n-gram draft at every step the
engine takes. After a DFlash window those are DFlash's step positions.

| Previous window drafted by | Mean, training measure | Mean, drafter's measure | Correlation | Same side of 2.5 |
|---|---|---|---|---|
| n-gram | 1.385 | 1.404 | 0.998 | 99.3% |
| DFlash | 1.385 | 1.601 | 0.945 | 93.5% |

24,738 windows that have a previous window (`live_measure_agreement.csv`).
After an n-gram window the two are the same number but for drafts that settle
across a window's edge. After a DFlash window the drafter's reads 0.22 higher
on average: n-gram's own chain skips over the tokens it accepted, while
DFlash's steps land inside those runs and score them again.

## Saving of the rule

Against plain always DFlash k 7; 95% interval from 2,000 bootstrap draws over
source documents; no lag. "Held-out" thresholds are tuned on the other four
folds of source documents (`live_measure_check.csv`).

| Scenario | Training measure, held-out threshold | Drafter's measure, threshold from model.json | Drafter's measure, held-out threshold | Best threshold for the drafter's measure |
|---|---|---|---|---|
| sync 0 | 4.23% [2.53, 5.96] | 3.96% [2.23, 5.72] at 2.5 | 3.97% [2.26, 5.68] | 2.75 |
| sync 0.5 | 3.25% [1.66, 4.89] | 2.71% [1.03, 4.40] at 2.75 | 2.82% [1.26, 4.42] | 3.75 |
| sync 1 | 2.47% [0.97, 4.03] | 1.73% [0.14, 3.32] at 3.25 | 2.00% [0.49, 3.51] | 4.0 |

The first column equals the "threshold rule" rows of `REPORT_CARD.md` for
held-out source documents, which checks this script against the trainer.

With the choice applied two steps late in every window that changes arm, the
drafter's-measure rows become 4.18%, 3.06% and 2.13% (held-out thresholds).
That is not lower than without lag, so lag is not a concern at this window
size. The small rise is within the intervals and is not claimed as a gain.

## What this does not cover

- The gradient-boosted router (6.6% at sync 0) is not what the drafter runs;
  the drafter runs the rule. These rows are the ones to expect from it.
- After an n-gram window, real DFlash steps would not start where the
  recorded ones did. The recorded positions are used.
- All of `REPORT_CARD.md`'s assumptions carry over: batch 1, per-prompt
  seconds per step, the sync fraction unmeasured.
