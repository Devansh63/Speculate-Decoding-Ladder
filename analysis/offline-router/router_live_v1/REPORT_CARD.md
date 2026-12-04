# Live router v1: a router for a combined drafter (4 Dec 2026)

`router_v1` cannot run inside vLLM 0.33.0 as it stands: the engine holds one
drafter and one draft length, and the drafter does not see the target's
log-probabilities. This router is trained for a drafter we would write: a
DFlash drafter with the n-gram drafter inside it, which decides every 32
answer tokens which of the two fills the draft.

No such drafter exists yet. Every number below is a simulation on dtai3's
batch-1 recordings, from `train_live_router.py`, and is in `report_card.csv`.

## What it assumes about the engine

| Point | Assumption | Basis |
|---|---|---|
| Draft length | 7 for both drafters | the engine sizes its buffers by one k at start-up (`vllm/v1/worker/gpu/model_runner.py`, v0.33.0) |
| Arms | n-gram cut to 7 (`ng7`), DFlash k 7 (`df7`). No "off" arm, no n-gram k 11 | follows from one k |
| n-gram k 7 timing | a recorded n-gram k 11 step that accepted a tokens needs ceil((a+1)/8) steps | approximation; `code/ngram_replay.py` gives it exactly once run |
| n-gram scan | runs on every step, DFlash steps included, and is charged | lets the drafter score n-gram's draft against the tokens then produced |
| Keeping DFlash warm | not measured; five scenarios | see below |

DFlash can only draft if it has taken in the target's hidden states for the
tokens so far. While n-gram drafts, that is either done every step ("sync":
each n-gram step pays a fraction f of DFlash's extra time per step) or
skipped and made up on return ("lazy": each change from n-gram back to
DFlash pays c plain steps).

## Features, all free inside the drafter

| Feature | Meaning |
|---|---|
| `log_prompt_tokens` | log of the prompt's token count |
| `window_start` | answer position of the window's first token |
| `ng_prev` | accepted tokens per step n-gram had, or would have had, over the previous window |
| `df_prev` | the same for DFlash; unknown when n-gram drafted the previous window |

## Report card

Time saved against plain always DFlash k 7, 32-token windows, 2,319 prompts
from 1,306 source documents, 95% interval from 2,000 bootstrap draws over
source documents. Scored on windows the model did not train on.

| Scenario | Held-out documents | Held-out task families | Threshold rule, held-out documents | Window ceiling (hindsight) |
|---|---|---|---|---|
| sync, f = 0 | 5.7% [4.0, 7.4] | 4.9% [3.2, 6.5] | 3.4% [1.8, 5.0] | 8.8% |
| sync, f = 0.5 | 4.3% [2.8, 5.8] | 3.1% [1.7, 4.6] | 2.3% [0.8, 3.8] | 7.2% |
| sync, f = 1 | 3.2% [1.8, 4.7] | 1.8% [0.5, 3.0] | 1.3% [-0.1, 2.7] | 6.1% |
| lazy, c = 1 | 5.5% [3.8, 7.2] | 4.7% [3.0, 6.4] | 3.1% [1.6, 4.7] | 8.5% |
| lazy, c = 2 | 5.3% [3.6, 7.0] | 4.5% [2.8, 6.2] | 2.9% [1.3, 4.5] | 8.3% |

Reading it:

- The saving is 3 to 6% depending on the one number we have not measured.
  `router_v1`'s 8.9% is not reachable here: it had four arms, including
  n-gram k 11 and no speculation, and paid nothing to keep DFlash warm.
- The router sends 14 to 26% of tokens to n-gram and changes arm about twice
  per 1,000 tokens. Always n-gram k 7 would be at least 40% slower than always DFlash.
- The target's log-probabilities add nothing once `ng_prev` and `df_prev`
  are there (5.7% with them, 5.7% without, sync f = 0). The drafter does not
  need the logits.
- Without `df_prev` the router loses little on held-out documents (5.5%) and
  more on held-out task families (4.3% against 4.9%, sync f = 0).
- The threshold rule (n-gram when `ng_prev` is at least 2.25 to 3.0) keeps
  about half the saving with no model in the engine.
- 8-token windows give 6.4% at sync f = 0 but lose under the lazy scenarios
  (3.0% at c = 2), because they change arm five times as often.
- Lazy looks better than sync unless syncing is nearly free. That choice is
  a design decision for the drafter, and the measurement decides it.

## Files

| File | What it is |
|---|---|
| `train_live_router.py` | simulates, scores held out, freezes one model per scenario |
| `router.py` | `load(directory, scenario=None)`, `Router.choose(features, current_arm)`, `Router.rule(ng_prev)` |
| `model.pkl`, `model.json` | frozen models, thresholds, scenarios, hashes, package versions |
| `report_card.csv` | every row, including 8-token windows and the ablations |
| `test_live_router.py` | 16 offline tests |

`model.json` marks the default scenario (sync f = 0.5) as provisional. Once
the cost is measured:

```bash
python3 analysis/offline-router/router_live_v1/train_live_router.py --sync-fraction 0.3 --out analysis/offline-router/router_live_v2
python3 analysis/offline-router/router_live_v1/train_live_router.py --lazy-cost 0.8 --out analysis/offline-router/router_live_v2
```

## What this is not

- **Not run in an engine.** The combined drafter is not written.
- **Batch 1 only.** One draft source per window per request is assumed;
  under load the engine batches requests, and DFlash's step cost rises.
- **The n-gram k 7 timing is approximate** until the replay has run.
- **`ng_prev` is taken from the n-gram run's own steps.** In the engine it
  would be scored at the steps the active drafter took, which fall on other
  positions.
- **The two measured inputs it needs:** the cost of a DFlash step that only
  takes in hidden states (sync), and the catch-up cost after n-gram steps
  (lazy). The dtai5 resume test bounds the second.

## Robustness to timing noise (`robustness.py`)

dtai3 timed every speculative arm twice per prompt, in separate jobs (timing
cells and acceptance cells). Used as a repeat (`noise_pairs.csv`,
`robustness.csv`):

- **The two timings agree to a fraction of a percent.** Per prompt, the
  spread of the ratio between them is 0.24% for n-gram k 11 and 0.30% for
  DFlash k 7; the totals differ by 0.2% and 0.1%. The faster of the two arms
  over a whole request changes for 0.17% of prompts.
- **The savings do not depend on which timing is used.** Choosing policies on
  one timing and scoring on the other moves every figure by 0.1 points or
  less: the live router at sync f = 0 gives 5.68%, 5.61%, 5.68%, 5.61% over
  the four combinations.
- **The hindsight ceilings are not inflated by noise.** Picked on one timing
  and paid on the other, the window ceiling is 8.71% against 8.81%.
- **Step cost barely depends on position.** No run recorded per-step time, so
  this is indirect: across prompts, seconds per step rise with context length
  with a slope of 0.03 to 0.05 in logs, which over a median answer (context
  grows 6.2%) is 0.2 to 0.3%, and the ratio of a DFlash step to a plain step
  changes by 0.07%.

What this does not cover: both timings come from the same GPU type, engine
build and week. And it says nothing about the cost of keeping DFlash warm or
about n-gram at k 7, which are engine behaviours, not noise.
