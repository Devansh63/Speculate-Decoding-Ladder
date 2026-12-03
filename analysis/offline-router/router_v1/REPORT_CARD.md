# Window router v1: what it is and how it scores (4 Dec 2026)

A first frozen router. It chooses, every 32 answer tokens, between no
speculation, n-gram k 5, n-gram k 11 and DFlash k 7. It was trained and
scored offline on recorded acceptance from dtai3's batch-1 cells. It has
never driven an engine: every number below is a simulation.

Every number in this file comes from `train_router.py` and is in
`report_card.csv`.

## Files

| File | What it is |
|---|---|
| `train_router.py` | trains, scores held out, then freezes on all data |
| `router.py` | `load(directory)` and `Router.choose(features, current_arm, switch_cost_steps) -> arm` |
| `model.pkl`, `model.json` | the frozen model; its features, arms, package versions, the sha256 of the pickle and of the training data |
| `requirements.txt` | the pinned versions the pickle needs (numpy 2.2.0, pandas 3.0.1, scikit-learn 1.8.0, Python 3.12.6) |
| `report_card.csv` | the table below, in full |
| `test_router.py` | 20 offline tests of the loader and of the retraining options |

```python
import sys; sys.path.insert(0, "analysis/offline-router/router_v1")
from router import load
r = load("analysis/offline-router/router_v1")
r.choose({"log_prompt_tokens": 9.03, "window_start": 65, "prev_logprob": -0.21, "prev_gap": 2.4},
         current_arm="df7", switch_cost_steps=1.0)
```

## Features: fixed, and all known before the window starts

| Feature | Meaning | Where a server gets it |
|---|---|---|
| `log_prompt_tokens` | log of the templated prompt's token count | the tokenized request |
| `window_start` | answer position of the window's first token | a counter |
| `prev_logprob` | mean log-probability the target gave its own chosen token over the previous window; none in the first window | the target's logits, which it computes for every token whichever arm drafts |
| `prev_gap` | mean gap between the target's top two log-probabilities over the previous window, each capped at 5; none in the first window | the same logits |

No task label, no request type, nothing from the answer beyond what has
already been generated. The model is one gradient-boosted regressor per
speculative arm (`HistGradientBoostingRegressor`, 120 trees, depth 5,
learning rate 0.1) predicting log(window time of the arm / window time of
plain decoding); the router picks the smallest. With a current arm given it
stays unless the predicted saving over one window exceeds the switching cost.

Trained on 2,319 prompts from 1,306 source documents (832,434 answer
tokens, 27,057 windows): batch 1, thinking off, padding controls left out,
prompts where all three speculative arms wrote greedy's tokens.

## Report card

Time saved against always DFlash k 7 on the same prompts, 95% interval from
2,000 bootstrap draws over source documents. Every row is scored on windows
the model did not train on.

| Held out by | Policy | Cost 0 | Cost 1 | Cost 1, cost-aware | Cost 2 | Cost 2, cost-aware |
|---|---|---|---|---|---|---|
| source document (5 folds) | router v1 | 8.9% [7.0, 10.9] | 8.3% [6.3, 10.3] | 8.6% [6.7, 10.7] | 7.6% [5.7, 9.7] | 8.5% [6.6, 10.5] |
| source document | without `prev_logprob`, `prev_gap` | 4.0% [2.1, 6.1] | 3.8% [1.9, 5.9] | 4.3% [2.5, 6.3] | 3.6% [1.7, 5.6] | 4.7% [2.9, 6.6] |
| task family (train on the others) | router v1 | 7.7% [5.9, 9.7] | 7.1% [5.3, 9.1] | 7.3% [5.5, 9.3] | 6.5% [4.7, 8.5] | 6.9% [5.1, 8.8] |
| task family | without `prev_logprob`, `prev_gap` | -1.0% [-2.6, 0.8] | -1.1% [-2.8, 0.6] | -0.6% [-2.2, 1.2] | -1.3% [-2.9, 0.5] | 0.1% [-1.5, 2.0] |

Cost is plain decode steps charged per change of arm. For reference, with
hindsight: the per-request ceiling is 10.5% [8.8, 12.4]; the 32-token
window ceiling is 13.8%, 13.1% and 12.7% at costs 0, 1 and 2.

Reading it:

- The router sits 1.9% below the per-request ceiling at cost 0 and 2.3%
  below it at cost 2 when cost-aware. It does not reach what a perfect
  per-request choice would give, and it uses no label that choice would need.
- It keeps 87% of its saving when a whole task family is held out (7.7
  against 8.9).
- Remove the two previous-window features and the saving halves on held-out
  documents and disappears on held-out task families. Those two features
  are the router.
- It switches 2.9 times per 1,000 tokens (1.2 when cost-aware at cost 2), so
  the switching cost moves it little: 96% of the saving survives at two
  steps per switch when cost-aware.

## What this router is not

- **Not measured in an engine.** vLLM 0.33.0 does not switch drafter inside
  a request. The times are recorded per-step acceptance replayed under the
  assumptions in `../README.md` section 4.
- **The switching cost is provisional.** `model.json` stores 1 plain step as
  the default and says so. The dtai5 resume test (`code/dtai5_check.py`)
  measures it.
- **Batch 1 only, one GPU.** Step cost rises with concurrency, and the
  router has not seen that. (In dtai3's QA 2K load cells, accepted tokens
  per step over the per-token speedup gives 1.33 plain steps per DFlash k 7
  step at 4 requests and 2.00 at 32; that figure is from the 3 Dec review,
  not from a script in this folder.)
- **No DFlash k 15.** Half its answers differ from greedy's, so its windows
  cannot be laid on the same text.
- **`prev_logprob` and `prev_gap` came from the off arm's logprob cell.**
  On the 98% of prompts used here the speculative arms write the same
  tokens, so the values are the same; an engine would have to expose them
  per token for the router to read them.

## Retraining

Each option is independent; none changes the default run.

```bash
# n-gram from the exact replay instead of the recorded steps (after code/ngram_replay.py has run on DeltaAI)
python3 analysis/offline-router/router_v1/train_router.py --ngram-replay results/gh200r_replay/ngram_accept.json.gz --out analysis/offline-router/router_v2

# the measured switching cost, in plain steps (from code/dtai5_check.py)
python3 analysis/offline-router/router_v1/train_router.py --switch-cost 0.8 --out analysis/offline-router/router_v2

# concurrency as a feature, from the dtai4 load cells: a CSV with columns arm,concurrency,step_cost
python3 analysis/offline-router/router_v1/train_router.py --load-step-costs step_costs.csv --out analysis/offline-router/router_v2
```

- `--ngram-replay` steps n-gram exactly from each window's start and adds
  the feature `ngram_match_at_start` (n-gram k 11's accepted length if a
  step started at the window's first token).
- `--load-step-costs` repeats every window at each concurrency with each
  arm's time rescaled by its step cost there over its step cost at
  concurrency 1, and adds `concurrency` as a feature. This assumes
  acceptance does not change with load, which dtai3's counters support, and
  that the dtai4 load cells give a step cost per arm.
- Always write a retrained model to a new directory (`--out`), so `router_v1`
  stays the model this card describes.

The three options were run end to end on synthetic inputs
(`test_router.py`). None has been run on real replay, resume or load data,
because none exists yet.
