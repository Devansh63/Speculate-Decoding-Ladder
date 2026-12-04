# Live router v2: the same router with exact n-gram k 7 (4 Dec 2026)

`router_live_v1` had no n-gram k 7 run and estimated one from the k 11
recording. `code/ngram_replay.py` has now run on DeltaAI
(`results/gh200r_replay/`): it rebuilt all 2,729 prompts to their recorded
token counts and reproduced the recorded n-gram steps of every one
(`replay_validation.csv`; 2,611 for k 5 and 2,575 for k 11 match step for
step, the rest differ only at the answer's last step). n-gram k 7's accepted
length at a position is min(k 11's, 7), exactly, so the estimate is replaced.

Nothing else changed: same prompts, arms, features, scenarios and scoring as
`../router_live_v1/REPORT_CARD.md`, which describes them. Every number below
is from `train_replay.py` and is in `report_card.csv`. It is still a
simulation; no combined drafter exists.

## Report card

Time saved against plain always DFlash k 7, 32-token windows, 2,319 prompts
from 1,306 source documents, 95% interval from 2,000 bootstrap draws over
source documents, scored on windows the model did not train on. The v1
figure, from the estimate, is in brackets.

| Scenario | Held-out documents | Held-out task families | Threshold rule, held-out documents | Window ceiling (hindsight) |
|---|---|---|---|---|
| sync, f = 0 | 6.6% [4.8, 8.4] (v1 5.7%) | 5.7% [4.0, 7.5] (4.9%) | 4.2% [2.5, 6.0] | 9.9% |
| sync, f = 0.5 | 5.0% [3.4, 6.7] (4.3%) | 3.9% [2.3, 5.5] (3.1%) | 3.3% [1.7, 4.9] | 8.3% |
| sync, f = 1 | 4.0% [2.5, 5.7] (3.2%) | 2.9% [1.4, 4.4] (1.8%) | 2.5% [1.0, 4.0] | 7.1% |
| lazy, c = 1 | 6.3% [4.5, 8.2] (5.5%) | 5.5% [3.7, 7.3] (4.7%) | 4.1% [2.4, 5.9] | 9.6% |
| lazy, c = 2 | 6.1% [4.3, 7.9] (5.3%) | 5.3% [3.5, 7.1] (4.5%) | 3.9% [2.2, 5.7] | 9.3% |

Reading it:

- Every figure rose by 0.7 to 1.2 points. The estimate was conservative: a
  k 7 step that starts where a k 11 draft would have been cut often accepts
  more than the k 11 recording implies.
- The range is now 4.0% to 6.6% on held-out documents and 2.9% to 5.7% on
  held-out task families, and every interval excludes zero.
- The earlier readings stand: the target's log-probabilities add nothing
  (6.7% with them against 6.6%, sync f = 0), the threshold rule keeps about
  two thirds, and the router sends 16 to 28% of tokens to n-gram.
- The rule's threshold is `ng_prev` of at least 2.5 to 3.25, by scenario
  (`model.json`).
- 8-token windows: 7.3% at sync f = 0, 2.9% at lazy c = 2.

Load it with the v1 loader:

```python
import sys; sys.path.insert(0, "analysis/offline-router/router_live_v1")
from router import load
r = load("analysis/offline-router/router_live_v2")
```

Still open: the cost of keeping DFlash warm (the scenarios bracket it; the
dtai5 resume test measures the lazy version), and everything under load.
