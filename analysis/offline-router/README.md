# Offline router analysis on dtai3 (3 to 4 Dec 2026)

Steps 5 and 6 of `notes/2026-12-03-plan-to-dec8.md`. Everything here is
offline: it replays measured per-prompt times and per-step acceptance from
`results/gh200r`. No run ever switched drafter by request or inside a
request, so every router number is a simulation of a policy, not a
measurement of a served system.

To reproduce, from the repo root (needs numpy, pandas, scikit-learn):

```bash
python3 analysis/offline-router/load_batch1.py       # 10 s; writes batch1_prompts.csv and cache/steps.json.gz
python3 analysis/offline-router/router_request.py    # 2 min; sections 1 to 3
python3 analysis/offline-router/window_sim.py        # several minutes; section 4
```

| Script | Writes |
|---|---|
| `load_batch1.py` | `batch1_prompts.csv` (one row per prompt), `cache/steps.json.gz` (per-step acceptance and logprobs; not committed, rebuilt in seconds) |
| `router_request.py` | `router_results.csv`, `workload_breakdown.csv`, `leave_one_task_out.csv`, `workload_mix.csv`, `k15_scaling_check.csv` |
| `window_sim.py` | `window_results.csv`, `window_leave_one_task_out.csv` |

## Conventions

- **Prompts.** dtai3 batch 1, thinking off: 2,429 prompts from 1,337 source
  documents in 48 workload-length files. The six padding-control files
  (`eq_*`, 300 prompts) are left out: they test padding and were never meant
  for training. Thinking-mode cells are left out.
- **Arms.** No speculation, n-gram k 5, n-gram k 11, DFlash k 7, and DFlash
  k 15 where a table says "with k 15".
- **Time of an arm on a prompt.** Its decode seconds per generated token
  times the off arm's token count. Where the arm wrote greedy's tokens this
  is its measured decode time. Where it did not (2% of these prompts for
  three arms, 55.7% for DFlash k 15) it charges the arm for greedy's answer length
  at the speed it showed on its own text. Section 3 checks that rule.
  End to end adds the arm's own prefill seconds.
- **Time saved** is `1 - policy time / baseline time`, with times summed
  over prompts, so long answers weigh more. The mix is in section 1.
- **Held out.** Five folds by md5 of the source document; a document cut to
  several lengths or put under several instructions is one document.
  Intervals are 95%, from 2,000 bootstrap draws over source documents.
- **Ceiling** always means the fastest arm per prompt, chosen with
  hindsight. No policy can beat it and none is expected to reach it.

## 1. Request-level router against both baselines

In short: with task and length known, a lookup saves 6.1% of decode time
against always DFlash k 7 and, when k 15 is an option, 5.2% against always
DFlash k 15. Without the task label the saving is 4.3% and 1.8%. Without
k 15 as an option, no router reaches always-k-15: the best is 6% slower.

Decode time, source: `router_request.py`, `router_results.csv`.

| Policy | Options exclude k 15: saved vs always k 7 | saved vs always k 15 | Options include k 15: saved vs always k 7 | saved vs always k 15 |
|---|---|---|---|---|
| always DFlash k 7 | 0 | -12.9% [-13.7, -12.1] | 0 | -12.9% [-13.7, -12.1] |
| always DFlash k 15 | | | 11.4% [10.8, 12.1] | 0 |
| length only (lookup) | 2.2% [0.8, 3.7] | -10.4% [-12.2, -8.5] | 12.8% [11.8, 13.8] | 1.6% [0.6, 2.6] |
| learned, prompt tokens | 4.3% [2.7, 6.0] | -8.0% [-10.0, -6.0] | 13.0% [11.5, 14.4] | 1.8% [0.3, 3.2] |
| task and length (lookup) | 6.1% [4.5, 7.7] | -6.1% [-7.9, -4.3] | 16.0% [14.6, 17.5] | 5.2% [3.8, 6.6] |
| learned, prompt tokens + task | 5.7% [4.1, 7.4] | -6.4% [-8.4, -4.5] | 15.0% [13.6, 16.4] | 4.1% [2.7, 5.5] |
| request type (**upper bound**, label a server does not have) | 8.0% [6.2, 9.8] | -3.9% [-5.9, -1.8] | 17.0% [15.3, 18.7] | 6.3% [4.6, 8.0] |
| **per-request ceiling** | 10.1% [8.3, 11.9] | -1.5% [-3.6, 0.6] | 19.2% [17.6, 20.9] | 8.8% [7.1, 10.5] |

The same as speedup over no speculation (decode): always k 7 2.00x, always
k 15 2.26x; task and length 2.13x without k 15 and 2.38x with; ceiling
2.23x and 2.48x. Always n-gram k 5 is 1.44x and k 11 1.48x.

End to end (prefill included), same source:

| Policy | Options exclude k 15: saved vs always k 7 | saved vs always k 15 | Options include k 15: saved vs always k 7 | saved vs always k 15 |
|---|---|---|---|---|
| always DFlash k 15 | | | 8.8% [8.3, 9.4] | 0 |
| length only (lookup) | 1.9% [0.8, 3.1] | -7.6% [-9.0, -6.2] | 10.0% [9.2, 10.8] | 1.3% [0.5, 2.0] |
| learned, prompt tokens | 3.7% [2.4, 5.0] | -5.7% [-7.1, -4.2] | 10.7% [9.6, 11.8] | 2.1% [1.1, 3.1] |
| task and length (lookup) | 4.8% [3.6, 6.1] | -4.4% [-5.8, -3.0] | 12.5% [11.4, 13.7] | 4.1% [3.0, 5.2] |
| learned, prompt tokens + task | 4.6% [3.4, 6.0] | -4.6% [-6.1, -3.2] | 11.7% [10.6, 12.8] | 3.1% [2.1, 4.2] |
| request type (**upper bound**) | 6.4% [5.0, 7.8] | -2.7% [-4.3, -1.2] | 13.3% [12.0, 14.6] | 4.9% [3.6, 6.2] |
| **per-request ceiling** | 8.0% [6.6, 9.4] | -0.9% [-2.5, 0.6] | 15.0% [13.7, 16.4] | 6.8% [5.5, 8.1] |

End-to-end speedup over no speculation: always k 7 1.77x, always k 15 1.95x,
task and length 1.86x and 2.03x, ceiling 1.93x and 2.09x.

Weighted equally per workload instead of by time (decode, saved against
always k 7): task and length 6.7% without k 15 and 15.0% with; ceiling 9.3%
and 17.6%. The two weightings agree, so the result is not carried by answer
length alone.

### The policies

- **Length only**: a table from length band (under 1,536 prompt tokens, to
  4,500, to 11,000, to 23,000, above) to the arm with the least training
  time. The band computed from prompt tokens equals the file's length label
  on every prompt.
- **Task and length**: the same table keyed on (workload, length band),
  falling back to the length table for an unseen key.
- **Learned**: gradient-boosted regression trees (scikit-learn
  `HistGradientBoostingRegressor`, 150 trees, depth 4, learning rate 0.08),
  one per arm, predicting log(arm time / off time); the router picks the
  smallest prediction. Two feature sets, below.
- **Request type**: the lookup keyed also on the builder's variant label
  (RAG-quote's extract, quote, explain, brief; the synth and AI code-edit
  variants). An upper bound: that label comes from how the prompt was
  built.

### Features, and why a server would have them

| Feature | Used by | Why a server has it at arrival |
|---|---|---|
| prompt tokens (log), after the chat template | every policy | the server tokenizes the request before scheduling it |
| length band | both lookups | derived from prompt tokens |
| task (workload name) | "task and length", "learned, prompt tokens + task" | only where the deployment already knows the application: one endpoint or API key per product, or a fixed system prompt. Not known for a general chat endpoint. Section 2 tests what happens without it |
| request type | the upper bound only | not available: it is the workload builder's label |
| n-gram accepted tokens per step, target log-probability and top-two gap over the first 32 answer tokens | the probe policy in section 2 only | not at arrival: observed after 32 tokens of decoding with n-gram k 11 |

Nothing computed from the prompt text is used, because the prompt token ids
are not in the repository yet (plan step 3). With them, the natural
features are the prompt's own repetition (share of 3- to 5-grams that
recur) and how much of the last turn is quoted from earlier turns. These
would replace the task label; until they exist the task label is the only
content signal, and section 2 shows the router has nothing else.

### The mix every overall number is weighted by

Source: `workload_mix.csv`. Share of the off arm's decode time.

| Workload | Prompts | Source documents | Share of off decode time | Mean answer tokens | Answers at the 1,024 cap |
|---|---|---|---|---|---|
| code | 175 | 158 | 13.5% | 666 | 25% |
| AI code edits | 150 | 137 | 12.8% | 761 | 41% |
| QA | 175 | 53 | 12.3% | 605 | 6% |
| WildChat | 100 | 100 | 8.7% | 794 | 50% |
| summarisation | 150 | 100 | 8.7% | 505 | 1% |
| code edits | 200 | 187 | 8.3% | 373 | 23% |
| RAG-quote | 232 | 16 | 7.2% | 269 | 4% |
| synth (AI instructions) | 204 | 53 | 6.8% | 288 | 5% |
| twins (real, AI) | 100 | 100 | 6.9% | 656 | 35% |
| Spec-Bench, six categories | 468 | 468 | 11.9% | 244 | 2% |
| agent traces | 125 | 125 | 2.0% | 139 | 0% |
| few-shot | 175 | 71 | 0.8% | 39 | 0% |
| multi-doc QA | 175 | 85 | 0.1% | 7 | 0% |

Two things to say wherever an overall number is quoted. RAG-quote's 232
prompts come from 16 documents and QA's 175 from 53, so their intervals
are wider than the prompt counts suggest. And 11% of answers stop at the
1,024-token cap (half of WildChat), so those prompts are timed on a
truncated answer.

## 2. Does the router generalise past the task label?

In short: no. Trained on every other task family and given only the prompt
length, the router saves 0.1% against always DFlash k 7 (interval -1.4 to
1.7) and loses 3.6% against always k 15. The gain in section 1 is the task
label.

Leave one task family out, decode time, no task label among the features.
Families: QA, code, summarisation, few-shot, multi-doc QA, RAG-quote,
synth, code edits (real and AI), chat (WildChat and twins), agent,
Spec-Bench. Source: `router_request.py`, `leave_one_task_out.csv`.

| Policy, all held-out families pooled | Options exclude k 15: saved vs always k 7 | Options include k 15: saved vs always k 15 |
|---|---|---|
| length only (lookup) | 0.9% [-0.3, 2.1] | 1.6% [0.6, 2.6] |
| learned, prompt tokens | 0.1% [-1.4, 1.7] | -3.6% [-5.2, -2.0] |
| probe: 32 tokens of n-gram k 11, then choose (**not at arrival, simulated**) | 0.4% [-1.4, 2.2] | -2.7% [-4.5, -0.9] |
| per-request ceiling | 10.1% [8.3, 11.9] | 8.8% [7.1, 10.5] |

By held-out family, options exclude k 15, saved against always k 7:

| Held out | length only | learned, prompt tokens | probe (not at arrival) | ceiling |
|---|---|---|---|---|
| agent | 34.6% | 5.3% | 28.6% | 38.5% |
| multi-doc QA | 22.3% | 0.2% | 15.1% | 28.6% |
| code edits | 0.0% | 8.2% | 17.1% | 28.6% |
| synth | 5.6% | 5.6% | 6.9% | 14.7% |
| code | 5.7% | 9.7% | 7.3% | 12.1% |
| RAG-quote | 5.2% | -5.2% | 2.6% | 10.7% |
| QA | -8.6% | -9.7% | -15.0% | 1.4% |
| summarisation | -2.2% | -12.6% | -8.9% | 0.5% |
| few-shot | -6.8% | -0.7% | -22.5% | 0.9% |
| chat | 0.0% | -1.1% | -3.3% | 0.4% |
| Spec-Bench | 0.0% | 0.0% | -13.9% | 0.0% |

What it shows. Length alone sends long prompts to n-gram, which is right
for agent traces and multi-doc QA and wrong for QA and summarisation at the
same lengths; the two cancel. The probe recovers part of the copy-heavy
families (agent 29%, code edits 17%) because it sees n-gram working, but
it pays 32 tokens at n-gram's speed on every request and loses on
everything DFlash wins, so pooled it is no better. The probe as built here
is a negative result; a cheaper signal of copying is what would be needed,
and the prompt text (step 3) is where to look for it.

## 3. Which workloads carry the gain, and the k 15 timing rule

In short: three workloads carry it. Without k 15 as an option, code edits,
code and agent traces hold 89% of the seconds the learned router saves
against always DFlash k 7. Twelve of the nineteen workloads gain
nothing and one loses.

Decode time, learned router (prompt tokens + task). Source:
`router_request.py`, `workload_breakdown.csv`. "Share of saving" is the
workload's share of all seconds saved against always k 7.

| Workload | Share of off decode time | Options exclude k 15: saved vs k 7 | ceiling vs k 7 | share of saving | Options include k 15: saved vs k 15 | ceiling vs k 15 |
|---|---|---|---|---|---|---|
| code edits | 8.3% | 46.0% | 54.9% | 54.8% | 36.6% | 51.1% |
| code | 13.5% | 9.8% | 12.1% | 22.8% | 8.6% | 12.4% |
| agent traces | 2.0% | 33.8% | 38.5% | 11.7% | 24.3% | 29.6% |
| RAG-quote | 7.2% | 8.1% | 10.7% | 11.5% | 4.8% | 9.8% |
| synth | 6.8% | 3.4% | 14.6% | 4.4% | 2.2% | 12.2% |
| multi-doc QA | 0.1% | 24.9% | 28.6% | 0.9% | 20.5% | 26.2% |
| AI code edits | 12.8% | -2.9% | 13.4% | -6.0% | -3.9% | 10.3% |
| QA | 12.3% | 0.0% | 1.4% | 0.0% | 0.0% | 1.0% |
| WildChat | 8.7% | 0.0% | 0.7% | 0.0% | 0.0% | 0.8% |
| summarisation | 8.7% | 0.0% | 0.5% | 0.0% | -0.1% | 0.3% |
| few-shot | 0.8% | 0.0% | 0.9% | 0.0% | 0.0% | 1.6% |
| twins, Spec-Bench (8 workloads) | 18.8% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0 to 2.8% |

- The router's choices are what the batch-1 tables predict: n-gram k 11 for
  code edits at 8K and 16K, agent traces at 16K and 32K, code at 32K,
  multi-doc QA at 8K and above, RAG-quote and synth at 32K; DFlash
  elsewhere.
- AI code edits is the one workload where the router loses. Its ceiling is
  13% but the winner changes prompt by prompt inside one length, and task
  and length cannot see that. Synth is similar (3% of a 15% ceiling). Both
  are the instruction-varies workloads: the request-type label would
  separate them, a server does not have it.
- Multi-doc QA saves 25% and contributes under 1% of the seconds: its
  answers are 7 tokens.

### How DFlash k 15 is timed where its text differs from greedy

DFlash k 15 writes greedy's tokens on 1,324 of 2,729 batch-1 prompts
(48.5%; 1,076 of the 2,429 used here, 44.3%). On the rest its time is its decode
seconds per token on its own text, times greedy's token count, as agreed.

A check on whether that flatters k 15 (`k15_scaling_check.csv`): on the
1,004 prompts where k 15 leaves greedy after token 32, compare accepted
tokens per step on the part that is still greedy's text with the whole
answer.

| Arm | Prompts | Tokens per step before the first differing token | Whole answer, same prompts | Ratio |
|---|---|---|---|---|
| DFlash k 15 | 1,004 | 2.718 | 2.763 | 1.017 |
| DFlash k 7 | 53 | 2.172 | 2.229 | 1.026 |
| n-gram k 11 | 55 | 1.436 | 1.407 | 0.980 |

k 15 accepts 1.7% more on its own continuation than on the greedy prefix,
and DFlash k 7 shows the same size of drift on its few diverging prompts,
so most of it is position in the answer, not the changed text. Per-token
scaling therefore overstates k 15 by at most about 2% of its time on half
the prompts: about 1 point on the 11.4% gap between always k 15 and always
k 7, and less on any router-against-k-15 number, where it enters both
sides.

The alternative considered was to time k 15 only on the tokens before the
first differing one. It was not used: the median first difference is at
token 71, so it would time k 15 on the opening of each answer only, and
per-request times do not split by position. The check above is that
alternative applied to acceptance, which does split.

What this rule cannot fix: the with-k-15 numbers describe a k 15 that
writes greedy's text at the speed measured on a different text. Plan step
1 tests whether a setup exists where it really does.

## 4. Window-level simulation

In short: re-choosing the arm every 32 answer tokens has a ceiling 3.6%
above the per-request ceiling, and a learned policy that sees only prompt
length, position and the previous window's target log-probabilities saves
8.9% against always DFlash k 7. That is below the per-request ceiling
(10.5%) but above every request-level router in section 1, and unlike them
it survives holding out a task family (7.7%). All of it is simulated.

Source for every number in this section: `window_sim.py`,
`window_results.csv`, `window_leave_one_task_out.csv`. Prompts: the 2,319
of section 1's 2,429 where n-gram k 5, k 11 and DFlash k 7 all wrote
greedy's tokens and the answer has at least three tokens (1,306 source
documents, 832,434 answer tokens). Baseline: always DFlash k 7 on the same
prompts. Options: no speculation, n-gram k 5, n-gram k 11, DFlash k 7.

### By window size, no switching cost

Time saved against always DFlash k 7. "Over the request ceiling" is the
further saving against the best single arm per prompt.

| Policy | 8 tokens | 32 tokens | 128 tokens |
|---|---|---|---|
| per-request ceiling (hindsight, one arm per prompt) | 10.5% [8.7, 12.4] | same | same |
| window ceiling (hindsight) | 17.2% [15.2, 19.1] | 13.8% [11.8, 15.7] | 12.0% [10.1, 14.0] |
| window ceiling, over the request ceiling | 7.4% [6.9, 7.9] | 3.6% [3.2, 4.0] | 1.7% [1.4, 1.9] |
| learned: prompt tokens, position, previous window's logprobs | 9.1% [7.1, 11.1] | 8.9% [6.9, 10.9] | 7.9% [6.1, 9.9] |
| learned: + previous window's n-gram rate | 11.2% [9.3, 13.2] | 9.9% [8.0, 11.9] | 8.3% [6.4, 10.2] |
| learned: + task | 11.4% [9.5, 13.4] | 10.1% [8.1, 12.1] | 8.8% [6.9, 10.8] |

The learned policy is held out by source document (5 folds). It is
gradient-boosted trees, one per arm, predicting log(window time / off
time); features are the log of prompt tokens, the window's start position,
and the mean chosen-token log-probability and mean top-two gap of the
previous window (missing for the first window). The "n-gram rate" variant
adds how fast n-gram k 11 ran in the previous window, which a server could
compute by running the n-gram lookup alongside whichever arm is active;
that cost is not charged.

### Switching cost

One switch costs 0, 1 or 2 plain decode steps (the off arm's seconds per
token on that prompt). "Cost-aware" is the same model, staying on its arm
unless the predicted saving of moving exceeds the cost. Learned policy with
the three agreed features:

| Window | Cost 0 | Cost 1 | Cost 1, cost-aware | Cost 2 | Cost 2, cost-aware | Window ceiling at cost 0 / 1 / 2 |
|---|---|---|---|---|---|---|
| 8 tokens | 9.1% | 6.5% [4.4, 8.5] | 8.4% [6.4, 10.3] | 3.9% [1.7, 6.0] | 6.4% [4.8, 8.1] | 17.2 / 14.4 / 13.4% |
| 32 tokens | 8.9% | 8.2% [6.3, 10.3] | 8.6% [6.7, 10.7] | 7.6% [5.7, 9.7] | 8.5% [6.5, 10.5] | 13.8 / 13.1 / 12.7% |
| 128 tokens | 7.9% | 7.7% [5.9, 9.7] | 7.8% [5.9, 9.7] | 7.5% [5.7, 9.5] | 7.7% [5.9, 9.6] | 12.0 / 11.9 / 11.8% |

How much survives: at 8 tokens the plain policy keeps 71% of its saving at
one step per switch and 43% at two (it switches 12.5 times per 1,000
tokens); cost-aware keeps 92% and 71% by cutting switches to 2.8 and 0.4
per 1,000 tokens. At 32 tokens it keeps 93% and 86% plain, 97% and 96%
cost-aware. At 128 tokens switching cost hardly matters (under one switch
per 1,000 tokens). So 32 tokens is the window to report: almost all of the
8-token policy's saving, and robust to the cost.

### Held-out task family

Trained on every other task family, 32-token windows, no task label:

| Policy | Cost 0 | Cost 2, cost-aware |
|---|---|---|
| learned: prompt tokens, position, previous window's logprobs | 7.7% [5.8, 9.7] | 6.9% [5.0, 8.8] |
| learned: + previous window's n-gram rate | 8.9% [7.0, 10.9] | 8.2% [6.3, 10.1] |

Against 8.9% and 9.9% when held out by document only. The request-level
router with length alone fell to 0.1% under the same test (section 2). The
previous window's signals do the work the task label did.

### With DFlash k 15 as an option

Only 1,037 prompts (703 documents) have all four speculative arms writing
greedy's text, and they are a selected sample: the per-request ceiling
there is 31% against always k 15, more than three times the full set's
8.8%, because
k 15 stays on greedy's text mostly in short or copy-heavy answers. On that
sample the window ceiling adds 11.0% (8 tokens), 5.2% (32) and 2.1% (128)
over the per-request ceiling, and the learned three-feature policy is 6.5
to 10.1% slower than the per-request ceiling. These should not be quoted
as overall numbers.

### How DFlash's acceptance is handled when a switch moves its step boundaries

A recorded DFlash step starts where DFlash's own previous step ended. The
simulation spreads each recorded step's time evenly over the tokens it
produced and sums over a window, so a window that starts in the middle of
a recorded step is charged that step's per-token rate for the tokens it
covers. That assumes a DFlash block started at the window boundary would
accept at the rate of the recorded block that straddles it. Two things are
therefore not modelled:

1. The first DFlash block after a switch starts at a different position
   from any recorded block. At worst it accepts nothing where the recorded
   one accepted its share: one extra DFlash step, about 1.25 plain steps
   (the batch-1 step cost).
2. DFlash keeps its own cache of the context. After steps run by another
   arm it has to catch up before it can draft. That cost was never
   measured in dtai3.

Both are per-switch costs, so the switching-cost rows bound them: item 1
alone is inside the 1-to-2-step rows, and the two together are inside them
only if the catch-up is under about one plain step. If catch-up costs more
than that, the 8-token results fall further and the 32- and 128-token
results barely move, because they switch 1 to 3 times per 1,000 tokens.
After a switch every later DFlash boundary is also shifted; the simulation
assumes acceptance per token does not depend on where blocks start, which
is the same assumption and is not testable without re-running the drafter.

Laying the recorded steps from answer position 0 instead of 1 changes no
number in the 8-token table by more than 0.2 points.

### What an exact n-gram replay would change

The workload files are not in the repository, so n-gram's acceptance here
is the recorded per-step acceptance of the n-gram runs, treated like
DFlash's. With the prompt token ids, n-gram's proposal at every answer
position can be recomputed exactly (it depends only on the tokens so far).
That would:

- make the n-gram side exact for any switching path, removing the boundary
  assumption for n-gram (it remains for DFlash);
- give the true "current n-gram match length" at each position as a
  feature, in place of the previous window's n-gram rate;
- allow n-gram settings that were not run (other k, other match lengths).

It would not change the ceilings much: they depend on per-window totals,
and n-gram's recorded totals are measurements of the same text.

## 5. Further errors found in the existing notes

Not fixed here; plan step 4 owns them. Each was recomputed from
`batch1_prompts.csv` or `results/gh200r`.

| File and line | Says | Recomputed |
|---|---|---|
| `notes/2026-12-02-dtai3-complete.md:7` | n-gram k 5, k 11, DFlash k 7 match greedy on 99.5% or more of prompts | 98.1%, 98.0%, 98.1% of 2,729; all three together on 2,658 (97.4%), the count line 71 of the same note uses |
| `notes/2026-12-02-dtai3-complete.md:8` | DFlash k 15 matches greedy on 51% | matches on 1,324 of 2,729, 48.5%. 51.5% is the share that differs |
| `notes/2026-11-30-dtai3-first-look.md:7` | DFlash k 15 matches greedy on 51% | same reversal on the complete data; the 29 Nov partial figure was not rechecked |
| `notes/2026-12-02-dtai3-complete.md:26` | WildChat 8K: D 2.28 / N 1.56 | on all 50 prompts 2.15 / 1.47. 2.28 / 1.58 is the 38 prompts where the three arms match greedy |
| `notes/2026-12-02-dtai3-complete.md:18` | QA 16K: D 1.81 | 1.76 on all 50 prompts, 1.79 on the 36 that match |
| `notes/2026-12-02-dtai3-complete.md:20` | code 16K: D 1.77 / N 1.52 | 1.79 / 1.59 on all 50; 1.75 / 1.52 on the 44 that match |
| `notes/2026-12-02-dtai3-complete.md:6` and `:16` to `:26` | the table is described as "lossless arms only" without saying it also drops prompts | seven files have under 95% of prompts matching and are affected: chat 2K (39 of 50), chat 8K (38), QA 16K (36), code 16K (44), AI code edits 16K (42), synth 2K (46 of 58), synth 32K (23 of 30). Synth 2K moves most: DFlash k 7 3.18 on all prompts, 3.54 on matching ones |
| `notes/2026-12-02-dtai3-complete.md:74` | a router keyed on workload, length and request type gives 8.4% | reproduced here as 8.0% [6.2, 9.8] on all prompts; the request type is the builder's label and is an upper bound, which the note does not say |
| `notes/2026-11-25-router-data-jobs.md:49` | "Our runs are greedy and lossless, so every arm writes the same tokens" | true on 98% of prompts for three arms and 48.5% for DFlash k 15 |
| `notes/2026-11-25-router-data-jobs.md:38` and `paper/related-work.md:15` | the note describes SpecRouter as choosing among retrieval, a draft model and a tree drafter (NeurIPS 2026); the related-work table lists SpecRouter (2505.07680) under routing within one mechanism class or across model sizes | the two descriptions disagree. Neither was checked against the paper here |
| `notes/2026-11-30-dtai3-first-look.md:24` | "Smaller than SpecRouter's reported 27 to 30%" | depends on which description of SpecRouter is right; not checked |

Not rechecked: the Spearman figures (`2026-12-02-dtai3-complete.md:53`),
the per-instruction winner shares for RAG-quote, the padding winner
shares, and everything in section 5 of that note except the repeat cells
(DFlash k 15 equal to greedy on 50 of 50 prompts in each of the four
`gh200v2_t*_p*rep` cells, confirmed).
