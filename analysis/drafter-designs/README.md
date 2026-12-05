# Per-step drafter designs for the combined n-gram + DFlash drafter (5 Dec 2026)

A simulation on dtai3 batch 1, same 2,319 prompts and 1,306 source documents as
`analysis/offline-router/router_live_v2`. Nothing here ran on a GPU.

```
python3 analysis/offline-router/load_batch1.py      # builds the cache, once
python3 analysis/drafter-designs/step_sim.py        # about 10 seconds; writes step_sim.csv
```

## The question

`router_live_v2` decides every 32 answer tokens, and the decision reaches the
CPU a step or two late, because skipping DFlash's drafting pass is a Python
branch. Its saving has two parts:

- **skipping DFlash's drafting pass** while n-gram drafts, which only happens
  when every row in the batch chose n-gram (so, in practice, batch 1);
- **n-gram's longer accepted runs** while the answer copies, which needs
  nothing from the CPU: the combined drafter already picks each row's draft on
  the GPU with `torch.where`.

The second part works per row, at any batch size, and can be decided every
step. This script prices both at the granularity of single steps.

## Results

Decode time saved against always DFlash k 7, 95% interval from 2,000 bootstrap
draws over source documents (`step_sim.csv`). `f` is what an n-gram step pays for
DFlash: 0 = its drafting pass is skipped, 1 = the pass runs anyway.

| Design | f | Saved | n-gram share of tokens |
|---|---|---|---|
| Per-step hindsight (upper bound) | 0 | 22.1% (20.5 to 23.7) | 42% |
| Per-step hindsight (upper bound) | 1 | 14.7% (13.1 to 16.4) | 20% |
| **Per-step GPU rule, select only** | 1 | **7.2% (5.6 to 8.9)** | 28% |
| Per-step GPU rule + CPU skip seen 2 steps late (batch 1) | 1 / 0 | 7.7% (6.0 to 9.5) | 29% |
| Per-step GPU rule, if the skip could also be decided on the GPU | 0 | 10.5% (8.8 to 12.3) | 28% |
| Both drafts verified every step (two-branch tree, bound) | 1 | 13.3% (11.6 to 15.0) | 18% |

For comparison, `router_live_v2/report_card.csv` (32-token windows, decided on
the CPU): trained router 6.6% and threshold rule 4.2% at sync 0, and 4.0% and
2.5% when the drafting pass is not skipped (sync 1).

**The rule.** Draft with n-gram at a step when the n-gram draft made at the
previous step had at least `t` of its tokens confirmed by the tokens written
since (the combined drafter already scores every n-gram draft on the GPU).
DFlash on the first step. `t` is the only parameter; chosen on four folds and
scored on the fifth (folds by source document), it came out as 1 at f = 1 and
f = 0, and 1 or 2 for the hybrid. With one parameter there is little to overfit.

**By workload** (f = 1, rule, `step_sim.csv` rows `lag-1 rule, t held out | <workload>`):
code edits 37.6%, agent traces 25.7%, AI-written code edits 12.8%, code 11.3%,
synthetic prompts 10.1%, RAG quoting 8.4%; QA 0.5%, summarisation 0.1%; chat -1.8%,
the twins -2.2 to -2.5%, the six Spec-Bench sets -0.5 to -8.6%. The losses are
single-token n-gram matches that do not continue; a stricter rule on those
workloads is the obvious next try.

## What this means for the drafter

1. Compared at the same cost assumption, deciding every step beats deciding
   every 32 tokens clearly: 7.2% against 4.0% when DFlash's pass still runs,
   and 10.5% against 6.6% when it is skipped for free (`router_live_v2` rows
   sync 1 and sync 0). The per-step choice is made entirely on the GPU (select
   only, no CPU read-back, nothing that touches CUDA graph capture), and it does
   not depend on every row in the batch agreeing.
2. Skipping DFlash's pass adds about 0.5 point at batch 1 when the CPU sees the
   choice two steps late. Most of the remaining gap to 10.5% needs the skip
   decided on the GPU (a conditional node in the CUDA graph around the drafting
   pass), which is not checked against vLLM or PyTorch.
3. Verifying both drafts each step bounds what a two-branch tree could add
   (13.3%); vLLM's Model Runner V2 verifies one chain per row today.

## A stricter rule (`rule_variants.py`, `rule_variants.csv`)

The one-token rule loses a little on DFlash-friendly work and switches about 55
times per 1,000 tokens. Requiring two n-gram drafts in a row to have their first
token confirmed before switching to n-gram, and staying on n-gram while the last
draft has one confirmed, does better on everything but copy-heavy work, and
halves the switching (DFlash's pass still running, f = 1):

| Rule | All | DFlash-friendly workloads | Copy-heavy workloads | Switches per 1,000 tokens |
|---|---|---|---|---|
| enter 1, stay 1 | 7.2% | -1.1% | 15.4% | 55 |
| **enter after 2 in a row, stay 1** | **7.6%** | **+0.2%** | 15.0% | **27** |
| enter 2, stay 1 | 6.6% | -0.7% | 13.9% | 36 |

DFlash-friendly: chat, fewshot, QA, summarisation, the twins, the six Spec-Bench
sets. Copy-heavy: code edits (both), agent traces, code, synthetic prompts, RAG
quoting, document QA. The five rules were compared on all prompts, not on held-out
folds, so the winner is slightly flattered. Fewer switches also means the result
leans less on the approximation for DFlash's acceptance after a switch (below).

## Limits

- Batch 1 recordings only. Under load the per-row rule keeps n-gram's longer
  runs, but how much a saved step is worth at concurrency 8 or 32 needs the
  load cells.
- DFlash's acceptance at a position it did not draft from is read off its own
  recorded steps (`1 / (accepted + 1)` of a step per token), not measured.
- n-gram k 7 steps are priced at k 11's seconds per step, about 1% more than
  k 5's on the same prompts: n-gram is slightly overcharged.
- An n-gram step at f = 1 is priced as n-gram's step plus DFlash's overhead
  over plain decoding, which counts the verify of 8 tokens twice: slightly
  pessimistic for n-gram.
- Nothing here ran on a GPU.
