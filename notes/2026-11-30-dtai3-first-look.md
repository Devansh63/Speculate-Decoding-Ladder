# dtai3 first look: is the new data useful for a router? (30 Nov 2026)

From the 24 workload/length groups that were complete by 29 Nov evening (all
timing arms, all acceptance arms, the logprob cell); only prompts where the
lossless arms wrote the off arm's exact tokens. Script:
`code/dtai3_first_look.py` (run from `results/gh200r`). DFlash k 15 is left
out: it matches greedy on 51% of prompts (LOG 29 Nov).

**1. The instruction moves the winner on the same documents** (RAG-quote,
fastest arm per prompt): *extract* n-gram 55%, DFlash 45%; *quote* n-gram
32%, DFlash 68%; *explain* DFlash 95%; *brief* no speculation 56% (answers of
a few tokens). The raw-format data never varied the instruction, which is
why the per-prompt router found nothing to learn.

**2. Where routing pays.** A perfect per-prompt choice is faster than each
workload's best single arm by 17% on multi-doc QA, 13% on RAG-quote, 10% on
agent traces, 8.5% on the real-padding test; 0 to 2% on Spec-Bench, code and
few-shot, where DFlash k 7 wins nearly every prompt. Over the whole mix, 4.4%
(4.7% over DFlash k 7 everywhere). The value of a router is concentrated in
long-context, copy-varying requests.

**3. Switching inside an answer** (arm picked per 32-token window, switching
cost ignored) adds a further 4% over the per-prompt choice (code 7%, agent and
RAG-quote 4%, Spec-Bench 0). Smaller than SpecRouter's reported 27 to 30%.

**4. Features for a step-level choice.** Next-step acceptance correlates with
the previous step's acceptance (Spearman +0.76 n-gram, +0.31 DFlash k 7) far
more than with the target's confidence over the last 8 tokens (+0.16, +0.17).
The logprob cell adds a weak, real signal; acceptance history is the main one.

**Caveats.** 24 of 46 groups; WildChat, QA at all lengths, tiers 2 and 3 not
complete yet. Per-prompt time is decode time only. For answers of a few tokens
(multi-doc QA, about 8 tokens) the per-token time is noisy, so "no
speculation wins" there is partly noise.
