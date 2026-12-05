#!/usr/bin/env python3
"""Stricter versions of the per-step rule in step_sim.py, to cut its losses on DFlash-friendly work.

    python3 analysis/drafter-designs/rule_variants.py      # after load_batch1.py; seconds

Same prompts, costs and signal as step_sim.py. "Confirmed" is how many tokens of
the n-gram draft made at a step's start the tokens written since have confirmed.
A rule says when to switch from DFlash to n-gram ("enter") and when to stay on
n-gram ("stay"). Writes rule_variants.csv: saving against always DFlash k 7,
overall and for two groups of workloads, and switches per 1,000 tokens.

The five rules were compared on all 2,319 prompts, not picked on held-out folds,
so the best of them is slightly flattered.
"""
import os
import runpy
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
argv = sys.argv[1:]
sys.argv = ["step_sim.py"] + argv
lib = runpy.run_path(os.path.join(HERE, "step_sim.py"), run_name="lib")
P, df_step_end = lib["load"](), lib["df_step_end"]

RULES = {  # name: (confirmed to enter, confirmed to stay, also need the draft before that confirmed)
    "enter 1, stay 1 (step_sim.py's rule)": (1, 1, False),
    "enter 2, stay 2": (2, 2, False),
    "enter 2, stay 1": (2, 1, False),
    "enter 3, stay 1": (3, 1, False),
    "enter after 2 drafts in a row with 1 confirmed, stay 1": (1, 1, True),
}
DFLASH_FRIENDLY = {"chat", "fewshot", "qa", "summ", "twins_ai", "twins_real"}
COPY_HEAVY = {"codeedit", "codeedit_ai", "agent", "code", "synth", "ragquote", "mdqa"}


def run(p, f, enter, stay, two):
    n, acc, cum, ps_d = p["n"], p["acc"], p["cum"], p["ps_d"]
    c_n = p["ps_n"] + f * max(ps_d - p["off_tok"], 0.0)
    pos, prev, prev2, cost, on_ng, sw = 1, None, None, 0.0, False, 0
    while pos < n:
        conf = None if prev is None else min(acc[prev], pos - prev)
        conf2 = None if prev2 is None else min(acc[prev2], prev - prev2)
        if conf is None:
            use = False
        elif on_ng:
            use = conf >= stay
        else:
            use = conf >= enter and (not two or (conf2 is not None and conf2 >= 1))
        sw += use != on_ng
        on_ng = use
        if use:
            cost += c_n
            q = min(pos + acc[pos] + 1, n)
        else:
            q = df_step_end(pos, cum, n)
            cost += (cum[q] - cum[pos]) * ps_d
        prev2, prev, pos = prev, pos, q
    return cost, sw


base = np.array([(p["cum"][p["n"]] - p["cum"][1]) * p["ps_d"] for p in P])
toks = sum(p["n"] - 1 for p in P)
wl = np.array([p["wl"] for p in P])
dfl = np.array([w in DFLASH_FRIENDLY or w.startswith("sb_") for w in wl])
cp = np.array([w in COPY_HEAVY for w in wl])
rows = []
for f in (1.0, 0.0):
    for name, (e, s, two) in RULES.items():
        r = [run(p, f, e, s, two) for p in P]
        c = np.array([x[0] for x in r])
        rows.append(dict(f=f, rule=name,
                         saved_all_pct=100 * (1 - c.sum() / base.sum()),
                         saved_dflash_friendly_pct=100 * (1 - c[dfl].sum() / base[dfl].sum()),
                         saved_copy_heavy_pct=100 * (1 - c[cp].sum() / base[cp].sum()),
                         switches_per_1000_tokens=1000 * sum(x[1] for x in r) / toks))
R = pd.DataFrame(rows)
R.round(2).to_csv(os.path.join(HERE, "rule_variants.csv"), index=False)
print(R.round(2).to_string(index=False))
