#!/usr/bin/env python3
"""Offline tests for the frozen live router. Run from the repo root:

    python3 analysis/offline-router/router_live_v1/test_live_router.py

Tests that the code runs and behaves as documented. Not evidence about speed.
"""
import json
import os
import shutil
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import router  # noqa: E402
import train_live_router as tr  # noqa: E402

PASS = FAIL = 0


def check(name, ok):
    global PASS, FAIL
    PASS, FAIL = PASS + bool(ok), FAIL + (not ok)
    print(("  ok    " if ok else "  FAIL  ") + name)


def raises(exc, fn):
    try:
        fn()
    except exc:
        return True
    except Exception:
        return False
    return False


meta = json.load(open(os.path.join(HERE, "model.json")))
r = router.load(HERE)
f = {"log_prompt_tokens": 9.0, "window_start": 65, "ng_prev": 0.2, "df_prev": 5.5}
g = dict(f, ng_prev=6.8, df_prev=None)
check("two arms and four features, as documented", r.arms == ["ng7", "df7"] and r.features == tr.FEATS and r.window == 32)
check("the default scenario is the one in model.json", r.scenario == meta["default_scenario"])
check("every scenario loads", all(router.load(HERE, s).choose(f) in r.arms for s in meta["scenarios"]))
check("unknown scenario rejected", raises(KeyError, lambda: router.load(HERE, "sync 9")))
check("no n-gram acceptance and good DFlash acceptance -> DFlash", r.choose(f) == "df7")
check("near-full n-gram acceptance -> n-gram", r.choose(g) == "ng7")
check("a first window with nothing known returns an arm", r.choose({"log_prompt_tokens": 9.0, "window_start": 1}) in r.arms)
lazy = router.load(HERE, "lazy 2")
lazy.back_cost_steps = 1e6
check("a lazy router with a huge catch-up cost stays on n-gram", lazy.choose(f, current_arm="ng7") == "ng7" and lazy.choose(f, current_arm="df7") == "df7")
check("the rule follows its threshold", r.rule(r.threshold) == "ng7" and r.rule(r.threshold - 0.01) == "df7" and r.rule(None) == "df7")
check("unknown feature rejected", raises(KeyError, lambda: r.choose({"task": "qa"})))
check("unknown arm rejected", raises(KeyError, lambda: r.choose(f, current_arm="ng11")))
check("training data on disk is the data the router was trained on",
      tr.sha256_file(os.path.join(tr.ROOT, "batch1_prompts.csv")) == meta["training"]["batch1_prompts_csv_sha256"]
      and tr.sha256_file(os.path.join(tr.ROOT, "cache", "steps.json.gz"), gz=True) == meta["training"]["steps_json_sha256"])
tmp = tempfile.mkdtemp(prefix="livetest.")
try:
    for name in ("model.json", "model.pkl"):
        shutil.copy(os.path.join(HERE, name), tmp)
    open(os.path.join(tmp, "model.pkl"), "ab").write(b"x")
    check("a pickle that does not match its hash is refused", raises(ValueError, lambda: router.load(tmp)))
finally:
    shutil.rmtree(tmp, ignore_errors=True)

# the simulation's pieces
check("lay() puts steps on positions 1.. and charges whole steps after the record ends",
      np.allclose(tr.lay(np.array([0.5, 0.5]), 5, 1.0), [0, 0.5, 0.5, 1, 1]))
p = {"t_ng": np.array([1.0, 1.0]), "s_ng": np.array([4.0, 4.0]), "t_df": np.array([2.0, 0.5]), "s_df": np.array([8.0, 2.0]),
     "over_df": 0.1, "over_ng": 0.0, "off_tok": 1.0, "cnt": np.array([32.0, 32.0])}
check("sync fraction adds DFlash's extra time to n-gram steps only", np.allclose(tr.times(p, 0.5), [[1.2, 2.0], [1.2, 0.5]]))
check("the window ceiling charges only the move back to DFlash", abs(tr.ceiling(p, 0.0, 1.0) - 2.0) < 1e-9 and abs(tr.ceiling(p, 0.0, 0.2) - 1.7) < 1e-9
      and abs(tr.ceiling(dict(p, t_df=np.array([2.0, 0.5]), t_ng=np.array([1.0, 3.0])), 0.0, 1.0) - 2.5) < 1e-9)
print(f"\npassed {PASS}, failed {FAIL}")
sys.exit(1 if FAIL else 0)
