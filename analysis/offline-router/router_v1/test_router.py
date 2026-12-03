#!/usr/bin/env python3
"""Offline tests for the frozen window router and its retraining options.

Run from the repo root, after load_batch1.py and train_router.py:

    python3 analysis/offline-router/router_v1/test_router.py

What it checks:
  T1 the frozen files load, hashes and package versions agree, and choose()
     behaves: returns an arm, accepts a first window with no previous-window
     features, stays on its arm when the switching cost exceeds the predicted
     saving, rejects unknown features and a tampered pickle
  T2 the training data on disk is the data the router was trained on
  T3 the retraining options run end to end into a temporary directory:
     --ngram-replay (on a replay file SYNTHESISED from the recorded steps, so
     this tests the code path, not the replay), --load-step-costs (made-up
     step costs) and --switch-cost
Nothing here is evidence about speed. It tests that the code runs.
"""
import gzip
import json
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import router  # noqa: E402
import train_router as tr  # noqa: E402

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


print("T1 the frozen router")
r = router.load(HERE)
f = {"log_prompt_tokens": 9.0, "window_start": 65, "prev_logprob": -0.2, "prev_gap": 2.0}
rel = r.predict(f)
check("four arms, off first, features as documented", r.arms == ["off", "ng5", "ng11", "df7"] and r.features == tr.BASE and r.window == 32)
check("predict gives a positive relative time per arm, off = 1", set(rel) == set(r.arms) and rel["off"] == 1.0 and all(v > 0 for v in rel.values()))
check("choose returns the arm with the smallest predicted time", r.choose(f) == min(rel, key=rel.get))
check("a first window without previous-window features is accepted", r.choose({"log_prompt_tokens": 9.0, "window_start": 1, "prev_logprob": None}) in r.arms)
best = r.choose(f)
other = next(a for a in r.arms if a != best)
check("with a huge switching cost the router stays on its arm", r.choose(f, current_arm=other, switch_cost_steps=1e6) == other)
check("with no switching cost it moves to the best arm", r.choose(f, current_arm=other, switch_cost_steps=0) == best)
check("the default switching cost comes from model.json", r.choose(f, current_arm=best) == best and "switch_cost_steps" in r.meta)
check("unknown feature rejected", raises(KeyError, lambda: r.choose({"log_prompt_tokens": 9.0, "task": "qa"})))
check("unknown current arm rejected", raises(KeyError, lambda: r.choose(f, current_arm="df15")))
tmp = tempfile.mkdtemp(prefix="routertest.")
try:
    for name in ("model.json", "model.pkl"):
        shutil.copy(os.path.join(HERE, name), tmp)
    with open(os.path.join(tmp, "model.pkl"), "ab") as fh:
        fh.write(b"x")
    check("a pickle that does not match its recorded hash is refused", raises(ValueError, lambda: router.load(tmp)))
    meta = json.load(open(os.path.join(HERE, "model.json")))
    meta["packages"]["scikit-learn"] = "0.0.0"
    shutil.copy(os.path.join(HERE, "model.pkl"), tmp)
    json.dump(meta, open(os.path.join(tmp, "model.json"), "w"))
    check("a different scikit-learn version is refused unless strict=False", raises(RuntimeError, lambda: router.load(tmp))
          and router.load(tmp, strict=False).choose(f) == best)

    print("T2 training data")
    meta = json.load(open(os.path.join(HERE, "model.json")))
    check("batch1_prompts.csv is the file the router was trained on",
          tr.sha256_file(os.path.join(ROOT, "batch1_prompts.csv")) == meta["training"]["batch1_prompts_csv_sha256"])
    check("cache/steps.json.gz holds the steps the router was trained on",
          tr.sha256_file(os.path.join(ROOT, "cache", "steps.json.gz"), gz=True) == meta["training"]["steps_json_sha256"])
    req = open(os.path.join(HERE, "requirements.txt")).read()
    check("requirements.txt pins the versions in model.json", all(f"{k}=={v}" in req for k, v in meta["packages"].items() if k != "python"))

    print("T3 retraining options (synthetic inputs)")
    S = json.load(gzip.open(os.path.join(ROOT, "cache", "steps.json.gz"), "rt"))
    rep = {}
    for key, st in S.items():
        out = {}
        for arm, tag in (("ng5", "n5"), ("ng11", "n11")):
            acc = [0] * (st["n"] + 1)
            pos = 1
            for a in (st["arms"].get(arm) or {"acc": []})["acc"]:
                for j in range(a + 1):          # inside a recorded step, what is left of its accepted run
                    if pos + j < len(acc):
                        acc[pos + j] = a - j
                pos += a + 1
            out[tag] = acc
        rep[key] = out
    rp = os.path.join(tmp, "replay.json.gz")
    json.dump(rep, gzip.open(rp, "wt"))
    sc = os.path.join(tmp, "step_costs.csv")
    open(sc, "w").write("arm,concurrency,step_cost\n" + "".join(
        f"{a},{c},{v}\n" for c, row in ((1, (1.02, 1.03, 1.25)), (8, (1.06, 1.08, 1.45)), (16, (1.13, 1.16, 1.64)))
        for a, v in zip(("ng5", "ng11", "df7"), row)))
    out = os.path.join(tmp, "retrained")
    p = subprocess.run([sys.executable, os.path.join(HERE, "train_router.py"), "--skip-report", "--out", out,
                        "--ngram-replay", rp, "--load-step-costs", sc, "--switch-cost", "0.7"], capture_output=True, text=True)
    check("train_router.py runs with a replay file, step costs and a measured switching cost", p.returncode == 0)
    if p.returncode != 0:
        print(p.stdout[-800:], p.stderr[-800:])
    else:
        m = json.load(open(os.path.join(out, "model.json")))
        base = json.load(open(os.path.join(HERE, "model.json")))
        check("the retrained router has the two extra features and three concurrencies",
              m["features"] == tr.BASE + ["ngram_match_at_start", "concurrency"] and m["training"]["concurrencies"] == [1, 8, 16]
              and m["training"]["rows"] == 3 * base["training"]["rows"] and m["training"]["ngram_source"] == "exact replay")
        check("the measured switching cost is stored and marked as measured", m["switch_cost_steps"] == 0.7 and m["switch_cost_source"].startswith("measured"))
        r2 = router.load(out)
        g = dict(f, ngram_match_at_start=0, concurrency=1)
        check("at higher concurrency the retrained router's predicted time for DFlash rises", r2.predict(dict(g, concurrency=16))["df7"] > r2.predict(g)["df7"])
        check("a long n-gram match at the window start lowers n-gram's predicted time", r2.predict(dict(g, ngram_match_at_start=11))["ng11"] < r2.predict(g)["ng11"])
        check("the frozen router in the repo was not overwritten", tr.sha256_file(os.path.join(HERE, "model.pkl")) == base["model_sha256"])
finally:
    shutil.rmtree(tmp, ignore_errors=True)

print(f"\npassed {PASS}, failed {FAIL}")
sys.exit(1 if FAIL else 0)
