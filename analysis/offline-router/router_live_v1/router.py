#!/usr/bin/env python3
"""Load the frozen live router and ask it which drafter fills the next window.

    import sys; sys.path.insert(0, "analysis/offline-router/router_live_v1")
    from router import load
    r = load("analysis/offline-router/router_live_v1")          # the default scenario in model.json
    r.choose({"log_prompt_tokens": 9.0, "window_start": 65, "ng_prev": 4.5, "df_prev": None}, current_arm="ng7")

choose() returns "ng7" or "df7". Features are listed in model.json; a missing
or None feature is treated as unknown (the first window has no ng_prev; df_prev
is unknown whenever n-gram drafted the previous window). In a lazy scenario a
move from n-gram back to DFlash is made only if the predicted saving over one
window exceeds the catch-up cost.

rule() is the same decision without a model, for a drafter that should not
import scikit-learn: n-gram when ng_prev reaches the stored threshold.
"""
import hashlib
import json
import math
import os
import pickle


class Router:
    def __init__(self, meta, models, scenario):
        self.meta, self.models, self.scenario = meta, models, scenario
        self.arms, self.features = meta["arms"], meta["features"]
        self.window = meta["window_tokens"]
        s = meta["scenarios"][scenario]
        self.back_cost_steps, self.threshold = s["back_to_dflash_cost_steps"], s["rule_threshold_ng_prev"]

    def predict(self, features):
        """Predicted window time of each arm relative to plain decoding."""
        unknown = set(features) - set(self.features)
        if unknown:
            raise KeyError(f"unknown features {sorted(unknown)}; this router uses {self.features}")
        row = [[float("nan") if features.get(f) is None else float(features[f]) for f in self.features]]
        return {a: math.exp(float(m.predict(row)[0])) for a, m in zip(self.arms, self.models)}

    def choose(self, features, current_arm=None):
        if current_arm is not None and current_arm not in self.arms:
            raise KeyError(f"unknown arm {current_arm!r}; arms are {self.arms}")
        rel = self.predict(features)
        best = min(rel, key=rel.get)
        if current_arm == "ng7" and best == "df7" and rel["df7"] * self.window + self.back_cost_steps >= rel["ng7"] * self.window:
            return "ng7"
        return best

    def rule(self, ng_prev):
        return "ng7" if ng_prev is not None and ng_prev >= self.threshold else "df7"


def load(directory, scenario=None, strict=True):
    meta = json.load(open(os.path.join(directory, "model.json")))
    blob = open(os.path.join(directory, "model.pkl"), "rb").read()
    if hashlib.sha256(blob).hexdigest() != meta["model_sha256"]:
        raise ValueError("model.pkl does not match the hash in model.json")
    if strict:
        import sklearn
        if sklearn.__version__ != meta["packages"]["scikit-learn"]:
            raise RuntimeError(f"model.pkl was written by scikit-learn {meta['packages']['scikit-learn']}, "
                               f"this is {sklearn.__version__}; install requirements.txt or pass strict=False")
    scenario = scenario or meta["default_scenario"]
    if scenario not in meta["scenarios"]:
        raise KeyError(f"unknown scenario {scenario!r}; have {sorted(meta['scenarios'])}")
    return Router(meta, pickle.loads(blob)[scenario], scenario)
