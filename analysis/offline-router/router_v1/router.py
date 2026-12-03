#!/usr/bin/env python3
"""Loader for a frozen window router (written by train_router.py).

    from router import load
    r = load("analysis/offline-router/router_v1")          # the directory holding model.pkl and model.json
    arm = r.choose({"log_prompt_tokens": 9.03, "window_start": 64,
                    "prev_logprob": -0.21, "prev_gap": 2.4},
                   current_arm="df7", switch_cost_steps=1.0)

choose() returns one of the arm names in model.json ("off", "ng5", "ng11",
"df7"): the arm to run for the next window of answer tokens. Every feature is
known before that window starts; a feature that is not available yet (the
previous-window ones, in an answer's first window) is passed as None or left
out. With current_arm given, the router stays on it unless the predicted
saving of moving over one window exceeds switch_cost_steps plain decode steps.

The model is one gradient-boosted regressor per speculative arm predicting
log(window time of the arm / window time of plain decoding). It was trained
offline on recorded acceptance; nothing here has driven a served engine.
"""
import hashlib
import json
import math
import os
import pickle
import warnings


class Router:
    def __init__(self, models, meta):
        self.models, self.meta = models, meta
        self.features = meta["features"]
        self.arms = meta["arms"]                 # "off" first, then one model per remaining arm
        self.window = meta["window_tokens"]

    def predict(self, features):
        """arm -> predicted window time relative to plain decoding (off = 1.0)."""
        unknown = set(features) - set(self.features)
        if unknown:
            raise KeyError(f"unknown features {sorted(unknown)}; this router takes {self.features}")
        row = [[float("nan") if features.get(f) is None else float(features[f]) for f in self.features]]
        out = {"off": 1.0}
        for arm, m in zip(self.arms[1:], self.models):
            out[arm] = math.exp(float(m.predict(row)[0]))
        return out

    def choose(self, features, current_arm=None, switch_cost_steps=None):
        rel = self.predict(features)
        best = min(rel, key=rel.get)
        if current_arm is None or current_arm == best:
            return best
        if current_arm not in rel:
            raise KeyError(f"current_arm {current_arm!r} is not one of {self.arms}")
        cost = self.meta.get("switch_cost_steps", 0.0) if switch_cost_steps is None else switch_cost_steps
        # times are in plain decode steps: a window of W tokens costs W steps undrafted
        if rel[best] * self.window + cost < rel[current_arm] * self.window:
            return best
        return current_arm


def load(directory, strict=True):
    """Load model.pkl and model.json from a directory, checking the pickle's hash and the package versions."""
    meta = json.load(open(os.path.join(directory, "model.json")))
    blob = open(os.path.join(directory, "model.pkl"), "rb").read()
    if hashlib.sha256(blob).hexdigest() != meta["model_sha256"]:
        raise ValueError("model.pkl does not match the hash in model.json")
    import sklearn
    if sklearn.__version__ != meta["packages"]["scikit-learn"]:
        msg = (f"this router was pickled with scikit-learn {meta['packages']['scikit-learn']}; "
               f"{sklearn.__version__} is installed. Install requirements.txt or retrain.")
        if strict:
            raise RuntimeError(msg)
        warnings.warn(msg)
    return Router(pickle.loads(blob), meta)
