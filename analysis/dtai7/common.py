"""One table of per-request numbers from the dtai7 result directories, shared
by every script in this folder.

    import common
    df = common.requests_table("results/gh200d7")

One row per (result directory, arm, prompt), with:
    wl bucket L cell kind piece src arm k window conc temp job host
    id prompt_tokens gen finish tps zero_share steps decode_s prefill_s
    ms_step ms_token lp_mean gap_mean
tps is tokens per decode step for a speculative arm (accepted + 1 per step),
zero_share the share of its steps that accepted nothing; lp_mean and
gap_mean are the target's mean chosen log-probability and mean gap between
its top two log-probabilities over the answer (l cells only).
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "code"))
import dtai7_io as io  # noqa: E402

LADDER_ORDER = ["1K", "2K", "3K", "4K", "6K", "8K", "12K", "16K", "24K", "32K"]


def requests_table(root):
    import pandas as pd
    recs = []
    for c in io.cells(root):
        for arm, r in c.arms().items():
            reqs = c.requests(r) or []
            for q in reqs:
                acc = io.steps_acc(q)
                lp = q.get("logprobs") if isinstance(q.get("logprobs"), dict) else None
                chosen = [x for x in (lp or {}).get("chosen", []) if x is not None]
                gaps = [t[0] - t[1] for t in (lp or {}).get("top_lps", []) if len(t) > 1]
                t = q.get("timing") or {}
                recs.append({
                    "wl": c.wl, "bucket": c.bucket, "L": c.L, "cell": c.cell, "kind": c.kind, "piece": c.piece,
                    "src": c.src, "arm": arm, "k": r.get("k"), "window": io.window_of(r),
                    "conc": r.get("max_num_seqs"), "temp": r.get("temperature") or 0.0,
                    "job": (r.get("env") or {}).get("slurm_job"), "host": (r.get("env") or {}).get("host"),
                    "id": q["id"], "prompt_tokens": q.get("prompt_tokens"), "gen": q.get("gen_tokens"),
                    "finish": q.get("finish_reason"),
                    "tps": io.tokens_per_step(q), "zero_share": (sum(1 for x in acc if x == 0) / len(acc)) if acc else None,
                    "steps": io.decode_steps(q, arm), "decode_s": t.get("decode_s"), "prefill_s": t.get("prefill_s"),
                    "ms_step": io.ms_per_step(q, arm), "ms_token": io.ms_per_token(q),
                    "lp_mean": (sum(chosen) / len(chosen)) if chosen else None,
                    "gap_mean": (sum(gaps) / len(gaps)) if gaps else None,
                    "tokens_sha": hash(tuple(q.get("token_ids") or ())),
                })
    return pd.DataFrame.from_records(recs)


def ladder_parts(wl):
    """lad_<instr>_<depth> -> (instr, depth), else (None, None)."""
    p = wl.split("_")
    if len(p) == 3 and p[0] == "lad":
        return p[1], p[2]
    return None, None


def boot_mean_ci(x, n_boot=2000, seed=7):
    import numpy as np
    x = np.asarray([v for v in x if v is not None and v == v], dtype=float)
    if len(x) < 2:
        return (float(x.mean()) if len(x) else float("nan")), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    bs = x[idx].mean(axis=1)
    return float(x.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def boot_stat_ci(ids, stat, n_boot=2000, seed=7):
    """stat(list of ids) and its 95% interval, resampling ids with replacement."""
    import numpy as np
    ids = list(ids)
    if len(ids) < 2:
        return stat(ids) if ids else float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        s = [ids[i] for i in rng.integers(0, len(ids), size=len(ids))]
        v = stat(s)
        if v == v:
            vals.append(v)
    if not vals:
        return stat(ids), float("nan"), float("nan")
    return stat(ids), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))
