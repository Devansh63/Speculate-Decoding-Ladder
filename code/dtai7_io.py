#!/usr/bin/env python3
"""Readers for dtai7 result directories, shared by dtai7_check.py,
ngram_replay_d7.py and analysis/dtai7/. Standard library only.

A result directory is gh200d7_<workload>_<bucket>_<cell>_p<piece>, holding
results.jsonl (one row per arm run), the per-request files the rows name
(perreq_*.json on DeltaAI, perreq_*.json.gz once pushed) and setup.jsonl.

Arms are labelled from the row itself, never from the directory name:
    off       the off arm (rung off)
    ng<k>     GPU n-gram with draft length k
    df<k>     DFlash with draft length k, the unmodified head
    df<k>w<W> DFlash with a W-token drafter window (the row's draft path is a
              make_dflash_window.py copy, Qwen3-8B-DFlash-b16-swa<W>)
"""
import glob
import gzip
import json
import os
import random
import re

NAME = re.compile(r"gh200d7_(.+)_(nat|mix|\d+K)_([A-Za-z0-9]+)_p([A-Za-z0-9]+)$")
SWA = re.compile(r"-swa(\d+)/?$")


def bucket_tokens(b):
    return int(b[:-1]) * 1024 if b.endswith("K") else 0


def window_of(row):
    m = SWA.search(row.get("draft") or "")
    return int(m.group(1)) if m else None


def arm_of(row):
    if row["rung"] == "off":
        return "off"
    if row["rung"].startswith("ngram"):
        return f"ng{row['k']}"
    w = window_of(row)
    return f"df{row['k']}" + (f"w{w}" if w else "")


def cell_kind(cell):
    m = re.fullmatch(r"([ltad])|w(\d+)|c(\d+)([ondw])|v(\d+)|s(\d+)", cell)
    if not m:
        return None
    if m.group(1):
        return m.group(1)
    if m.group(2):
        return "w"
    if m.group(3):
        return "c"
    if m.group(5):
        return "v"
    return "s"


class Cell:
    def __init__(self, path):
        self.path = path
        m = NAME.match(os.path.basename(path.rstrip("/")))
        if not m:
            raise ValueError(f"not a dtai7 result directory: {path}")
        self.wl, self.bucket, self.cell, self.piece = m.groups()
        self.kind = cell_kind(self.cell)
        self.L = bucket_tokens(self.bucket)
        self.rows, self.dup, self.bad = [], [], []
        rp = os.path.join(path, "results.jsonl")
        if os.path.isfile(rp):
            seen = {}
            for line in open(rp, encoding="utf-8"):
                if line.strip():
                    try:
                        r = json.loads(line)
                    except ValueError:
                        self.bad.append(line[:80]); continue
                    if not all(k in r for k in ("run_id", "rung", "k", "perreq", "limit")):
                        self.bad.append(line[:80]); continue
                    if r["run_id"] in seen:     # a rerun of the same arm: the last row wins
                        self.dup.append(r["run_id"])
                        self.rows[seen[r["run_id"]]] = r
                    else:
                        seen[r["run_id"]] = len(self.rows)
                        self.rows.append(r)
        self.setup = []
        sp = os.path.join(path, "setup.jsonl")
        if os.path.isfile(sp):
            self.setup = [json.loads(x) for x in open(sp, encoding="utf-8") if x.strip()]
        self._req = {}

    @property
    def src(self):
        return self.setup[-1].get("src", "d7") if self.setup else "d7"

    def arms(self):
        return {arm_of(r): r for r in self.rows}

    def requests(self, row):
        """The row's per-request records, as a list."""
        key = row["perreq"]
        if key not in self._req:
            p = os.path.join(self.path, key)
            if os.path.isfile(p):
                with open(p, encoding="utf-8") as f:
                    self._req[key] = json.load(f)
            elif os.path.isfile(p + ".gz"):
                with gzip.open(p + ".gz", "rt", encoding="utf-8") as f:
                    self._req[key] = json.load(f)
            else:
                self._req[key] = None
        return self._req[key]

    def __repr__(self):
        return f"Cell({self.wl} {self.bucket} {self.cell} p{self.piece})"


def cells(root):
    out = []
    for d in sorted(glob.glob(os.path.join(root, "gh200d7_*"))):
        if os.path.isdir(d) and NAME.match(os.path.basename(d)):
            out.append(Cell(d))
    return out


# ---------------------------------------------------------------- per request

def steps_acc(req):
    sm = req.get("spec_decode_metrics") or {}
    acc = sm.get("per_step_accepted")
    return acc if isinstance(acc, list) else None


def tokens_per_step(req):
    """Answer tokens per decode step of a speculative arm: each step writes its
    accepted draft tokens plus one; the first answer token comes from prefill."""
    acc = steps_acc(req)
    if not acc:
        return None
    return (sum(acc) + len(acc)) / len(acc)


def decode_steps(req, arm):
    if arm == "off":
        return max(req.get("gen_tokens", 0) - 1, 0)
    acc = steps_acc(req)
    return len(acc) if acc else None


def ms_per_step(req, arm):
    t = (req.get("timing") or {}).get("decode_s")
    n = decode_steps(req, arm)
    if t is None or not n:
        return None
    return 1000.0 * t / n


def ms_per_token(req):
    t = (req.get("timing") or {}).get("decode_s")
    g = req.get("gen_tokens", 0)
    if t is None or g < 2:
        return None
    return 1000.0 * t / (g - 1)


def first_diff(a, b):
    n = min(len(a), len(b))
    for j in range(n):
        if a[j] != b[j]:
            return j
    return None if len(a) == len(b) else n


def achieved_concurrency(reqs):
    """(peak, time-weighted mean) number of requests between their scheduling
    and their last token, from the engine's per-request timestamps."""
    ev = []
    for q in reqs or []:
        t = q.get("timing") or {}
        s, e = t.get("scheduled_ts"), t.get("last_token_ts")
        if s is None or e is None or e < s:
            continue
        ev += [(s, 1), (e, -1)]
    if not ev:
        return None, None
    ev.sort()
    cur = peak = 0
    area = 0.0
    last = ev[0][0]
    for t, d in ev:
        area += cur * (t - last)
        last = t
        cur += d
        peak = max(peak, cur)
    span = ev[-1][0] - ev[0][0]
    return peak, (area / span if span > 0 else float(peak))


# ---------------------------------------------------------------- statistics

def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def bootstrap_ci(values, n_boot=2000, seed=7, stat=None):
    """95% percentile interval of the mean (or of stat) over resampled values."""
    xs = [x for x in values if x is not None]
    if len(xs) < 2:
        return None, None
    stat = stat or (lambda v: sum(v) / len(v))
    rng = random.Random(seed)
    bs = sorted(stat([xs[rng.randrange(len(xs))] for _ in xs]) for _ in range(n_boot))
    return bs[int(0.025 * n_boot)], bs[int(0.975 * n_boot) - 1]


def paired(a, b):
    """Differences b[id] - a[id] over the ids both dicts have."""
    return [b[k] - a[k] for k in a if k in b and a[k] is not None and b[k] is not None]
