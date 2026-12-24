#!/usr/bin/env python3
"""Offline test of the dtai7 analysis scripts on synthetic result directories
whose answers are known: acceptance_study.py, cost_grid.py and
router_lengthload.py, plus code/dtai7_check.py on the same files.

    python3 analysis/dtai7/test_analysis.py

The synthetic data are built to pass predictions P1 to P8 (DFlash's tokens per
step fall past 3K with content fixed, a 3,072-token window recovers 70% of the
loss at depth end, n-gram ignores depth, the 4096 window matches the plain
head step for step, step costs follow a known linear model, acceptance does
not move with load, and the rule picks the faster drafter in the validation
cells), and a second set built to fail P3. The test checks that the scripts
recover the numbers that went in and score the predictions accordingly. It
says nothing about real data.
"""
import gzip
import json
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
LADDER = ["1K", "2K", "3K", "4K", "6K", "8K", "12K", "16K", "24K", "32K"]
TRUE = {"off": [6.0, 0.30, 0.8, 0.95], "ng7": [6.2, 0.32, 0.8, 0.97], "df7": [7.5, 0.40, 1.0, 1.05]}
N_ITEMS = 40
G = 160          # answer tokens per request


def L_of(b):
    return int(b[:-1]) * 1024


def ms_true(arm, L, B):
    c = TRUE[arm]
    Lp = L / 10000.0
    return c[0] + c[1] * B + c[2] * Lp + c[3] * B * Lp


def steps_for(m, g=G):
    """Integer accepted counts with mean m whose tokens (accepted + 1 each) fill g - 1."""
    out, j, tot = [], 0, 0
    while tot < g - 1:
        a = int(math.floor((j + 1) * m) - math.floor(j * m))
        a = max(0, min(7, a))
        a = min(a, g - 1 - tot - 1)
        out.append(a)
        tot += a + 1
        j += 1
    return out


def req(i, m, arm, L, B, lp=False, toks=None):
    acc = steps_for(m) if arm != "off" else None
    steps = len(acc) if acc else G - 1
    dec = ms_true(arm if arm in TRUE else "df7", L, B) * steps / 1000.0
    r = {"id": i, "prompt_tokens": L, "gen_tokens": G, "token_ids": toks or list(range(G)), "finish_reason": "stop",
         "timing": {"decode_s": dec, "prefill_s": 0.1, "scheduled_ts": 100.0, "last_token_ts": 100.0 + dec}}
    if acc:
        r["spec_decode_metrics"] = {"per_step_accepted": acc}
    if lp:
        r["logprobs"] = {"chosen": [-0.3] * G, "top_lps": [[-0.3, -1.5]] * G}
    return r


def write_cell(root, wl, b, cell, piece, arms, src="d7"):
    d = os.path.join(root, f"gh200d7_{wl}_{b}_{cell}_p{piece}")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "setup.jsonl"), "w") as f:
        f.write(json.dumps({"jobset": "dtai7", "piece": piece, "cell": cell, "workload": wl, "src": src, "bucket": b}) + "\n")
    with open(os.path.join(d, "results.jsonl"), "w") as f:
        for rung, k, draft, conc, temp, reqs, lp in arms:
            rid = f"{rung}_{b}_k{k}_n{len(reqs)}_s1234_c{conc}" + ("_lp5" if lp else "") + (f"_{draft[-7:]}" if draft else "")
            row = {"run_id": rid, "harness": "v5d-2026-11-28", "rung": rung, "bucket": b, "k": k, "limit": len(reqs),
                   "max_num_seqs": conc, "temperature": temp, "prompt_format": "chat",
                   "per_request_spec": "detailed" if rung != "off" else "none",
                   "per_request_spec_seen": len(reqs) if rung != "off" else 0,
                   "logprobs_seen": len(reqs) if lp else 0, "draft": draft,
                   "perreq": f"perreq_{rid}.json", "env": {"slurm_job": "1", "host": "gh001"}}
            f.write(json.dumps(row) + "\n")
            with gzip.open(os.path.join(d, row["perreq"] + ".gz"), "wt") as g:
                json.dump(reqs, g)


def m_df(instr, depth, b, e):
    L = L_of(b)
    base = {"explain": 1.6, "quote": 1.9}[instr]
    f = 1.0 if L <= 3072 else 1 - 0.45 * math.log2(L / 3072) / math.log2(32768 / 3072)
    return max(0.05, base * f * (0.95 if depth == "start" else 1.0) + e)


def m_ng(instr, b, e):
    return max(0.05, {"explain": 0.4, "quote": 0.9}[instr] + 0.02 * math.log2(L_of(b) / 1024) + e / 2)


def build(root, recover_end=0.7):
    rng = random.Random(3)
    noise = {i: rng.gauss(0, 0.08) for i in range(N_ITEMS)}
    ids = [f"hp:{i}" for i in range(N_ITEMS)]
    head = "/hf/models--z-lab--Qwen3-8B-DFlash-b16/snapshots/9b41424b"
    for instr in ("explain", "quote"):
        for depth in ("end", "start", "mid"):
            wl = f"lad_{instr}_{depth}"
            bs = LADDER if depth != "mid" else ["4K", "8K", "16K", "32K"]
            for b in bs:
                L = L_of(b)
                off = [req(i, 0, "off", L, 1, lp=True) for i in ids]
                write_cell(root, wl, b, "l", "x", [("off", 0, None, 1, 0.0, off, True)])
                write_cell(root, wl, b, "t", "x", [("off", 0, None, 1, 0.0, [req(i, 0, "off", L, 1) for i in ids], False)])
                ng = [req(i, m_ng(instr, b, noise[n]), "ng7", L, 1) for n, i in enumerate(ids)]
                dfr = [req(i, m_df(instr, depth, b, noise[n]), "df7", L, 1) for n, i in enumerate(ids)]
                write_cell(root, wl, b, "a", "x", [("ngram_gpu", 7, None, 1, 0.0, ng, False),
                                                   ("dflash", 7, head, 1, 0.0, dfr, False)])
                if depth == "mid":
                    continue
                wins = {"1K": [4096], "2K": [4096, 1024], "3K": [1024, 2048]}.get(b, [1024, 2048, 3072])
                for W in wins:
                    reqs = []
                    for n, i in enumerate(ids):
                        mL, m2 = m_df(instr, depth, b, noise[n]), m_df(instr, depth, "2K", noise[n])
                        if W >= L + 1024:
                            m = mL
                        elif L <= 3072:
                            m = mL - 0.1
                        else:
                            frac = ({1024: 0.4, 2048: 0.6, 3072: recover_end} if depth == "end"
                                    else {1024: 0.1, 2048: 0.2, 3072: 0.3})[W]
                            m = mL + frac * (m2 - mL)
                        reqs.append(req(i, m, "df7", L, 1))
                    write_cell(root, wl, b, f"w{W}", "x", [("dflash", 7, f"/root/drafters/Qwen3-8B-DFlash-b16-swa{W}",
                                                            1, 0.0, reqs, False)])
    # the cost grid
    grid = {"2K": [1, 2, 4, 8, 16, 32], "8K": [1, 2, 4, 8, 16, 32], "16K": [1, 2, 4, 8, 16, 24], "32K": [1, 2, 4, 8, 12]}
    for b, Bs in grid.items():
        L = L_of(b)
        for arm, rung, k, x in (("off", "off", 0, "o"), ("ng7", "ngram_gpu", 7, "n"), ("df7", "dflash", 7, "d")):
            for B in Bs:
                n = max(2 * B, 8)
                reqs = [req(f"cg{j}", (1.5 if arm == "df7" else 0.5) + 0.01 * (j % 5), arm, L, B) for j in range(n)]
                write_cell(root, "cg", b, f"c{B}{x}", "x", [(rung, k, head if rung == "dflash" else None, B, 0.0, reqs, False)])
    # two families with opposite winners, and their validation cells
    for wl, mdf, mng in (("fam_copy", 1.2, 3.5), ("fam_free", 2.2, 0.3)):
        for b in ("4K", "16K"):
            L = L_of(b)
            ids2 = [f"{wl}{j}" for j in range(30)]
            write_cell(root, wl, b, "a", "x", [("ngram_gpu", 7, None, 1, 0.0, [req(i, mng, "ng7", L, 1) for i in ids2], False),
                                               ("dflash", 7, head, 1, 0.0, [req(i, mdf, "df7", L, 1) for i in ids2], False)])
            write_cell(root, wl, b, "v16", "x", [("off", 0, None, 16, 0.0, [req(i, 0, "off", L, 16) for i in ids2], False),
                                                 ("ngram_gpu", 7, None, 16, 0.0, [req(i, mng, "ng7", L, 16) for i in ids2], False),
                                                 ("dflash", 7, head, 16, 0.0, [req(i, mdf, "df7", L, 16) for i in ids2], False)])


def run(args):
    p = subprocess.run([sys.executable] + args, capture_output=True, text=True, cwd=REPO)
    return p.returncode, p.stdout + p.stderr


def main():
    fails = []

    def check(name, cond, detail=""):
        print(("  ok    " if cond else "  FAIL  ") + name + ("" if cond else f"   [{detail}]"))
        if not cond:
            fails.append(name)

    tmp = tempfile.mkdtemp(prefix="dtai7an.")
    try:
        root, out = os.path.join(tmp, "res"), os.path.join(tmp, "out")
        build(root)
        rc, log = run([os.path.join(HERE, "acceptance_study.py"), "--root", root, "--out", out])
        check("acceptance_study.py runs", rc == 0, log[-800:])
        pred = open(os.path.join(out, "predictions.txt")).read() if os.path.isfile(os.path.join(out, "predictions.txt")) else ""
        for p in ("P1 (explain)", "P1 (quote)", "P2 (explain)", "P2 (quote)", "P3 (explain)", "P3 (quote)",
                  "P4 (explain)", "P4 (quote)", "P5 (explain)", "P5 (quote)", "P6"):
            check(f"{p} scored PASS on data built to pass", f"{p}: PASS" in pred, pred)
        import pandas as pd
        lad = pd.read_csv(os.path.join(out, "ladder.csv"))
        x = lad[(lad.instr == "explain") & (lad.depth == "end") & (lad.arm == "df7") & (lad.bucket == "2K")]
        rr = random.Random(3)
        built = [steps_for(m_df("explain", "end", "2K", rr.gauss(0, 0.08))) for _ in range(N_ITEMS)]
        want = sum((sum(s) + len(s)) / len(s) for s in built) / N_ITEMS
        check("ladder.csv: DFlash tokens per step at 2K is what went in", len(x) and abs(x.tps.iloc[0] - want) < 1e-9,
              f"{x.tps.tolist()} vs {want:.3f}")
        w = pd.read_csv(os.path.join(out, "window.csv"))
        x = w[(w.instr == "quote") & (w.depth == "end") & (w.bucket == "32K") & (w.window == 3072)]
        check("window.csv: recovery 0.70 recovered", len(x) and abs(x.recovery.iloc[0] - 0.70) < 0.05, x.to_dict("records"))
        rc, log = run([os.path.join(HERE, "cost_grid.py"), "--root", root, "--out", out])
        check("cost_grid.py runs", rc == 0, log[-800:])
        m = json.load(open(os.path.join(out, "cost_model.json")))
        for arm in ("off", "ng7", "df7"):
            got = m["arms"][arm]["coef"]
            check(f"cost model for {arm} recovers the true coefficients",
                  all(abs(g - t) < 0.02 * max(abs(t), 0.5) for g, t in zip(got, TRUE[arm])), f"{got} vs {TRUE[arm]}")
        check("P7 scored PASS", "P7: PASS" in open(os.path.join(out, "predictions_cost.txt")).read())
        rc, log = run([os.path.join(HERE, "router_lengthload.py"), "--d7", root, "--d3", os.path.join(tmp, "none"),
                       "--cost-model", os.path.join(out, "cost_model.json"), "--out", out,
                       "--features", os.path.join(tmp, "none.csv"), "--meta", os.path.join(tmp, "none.csv")])
        check("router_lengthload.py runs", rc == 0, log[-1200:])
        pol = pd.read_csv(os.path.join(out, "router_policies.csv"))
        for B in sorted(pol.B.unique()):
            g = pol[pol.B == B].set_index("policy")["saving_vs_always_df_pct"]
            check(f"B={B}: no policy beats the oracle", all(g <= g["oracle"] + 1e-9), g.to_dict())
        check("P8 scored PASS", "P8: PASS" in open(os.path.join(out, "predictions_router.txt")).read(),
              open(os.path.join(out, "predictions_router.txt")).read())
        rc, log = run([os.path.join(REPO, "code", "dtai7_check.py"), "--root", root])
        check("dtai7_check.py reads the synthetic cells without a problem", rc == 0, log[-1500:])

        root2, out2 = os.path.join(tmp, "res2"), os.path.join(tmp, "out2")
        build(root2, recover_end=0.2)
        rc, log = run([os.path.join(HERE, "acceptance_study.py"), "--root", root2, "--out", out2])
        pred = open(os.path.join(out2, "predictions.txt")).read()
        check("P3 scored FAIL on data built to fail it", "P3 (explain): FAIL" in pred and "P3 (quote): FAIL" in pred, pred)
        check("the other predictions are unchanged there", "P1 (explain): PASS" in pred and "P6: PASS" in pred, pred)
    finally:
        if os.environ.get("KEEP") == "1":
            print("kept", tmp)
        else:
            shutil.rmtree(tmp, ignore_errors=True)
    print(f"\n{'all passed' if not fails else str(len(fails)) + ' failed'}")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
