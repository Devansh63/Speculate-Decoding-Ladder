#!/usr/bin/env python3
"""The dtai7 piece table: what each step runs, how long it should take, and
how it is cut into Slurm jobs. submit_dtai7.sh calls this; it can also be run
alone to read the plan (no GPU, no Slurm):

    python3 dtai7_plan.py --steps A --d7 $LADDER_ROOT/data/dtai7 --router $LADDER_ROOT/data/router

Output: one line per piece, fields separated by "|":
    SUB|step|piece|workload|src|bucket|cells|lim1|worst_min|expected_min|walltime|windows
    HELD|step|piece|workload|src|bucket|cells|-|-|-|-|reason
src is "d7" (data/dtai7, build_dtai7_workloads.py) or "router" (data/router,
dtai3's files). The design and the reasons for every number are in
notes/2026-12-24-dtai7-plan.md.

Steps (notes/2026-12-24-dtai7-plan.md gives the reasons):
    smoke  one piece, 5 prompts: every cell type once, before anything else
    A      what moves acceptance: the length ladder (10 lengths x 2 depths x 2
           instructions; l t a and the drafter windows), mid depth at 4 lengths,
           and the windows on dtai3's qa, summ and code files at 16K and 32K
    B      router data: the held-out task families and dtai3's tasks at 4K and 24K
    C      the step-cost grid: 6 lengths x 5 or 6 loads x off, n-gram, DFlash
    C2     the windowed DFlash head in the cost grid (8K and up)
    D      validation under load: full answers at 4 and 16 requests in flight
    E      sampling at temperature 0.7
    R      repeats of four batch-1 timing cells on another node
    CR DR  repeats of C and D on another node (intervals for the costs)

Cells (dtai7_job.sh runs them):
    l        batch 1: the off arm with the target's top-5 log-probabilities
             (greedy tokens for the n-gram replay, and the target's
             confidence at every answer position)
    t        batch 1: the off arm, timing only
    a        batch 1: n-gram k 7 and DFlash k 7, per-step acceptance and timing
    d        batch 1: DFlash k 7 alone, per-step acceptance and timing
    w<W>     batch 1: DFlash k 7 with a W-token drafter window
             (make_dflash_window.py), per-step acceptance and timing
    c<B><x>  B requests in flight, 256-token answers, one arm:
             x = o off, n n-gram k 7, d DFlash k 7, w DFlash k 7 window 3072
    v<B>     B requests in flight, full answers: off, n-gram k 7, DFlash k 7
    s<T>     batch 1, sampled at temperature T/10 (s07 = 0.7): off, n-gram
             k 7, DFlash k 7

Times. Prefill seconds per prompt and decode milliseconds per token at
batch 1 are dtai3's (submit_dtai4.sh's tables), interpolated in log length;
a step under load costs 5.9 + 9.2e-5 x B x L ms, the line through dtai3's
off-arm load cells at 8K and 16K (4, 8 and 16 requests: within 1.2 ms of
each); 1.15 minutes of load and warm-up per arm (2.25 worst). Worst case: every
answer at its cap, cold loads, speculation no faster than the off arm. These
are planning numbers; RULES section 7 says the floor is the nearest whole
job that ran, which for dtai3 was 29.1 GPU-hours for 695 arm runs.
"""
import argparse
import math
import os
import re
import sys

LADDER_B = ["1K", "2K", "3K", "4K", "6K", "8K", "12K", "16K", "24K", "32K"]
MID_B = ["4K", "8K", "16K", "32K"]
FAM_WL = ["fam_lb2dial", "fam_lb2struct", "fam_lb2icl", "fam_qmsum", "fam_mnews"]
FAM_B = ["2K", "4K", "8K", "16K", "32K"]
EXT_WL = ["ext_qa", "ext_summ", "ext_code"]
EXT_B = ["4K", "24K"]
CG_B = {"2K": [1, 2, 4, 8, 16, 32], "4K": [1, 2, 4, 8, 16, 32], "8K": [1, 2, 4, 8, 16, 32],
        "16K": [1, 2, 4, 8, 16, 24], "24K": [1, 2, 4, 8, 12, 16], "32K": [1, 2, 4, 8, 12]}
VALID = [("fam_lb2dial", "16K"), ("fam_lb2struct", "8K"), ("fam_lb2icl", "32K"), ("fam_qmsum", "8K"),
         ("fam_mnews", "4K"), ("ext_qa", "24K"), ("ext_code", "4K"), ("ext_summ", "24K")]
SAMPLED = [("d7", "lad_explain_end", "2K"), ("d7", "lad_explain_end", "8K"), ("d7", "lad_explain_end", "32K"),
           ("router", "qa", "2K"), ("router", "qa", "8K"), ("router", "qa", "32K"),
           ("router", "codeedit", "2K"), ("router", "codeedit", "8K")]
REPEATS = [("lad_explain_end", "2K"), ("lad_explain_end", "8K"), ("lad_explain_end", "32K"),
           ("lad_quote_end", "8K")]
NATURAL_WINDOW = [("qa", "16K"), ("qa", "32K"), ("summ", "16K"), ("summ", "32K"), ("code", "16K"), ("code", "32K")]

SHORT = {"lad_explain_end": "xe", "lad_explain_start": "xs", "lad_explain_mid": "xm",
         "lad_quote_end": "qe", "lad_quote_start": "qs", "lad_quote_mid": "qm",
         "fam_lb2dial": "fd", "fam_lb2struct": "ft", "fam_lb2icl": "fi", "fam_qmsum": "fq", "fam_mnews": "fn",
         "ext_qa": "eq", "ext_summ": "es", "ext_code": "ec", "cg": "cg",
         "qa": "rqa", "summ": "rsu", "code": "rco", "codeedit": "rce", "mdqa": "rmd"}
OUT = {"lad_explain": 330, "lad_quote": 280, "fam_lb2": 610, "fam_qmsum": 160, "fam_mnews": 420,
       "ext_qa": 610, "ext_summ": 520, "ext_code": 700, "cg": 256, "qa": 610, "summ": 520, "code": 700,
       "codeedit": 400}
PRE = {1024: 0.03, 2048: 0.056, 8192: 0.247, 16384: 0.56, 32768: 1.42}
OFF_MS = {1024: 5.85, 2048: 5.9, 8192: 6.1, 16384: 6.5, 32768: 7.1}
SPEED = {"off": 1.0, "off_lp": 1.1, "ng": 0.85, "df": 0.6}     # time per token against off, expected
LOAD, LOAD_WORST, JOB_MIN, CAP = 1.15, 2.25, 2.0, 55.0
WALLS = [(18, "00:20:00"), (28, "00:30:00"), (43, "00:45:00"), (58, "01:00:00"), (88, "01:30:00"),
         (118, "02:00:00")]
STEPS = ["smoke", "A", "B", "C", "C2", "D", "E", "R", "CR", "DR"]


def tokens(b):
    return int(b[:-1]) * 1024


def interp(table, L):
    xs = sorted(table)
    if L <= xs[0]:
        return table[xs[0]] * (L / xs[0])
    if L >= xs[-1]:
        return table[xs[-1]] * (L / xs[-1])
    for a, b in zip(xs, xs[1:]):
        if a <= L <= b:
            t = (math.log(L) - math.log(a)) / (math.log(b) - math.log(a))
            return table[a] + t * (table[b] - table[a])
    return table[xs[-1]]


def out_tokens(wl):
    for k in sorted(OUT, key=len, reverse=True):
        if wl.startswith(k):
            return OUT[k]
    return 600


def step_ms(L, B):
    return 5.9 + 9.2e-5 * B * L


def cell_arms(cell):
    """(arms, concurrency, maxtok) for a cell name; raises on an unknown one."""
    if cell == "l":
        return ["off_lp"], 1, 1024
    if cell == "t":
        return ["off"], 1, 1024
    if cell == "a":
        return ["ng", "df"], 1, 1024
    if cell == "d":
        return ["df"], 1, 1024
    m = re.fullmatch(r"w(\d+)", cell)
    if m:
        return ["df"], 1, 1024
    m = re.fullmatch(r"c(\d+)([ondw])", cell)
    if m:
        return [{"o": "off", "n": "ng", "d": "df", "w": "df"}[m.group(2)]], int(m.group(1)), 256
    m = re.fullmatch(r"v(\d+)", cell)
    if m:
        return ["off", "ng", "df"], int(m.group(1)), 1024
    m = re.fullmatch(r"s(\d+)", cell)
    if m:
        return ["off", "ng", "df"], 1, 1024
    raise ValueError(f"unknown cell {cell}")


def cell_limit(cell, lim1, rows):
    _, B, _ = cell_arms(cell)
    if cell.startswith("c"):
        return min(max(2 * B, 8), rows - 2)
    if cell.startswith("v"):
        return min(4 * B, rows - 2)
    return lim1


def cell_minutes(wl, b, cell, lim1, rows, worst):
    arms, B, maxtok = cell_arms(cell)
    L = tokens(b)
    n = cell_limit(cell, lim1, rows)
    o = maxtok if worst else min(out_tokens(wl), maxtok)
    pre = interp(PRE, L)
    tot = 0.0
    for arm in arms:
        f = max(SPEED[arm], 1.0) * 1.3 if worst else SPEED[arm]
        if B == 1:
            sec = n * (pre + o * interp(OFF_MS, L) * f / 1000)
        else:
            sec = n * pre + math.ceil(n / B) * o * step_ms(L, B) * f / 1000
        tot += (LOAD_WORST if worst else LOAD) + sec / 60
    return tot


def cell_code(cell):
    m = re.fullmatch(r"w(\d+)", cell)
    if m:
        return "w" + str(int(m.group(1)) // 1024)
    m = re.fullmatch(r"c(\d+)([ondw])", cell)
    if m:
        return "c" + m.group(2) + m.group(1)
    m = re.fullmatch(r"s(\d+)", cell)
    if m:
        return "s" + m.group(1)
    return cell


def walltime(worst):
    for lim, w in WALLS:
        if worst + JOB_MIN <= lim:
            return w
    return None


def windows_for(b):
    return {"1K": [4096], "2K": [4096, 1024], "3K": [1024, 2048]}.get(b, [1024, 2048, 3072])


def design(steps, d7_rows, router_rows):
    """[(step, wl, src, bucket, [cells], tag_suffix)]: everything each step
    asks for, before packing. d7_rows / router_rows: {(wl, b): rows}."""
    want = []
    if "smoke" in steps:
        want.append(("smoke", "lad_explain_end", "d7", "2K", ["l", "t", "a", "w4096", "w1024", "c4o", "c4n", "c4d"], ""))
    if "A" in steps:
        for instr in ("explain", "quote"):
            for depth in ("end", "start"):
                for b in LADDER_B:
                    want.append(("A", f"lad_{instr}_{depth}", "d7", b,
                                 ["l", "t", "a"] + [f"w{w}" for w in windows_for(b)], ""))
            for b in MID_B:
                want.append(("A", f"lad_{instr}_mid", "d7", b, ["l", "t", "a"], ""))
        for wl, b in NATURAL_WINDOW:
            want.append(("A", wl, "router", b, ["d", "w1024", "w3072"], ""))
    if "B" in steps:
        for wl in FAM_WL:
            for b in FAM_B:
                if (wl, b) in d7_rows:
                    want.append(("B", wl, "d7", b, ["l", "t", "a"], ""))
        for wl in EXT_WL:
            for b in EXT_B:
                want.append(("B", wl, "d7", b, ["l", "t", "a"], ""))
    for st, x, suf in (("C", "o n d", ""), ("C2", "w", ""), ("CR", "o n d", "r2")):
        if st in steps:
            for b, Bs in CG_B.items():
                if st == "C2" and tokens(b) < 8192:
                    continue
                for arm in x.split():
                    want.append((st, "cg", "d7", b, [f"c{B}{arm}" for B in Bs], suf))
    for st, suf in (("D", ""), ("DR", "r2")):
        if st in steps:
            for wl, b in VALID:
                if (wl, b) in d7_rows:
                    for B in (4, 16):
                        want.append((st, wl, "d7", b, [f"v{B}"], suf))
    if "E" in steps:
        for src, wl, b in SAMPLED:
            want.append(("E", wl, src, b, ["s07"], ""))
    if "R" in steps:
        for wl, b in REPEATS:
            want.append(("R", wl, "d7", b, ["t", "a"], "r2"))
    return want


def pack(step, wl, b, cells, lim1, rows):
    """Cells of one file into pieces whose worst case fits CAP minutes."""
    pieces, cur, cw = [], [], 0.0
    for c in cells:
        w = cell_minutes(wl, b, c, lim1, rows, True)
        if cur and cw + w > CAP:
            pieces.append(cur)
            cur, cw = [], 0.0
        cur.append(c)
        cw += w
    if cur:
        pieces.append(cur)
    return pieces


def count_rows(path):
    try:
        with open(path, encoding="utf-8") as f:
            return sum(1 for x in f if x.strip())
    except OSError:
        return 0


def scan(root):
    out = {}
    if not root or not os.path.isdir(root):
        return out
    for wl in sorted(os.listdir(root)):
        d = os.path.join(root, wl)
        if not os.path.isdir(d):
            continue
        for fn in os.listdir(d):
            if fn.endswith(".jsonl"):
                n = count_rows(os.path.join(d, fn))
                if n:
                    out[(wl, fn[:-6])] = n
    return out


def plan(steps, d7_root, router_root, lim1_default=50, only=(), skip=(), drafters=None):
    d7_rows, router_rows = scan(d7_root), scan(router_root)
    lines, seen = [], set()
    for step, wl, src, b, cells, suffix in design(steps, d7_rows, router_rows):
        rows = (d7_rows if src == "d7" else router_rows).get((wl, b), 0)
        lim1 = min(lim1_default if step != "smoke" else 5, max(rows - 2, 0))
        for pc in pack(step, wl, b, cells, lim1, max(rows, 10)):
            tag = re.sub(r"[^A-Za-z0-9]", "", step + SHORT.get(wl, wl[:3]) + b[:-1] + "".join(cell_code(c) for c in pc) + suffix)
            if tag in seen:
                raise SystemExit(f"the plan made the piece tag {tag} twice")
            seen.add(tag)
            if (only and tag not in only) or tag in skip:
                continue
            cs = " ".join(pc)
            wins = sorted({int(c[1:]) for c in pc if re.fullmatch(r"w\d+", c)} |
                          ({3072} if any(re.fullmatch(r"c\d+w", c) for c in pc) else set()))
            if rows == 0:
                lines.append(f"HELD|{step}|{tag}|{wl}|{src}|{b}|{cs}|-|-|-|-|no workload file "
                             f"({'build_dtai7_workloads.py' if src == 'd7' else 'build_router_workloads.py'})")
                continue
            if rows < 7 or lim1 < 5:
                lines.append(f"HELD|{step}|{tag}|{wl}|{src}|{b}|{cs}|-|-|-|-|only {rows} rows")
                continue
            if drafters is not None:
                missing = [w for w in wins if w not in drafters]
                if missing:
                    lines.append(f"HELD|{step}|{tag}|{wl}|{src}|{b}|{cs}|-|-|-|-|no verified drafter window "
                                 f"{' '.join(map(str, missing))} (make_dflash_window.py)")
                    continue
            worst = sum(cell_minutes(wl, b, c, lim1, rows, True) for c in pc)
            exp = sum(cell_minutes(wl, b, c, lim1, rows, False) for c in pc)
            wall = walltime(worst)
            if wall is None:
                lines.append(f"HELD|{step}|{tag}|{wl}|{src}|{b}|{cs}|-|-|-|-|worst case {worst:.0f} min "
                             f"does not fit two hours")
                continue
            lines.append(f"SUB|{step}|{tag}|{wl}|{src}|{b}|{cs}|{lim1}|{worst:.0f}|{exp:.1f}|{wall}|"
                         f"{' '.join(map(str, wins)) or '-'}")
    return lines


def main():
    ap = argparse.ArgumentParser(description="the dtai7 piece table")
    ap.add_argument("--steps", default="A", help=f"one or more of {' '.join(STEPS)}")
    ap.add_argument("--d7", default=os.path.join(os.environ.get("LADDER_ROOT", ""), "data", "dtai7"))
    ap.add_argument("--router", default=os.environ.get("LADDER_ROUTER")
                    or os.path.join(os.environ.get("LADDER_ROOT", ""), "data", "router"))
    ap.add_argument("--only", default="", help="piece tags to keep")
    ap.add_argument("--skip", default="", help="piece tags to drop")
    ap.add_argument("--lim1", type=int, default=50, help="prompts in a batch-1 cell")
    ap.add_argument("--drafters", default=None,
                    help="windows with a verified copy, e.g. '1024 2048 3072 4096'; pieces needing others are held")
    ap.add_argument("--table", action="store_true", help="print a readable table and the totals instead")
    a = ap.parse_args()
    steps = a.steps.replace(",", " ").split()
    bad = [s for s in steps if s not in STEPS]
    if bad:
        sys.exit(f"unknown step(s) {bad}; steps are {' '.join(STEPS)}")
    dr = None if a.drafters is None else {int(x) for x in a.drafters.split()}
    lines = plan(steps, a.d7, a.router, a.lim1, set(a.only.split()), set(a.skip.split()), dr)
    if not a.table:
        print("\n".join(lines))
        return
    tot_e = tot_w = 0.0
    n = held = 0
    for ln in lines:
        f = ln.split("|")
        if f[0] == "SUB":
            n += 1
            tot_e += float(f[9])
            tot_w += float(f[8])
            print(f"{f[1]:5s} {f[2]:26s} {f[3]:18s} {f[5]:4s} {f[6]:28s} n={f[7]:>3s} exp {f[9]:>5s} worst {f[8]:>4s} {f[10]}")
        else:
            held += 1
            print(f"{f[1]:5s} {f[2]:26s} {f[3]:18s} {f[5]:4s} {f[6]:28s} HELD: {f[11]}")
    print(f"\n{n} pieces, {held} held; expected {tot_e / 60:.1f} GPU-hours, worst case {tot_w / 60:.1f}")


if __name__ == "__main__":
    main()
