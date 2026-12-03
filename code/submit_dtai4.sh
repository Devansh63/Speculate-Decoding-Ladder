#!/bin/bash
# Submit the dtai4 job set, one Slurm job per piece. Prints the plan and
# submits nothing unless GO=1. A new file next to submit_dtai3.sh, which is
# unchanged. Commands and checks: notes/2026-12-03-dtai4-jobs.md.
#
#   cd $LADDER_ROOT/repo/code
#   PROJ=<code> ACCOUNT=<name> source deltaai_env.sh
#   bash submit_dtai4.sh STEP=1            # the plan
#   bash submit_dtai4.sh STEP=1 GO=1       # submit
#
# Knobs (KEY=VALUE arguments or environment):
#   STEP    which step of notes/2026-12-03-plan-to-dec8.md: 1, 2 or 7 (or "1 2")
#   ONLY    only these pieces (by tag), e.g. ONLY="k15F r15F"
#   SKIP    skip these pieces
#   CACHE   step 7 only, mandatory there: sahil, devansh, fresh or an absolute
#           path. The cache step 1 showed DFlash k 15 lossless in.
#   GO      1 to submit
#   PART    partition, default ghx4
#   SAHIL_CACHE DEVANSH_CACHE   where the two teammates' compile caches are
#
# Steps:
#   1  Does a setup exist where DFlash k 15 writes greedy's tokens? Six pieces:
#      the chat QA 2K cell (off and k 15, the dtai3 settings) and the raw
#      summarisation 2K cell that had k 15 lossless on 18 Nov (the positive
#      control), each under three compile caches: Sahil's, Devansh's, fresh.
#   2  Load cells where n-gram wins at batch 1: agent 16K, code edits 8K,
#      RAG-quote 16K at 4, 8 and 16 requests; off, n-gram k 5 and 11, DFlash
#      k 4, 7 and 15. Each concurrency is two pieces (n-gram half, DFlash half).
#   7  Only if step 1 found a lossless setup: DFlash k 15 with per-request
#      acceptance on every dtai3 batch-1 file, under that cache (CACHE=...).
#      One run per file gives timing and acceptance: in dtai3 the same arm's
#      timing in the acceptance cell and the timing cell agreed to a median
#      ratio of 1.000 (5th to 95th percentile 0.995 to 1.013).
#
# A cache that is not under this user's LADDER_ROOT is copied for the job
# (dtai4_job.sh, CACHE_FROM=copy:<path>), so a teammate's cache is never
# written. This user's own cache is used in place, as dtai3 used it.
# Every piece asks for 20 or 30 minutes; none needs more.

set -euo pipefail
for kv in "$@"; do
  case "$kv" in *=*) export "${kv%%=*}"="${kv#*=}" ;; *) echo "arguments are KEY=VALUE, got '$kv'" >&2; exit 1 ;; esac
done
HERE=$(cd "$(dirname "$0")" && pwd)
STEP=${STEP:-}
GO=${GO:-0}
PART=${PART:-ghx4}
[ -n "$STEP" ] || { echo "say which step: STEP=1, STEP=2 or STEP=7" >&2; exit 1; }
for s in $STEP; do case "$s" in 1|2|7) ;; *) echo "STEP='$s': 1, 2 or 7" >&2; exit 1 ;; esac; done

miss=0
for v in LADDER_ROOT LADDER_VENV LADDER_HF LADDER_CACHE ACCOUNT; do
  [ -n "${!v:-}" ] || { echo "missing $v" >&2; miss=1; }
done
[ "$miss" = "0" ] || { echo "Run first:  PROJ=<code> ACCOUNT=<name> source deltaai_env.sh" >&2; exit 1; }
if [ "$(uname -m)" != "aarch64" ] && [ "${LADDER_TEST_HOST:-0}" != "1" ]; then
  echo "This is a $(uname -m) machine. Submit from a DeltaAI login node." >&2; exit 1
fi
[ "${LADDER_CAPS:-}" = "90" ] || { echo "LADDER_CAPS=${LADDER_CAPS:-unset}; source deltaai_env.sh" >&2; exit 1; }
[ "${LADDER_MRV2:-0}" = "1" ] || { echo "LADDER_MRV2 must be 1 (Model Runner V2)." >&2; exit 1; }
[ -f "$LADDER_VENV/ladder_modules" ] || { echo "no $LADDER_VENV/ladder_modules" >&2; exit 1; }
for f in dtai4_job.sh router_cell.sh run_benchmark.v5d.py; do
  [ -f "$HERE/$f" ] || { echo "missing $HERE/$f (git pull?)" >&2; exit 1; }
done
ROUTER=${LADDER_ROUTER:-$LADDER_ROOT/data/router}
TASKS=${LADDER_TASKS:-$LADDER_ROOT/data/tasks}
SAHIL_CACHE=${SAHIL_CACHE:-/work/nvme/bikd/ssashi/Speculative_Ladder/.vllm_cache}
DEVANSH_CACHE=${DEVANSH_CACHE:-/work/nvme/bikd/dagraw2/Speculative_Ladder/.vllm_cache}
case " $STEP " in *" 7 "*)
  [ -n "${CACHE:-}" ] || { echo "STEP=7 needs CACHE=sahil|devansh|fresh|<path>: the cache step 1 found k 15 lossless in." >&2; exit 1; } ;;
esac
mkdir -p "$LADDER_ROOT/logs" "$LADDER_ROOT/results"

# The plan. Times from dtai3's own rows (results/gh200r): decode ms per token
# per arm and length at batch 1, off-arm ms per token under load, mean answer
# length per workload, and 1.15 minutes of load and warm-up per arm (29.1
# GPU-hours for 695 arm runs holding 15.8 hours of generation). Worst case as
# submit_dtai3.sh sizes it: every answer at the 1,024-token cap, loads cold.
plan () {
  STEP="$STEP" ONLY="${ONLY:-}" SKIP="${SKIP:-}" ROUTER="$ROUTER" TASKS="$TASKS" CACHE="${CACHE:-}" \
  SAHIL_CACHE="$SAHIL_CACHE" DEVANSH_CACHE="$DEVANSH_CACHE" LADDER_ROOT="$LADDER_ROOT" LADDER_CACHE="$LADDER_CACHE" \
  "$LADDER_VENV/bin/python3" - <<'EOF'
import os, re
E = os.environ
PRE = {"nat": 0.03, "2K": 0.056, "8K": 0.247, "16K": 0.56, "32K": 1.42}
DEC = {"off": {"nat": 5.75, "2K": 5.9, "8K": 6.1, "16K": 6.5, "32K": 7.1},
       "df15": {"nat": 2.5, "2K": 2.1, "8K": 3.3, "16K": 3.7, "32K": 5.2}}
STEP_MS = {"8K": {4: 8.3, 8: 11.2, 16: 16.7}, "16K": {4: 11.1, 8: 16.9, 16: 30.0}}   # off, per token, under load
OUT = {"qa": 610, "code": 700, "summ": 520, "fewshot": 40, "mdqa": 8, "ragquote": 270, "codeedit": 400,
       "codeedit_ai": 770, "chat": 800, "agent": 140, "synth": 300, "twins_real": 670, "twins_ai": 640,
       "sb_mt": 420, "sb_trans": 26, "sb_summ": 200, "sb_qa": 300, "sb_math": 250, "sb_rag": 280}
ROWS1 = {"ragquote": {"2K": 62, "8K": 62, "16K": 62, "32K": 46}, "synth": {"2K": 58, "8K": 58, "16K": 58, "32K": 30}}
LOAD_ARM, FIT20, FIT30, JOB = (1.15, 2.25), 17.0, 27.0, 1.5

def cache_spec(label):
    """label -> (label, CACHE_FROM, path that must be readable or '')."""
    own_root = os.path.realpath(E["LADDER_ROOT"]) + os.sep
    if label == "fresh":
        return "fresh", "fresh", ""
    if label == "own":
        return "own", "asis", ""
    path = {"sahil": E["SAHIL_CACHE"], "devansh": E["DEVANSH_CACHE"]}.get(label, label)
    name = label if label in ("sahil", "devansh") else "path"
    if not path.startswith("/"):
        return name, "BAD", path
    if os.path.realpath(path) == os.path.realpath(E["LADDER_CACHE"]) or os.path.realpath(path).startswith(own_root):
        return name, "asis:" + path, path      # this user's own: in place
    return name, "copy:" + path, path

def out_tok(wl, worst):
    return 1024 if worst else OUT.get(wl, 10 if "mdqa" in wl else 45 if "fewshot" in wl else 600)

def cell_min(wl, b, cell, n1, nl, worst):
    load = LOAD_ARM[1] if worst else LOAD_ARM[0]
    o = out_tok(wl, worst)
    if cell == "kr":                       # raw, 256 tokens, off and k 15
        return sum(load + n1 * (PRE[b] + 256 * DEC[a][b] * (1.3 if worst else 1) / 1000) / 60 for a in ("off", "df15"))
    if cell == "kc":
        return sum(load + n1 * (PRE[b] + o * DEC[a][b] * (1.3 if worst else 1) / 1000) / 60 for a in ("off", "df15"))
    if cell in ("a15", "t15"):
        return load + n1 * (PRE[b] + o * DEC["df15"][b] * (1.3 if worst else 1) / 1000) / 60 * 1.05
    m = re.fullmatch(r"c(\d+)([nd])", cell)
    c = int(m.group(1))
    step = STEP_MS[b][c]
    per_arm = nl * PRE[b] + -(-nl // c) * o * step / 1000
    if not worst:
        per_arm *= 0.8                     # speculation is faster than the off arm
    return 3 * (load + per_arm / 60)

rows_out = []
def add(step, piece, wl, b, cells, label):
    rows_out.append((step, piece, wl, b, cells, label))

steps = E["STEP"].split()
if "1" in steps:
    for tag, label in (("S", "sahil"), ("D", "devansh"), ("F", "fresh")):
        add("1", "k15" + tag, "qa", "2K", "kc", label)
        add("1", "r15" + tag, "summ", "2K", "kr", label)
if "2" in steps:
    for short, wl, b in (("ag16", "agent", "16K"), ("ce8", "codeedit", "8K"), ("rq16", "ragquote", "16K")):
        for c in (4, 8, 16):
            add("2", f"{short}c{c}n", wl, b, f"c{c}n", "own")
            add("2", f"{short}c{c}d", wl, b, f"c{c}d", "own")
if "7" in steps:
    files = [("qa", "2K 8K 16K 32K"), ("code", "2K 8K 16K 32K"), ("summ", "2K 8K 16K 32K"), ("fewshot", "2K 8K 16K 32K"),
             ("mdqa", "2K 8K 16K 32K"), ("ragquote", "2K 8K 16K 32K"), ("synth", "2K 8K 16K 32K"),
             ("codeedit", "nat 2K 8K 16K"), ("codeedit_ai", "2K 8K 16K"), ("chat", "2K 8K"), ("agent", "8K 16K 32K"),
             ("eq_mdqa_realpad", "8K"), ("eq_mdqa_repeatpad", "8K"), ("eq_mdqa_llmpad", "8K"),
             ("eq_fewshot_realpad", "8K"), ("eq_fewshot_repeatpad", "8K"), ("eq_fewshot_llmpad", "8K"),
             ("sb_mt", "nat"), ("sb_trans", "nat"), ("sb_summ", "nat"), ("sb_qa", "nat"), ("sb_math", "nat"),
             ("sb_rag", "nat"), ("twins_real", "nat"), ("twins_ai", "nat")]
    for wl, bs in files:
        for b in bs.split():
            add("7", "r" + re.sub(r"[^A-Za-z0-9]", "", wl) + b, wl, b, "a15", E["CACHE"])

only, skip = E["ONLY"].split(), E["SKIP"].split()
for step, piece, wl, b, cells, label in rows_out:
    if (only and piece not in only) or piece in skip:
        continue
    f = (os.path.join(E["TASKS"], wl, f"longbench_v2_{b}.jsonl") if cells == "kr"
         else os.path.join(E["ROUTER"], wl, b + ".jsonl"))
    name, frm, path = cache_spec(label)
    def held(why):
        print("|".join(["HELD", step, piece, wl, b, cells, name, "-", "-", "-", "-", "-", "HELD: " + why]))
    if frm == "BAD":
        held(f"CACHE '{path}' is not sahil, devansh, fresh or an absolute path"); continue
    if path and not (os.path.isdir(path) and os.access(path, os.R_OK | os.X_OK)):
        held(f"cannot read the {name} cache at {path}"); continue
    if frm.startswith("asis:"):
        frm = "asis"                       # dtai4_job.sh then uses LADDER_CACHE, set to this path at submit
    if not os.path.isfile(f) or os.path.getsize(f) == 0:
        held(f"no {f}"); continue
    rows = sum(1 for x in open(f) if x.strip())
    if rows < 7:
        held(f"only {rows} rows"); continue
    lim1 = ROWS1.get(wl, {}).get(b) or (78 if wl.startswith("sb_") else 25 if b == "32K" else 50)
    n1 = min(lim1, rows - 2)
    nl = min({"2K": 128, "8K": 128, "32K": 48}.get(b, 64), rows - 2)
    worst = sum(cell_min(wl, b, c, n1, nl, True) for c in cells.split())
    exp = sum(cell_min(wl, b, c, n1, nl, False) for c in cells.split())
    need = worst + JOB
    wall = "00:20:00" if need <= FIT20 else "00:30:00" if need <= FIT30 else "TOOLONG"
    if wall == "TOOLONG":
        held(f"worst case {worst:.0f} min does not fit 30 minutes"); continue
    print("|".join(["SUB", step, piece, wl, b, cells, name, frm, path, str(n1), f"{worst:.0f}", f"{exp:.1f}", wall]))
EOF
}

PLAN=$(plan) || { echo "the planner failed (above); nothing submitted" >&2; exit 1; }
QUEUED=$(squeue -u "${USER:-$(id -un)}" -h -o "%j" 2>/dev/null | sort -u || true)
done_already () {  # $1 wl $2 b $3 cells $4 piece
  local c
  for c in $3; do [ -s "$LADDER_ROOT/results/gh200d4_$1_$2_${c}_p$4/results.jsonl" ] || return 1; done
  return 0
}

FMT='%-4s %-22s %-20s %-4s %-6s %-8s %6s %6s  %s\n'
# shellcheck disable=SC2059
printf "$FMT" step piece workload len cells cache worst expect status
total=0; n=0; nsub=0; seen=" "
SUBMITTED=()
while IFS='|' read -r kind step piece wl b cells cname cfrom cpath lim1 worst exp wall; do
  [ -z "$kind" ] && continue
  if [ "$kind" = "HELD" ]; then
    # shellcheck disable=SC2059
    printf "$FMT" "$step" "$piece" "$wl" "$b" "$cells" "$cname" - - "$wall"
    continue
  fi
  case "$seen" in *" $piece "*) echo "planner made the tag $piece twice; stopping" >&2; exit 1 ;; esac
  seen="$seen$piece "
  name="dtai4-${wl}_${b}-p$piece"
  if grep -qxF "$name" <<< "$QUEUED"; then
    # shellcheck disable=SC2059
    printf "$FMT" "$step" "$piece" "$wl" "$b" "$cells" "$cname" "$worst" "$exp" "already queued, skipped"; continue
  fi
  if done_already "$wl" "$b" "$cells" "$piece"; then
    # shellcheck disable=SC2059
    printf "$FMT" "$step" "$piece" "$wl" "$b" "$cells" "$cname" "$worst" "$exp" "results exist, skipped"; continue
  fi
  # shellcheck disable=SC2059
  printf "$FMT" "$step" "$piece" "$wl" "$b" "$cells" "$cname" "$worst" "$exp" "ok, walltime $wall"
  total=$(awk -v t="$total" -v e="$exp" 'BEGIN { print t + e }'); n=$((n + 1))
  if [ "$GO" = "1" ]; then
    # A cache of this user's own that is not the default LADDER_CACHE is passed
    # as LADDER_CACHE and used in place.
    jobcache=$LADDER_CACHE
    [ "$cfrom" = "asis" ] && [ -n "$cpath" ] && jobcache=$cpath
    if ! jid=$(cd "$HERE" && PIECE="$piece" WL="$wl" B="$b" CELLS="$cells" LIM1="$lim1" \
          CACHE_FROM="$cfrom" CACHE_LABEL="$cname" LADDER_CACHE="$jobcache" \
          env -u DEEPSEEK_API_KEY sbatch --parsable --partition="$PART" --account="$ACCOUNT" \
            --nodes=1 --gpus-per-node=1 --cpus-per-task=16 --mem=64g \
            --time="$wall" --job-name="$name" \
            --output="$LADDER_ROOT/logs/dtai4-$piece-%j.out" --export=ALL dtai4_job.sh); then
      echo "sbatch refused $piece; stopping. Submitted before it:" >&2
      for s in "${SUBMITTED[@]:-}"; do echo "  $s" >&2; done
      exit 1
    fi
    SUBMITTED+=("$jid $piece"); nsub=$((nsub + 1))
    sleep "${PACE:-0.5}"
  fi
done <<< "$PLAN"
echo
echo "$n pieces, about $(awk -v t="$total" 'BEGIN { printf "%d h %d min", t / 60, t % 60 }') of GPU time expected (each piece asks for 1 GPU, 20 or 30 minutes)."
if [ "$GO" = "1" ]; then
  echo "submitted $nsub:"; for s in "${SUBMITTED[@]:-}"; do echo "  $s"; done
  echo "logs: $LADDER_ROOT/logs/dtai4-<piece>-<job>.out   results: $LADDER_ROOT/results/gh200d4_*"
else
  echo "plan only. Add GO=1 to submit."
fi
