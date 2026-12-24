#!/bin/bash
# Submit the dtai7 job set, one Slurm job per piece. Prints the plan and
# submits nothing unless GO=1. A new file next to submit_dtai3.sh and
# submit_dtai4.sh, which are unchanged. The plan and the commands:
# notes/2026-12-24-dtai7-plan.md.
#
#   cd $LADDER_ROOT/repo/code
#   PROJ=<code> ACCOUNT=<name> source deltaai_env.sh
#   bash submit_dtai7.sh STEP=smoke            # the plan
#   bash submit_dtai7.sh STEP=smoke GO=1       # submit
#
# Knobs (KEY=VALUE arguments or environment):
#   STEP    one or more of: smoke A B C C2 D E R CR DR (dtai7_plan.py says what each is)
#   ONLY    only these pieces (by tag)          SKIP   skip these pieces
#   LIM1    prompts in a batch-1 cell (default 50)
#   GO      1 to submit (and to make the drafter-window copies it needs)
#   PART    partition, default ghx4
#   PACE    seconds between submissions, default 0.5
#
# Pieces with drafter-window cells (w<W>, c<B>w) need a copy of the DFlash
# head with that window under $LADDER_ROOT/drafters. With GO=1 this script
# makes any that are missing (make_dflash_window.py: links and one rewritten
# config.json, seconds) and checks every copy against the installed vLLM
# before it submits; a piece whose copy does not check out is held.

set -euo pipefail
for kv in "$@"; do
  case "$kv" in *=*) export "${kv%%=*}"="${kv#*=}" ;; *) echo "arguments are KEY=VALUE, got '$kv'" >&2; exit 1 ;; esac
done
HERE=$(cd "$(dirname "$0")" && pwd)
STEP=${STEP:-}
GO=${GO:-0}
PART=${PART:-ghx4}
[ -n "$STEP" ] || { echo "say which step: STEP=smoke (first), then A B C C2 D E R CR DR" >&2; exit 1; }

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
for f in dtai7_job.sh dtai7_cell.sh dtai7_plan.py make_dflash_window.py run_benchmark.v5d.py; do
  [ -f "$HERE/$f" ] || { echo "missing $HERE/$f (git pull?)" >&2; exit 1; }
done
D7=${LADDER_D7:-$LADDER_ROOT/data/dtai7}
ROUTER=${LADDER_ROUTER:-$LADDER_ROOT/data/router}
DRAFTERS=${LADDER_DRAFTERS:-$LADDER_ROOT/drafters}
PY=$LADDER_VENV/bin/python3
[ -s "$D7/manifest.json" ] || echo "NOTE: no $D7/manifest.json: build the workloads first (build_dtai7_workloads.py); pieces reading them are held." >&2
mkdir -p "$LADDER_ROOT/logs" "$LADDER_ROOT/results"

planner () {  # $1: the windows to treat as available ("" for none)
  "$PY" "$HERE/dtai7_plan.py" --steps "$STEP" --d7 "$D7" --router "$ROUTER" \
    --only "${ONLY:-}" --skip "${SKIP:-}" --lim1 "${LIM1:-50}" --drafters "$1"
}

# ---- drafter-window copies: which the plan needs, which exist and check out
NEED=$(planner "1024 2048 3072 4096 8192" | awk -F'|' '$1 == "SUB" && $12 != "-" { print $12 }' | tr ' ' '\n' | sort -nu | tr '\n' ' ')
OKW=""; MAKE=""
for w in $NEED; do
  d=$DRAFTERS/Qwen3-8B-DFlash-b16-swa$w
  if [ -f "$d/ladder_variant.json" ]; then
    if "$PY" "$HERE/make_dflash_window.py" --verify "$d" --window "$w" > "$LADDER_ROOT/logs/dtai7-window-$w-check.txt" 2>&1; then
      OKW="$OKW $w"
    else
      echo "the window copy $d does not check out: $LADDER_ROOT/logs/dtai7-window-$w-check.txt" >&2
    fi
  else
    MAKE="$MAKE $w"
  fi
done
if [ -n "$MAKE" ]; then
  if [ "$GO" = "1" ]; then
    echo "making the drafter-window copies:$MAKE"
    for w in $MAKE; do
      d=$DRAFTERS/Qwen3-8B-DFlash-b16-swa$w
      if "$PY" "$HERE/make_dflash_window.py" --window "$w" --out-root "$DRAFTERS" \
         && "$PY" "$HERE/make_dflash_window.py" --verify "$d" --window "$w"; then
        OKW="$OKW $w"
      else
        echo "could not make or check the window-$w copy; its pieces are held" >&2
      fi
    done
  else
    echo "will make the drafter-window copies on submission:$MAKE"
    OKW="$OKW $MAKE"
  fi
fi

PLAN=$(planner "$OKW") || { echo "the planner failed (above); nothing submitted" >&2; exit 1; }
QUEUED=$(squeue -u "${USER:-$(id -un)}" -h -o "%j" 2>/dev/null | sort -u || true)
done_already () {  # $1 wl $2 b $3 cells $4 piece: every cell has a results.jsonl
  local c
  for c in $3; do [ -s "$LADDER_ROOT/results/gh200d7_$1_$2_${c}_p$4/results.jsonl" ] || return 1; done
  return 0
}

FMT='%-5s %-28s %-18s %-4s %-30s %4s %6s %6s  %s\n'
# shellcheck disable=SC2059
printf "$FMT" step piece workload len cells n worst expect status
total=0; n=0; nsub=0
SUBMITTED=()
while IFS='|' read -r kind step piece wl src b cells lim1 worst exp wall extra; do
  [ -z "$kind" ] && continue
  if [ "$kind" = "HELD" ]; then
    # shellcheck disable=SC2059
    printf "$FMT" "$step" "$piece" "$wl" "$b" "$cells" - - - "HELD: $extra"
    continue
  fi
  name="dtai7-${wl}_${b}-p$piece"
  if grep -qxF "$name" <<< "$QUEUED"; then
    # shellcheck disable=SC2059
    printf "$FMT" "$step" "$piece" "$wl" "$b" "$cells" "$lim1" "$worst" "$exp" "already queued, skipped"; continue
  fi
  if done_already "$wl" "$b" "$cells" "$piece"; then
    # shellcheck disable=SC2059
    printf "$FMT" "$step" "$piece" "$wl" "$b" "$cells" "$lim1" "$worst" "$exp" "results exist, skipped"; continue
  fi
  # shellcheck disable=SC2059
  printf "$FMT" "$step" "$piece" "$wl" "$b" "$cells" "$lim1" "$worst" "$exp" "ok, walltime $wall"
  total=$(awk -v t="$total" -v e="$exp" 'BEGIN { print t + e }'); n=$((n + 1))
  if [ "$GO" = "1" ]; then
    if ! jid=$(cd "$HERE" && PIECE="$piece" WL="$wl" SRC="$src" B="$b" CELLS="$cells" LIM1="$lim1" \
          LADDER_D7="$D7" LADDER_ROUTER="$ROUTER" LADDER_DRAFTERS="$DRAFTERS" \
          env -u DEEPSEEK_API_KEY sbatch --parsable --partition="$PART" --account="$ACCOUNT" \
            --nodes=1 --gpus-per-node=1 --cpus-per-task=16 --mem=64g \
            --time="$wall" --job-name="$name" \
            --output="$LADDER_ROOT/logs/dtai7-$piece-%j.out" --export=ALL dtai7_job.sh); then
      echo "sbatch refused $piece; stopping. Submitted before it:" >&2
      for s in "${SUBMITTED[@]:-}"; do echo "  $s" >&2; done
      exit 1
    fi
    SUBMITTED+=("$jid $piece"); nsub=$((nsub + 1))
    sleep "${PACE:-0.5}"
  fi
done <<< "$PLAN"
echo
echo "$n pieces, about $(awk -v t="$total" 'BEGIN { printf "%d h %d min", t / 60, t % 60 }') of GPU time expected (planning estimate; dtai3's floor was 2.5 GPU-minutes per arm run)."
if [ "$GO" = "1" ]; then
  echo "submitted $nsub:"; for s in "${SUBMITTED[@]:-}"; do echo "  $s"; done
  echo "logs: $LADDER_ROOT/logs/dtai7-<piece>-<job>.out   results: $LADDER_ROOT/results/gh200d7_*"
else
  echo "plan only. Add GO=1 to submit."
fi
