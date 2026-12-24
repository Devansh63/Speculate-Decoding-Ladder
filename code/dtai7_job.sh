#!/bin/bash
# One piece of the dtai7 job set on one GH200: a few cells of one workload
# file, back to back. Submit with submit_dtai7.sh, never with a bare sbatch:
# the account, partition, memory, walltime and log path come from there, and
# so do the piece's settings. A new file next to dtai3_job.sh and
# dtai4_job.sh, which are unchanged (RULES section 6). The plan, the cells and
# the reasons are in notes/2026-12-24-dtai7-plan.md and code/dtai7_plan.py.
#
# Settings (environment, set by submit_dtai7.sh):
#   PIECE   a tag, letters and digits, unique per piece (directory suffix)
#   WL B    the workload and bucket: <data root>/<WL>/<B>.jsonl
#   SRC     d7      data root $LADDER_D7 (default $LADDER_ROOT/data/dtai7,
#                   build_dtai7_workloads.py)
#           router  data root $LADDER_ROUTER (default $LADDER_ROOT/data/router,
#                   dtai3's files)
#   CELLS   cells to run, in order (dtai7_plan.py lists them):
#             l      batch 1: off arm, the target's top-5 log-probabilities
#             t      batch 1: off arm, timing
#             a      batch 1: n-gram k 7 and DFlash k 7, per-step acceptance
#             d      batch 1: DFlash k 7, per-step acceptance
#             w<W>   batch 1: DFlash k 7 with a W-token drafter window
#             c<B>o c<B>n c<B>d c<B>w   B requests in flight, 256 tokens, one
#                    arm: off, n-gram k 7, DFlash k 7, DFlash k 7 window 3072
#             v<B>   B requests in flight, full answers: off, n-gram k 7,
#                    DFlash k 7
#             s<T>   batch 1, temperature T/10: off, n-gram k 7, DFlash k 7
#   LIM1    prompts in a batch-1 cell (default 50, never more than the file
#           holds less two for the warm-up)
#
# A cell's arms with per-step acceptance (PERREQ=detailed) and its off arm
# run as separate calls of dtai7_cell.sh into one directory, because vLLM
# 0.33.0 refuses per-request acceptance without a drafter. A rerun of a piece
# skips each call whose rows are already there.
#
# Every cell: harness v5d, chat format (the target's own template, thinking
# off), natural stopping at the end of the turn, max model length 40960.
# Results: $LADDER_ROOT/results/gh200d7_<WL>_<B>_<cell>_p<PIECE>, one directory
# per cell and piece, with setup.jsonl saying what the cell ran on.
#
# Written 24 Dec 2026. Tested offline only (test_dtai7.sh, stub engine).

set -uo pipefail

for v in PIECE WL B CELLS SRC; do
  [ -n "${!v:-}" ] || { echo "ABORT: $v is not set. Submit with submit_dtai7.sh."; exit 1; }
done
[[ "$PIECE" =~ ^[A-Za-z0-9]+$ ]] || { echo "ABORT: PIECE='$PIECE': letters and digits only."; exit 1; }
[[ "$B" =~ ^(nat|mix|[1-9][0-9]*K)$ ]] || { echo "ABORT: B='$B'."; exit 1; }
for v in LADDER_ROOT LADDER_VENV LADDER_HF LADDER_CACHE LADDER_CAPS LADDER_MRV2; do
  [ -n "${!v:-}" ] || { echo "ABORT: $v is not set. PROJ=<code> ACCOUNT=<name> source deltaai_env.sh"; exit 1; }
done
[ "$LADDER_MRV2" = "1" ] || { echo "ABORT: LADDER_MRV2=$LADDER_MRV2; these jobs are for Model Runner V2."; exit 1; }
[ "$LADDER_CAPS" = "90" ] || { echo "ABORT: LADDER_CAPS=$LADDER_CAPS; on DeltaAI it is 90."; exit 1; }
if [ "$(uname -m)" != "aarch64" ] && [ "${LADDER_TEST_HOST:-0}" != "1" ]; then
  echo "ABORT: this node is $(uname -m); the dtai7 jobs run on DeltaAI's GH200 nodes."; exit 1
fi
case "$SRC" in
  d7) DATA=${LADDER_D7:-$LADDER_ROOT/data/dtai7} ;;
  router) DATA=${LADDER_ROUTER:-$LADDER_ROOT/data/router} ;;
  *) echo "ABORT: SRC='$SRC' (d7 or router)."; exit 1 ;;
esac
RES=${LADDER_RESULTS:-$LADDER_ROOT/results}
DRAFTERS=${LADDER_DRAFTERS:-$LADDER_ROOT/drafters}
for v in LADDER_ROOT LADDER_VENV LADDER_HF LADDER_CACHE DATA RES DRAFTERS; do
  case "${!v}" in /projects/*) echo "ABORT: $v=${!v} is under /projects; a ghx4 job may not see it."; exit 1 ;; esac
done
[ -f "$LADDER_VENV/ladder_modules" ] || { echo "ABORT: no $LADDER_VENV/ladder_modules."; exit 1; }

HERE=${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")" && pwd)}
CELLSH=${LADDER_CELL:-$HERE/dtai7_cell.sh}
RUN=${LADDER_RUN:-$HERE/run_benchmark.v5d.py}
WINDOW_PY=$HERE/make_dflash_window.py
[ -f "$CELLSH" ] || { echo "ABORT: no $CELLSH. Submit from the repository's code/ directory."; exit 1; }
grep -q 'HARNESS_VERSION = "v5d' "$RUN" 2>/dev/null || { echo "ABORT: $RUN is not harness v5d."; exit 1; }
export LADDER_RUN=$RUN
JOB=${SLURM_JOB_ID:-nojob}

F=$DATA/$WL/$B.jsonl
[ -s "$F" ] || { echo "ABORT: no workload $F."; exit 1; }
ROWS=$(grep -c . "$F")
FSHA=$(sha256sum "$F" | cut -c1-16)
cap () { local w=$1; [ "$w" -gt $((ROWS - 2)) ] && w=$((ROWS - 2)); echo "$w"; }
LIM1=$(cap "${LIM1:-50}")
[ "$LIM1" -ge 1 ] || { echo "ABORT: $F holds $ROWS rows; a cell needs at least 3."; exit 1; }
climit () { local n=$((2 * $1)); [ "$n" -lt 8 ] && n=8; cap "$n"; }   # cost cells: two waves, at least 8
vlimit () { cap $((4 * $1)); }                                          # validation cells: four waves

mkdir -p "$LADDER_CACHE" || { echo "ABORT: cannot create $LADDER_CACHE"; exit 1; }
cache_files () { find "$LADDER_CACHE" -type f 2>/dev/null | wc -l | tr -d ' '; }
FILES_BEFORE=$(cache_files)

echo "dtai7 piece $PIECE   workload $WL ($SRC)   bucket $B   cells '$CELLS'   job $JOB   host $(hostname)   $(date)"
echo "file $F: $ROWS rows (sha256 $FSHA...); batch-1 cells measure $LIM1"
echo "compile cache: $LADDER_CACHE ($FILES_BEFORE files before the first arm)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null || true

GPULOG=$LADDER_ROOT/logs/dtai7-$PIECE-$JOB-gpu.csv
mkdir -p "$LADDER_ROOT/logs"
GPUPID=""
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,power.draw,temperature.gpu,utilization.gpu,memory.used \
    --format=csv -l 5 > "$GPULOG" 2>&1 &
  GPUPID=$!
fi
trap '[ -n "$GPUPID" ] && kill "$GPUPID" 2>/dev/null' EXIT

setup_row () {  # $1 results directory, $2 cell, $3 draft path ("" for the default head)
  mkdir -p "$1"
  printf '{"jobset":"dtai7","piece":"%s","cell":"%s","workload":"%s","src":"%s","bucket":"%s","job":"%s","host":"%s","user":"%s","time":"%s","dataset":"%s","dataset_sha256_16":"%s","rows":%s,"lim1":%s,"draft":"%s","cache_path":"%s","cache_files_before":%s}\n' \
    "$PIECE" "$2" "$WL" "$SRC" "$B" "$JOB" "$(hostname)" "${USER:-$(id -un)}" "$(date +%Y-%m-%dT%H:%M:%S)" \
    "$F" "$FSHA" "$ROWS" "$LIM1" "$3" "$LADDER_CACHE" "$FILES_BEFORE" >> "$1/setup.jsonl"
}

STATUS=(); FAILED=0
have_rows () { local n; n=$(grep -c . "$1/results.jsonl" 2>/dev/null) || n=0; echo "${n:-0}"; }
count_words () { echo $#; }
group_want () {  # rows one call of dtai7_cell.sh adds: the off arm unless skipped, and one per k
  local skip=0 kn=7 kd=7 kv
  while IFS= read -r kv; do
    case "$kv" in
      SKIP_OFF=1) skip=1 ;;
      K_NGRAM_GPU=*) kn=${kv#K_NGRAM_GPU=} ;;
      K_DFLASH=*) kd=${kv#K_DFLASH=} ;;
    esac
  done <<< "$1"
  # shellcheck disable=SC2086
  echo $(( (skip == 1 ? 0 : 1) + $(count_words $kn) + $(count_words $kd) ))
}

# Every window copy used in this piece is checked once, against the installed
# vLLM, before its first cell: a few seconds, so a wrong copy never costs a
# GPU run.
VERIFIED=" "
window_ok () {  # $1 window size
  case "$VERIFIED" in *" $1 "*) return 0 ;; esac
  local d="$DRAFTERS/Qwen3-8B-DFlash-b16-swa$1"
  echo "checking the drafter window copy $d against the installed vLLM"
  if "$LADDER_VENV/bin/python3" "$WINDOW_PY" --verify "$d" --window "$1"; then
    VERIFIED="$VERIFIED$1 "; return 0
  fi
  echo "ABORT (cell): the window copy $d did not verify; make it on a login node with make_dflash_window.py"
  return 1
}

# cell NAME DRAFT GROUP [-- GROUP ...]: each GROUP is KEY=VALUE settings for one
# call of dtai7_cell.sh, all into one results directory. A group whose rows
# are already there (a rerun after a timeout) is skipped.
cell () {
  local name=$1 draft=$2; shift 2
  local out="$RES/gh200d7_${WL}_${B}_${name}_p$PIECE"
  echo "==================== cell $name  $(date +%H:%M:%S)"
  local groups=() g=""
  for x in "$@"; do
    if [ "$x" = "--" ]; then groups+=("$g"); g=""; else g="$g$x"$'\n'; fi
  done
  groups+=("$g")
  local have want=0 rc=0 first=1 n
  have=$(have_rows "$out")
  for g in "${groups[@]}"; do
    n=$(group_want "$g")
    want=$((want + n))
    if [ "$have" -ge "$want" ]; then
      echo "cell $name: rows for this call already there ($have of $want so far); skipped"
      continue
    fi
    [ "$first" = "1" ] && { setup_row "$out" "$name" "$draft"; first=0; }
    (
      unset CONC LIMIT PC PERREQ MAXTOK MAXLEN PFORMAT THINK PSTYLE SKIP_OFF K_NGRAM_GPU K_DFLASH LOGPROBS SAMPLE_T
      export BUCKET="$B" LADDER_DATA="$DATA/$WL" LADDER_OUT="$out"
      if [ -n "$draft" ]; then export LADDER_DRAFT="$draft"; else unset LADDER_DRAFT; fi
      while IFS= read -r kv; do [ -n "$kv" ] && export "$kv"; done <<< "$g"
      bash "$CELLSH"
    )
    [ $? -eq 0 ] || rc=1
  done
  STATUS+=("cell $name exit=$rc  -> gh200d7_${WL}_${B}_${name}_p$PIECE")
  [ "$rc" -eq 0 ] || FAILED=$((FAILED + 1))
}

ACC="SKIP_OFF=1 PERREQ=detailed"
for c in $CELLS; do
  case "$c" in
    l) cell l "" CONC=1 LIMIT="$LIM1" LOGPROBS=5 K_NGRAM_GPU= K_DFLASH= ;;
    t) cell t "" CONC=1 LIMIT="$LIM1" K_NGRAM_GPU= K_DFLASH= ;;
    a) cell a "" CONC=1 LIMIT="$LIM1" $ACC K_NGRAM_GPU=7 K_DFLASH=7 ;;
    d) cell d "" CONC=1 LIMIT="$LIM1" $ACC K_NGRAM_GPU= K_DFLASH=7 ;;
    w[0-9]*)
      W=${c#w}
      case "$W" in *[!0-9]*) echo "unknown cell $c"; STATUS+=("cell $c unknown"); FAILED=$((FAILED + 1)); continue ;; esac
      if ! window_ok "$W"; then STATUS+=("cell $c: window copy not verified"); FAILED=$((FAILED + 1)); continue; fi
      cell "$c" "$DRAFTERS/Qwen3-8B-DFlash-b16-swa$W" CONC=1 LIMIT="$LIM1" $ACC K_NGRAM_GPU= K_DFLASH=7 ;;
    c[0-9]*[ondw])
      n=${c#c}; arm=${n: -1}; n=${n%?}
      case "$n" in *[!0-9]*|"") echo "unknown cell $c"; STATUS+=("cell $c unknown"); FAILED=$((FAILED + 1)); continue ;; esac
      L=$(climit "$n")
      case "$arm" in
        o) cell "$c" "" CONC="$n" LIMIT="$L" MAXTOK=256 K_NGRAM_GPU= K_DFLASH= ;;
        n) cell "$c" "" CONC="$n" LIMIT="$L" MAXTOK=256 $ACC K_NGRAM_GPU=7 K_DFLASH= ;;
        d) cell "$c" "" CONC="$n" LIMIT="$L" MAXTOK=256 $ACC K_NGRAM_GPU= K_DFLASH=7 ;;
        w) if ! window_ok 3072; then STATUS+=("cell $c: window copy not verified"); FAILED=$((FAILED + 1)); continue; fi
           cell "$c" "$DRAFTERS/Qwen3-8B-DFlash-b16-swa3072" CONC="$n" LIMIT="$L" MAXTOK=256 $ACC K_NGRAM_GPU= K_DFLASH=7 ;;
      esac ;;
    v[0-9]*)
      n=${c#v}
      case "$n" in *[!0-9]*|"") echo "unknown cell $c"; STATUS+=("cell $c unknown"); FAILED=$((FAILED + 1)); continue ;; esac
      L=$(vlimit "$n")
      cell "$c" "" CONC="$n" LIMIT="$L" K_NGRAM_GPU= K_DFLASH= -- CONC="$n" LIMIT="$L" $ACC K_NGRAM_GPU=7 K_DFLASH=7 ;;
    s[0-9]*)
      t=${c#s}
      case "$t" in *[!0-9]*|"") echo "unknown cell $c"; STATUS+=("cell $c unknown"); FAILED=$((FAILED + 1)); continue ;; esac
      T=$(awk -v t="$t" 'BEGIN { printf "%g", t / 10 }')
      cell "$c" "" CONC=1 LIMIT="$LIM1" SAMPLE_T="$T" K_NGRAM_GPU= K_DFLASH= -- CONC=1 LIMIT="$LIM1" SAMPLE_T="$T" $ACC K_NGRAM_GPU=7 K_DFLASH=7 ;;
    *) echo "unknown cell $c"; STATUS+=("cell $c unknown"); FAILED=$((FAILED + 1)) ;;
  esac
done

echo
echo "==================== dtai7 piece $PIECE summary  $(date)"
for s in "${STATUS[@]}"; do echo "  $s"; done
echo "compile cache: $(cache_files) files after the last arm (was $FILES_BEFORE)"
echo "gpu log: $GPULOG"
[ "$FAILED" -eq 0 ] || { echo "INCOMPLETE: $FAILED cell(s) failed. Read the cell logs above."; exit 1; }
echo "done."
