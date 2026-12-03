#!/bin/bash
# One piece of the dtai4 job set on one GH200: the last GPU runs before the
# 8 Dec report (notes/2026-12-03-plan-to-dec8.md, notes/2026-12-03-dtai4-jobs.md).
# Submit with submit_dtai4.sh, never with a bare sbatch. A new file next to
# dtai3_job.sh, which is unchanged (RULES section 6).
#
# Settings (environment, set by submit_dtai4.sh):
#   PIECE   a tag, letters and digits, unique per piece (directory suffix)
#   WL B    the workload and bucket, as in dtai3 ($LADDER_ROUTER/<WL>/<B>.jsonl)
#   CELLS   cells to run, in order, from:
#             kc      batch 1, chat format: off and DFlash k 15, the two arms
#                     of a dtai3 t cell (same harness, same settings), to see
#                     whether k 15 writes greedy's tokens in this setup
#             kr      batch 1, RAW format, 256 tokens, ignore-eos: off and
#                     DFlash k 15 exactly as the 18 Nov repeat cells ran them
#                     (gh200v2_t<WL>_<B>_p*rep, harness v5c settings; v5d in raw
#                     mode reproduces v5c). The positive control: those cells
#                     had k 15 equal to greedy on every prompt. Reads
#                     $LADDER_TASKS/<WL>/longbench_v2_<B>.jsonl. A kr piece
#                     holds kr cells only.
#             c<N>n   concurrency N: off, n-gram k 5 and 11
#             c<N>d   concurrency N: DFlash k 4, 7, 15
#                     (dtai3's load cells, plus n-gram k 11)
#             a15     batch 1: DFlash k 15 with per-request acceptance
#             t15     batch 1: DFlash k 15, timing only
#   CACHE_FROM   which torch compile cache the engine uses (VLLM_CACHE_ROOT):
#             asis          $LADDER_CACHE as it is (default)
#             fresh         a new, empty directory made for this job
#             copy:<path>   a copy of <path> made for this job, so a teammate's
#                           cache is read but never written
#   CACHE_LABEL  a short name for that choice (own, sahil, devansh, fresh),
#                written into every cell's setup.jsonl
#   LIM1    prompts in a batch-1 cell (default 50, 25 at 32K)
#
# The job prints which cache it used and what was in it, and writes the same
# to setup.jsonl in each results directory, so a result can never be read
# without knowing its cache. Results:
#   $LADDER_ROOT/results/gh200d4_<WL>_<B>_<cell>_p<PIECE>
#
# Written 3 Dec 2026. Tested offline only (test_dtai4.sh, stub engine).

set -uo pipefail

for v in PIECE WL B CELLS; do
  [ -n "${!v:-}" ] || { echo "ABORT: $v is not set. Submit with submit_dtai4.sh."; exit 1; }
done
[[ "$PIECE" =~ ^[A-Za-z0-9]+$ ]] || { echo "ABORT: PIECE='$PIECE': letters and digits only."; exit 1; }
for v in LADDER_ROOT LADDER_VENV LADDER_HF LADDER_CACHE LADDER_CAPS LADDER_MRV2; do
  [ -n "${!v:-}" ] || { echo "ABORT: $v is not set. PROJ=<code> ACCOUNT=<name> source deltaai_env.sh"; exit 1; }
done
[ "$LADDER_MRV2" = "1" ] || { echo "ABORT: LADDER_MRV2=$LADDER_MRV2; these jobs are for Model Runner V2."; exit 1; }
[ "$LADDER_CAPS" = "90" ] || { echo "ABORT: LADDER_CAPS=$LADDER_CAPS; on DeltaAI it is 90."; exit 1; }
if [ "$(uname -m)" != "aarch64" ] && [ "${LADDER_TEST_HOST:-0}" != "1" ]; then
  echo "ABORT: this node is $(uname -m); the dtai4 jobs run on DeltaAI's GH200 nodes."; exit 1
fi
ROUTER=${LADDER_ROUTER:-$LADDER_ROOT/data/router}
TASKS=${LADDER_TASKS:-$LADDER_ROOT/data/tasks}
RES=${LADDER_RESULTS:-$LADDER_ROOT/results}
for v in LADDER_ROOT LADDER_VENV LADDER_HF ROUTER TASKS RES; do
  case "${!v}" in /projects/*) echo "ABORT: $v=${!v} is under /projects; a ghx4 job may not see it."; exit 1 ;; esac
done
[ -f "$LADDER_VENV/ladder_modules" ] || { echo "ABORT: no $LADDER_VENV/ladder_modules."; exit 1; }

HERE=${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")" && pwd)}
CELLSH=${LADDER_CELL:-$HERE/router_cell.sh}
RUN=${LADDER_RUN:-$HERE/run_benchmark.v5d.py}
[ -f "$CELLSH" ] || { echo "ABORT: no $CELLSH. Submit from the repository's code/ directory."; exit 1; }
grep -q 'HARNESS_VERSION = "v5d' "$RUN" 2>/dev/null || { echo "ABORT: $RUN is not harness v5d."; exit 1; }
JOB=${SLURM_JOB_ID:-nojob}

# A kr piece reads the task-type file the repeat cells read; every other piece
# reads the router file. One piece, one file.
RAW=0
case " $CELLS " in *" kr "*) RAW=1 ;; esac
if [ "$RAW" = "1" ]; then
  [ "$CELLS" = "kr" ] || { echo "ABORT: a kr piece holds the kr cell only (CELLS='$CELLS')."; exit 1; }
  F=$TASKS/$WL/longbench_v2_$B.jsonl
else
  F=$ROUTER/$WL/$B.jsonl
fi
[ -s "$F" ] || { echo "ABORT: no workload $F."; exit 1; }
ROWS=$(grep -c . "$F")

cap () { local w=$1; [ "$w" -gt $((ROWS - 2)) ] && w=$((ROWS - 2)); echo "$w"; }
case "$B" in 32K) D1=25 ;; *) D1=50 ;; esac
case "$B" in 2K|8K) DL=128 ;; 32K) DL=48 ;; *) DL=64 ;; esac
LIM1=$(cap "${LIM1:-$D1}")
LIML=$(cap "${LIML:-$DL}")
# As dtai3: workloads whose rows share a document run with prefix caching off.
case "$WL" in ragquote|synth) PCW=off ;; *) PCW="" ;; esac

# ---- the compile cache. Chosen here, before any arm, and printed.
CACHE_FROM=${CACHE_FROM:-asis}
CACHE_LABEL=${CACHE_LABEL:-own}
[[ "$CACHE_LABEL" =~ ^[A-Za-z0-9]+$ ]] || { echo "ABORT: CACHE_LABEL='$CACHE_LABEL': letters and digits only."; exit 1; }
CACHE_SRC=""
case "$CACHE_FROM" in
  asis)
    CACHE_MODE=in-place
    mkdir -p "$LADDER_CACHE" || { echo "ABORT: cannot create $LADDER_CACHE"; exit 1; } ;;
  fresh)
    CACHE_MODE=fresh
    LADDER_CACHE=$LADDER_ROOT/cache_trials/fresh-$PIECE-$JOB
    if [ -d "$LADDER_CACHE" ] && [ -n "$(ls -A "$LADDER_CACHE" 2>/dev/null)" ]; then
      echo "ABORT: $LADDER_CACHE exists and is not empty; a fresh cache must start empty."; exit 1
    fi
    mkdir -p "$LADDER_CACHE" || { echo "ABORT: cannot create $LADDER_CACHE"; exit 1; } ;;
  copy:*)
    CACHE_MODE=copy
    CACHE_SRC=${CACHE_FROM#copy:}
    [ -d "$CACHE_SRC" ] && [ -r "$CACHE_SRC" ] || { echo "ABORT: cannot read the cache to copy: $CACHE_SRC"; exit 1; }
    LADDER_CACHE=$LADDER_ROOT/cache_trials/copy-$CACHE_LABEL-$PIECE-$JOB
    if [ -d "$LADDER_CACHE" ] && [ -n "$(ls -A "$LADDER_CACHE" 2>/dev/null)" ]; then
      echo "ABORT: $LADDER_CACHE exists and is not empty."; exit 1
    fi
    mkdir -p "$LADDER_CACHE" || { echo "ABORT: cannot create $LADDER_CACHE"; exit 1; }
    cp -Rp "$CACHE_SRC"/. "$LADDER_CACHE"/ || { echo "ABORT: copying $CACHE_SRC failed; the cache would be partial."; exit 1; } ;;
  *) echo "ABORT: CACHE_FROM='$CACHE_FROM' (asis, fresh or copy:<path>)."; exit 1 ;;
esac
export LADDER_CACHE
AOT=$LADDER_CACHE/torch_compile_cache/torch_aot_compile
cache_files () { find "$LADDER_CACHE" -type f 2>/dev/null | wc -l | tr -d ' '; }
aot_list () { ls "$AOT" 2>/dev/null | cut -c1-12 | tr '\n' ' ' | sed 's/ $//'; }
FILES_BEFORE=$(cache_files); AOT_BEFORE=$(aot_list)
FI_DIR=$HOME/.cache/flashinfer
FI_STATE=absent; [ -d "$FI_DIR" ] && FI_STATE=present

echo "dtai4 piece $PIECE   workload $WL   bucket $B   cells '$CELLS'   job $JOB   host $(hostname)   $(date)"
echo "file $F: $ROWS rows; batch-1 cells measure $LIM1, load cells $LIML"
echo "COMPILE CACHE: label=$CACHE_LABEL mode=$CACHE_MODE path=$LADDER_CACHE${CACHE_SRC:+ copied-from=$CACHE_SRC}"
echo "COMPILE CACHE: $FILES_BEFORE files before the first arm; compiled graphs: ${AOT_BEFORE:-none}"
echo "user ${USER:-$(id -un)}   home $HOME   flashinfer cache under home: $FI_STATE ($FI_DIR)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null || true

GPULOG=$LADDER_ROOT/logs/dtai4-$PIECE-$JOB-gpu.csv
mkdir -p "$LADDER_ROOT/logs"
GPUPID=""
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,power.draw,temperature.gpu,utilization.gpu,memory.used \
    --format=csv -l 5 > "$GPULOG" 2>&1 &
  GPUPID=$!
fi
trap '[ -n "$GPUPID" ] && kill "$GPUPID" 2>/dev/null' EXIT

setup_row () {  # $1 results directory, $2 cell: one line saying what this cell ran on
  mkdir -p "$1"
  printf '{"piece":"%s","cell":"%s","workload":"%s","bucket":"%s","job":"%s","host":"%s","user":"%s","time":"%s","cache_label":"%s","cache_mode":"%s","cache_path":"%s","cache_source":"%s","cache_files_before":%s,"compiled_graphs_before":"%s","flashinfer_home_cache":"%s","dataset":"%s"}\n' \
    "$PIECE" "$2" "$WL" "$B" "$JOB" "$(hostname)" "${USER:-$(id -un)}" "$(date +%Y-%m-%dT%H:%M:%S)" \
    "$CACHE_LABEL" "$CACHE_MODE" "$LADDER_CACHE" "$CACHE_SRC" "$FILES_BEFORE" "$AOT_BEFORE" "$FI_STATE" "$F" \
    >> "$1/setup.jsonl"
}

STATUS=(); FAILED=0
have_rows () { grep -c . "$1/results.jsonl" 2>/dev/null || true; }

cell () {  # $1 cell name, then KEY=VALUE pairs for router_cell.sh (chat format)
  local name=$1; shift
  local out="$RES/gh200d4_${WL}_${B}_${name}_p$PIECE"
  echo "==================== cell $name  $(date +%H:%M:%S)"
  (
    unset CONC LIMIT PC PERREQ MAXTOK MAXLEN PFORMAT THINK PSTYLE SKIP_OFF K_NGRAM_GPU K_DFLASH LADDER_OUT LOGPROBS
    export BUCKET="$B" LADDER_DATA="$ROUTER/$WL" LADDER_OUT="$out"
    [ -n "$PCW" ] && export PC="$PCW"
    for kv in "$@"; do export "$kv"; done
    want=$(( ${SKIP_OFF:-0} == 1 ? 0 : 1 ))
    for k in ${K_NGRAM_GPU-5 11} ${K_DFLASH-7 15}; do want=$((want + 1)); done
    have=$(have_rows "$LADDER_OUT")
    if [ "${have:-0}" -ge "$want" ]; then
      echo "cell $name already has $have of $want rows; skipped"; exit 0
    fi
    setup_row "$LADDER_OUT" "$name"
    bash "$CELLSH"
  )
  local rc=$?
  STATUS+=("cell $name exit=$rc  -> gh200d4_${WL}_${B}_${name}_p$PIECE")
  [ "$rc" -eq 0 ] || FAILED=$((FAILED + 1))
}

raw_cell () {  # kr: the 18 Nov repeat cell's off and DFlash k 15 arms, raw format
  local out="$RES/gh200d4_${WL}_${B}_kr_p$PIECE"
  echo "==================== cell kr  $(date +%H:%M:%S)"
  (
    have=$(have_rows "$out")
    if [ "${have:-0}" -ge 2 ]; then echo "cell kr already has $have of 2 rows; skipped"; exit 0; fi
    while IFS= read -r M; do [ -n "$M" ] && module load "$M"; done < "$LADDER_VENV/ladder_modules"
    [ -x "$LADDER_VENV/bin/python3" ] || { echo "ABORT: no usable virtualenv at $LADDER_VENV"; exit 1; }
    source "$LADDER_VENV/bin/activate"
    export VLLM_USE_V2_MODEL_RUNNER=1 VLLM_CACHE_ROOT=$LADDER_CACHE
    MODEL=${LADDER_MODEL:-$LADDER_HF/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218}
    DRAFT=${LADDER_DRAFT:-$LADDER_HF/models--z-lab--Qwen3-8B-DFlash-b16/snapshots/9b41424b7109f9c5413454f481b09a82b85333f4}
    CAP=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d ' .')
    [ "$CAP" = "$LADDER_CAPS" ] || { echo "ABORT: compute capability $CAP, expected $LADDER_CAPS (GH200)."; exit 1; }
    setup_row "$out" kr
    echo "harness: $RUN (raw format, 256 tokens, ignore-eos, as harness v5c ran the repeat cells)"
    before=$(have_rows "$out"); before=${before:-0}; failed=0
    arm () {  # $1 rung, $2 k, $3 extra
      echo "### arm rung=$1 k=$2 conc=1 bucket=$B  $(date +%H:%M:%S)"
      # shellcheck disable=SC2086
      python3 "$RUN" --dataset "$F" --model "$MODEL" --rung "$1" --k "$2" --bucket "$B" \
        --limit "$LIM1" --max-tokens 256 --seed 1234 --max-num-seqs 1 --outdir "$out" \
        --prompt-style context --ignore-eos $3 || { failed=$((failed + 1)); echo "FAILED rung=$1 k=$2"; }
    }
    arm off 0 ""
    arm dflash 15 "--draft $DRAFT"
    after=$(have_rows "$out"); after=${after:-0}
    echo "arms run: 2   failed: $failed   rows added: $((after - before))"
    if [ "$failed" -ne 0 ] || [ $((after - before)) -ne 2 ]; then
      echo "INCOMPLETE: expected 2 new rows. Read the log before using this cell."; exit 1
    fi
    echo "done."
  )
  local rc=$?
  STATUS+=("cell kr exit=$rc  -> gh200d4_${WL}_${B}_kr_p$PIECE")
  [ "$rc" -eq 0 ] || FAILED=$((FAILED + 1))
}

for c in $CELLS; do
  case "$c" in
    kc)  cell kc  CONC=1 LIMIT="$LIM1" K_NGRAM_GPU= K_DFLASH=15 ;;
    kr)  raw_cell ;;
    a15) cell a15 CONC=1 LIMIT="$LIM1" SKIP_OFF=1 PERREQ=detailed K_NGRAM_GPU= K_DFLASH=15 ;;
    t15) cell t15 CONC=1 LIMIT="$LIM1" SKIP_OFF=1 K_NGRAM_GPU= K_DFLASH=15 ;;
    c[0-9]*)
      n=${c#c}; half=""
      case "$n" in *n) half=n; n=${n%n} ;; *d) half=d; n=${n%d} ;; esac
      case "$n" in *[!0-9]*|"") echo "unknown cell $c"; STATUS+=("cell $c unknown"); FAILED=$((FAILED + 1)); continue ;; esac
      case "$half" in
        n)  cell "$c" CONC="$n" LIMIT="$LIML" "K_NGRAM_GPU=5 11" K_DFLASH= ;;
        d)  cell "$c" CONC="$n" LIMIT="$LIML" SKIP_OFF=1 K_NGRAM_GPU= "K_DFLASH=4 7 15" ;;
        *)  echo "unknown cell $c (load cells come as halves: c${n}n c${n}d)"; STATUS+=("cell $c unknown"); FAILED=$((FAILED + 1)) ;;
      esac ;;
    *) echo "unknown cell $c"; STATUS+=("cell $c unknown"); FAILED=$((FAILED + 1)) ;;
  esac
done

echo
echo "==================== dtai4 piece $PIECE summary  $(date)"
for s in "${STATUS[@]}"; do echo "  $s"; done
echo "COMPILE CACHE: label=$CACHE_LABEL mode=$CACHE_MODE path=$LADDER_CACHE"
echo "COMPILE CACHE: $(cache_files) files after the last arm (was $FILES_BEFORE); compiled graphs: $(aot_list)"
echo "gpu log: $GPULOG"
[ "$FAILED" -eq 0 ] || { echo "INCOMPLETE: $FAILED cell(s) failed. Read the cell logs above."; exit 1; }
echo "done."
