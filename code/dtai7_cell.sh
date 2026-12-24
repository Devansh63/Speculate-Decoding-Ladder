#!/bin/bash
# One cell of the dtai7 job set: the arms of one workload file, one after
# another, each in its own process, into one results directory. A copy of
# router_cell.sh (dtai3 and dtai4 use that file, unchanged; RULES section 6)
# with three differences:
#
#   - BUCKET may be any <n>K label (1K 3K 4K 6K 12K 24K as well as 2K 8K 16K
#     32K), nat or mix: the dtai7 files come in lengths router_cell.sh refuses.
#     The label is only a file name and a row label; the harness reads it as
#     text.
#   - SAMPLE_T: the sampling temperature, passed as --temperature (default 0,
#     greedy, as every earlier cell). A non-zero SAMPLE_T puts _T<t> in run_id,
#     so a sampled row never shares a cell key with a greedy one. (Not TEMP:
#     many systems already set TEMP to a scratch directory.)
#   - default draft lengths are k 7 for both drafters, the pair the router
#     chooses between (router_live_v2, router_live_v3).
#
# Called by dtai7_job.sh inside its own allocation, never with sbatch.
#
# Knobs (environment):
#   BUCKET LIMIT          mandatory
#   CONC                  concurrency (max_num_seqs), default 1
#   PFORMAT THINK         chat|raw, off|on          default chat, off
#   MAXTOK MAXLEN         default 1024, 40960
#   PSTYLE                context|qa                default context
#   PERREQ                none|summary|detailed     default none
#   PC                    on|off (prefix caching)   default: engine default (on)
#   SAMPLE_T              sampling temperature      default 0 (greedy)
#   SKIP_OFF              1 to skip the off arm: vLLM 0.33.0 refuses
#                         per-request acceptance without a drafter, so a
#                         PERREQ cell's off arm can only fail
#   LOGPROBS              N: the off arm alone, with the target's top-N
#                         logprobs per position; needs K_NGRAM_GPU="" K_DFLASH=""
#   K_NGRAM_GPU K_DFLASH  k lists; "" drops the rung   default 7, 7
#   LADDER_DRAFT          the DFlash head (default the pinned snapshot); a
#                         make_dflash_window.py copy for the window cells
#   LADDER_OUT LADDER_DATA LADDER_VENV LADDER_HF LADDER_CACHE   mandatory

set -uo pipefail

BUCKET=${BUCKET:-}
CONC=${CONC:-1}
SEED=1234
MAXTOK=${MAXTOK:-1024}
MAXLEN=${MAXLEN:-40960}
PFORMAT=${PFORMAT:-chat}
THINK=${THINK:-off}
PSTYLE=${PSTYLE:-context}
K_NGRAM_GPU=${K_NGRAM_GPU-7}
K_DFLASH=${K_DFLASH-7}
SAMPLE_T=${SAMPLE_T:-0}

if ! [[ "$BUCKET" =~ ^(nat|mix|[1-9][0-9]*K)$ ]]; then
  echo "ABORT: BUCKET='$BUCKET'. nat, mix or <n>K such as 4K or 24K (case sensitive)."; exit 1
fi
if ! [[ "$SAMPLE_T" =~ ^[0-9]+(\.[0-9]+)?$ ]]; then
  echo "ABORT: SAMPLE_T='$SAMPLE_T' must be a number such as 0 or 0.7."; exit 1
fi
case "$CONC" in *[!0-9]*|""|0) echo "ABORT: CONC='$CONC' must be a positive integer."; exit 1 ;; esac
case "${LIMIT:-}" in *[!0-9]*|""|0) echo "ABORT: LIMIT='${LIMIT:-}' must be a positive integer."; exit 1 ;; esac
case "$PFORMAT" in chat|raw) ;; *) echo "ABORT: PFORMAT='$PFORMAT'"; exit 1 ;; esac
case "$THINK" in off|on) ;; *) echo "ABORT: THINK='$THINK'"; exit 1 ;; esac
for K in $K_DFLASH; do
  [ "$K" -le 15 ] || { echo "ABORT: dflash k=$K. The b16 head drafts at most 15 tokens."; exit 1; }
done
for v in LADDER_OUT LADDER_DATA LADDER_VENV LADDER_HF LADDER_CACHE; do
  [ -n "${!v:-}" ] || { echo "ABORT: $v is not set."; exit 1; }
done

HERE=${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")" && pwd)}
RUN=${LADDER_RUN:-$HERE/run_benchmark.v5d.py}
grep -q 'HARNESS_VERSION = "v5d' "$RUN" 2>/dev/null || { echo "ABORT: $RUN is not harness v5d."; exit 1; }
DATASET=$LADDER_DATA/$BUCKET.jsonl
[ -s "$DATASET" ] || { echo "ABORT: no workload at $DATASET (run build_dtai7_workloads.py or build_router_workloads.py)."; exit 1; }
HAVE=$(grep -c . "$DATASET")
if [ $((LIMIT + 2)) -gt "$HAVE" ]; then
  echo "ABORT: LIMIT=$LIMIT needs $((LIMIT + 2)) rows (two for the warm-up); $DATASET holds $HAVE."
  exit 1
fi

XARGS="--prompt-format $PFORMAT --prompt-style $PSTYLE --max-model-len $MAXLEN"
[ "$SAMPLE_T" != "0" ] && [ "$SAMPLE_T" != "0.0" ] && XARGS="$XARGS --temperature $SAMPLE_T"
[ "$PFORMAT" = "chat" ] && XARGS="$XARGS --thinking $THINK"
[ -n "${PERREQ:-}" ] && [ "$PERREQ" != "none" ] && XARGS="$XARGS --per-request-spec $PERREQ"
if [ -n "${LOGPROBS:-}" ] && [ "$LOGPROBS" != "0" ]; then
  case "$LOGPROBS" in *[!0-9]*) echo "ABORT: LOGPROBS='$LOGPROBS' must be a number."; exit 1 ;; esac
  if [ -n "$K_NGRAM_GPU$K_DFLASH" ] || [ "${SKIP_OFF:-0}" = "1" ]; then
    echo "ABORT: LOGPROBS is an off-arm-only cell: set K_NGRAM_GPU=\"\" K_DFLASH=\"\" and no SKIP_OFF."; exit 1
  fi
  XARGS="$XARGS --logprobs $LOGPROBS"
fi
case "${PC:-}" in
  "") ;;
  on) XARGS="$XARGS --prefix-caching" ;;
  off) XARGS="$XARGS --no-prefix-caching" ;;
  *) echo "ABORT: PC='$PC' must be on or off."; exit 1 ;;
esac

if [ -f "$LADDER_VENV/ladder_modules" ]; then
  while IFS= read -r M; do [ -n "$M" ] && module load "$M"; done < "$LADDER_VENV/ladder_modules"
else
  echo "ABORT: no $LADDER_VENV/ladder_modules (use the venv install_deltaai.sh built)."; exit 1
fi
[ -x "$LADDER_VENV/bin/python3" ] || { echo "ABORT: no usable virtualenv at $LADDER_VENV"; exit 1; }
source "$LADDER_VENV/bin/activate"
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_CACHE_ROOT=$LADDER_CACHE
MODEL=${LADDER_MODEL:-$LADDER_HF/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218}
DRAFT=${LADDER_DRAFT:-$LADDER_HF/models--z-lab--Qwen3-8B-DFlash-b16/snapshots/9b41424b7109f9c5413454f481b09a82b85333f4}
CAP=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d ' .')
[ "$CAP" = "${LADDER_CAPS:-90}" ] || { echo "ABORT: compute capability $CAP, expected ${LADDER_CAPS:-90} (GH200)."; exit 1; }

mkdir -p "$LADDER_OUT" "$VLLM_CACHE_ROOT"
echo "harness: $RUN"
echo "bucket=$BUCKET conc=$CONC limit=$LIMIT maxtok=$MAXTOK maxlen=$MAXLEN format=$PFORMAT thinking=$THINK temperature=$SAMPLE_T"
echo "k_ngram_gpu='$K_NGRAM_GPU' k_dflash='$K_DFLASH' skip_off=${SKIP_OFF:-0} extra='$XARGS'"
echo "dataset=$DATASET ($HAVE rows)"
echo "draft=$DRAFT"
echo "out=$LADDER_OUT"
date

ROWS_BEFORE=0
[ -f "$LADDER_OUT/results.jsonl" ] && ROWS_BEFORE=$(grep -c . "$LADDER_OUT/results.jsonl")
ARMS_RUN=0; ARMS_FAILED=0
run () {  # $1 rung, $2 k, $3 extra args
  ARMS_RUN=$((ARMS_RUN + 1))
  echo "### arm $ARMS_RUN rung=$1 k=$2 conc=$CONC bucket=$BUCKET  $(date +%H:%M:%S)"
  # shellcheck disable=SC2086
  python3 "$RUN" --dataset "$DATASET" --model "$MODEL" --rung "$1" --k "$2" --bucket "$BUCKET" \
    --limit "$LIMIT" --max-tokens "$MAXTOK" --seed "$SEED" --max-num-seqs "$CONC" \
    --outdir "$LADDER_OUT" $3 $XARGS
  if [ $? -ne 0 ]; then
    ARMS_FAILED=$((ARMS_FAILED + 1)); echo "FAILED rung=$1 k=$2 conc=$CONC bucket=$BUCKET"
  fi
}
[ "${SKIP_OFF:-0}" = "1" ] || run off 0 ""
for K in $K_NGRAM_GPU; do run ngram_gpu "$K" ""; done
for K in $K_DFLASH; do run dflash "$K" "--draft $DRAFT"; done
date
ROWS_AFTER=0
[ -f "$LADDER_OUT/results.jsonl" ] && ROWS_AFTER=$(grep -c . "$LADDER_OUT/results.jsonl")
GREW=$((ROWS_AFTER - ROWS_BEFORE))
echo "arms run: $ARMS_RUN   failed: $ARMS_FAILED   rows added: $GREW"
if [ "$ARMS_RUN" -eq 0 ] || [ "$ARMS_FAILED" -ne 0 ] || [ "$GREW" -ne "$ARMS_RUN" ]; then
  echo "INCOMPLETE: expected $ARMS_RUN new rows, found $GREW. Read the log before using this cell."
  exit 1
fi
echo "done."
