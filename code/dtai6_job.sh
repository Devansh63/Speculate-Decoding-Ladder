#!/bin/bash
# One piece of the combined-drafter forced-mode test (dtai6) on one GH200.
# Submit with submit_dtai6.sh, never with a bare sbatch. New file; nothing
# existing is changed (RULES section 6). Notes:
# notes/2026-12-04-combined-drafter-source-check.md, code/combined_drafter.py.
#
# What a piece runs: one workload file, batch 1, chat format, the settings of
# a dtai3 timing cell (harness v5e, 1024 new tokens, natural stopping), each
# arm in its own process. EVERY arm runs with the engine in this process
# (VLLM_ENABLE_V1_MULTIPROCESSING=0), because the combined drafter can only
# run that way and its baselines must match. The dtai3 cells used the
# background-process engine and are not the baseline here.
#
#   arm     engine                               what it is for
#   off     stock, no drafter                    plain decoding; output reference
#   ng      stock n-gram k 7                     n-gram alone
#   pass    launcher, mode passthrough           DFlash k 7 alone, through the launcher
#   cdf     launcher, mode dflash                DFlash drafts, n-gram scan beside it
#   cng     launcher, mode ngram                 n-gram drafts, DFlash stores context
#   router  launcher, mode router, tau $TAU      the threshold rule
#   df      stock DFlash k 7 (not in the default list)   checks pass against stock
#
# Read together (code/dtai6_check.py does it):
#   cng against ng      the cost of keeping DFlash warm (the sync fraction)
#   cdf against pass    the cost of the n-gram scan and its scoring
#   every arm against off   the output must be the same tokens
#   router against pass     the saving, if the first three look sane
#
# Settings (environment, set by submit_dtai6.sh):
#   PIECE   a tag, letters and digits (directory suffix)
#   WL B    workload and bucket, as dtai3: $LADDER_ROUTER/<WL>/<B>.jsonl
#   ARMS    default "off ng pass cdf cng router"
#   LIM1    prompts read (default 30)
#   MAXTOK  new tokens (default 1024, as dtai3)
#   TAU     the rule's threshold (default 2.75: router_live_v2/LIVE_MEASURE_CHECK.md)
#
# Results, one directory per engine so that run ids cannot collide:
#   $LADDER_ROOT/results/gh200d6_<WL>_<B>_inproc_p<PIECE>            off, ng, df
#   $LADDER_ROOT/results/gh200d6_<WL>_<B>_combined_<mode>_p<PIECE>   pass, cdf, cng, router
#
# Written 4 Dec 2026. Tested offline only (test_dtai6.sh, stub engine). The
# combined drafter itself has never run on a GPU: an arm that fails here is a
# finding, and the arms before it still stand.

set -uo pipefail

for v in PIECE WL B; do
  [ -n "${!v:-}" ] || { echo "ABORT: $v is not set. Submit with submit_dtai6.sh."; exit 1; }
done
[[ "$PIECE" =~ ^[A-Za-z0-9]+$ ]] || { echo "ABORT: PIECE='$PIECE': letters and digits only."; exit 1; }
for v in LADDER_ROOT LADDER_VENV LADDER_HF LADDER_CACHE LADDER_CAPS LADDER_MRV2; do
  [ -n "${!v:-}" ] || { echo "ABORT: $v is not set. PROJ=<code> ACCOUNT=<name> source deltaai_env.sh"; exit 1; }
done
[ "$LADDER_MRV2" = "1" ] || { echo "ABORT: LADDER_MRV2=$LADDER_MRV2; these jobs are for Model Runner V2."; exit 1; }
[ "$LADDER_CAPS" = "90" ] || { echo "ABORT: LADDER_CAPS=$LADDER_CAPS; on DeltaAI it is 90."; exit 1; }
if [ "$(uname -m)" != "aarch64" ] && [ "${LADDER_TEST_HOST:-0}" != "1" ]; then
  echo "ABORT: this node is $(uname -m); the dtai6 jobs run on DeltaAI's GH200 nodes."; exit 1
fi
ROUTER=${LADDER_ROUTER:-$LADDER_ROOT/data/router}
RES=${LADDER_RESULTS:-$LADDER_ROOT/results}
for v in LADDER_ROOT LADDER_VENV LADDER_HF ROUTER RES; do
  case "${!v}" in /projects/*) echo "ABORT: $v=${!v} is under /projects; a ghx4 job may not see it."; exit 1 ;; esac
done
[ -f "$LADDER_VENV/ladder_modules" ] || { echo "ABORT: no $LADDER_VENV/ladder_modules."; exit 1; }

HERE=${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")" && pwd)}
RUN=${LADDER_RUN:-$HERE/run_benchmark.v5e.py}
grep -q 'HARNESS_VERSION = "v5e' "$RUN" 2>/dev/null || { echo "ABORT: $RUN is not harness v5e."; exit 1; }
for f in run_combined.py combined_drafter.py; do
  [ -f "$HERE/$f" ] || { echo "ABORT: no $HERE/$f (git pull?)."; exit 1; }
done
JOB=${SLURM_JOB_ID:-nojob}
F=$ROUTER/$WL/$B.jsonl
[ -s "$F" ] || { echo "ABORT: no workload $F."; exit 1; }
ROWS=$(grep -c . "$F")
LIM1=${LIM1:-30}
[ "$LIM1" -gt $((ROWS - 2)) ] && LIM1=$((ROWS - 2))
MAXTOK=${MAXTOK:-1024}
TAU=${TAU:-2.75}
ARMS=${ARMS:-off ng pass cdf cng router}
for a in $ARMS; do
  case "$a" in off|ng|df|pass|cdf|cng|router) ;; *) echo "ABORT: ARMS has '$a'; known: off ng df pass cdf cng router."; exit 1 ;; esac
done

OUT_S=$RES/gh200d6_${WL}_${B}_inproc_p$PIECE
out_c () { echo "$RES/gh200d6_${WL}_${B}_combined_${1}_p$PIECE"; }

echo "dtai6 piece $PIECE   workload $WL   bucket $B   arms '$ARMS'   job $JOB   host $(hostname)   $(date)"
echo "file $F: $ROWS rows; reads $LIM1 prompts; max new tokens $MAXTOK; rule threshold $TAU"
echo "COMPILE CACHE: in place, $LADDER_CACHE ($(find "$LADDER_CACHE" -type f 2>/dev/null | wc -l | tr -d ' ') files)"
echo "harness: $RUN   engine in-process for every arm"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null || true

while IFS= read -r M; do [ -n "$M" ] && module load "$M"; done < "$LADDER_VENV/ladder_modules"
[ -x "$LADDER_VENV/bin/python3" ] || { echo "ABORT: no usable virtualenv at $LADDER_VENV"; exit 1; }
source "$LADDER_VENV/bin/activate"
export VLLM_USE_V2_MODEL_RUNNER=1 VLLM_CACHE_ROOT=$LADDER_CACHE VLLM_ENABLE_V1_MULTIPROCESSING=0
MODEL=${LADDER_MODEL:-$LADDER_HF/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218}
DRAFT=${LADDER_DRAFT:-$LADDER_HF/models--z-lab--Qwen3-8B-DFlash-b16/snapshots/9b41424b7109f9c5413454f481b09a82b85333f4}
CAP=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d ' .')
[ "$CAP" = "$LADDER_CAPS" ] || { echo "ABORT: compute capability $CAP, expected $LADDER_CAPS (GH200)."; exit 1; }
mkdir -p "$LADDER_CACHE" "$LADDER_ROOT/logs"

COMMON=(--dataset "$F" --model "$MODEL" --bucket "$B" --limit "$LIM1" --max-tokens "$MAXTOK" --seed 1234
        --max-num-seqs 1 --prompt-format chat --prompt-style context --max-model-len 40960 --thinking off)
rows_in () { grep -c "\"rung\": \"$2\"" "$1/results.jsonl" 2>/dev/null || true; }

RAN=0; FAILED=0; SKIPPED=0; STATUS=()
note () {  # $1 arm, $2 exit code, $3 outdir, $4 rung, $5 rows before
  local after; after=$(rows_in "$3" "$4")
  if [ "$2" -ne 0 ] || [ "${after:-0}" -le "${5:-0}" ]; then
    FAILED=$((FAILED + 1)); STATUS+=("FAILED  $1  exit=$2  rows ${5:-0} -> ${after:-0}  $3")
  else
    STATUS+=("ok      $1  $3")
  fi
}
stock () {  # $1 arm, $2 rung, $3 k, then extra args
  local arm=$1 rung=$2 k=$3; shift 3
  local before; before=$(rows_in "$OUT_S" "$rung")
  if [ "${before:-0}" -ge 1 ]; then SKIPPED=$((SKIPPED + 1)); STATUS+=("have    $arm  $OUT_S"); return; fi
  echo "### arm $arm: stock rung=$rung k=$k  $(date +%H:%M:%S)"
  RAN=$((RAN + 1)); mkdir -p "$OUT_S"
  python3 "$RUN" "${COMMON[@]}" --rung "$rung" --k "$k" --outdir "$OUT_S" "$@"
  note "$arm" $? "$OUT_S" "$rung" "$before"
}
combined () {  # $1 arm, $2 mode, then extra launcher args
  local arm=$1 mode=$2; shift 2
  local out; out=$(out_c "$mode")
  local before; before=$(rows_in "$out" dflash)
  if [ "${before:-0}" -ge 1 ]; then SKIPPED=$((SKIPPED + 1)); STATUS+=("have    $arm  $out"); return; fi
  echo "### arm $arm: combined drafter, mode $mode  $(date +%H:%M:%S)"
  RAN=$((RAN + 1)); mkdir -p "$out"
  python3 "$HERE/run_combined.py" --combined-mode "$mode" "$@" "${COMMON[@]}" --rung dflash --k 7 \
    --draft "$DRAFT" --per-request-spec detailed --outdir "$out"
  note "$arm" $? "$out" dflash "$before"
}

for a in $ARMS; do
  case "$a" in
    off)    stock off off 0 ;;
    ng)     stock ng ngram_gpu 7 --per-request-spec detailed ;;
    df)     stock df dflash 7 --per-request-spec detailed --draft "$DRAFT" ;;
    pass)   combined pass passthrough ;;
    cdf)    combined cdf dflash ;;
    cng)    combined cng ngram ;;
    router) combined router router --combined-tau "$TAU" ;;
  esac
done
date
echo "arms run: $RAN   failed: $FAILED   already there: $SKIPPED"
for s in "${STATUS[@]:-}"; do echo "  $s"; done
echo "read it with:  python3 $HERE/dtai6_check.py --results $RES --wl $WL --b $B --piece $PIECE"
if [ "$FAILED" -ne 0 ]; then
  echo "INCOMPLETE: $FAILED arm(s) failed. The arms marked ok still stand; read the log for the others."; exit 1
fi
echo "done."
