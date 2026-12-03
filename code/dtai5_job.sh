#!/bin/bash
# One piece of the DFlash resume test (dtai5) on one GH200. Submit with
# submit_dtai5.sh, never with a bare sbatch. New file; nothing existing is
# changed (RULES section 6). Note: notes/2026-12-04-router-groundwork.md.
#
# What a piece runs: one workload file, batch 1, chat format, three arms one
# after another, each in its own process, into one results directory:
#     off            the check: resumed from a stored prefix, greedy must go on
#                    writing the stored answer
#     n-gram k 5     the control: n-gram keeps no state between steps
#     DFlash k 7     the measurement: DFlash switched on at answer position N
# Every arm sends each prompt once per N as "chat prompt + first N tokens of
# the stored greedy answer" (harness v5e, --resume-answers), generates at most
# 256 more tokens, with prefix caching off so that no request's prefill is a
# cache hit of the same prompt at a smaller N. The two speculative arms record
# per-step acceptance.
#
# Settings (environment, set by submit_dtai5.sh):
#   PIECE   a tag, letters and digits (directory suffix)
#   WL B    workload and bucket, as dtai3: $LADDER_ROUTER/<WL>/<B>.jsonl
#   NS      the prefix lengths, e.g. "32 128 512"
#   LIM1    prompts read (default 50; the stored dtai3 cell measured the same)
#   MAXTOK  tokens generated after the prefix (default 256)
#
# The stored answers are dtai3's off arm for the same file, read from the
# repository this script sits in: results/gh200r/gh200r_<WL>_<B>_t*_p*/.
# Results: $LADDER_ROOT/results/gh200d5_<WL>_<B>_rs_p<PIECE>
#
# Written 4 Dec 2026. Tested offline only (test_dtai5.sh, stub engine).

set -uo pipefail

for v in PIECE WL B NS; do
  [ -n "${!v:-}" ] || { echo "ABORT: $v is not set. Submit with submit_dtai5.sh."; exit 1; }
done
[[ "$PIECE" =~ ^[A-Za-z0-9]+$ ]] || { echo "ABORT: PIECE='$PIECE': letters and digits only."; exit 1; }
for n in $NS; do case "$n" in *[!0-9]*|""|0) echo "ABORT: NS='$NS': positive integers only."; exit 1 ;; esac; done
for v in LADDER_ROOT LADDER_VENV LADDER_HF LADDER_CACHE LADDER_CAPS LADDER_MRV2; do
  [ -n "${!v:-}" ] || { echo "ABORT: $v is not set. PROJ=<code> ACCOUNT=<name> source deltaai_env.sh"; exit 1; }
done
[ "$LADDER_MRV2" = "1" ] || { echo "ABORT: LADDER_MRV2=$LADDER_MRV2; these jobs are for Model Runner V2."; exit 1; }
[ "$LADDER_CAPS" = "90" ] || { echo "ABORT: LADDER_CAPS=$LADDER_CAPS; on DeltaAI it is 90."; exit 1; }
if [ "$(uname -m)" != "aarch64" ] && [ "${LADDER_TEST_HOST:-0}" != "1" ]; then
  echo "ABORT: this node is $(uname -m); the dtai5 jobs run on DeltaAI's GH200 nodes."; exit 1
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
STORED=${LADDER_STORED:-$HERE/../results/gh200r}
JOB=${SLURM_JOB_ID:-nojob}
F=$ROUTER/$WL/$B.jsonl
[ -s "$F" ] || { echo "ABORT: no workload $F."; exit 1; }
ROWS=$(grep -c . "$F")
case "$B" in 32K) D1=25 ;; *) D1=50 ;; esac
LIM1=${LIM1:-$D1}
[ "$LIM1" -gt $((ROWS - 2)) ] && LIM1=$((ROWS - 2))
MAXTOK=${MAXTOK:-256}

# The stored off arm of the dtai3 timing cell for this file: exactly one.
ANS=""; NANS=0
for f in "$STORED"/gh200r_"${WL}"_"${B}"_t_p*/perreq_off_*_chat_j*.json.gz \
         "$STORED"/gh200r_"${WL}"_"${B}"_t0_p*/perreq_off_*_chat_j*.json.gz \
         "$STORED"/gh200r_"${WL}"_"${B}"_t1_p*/perreq_off_*_chat_j*.json.gz; do
  [ -f "$f" ] || continue
  case "$f" in *_psmoke/*) continue ;; esac
  ANS=$f; NANS=$((NANS + 1))
done
[ "$NANS" = "1" ] || { echo "ABORT: expected one stored off-arm file for $WL $B under $STORED, found $NANS (git pull?)."; exit 1; }

OUT=$RES/gh200d5_${WL}_${B}_rs_p$PIECE
NSC=$(echo $NS | tr ' ' ',')
echo "dtai5 piece $PIECE   workload $WL   bucket $B   prefixes '$NS'   job $JOB   host $(hostname)   $(date)"
echo "file $F: $ROWS rows; reads $LIM1 prompts; stored answers: $ANS"
echo "COMPILE CACHE: in place, $LADDER_CACHE ($(find "$LADDER_CACHE" -type f 2>/dev/null | wc -l | tr -d ' ') files)"
echo "harness: $RUN   max new tokens $MAXTOK   prefix caching off"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null || true

have=$(grep -c . "$OUT/results.jsonl" 2>/dev/null || true)
if [ "${have:-0}" -ge 3 ]; then echo "piece already has $have of 3 rows; skipped"; echo "done."; exit 0; fi
if [ "${have:-0}" -gt 0 ]; then
  echo "ABORT: $OUT holds $have of 3 rows from an earlier run. Move it aside and rerun."; exit 1
fi

while IFS= read -r M; do [ -n "$M" ] && module load "$M"; done < "$LADDER_VENV/ladder_modules"
[ -x "$LADDER_VENV/bin/python3" ] || { echo "ABORT: no usable virtualenv at $LADDER_VENV"; exit 1; }
source "$LADDER_VENV/bin/activate"
export VLLM_USE_V2_MODEL_RUNNER=1 VLLM_CACHE_ROOT=$LADDER_CACHE
MODEL=${LADDER_MODEL:-$LADDER_HF/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218}
DRAFT=${LADDER_DRAFT:-$LADDER_HF/models--z-lab--Qwen3-8B-DFlash-b16/snapshots/9b41424b7109f9c5413454f481b09a82b85333f4}
CAP=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d ' .')
[ "$CAP" = "$LADDER_CAPS" ] || { echo "ABORT: compute capability $CAP, expected $LADDER_CAPS (GH200)."; exit 1; }
mkdir -p "$OUT" "$LADDER_CACHE" "$LADDER_ROOT/logs"

FAILED=0
arm () {  # $1 rung, $2 k, $3 extra args
  echo "### arm rung=$1 k=$2 conc=1 bucket=$B resume=$NSC  $(date +%H:%M:%S)"
  # shellcheck disable=SC2086
  python3 "$RUN" --dataset "$F" --model "$MODEL" --rung "$1" --k "$2" --bucket "$B" \
    --limit "$LIM1" --max-tokens "$MAXTOK" --seed 1234 --max-num-seqs 1 --outdir "$OUT" \
    --prompt-format chat --prompt-style context --max-model-len 40960 --thinking off \
    --no-prefix-caching --resume-answers "$ANS" --resume-n "$NSC" $3
  if [ $? -ne 0 ]; then FAILED=$((FAILED + 1)); echo "FAILED rung=$1 k=$2"; fi
}
arm off 0 ""
arm ngram_gpu 5 "--per-request-spec detailed"
arm dflash 7 "--per-request-spec detailed --draft $DRAFT"
date
after=$(grep -c . "$OUT/results.jsonl" 2>/dev/null || true)
echo "arms run: 3   failed: $FAILED   rows: ${after:-0}"
if [ "$FAILED" -ne 0 ] || [ "${after:-0}" -ne 3 ]; then
  echo "INCOMPLETE: expected 3 rows in $OUT. Read the log before using this piece."; exit 1
fi
echo "done."
