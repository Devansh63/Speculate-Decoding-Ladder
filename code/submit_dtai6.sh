#!/bin/bash
# Submit the combined-drafter forced-mode test (dtai6), one Slurm job per
# workload. Prints the plan and submits nothing unless GO=1. New file; no
# other submit script and no queued job is touched: job names start dtai6-,
# logs are dtai6-<piece>-<job>.out, results are gh200d6_*.
#
#   cd $LADDER_ROOT/repo/code
#   PROJ=<code> ACCOUNT=<name> source deltaai_env.sh
#   bash submit_dtai6.sh            # the plan
#   bash submit_dtai6.sh GO=1       # submit
#
# Knobs (KEY=VALUE arguments or environment):
#   ONLY SKIP   piece tags to keep or leave out
#   ARMS        default "off ng pass cdf cng router" (see dtai6_job.sh)
#   LIM1        prompts per arm, default 30
#   TAU         the rule's threshold, default 2.75
#   WALL        walltime, default 00:30:00
#   GO PART     1 to submit; partition, default ghx4
#
# Pieces: one workload where n-gram wins at batch 1 and one where DFlash does.
#   fmce8   code edits 8K
#   fmqa2   QA 2K
#
# Time. A dtai3 timing cell took about 130 s for the off arm on code edits 8K
# at 50 prompts (results/gh200r/gh200r_codeedit_8K_t1_pce8ts1/results.jsonl,
# elapsed_s), plus one to two minutes to load the engine. Six arms at 30
# prompts is sized at about 15 minutes, 22 at worst. The in-process engine
# has not been timed; if a piece runs out of time, rerun it: arms that
# finished are skipped.

set -euo pipefail
for kv in "$@"; do
  case "$kv" in *=*) export "${kv%%=*}"="${kv#*=}" ;; *) echo "arguments are KEY=VALUE, got '$kv'" >&2; exit 1 ;; esac
done
HERE=$(cd "$(dirname "$0")" && pwd)
GO=${GO:-0}
PART=${PART:-ghx4}
WALL=${WALL:-00:30:00}
ARMS=${ARMS:-off ng pass cdf cng router}
LIM1=${LIM1:-30}
TAU=${TAU:-2.75}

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
for f in dtai6_job.sh run_benchmark.v5e.py run_combined.py combined_drafter.py; do
  [ -f "$HERE/$f" ] || { echo "missing $HERE/$f (git pull?)" >&2; exit 1; }
done
grep -q 'HARNESS_VERSION = "v5e' "$HERE/run_benchmark.v5e.py" || { echo "run_benchmark.v5e.py is not harness v5e" >&2; exit 1; }
for a in $ARMS; do
  case "$a" in off|ng|df|pass|cdf|cng|router) ;; *) echo "ARMS has '$a'; known: off ng df pass cdf cng router" >&2; exit 1 ;; esac
done
ROUTER=${LADDER_ROUTER:-$LADDER_ROOT/data/router}
mkdir -p "$LADDER_ROOT/logs" "$LADDER_ROOT/results"

QUEUED=$(squeue -u "${USER:-$(id -un)}" -h -o "%j" 2>/dev/null | sort -u || true)
FMT='%-7s %-10s %-4s %-8s  %s\n'
# shellcheck disable=SC2059
printf "$FMT" piece workload len prompts status
n=0; nsub=0
SUBMITTED=()
while read -r piece wl b; do
  [ -z "$piece" ] && continue
  if [ -n "${ONLY:-}" ] && ! grep -qw "$piece" <<< "$ONLY"; then continue; fi
  if [ -n "${SKIP:-}" ] && grep -qw "$piece" <<< "$SKIP"; then continue; fi
  f=$ROUTER/$wl/$b.jsonl
  name="dtai6-${wl}_${b}-p$piece"
  if [ ! -s "$f" ]; then
    # shellcheck disable=SC2059
    printf "$FMT" "$piece" "$wl" "$b" - "HELD: no $f"; continue
  fi
  rows=$(grep -c . "$f"); lim=$LIM1; [ "$lim" -gt $((rows - 2)) ] && lim=$((rows - 2))
  if grep -qxF "$name" <<< "$QUEUED"; then
    # shellcheck disable=SC2059
    printf "$FMT" "$piece" "$wl" "$b" "$lim" "already queued, skipped"; continue
  fi
  # shellcheck disable=SC2059
  printf "$FMT" "$piece" "$wl" "$b" "$lim" "ok, walltime $WALL, arms: $ARMS"
  n=$((n + 1))
  if [ "$GO" = "1" ]; then
    if ! jid=$(cd "$HERE" && PIECE="$piece" WL="$wl" B="$b" ARMS="$ARMS" LIM1="$LIM1" TAU="$TAU" \
          env -u DEEPSEEK_API_KEY sbatch --parsable --partition="$PART" --account="$ACCOUNT" \
            --nodes=1 --gpus-per-node=1 --cpus-per-task=16 --mem=64g \
            --time="$WALL" --job-name="$name" \
            --output="$LADDER_ROOT/logs/dtai6-$piece-%j.out" --export=ALL dtai6_job.sh); then
      echo "sbatch refused $piece; stopping. Submitted before it:" >&2
      for s in "${SUBMITTED[@]:-}"; do echo "  $s" >&2; done
      exit 1
    fi
    SUBMITTED+=("$jid $piece"); nsub=$((nsub + 1))
    sleep "${PACE:-0.5}"
  fi
done <<'EOF'
fmce8 codeedit 8K
fmqa2 qa 2K
EOF
echo
echo "$n pieces, each 1 GPU for up to $WALL; about 15 minutes each expected."
echo "A piece that already has some arms runs only the missing ones."
if [ "$GO" = "1" ]; then
  echo "submitted $nsub:"; for s in "${SUBMITTED[@]:-}"; do echo "  $s"; done
  echo "logs: $LADDER_ROOT/logs/dtai6-<piece>-<job>.out   results: $LADDER_ROOT/results/gh200d6_*"
else
  echo "plan only. Add GO=1 to submit."
fi
