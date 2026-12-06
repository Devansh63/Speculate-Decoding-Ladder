#!/bin/bash
# Submit the per-step drafter's first GPU test (dtai6s), one Slurm job per
# workload. Prints the plan and submits nothing unless GO=1. New file; no other
# submit script and no queued job is touched: job names start dtai6s-, logs are
# dtai6s-<piece>-<job>.out. Results are gh200d6_*, shared with dtai6 on purpose
# (see dtai6s_job.sh).
#
#   cd $LADDER_ROOT/repo/code
#   PROJ=<code> ACCOUNT=<name> source deltaai_env.sh
#   bash submit_dtai6s.sh            # the plan
#   bash submit_dtai6s.sh GO=1       # submit
#
# Knobs (KEY=VALUE arguments or environment):
#   ONLY SKIP   piece tags to keep or leave out
#   ARMS        default "off ng pass step step2". If a dtai6 job of the same piece is
#               queued or running under this user, the arms it will write (off
#               ng pass cdf cng router) are left to it and only the rest run
#               here, so the two never write one directory at once.
#   STEP_T      the per-step rule's t, default 1
#   LIM1        prompts per arm, default 30
#   TAU         the window rule's threshold (only if ARMS has router)
#   WALL        walltime, default 00:25:00
#   GO PART     1 to submit; partition, default ghx4
#
# Pieces, as dtai6:
#   fmce8   code edits 8K     (simulated saving of the per-step rule: 37.6%)
#   fmqa2   QA 2K             (simulated: 0.5%)
#
# Time. Five arms at 30 prompts, sized from dtai6's estimate of about 2.5
# minutes an arm: about 13 minutes, 20 at worst. The two step arms alone: about 6.

set -euo pipefail
for kv in "$@"; do
  case "$kv" in *=*) export "${kv%%=*}"="${kv#*=}" ;; *) echo "arguments are KEY=VALUE, got '$kv'" >&2; exit 1 ;; esac
done
HERE=$(cd "$(dirname "$0")" && pwd)
GO=${GO:-0}
PART=${PART:-ghx4}
WALL=${WALL:-00:25:00}
ARMS=${ARMS:-off ng pass step step2}
STEP_T=${STEP_T:-1}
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
for f in dtai6s_job.sh run_benchmark.v5e.py run_combined.py combined_drafter.py run_step.py step_drafter.py; do
  [ -f "$HERE/$f" ] || { echo "missing $HERE/$f (git pull?)" >&2; exit 1; }
done
grep -q 'HARNESS_VERSION = "v5e' "$HERE/run_benchmark.v5e.py" || { echo "run_benchmark.v5e.py is not harness v5e" >&2; exit 1; }
for a in $ARMS; do
  case "$a" in off|ng|df|pass|cdf|cng|router|step|step2) ;; *) echo "ARMS has '$a'; known: off ng df pass cdf cng router step step2" >&2; exit 1 ;; esac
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
  name="dtai6s-${wl}_${b}-p$piece"
  other="dtai6-${wl}_${b}-p$piece"
  if [ ! -s "$f" ]; then
    # shellcheck disable=SC2059
    printf "$FMT" "$piece" "$wl" "$b" - "HELD: no $f"; continue
  fi
  rows=$(grep -c . "$f"); lim=$LIM1; [ "$lim" -gt $((rows - 2)) ] && lim=$((rows - 2))
  if grep -qxF "$name" <<< "$QUEUED"; then
    # shellcheck disable=SC2059
    printf "$FMT" "$piece" "$wl" "$b" "$lim" "already queued, skipped"; continue
  fi
  arms=$ARMS
  if grep -qxF "$other" <<< "$QUEUED"; then
    arms=""
    for a in $ARMS; do
      case "$a" in off|ng|pass|cdf|cng|router) ;; *) arms="$arms $a" ;; esac
    done
    arms=${arms# }
    if [ -z "$arms" ]; then
      # shellcheck disable=SC2059
      printf "$FMT" "$piece" "$wl" "$b" "$lim" "nothing to run: $other is queued and will write every arm asked for"; continue
    fi
    echo "  note: $other is queued or running; its arms are left to it. This job runs: $arms" >&2
  fi
  # shellcheck disable=SC2059
  printf "$FMT" "$piece" "$wl" "$b" "$lim" "ok, walltime $WALL, arms: $arms"
  n=$((n + 1))
  if [ "$GO" = "1" ]; then
    if ! jid=$(cd "$HERE" && PIECE="$piece" WL="$wl" B="$b" ARMS="$arms" LIM1="$LIM1" TAU="$TAU" STEP_T="$STEP_T" \
          env -u DEEPSEEK_API_KEY sbatch --parsable --partition="$PART" --account="$ACCOUNT" \
            --nodes=1 --gpus-per-node=1 --cpus-per-task=16 --mem=64g \
            --time="$WALL" --job-name="$name" \
            --output="$LADDER_ROOT/logs/dtai6s-$piece-%j.out" --export=ALL dtai6s_job.sh); then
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
echo "$n pieces, each 1 GPU for up to $WALL; about 13 minutes each expected (6 for the two step arms alone)."
echo "A piece that already has some arms runs only the missing ones."
if [ "$GO" = "1" ]; then
  echo "submitted $nsub:"; for s in "${SUBMITTED[@]:-}"; do echo "  $s"; done
  echo "logs: $LADDER_ROOT/logs/dtai6s-<piece>-<job>.out   results: $LADDER_ROOT/results/gh200d6_*"
else
  echo "plan only. Add GO=1 to submit."
fi
