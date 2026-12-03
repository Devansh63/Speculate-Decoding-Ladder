#!/bin/bash
# Submit the DFlash resume test (dtai5), one Slurm job per workload. Prints the
# plan and submits nothing unless GO=1. New file; submit_dtai4.sh and the
# queued dtai4 jobs are not touched: job names start dtai5-, logs are
# dtai5-<piece>-<job>.out, results are gh200d5_*.
#
#   cd $LADDER_ROOT/repo/code
#   PROJ=<code> ACCOUNT=<name> source deltaai_env.sh
#   bash submit_dtai5.sh            # the plan
#   bash submit_dtai5.sh GO=1       # submit
#
# Knobs (KEY=VALUE arguments or environment):
#   ONLY SKIP   piece tags to keep or leave out
#   NS          prefix lengths to try, default "32 128 512"
#   MINN        a prefix length is dropped for a workload when fewer than this
#               many of its prompts have a stored answer of N + 64 tokens (default 5)
#   GO PART     1 to submit; partition, default ghx4
#
# Pieces: one copy-heavy workload at two lengths and one that is not.
#   rsce8   code edits 8K      n-gram wins at batch 1
#   rsag16  agent traces 16K   n-gram wins; answers are short, so N=32 mostly
#   rsqa2   QA 2K              DFlash wins
# Each piece: off, n-gram k 5, DFlash k 7, every eligible (prompt, N) pair,
# 256 new tokens, on this user's own compile cache, in place.

set -euo pipefail
for kv in "$@"; do
  case "$kv" in *=*) export "${kv%%=*}"="${kv#*=}" ;; *) echo "arguments are KEY=VALUE, got '$kv'" >&2; exit 1 ;; esac
done
HERE=$(cd "$(dirname "$0")" && pwd)
GO=${GO:-0}
PART=${PART:-ghx4}
NS=${NS:-32 128 512}
MINN=${MINN:-5}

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
for f in dtai5_job.sh run_benchmark.v5e.py; do
  [ -f "$HERE/$f" ] || { echo "missing $HERE/$f (git pull?)" >&2; exit 1; }
done
grep -q 'HARNESS_VERSION = "v5e' "$HERE/run_benchmark.v5e.py" || { echo "run_benchmark.v5e.py is not harness v5e" >&2; exit 1; }
ROUTER=${LADDER_ROUTER:-$LADDER_ROOT/data/router}
STORED=${LADDER_STORED:-$HERE/../results/gh200r}
mkdir -p "$LADDER_ROOT/logs" "$LADDER_ROOT/results"

# Which prefix lengths each workload can carry, and how long each piece takes,
# from the stored dtai3 answers themselves.
plan () {
  ONLY="${ONLY:-}" SKIP="${SKIP:-}" ROUTER="$ROUTER" STORED="$STORED" NS="$NS" MINN="$MINN" \
  "$LADDER_VENV/bin/python3" - <<'EOF'
import glob, gzip, json, os
E = os.environ
PRE = {"2K": 0.056, "8K": 0.247, "16K": 0.56, "32K": 1.42}       # prefill seconds, off, dtai3
MS = {"off": 6.5, "ng5": 6.5, "df7": 4.0}                        # ms per token; n-gram sized at off speed
REST, NEW = 64, 256
for piece, wl, b in (("rsce8", "codeedit", "8K"), ("rsag16", "agent", "16K"), ("rsqa2", "qa", "2K")):
    only, skip = E["ONLY"].split(), E["SKIP"].split()
    if (only and piece not in only) or piece in skip:
        continue
    f = os.path.join(E["ROUTER"], wl, b + ".jsonl")
    files = [p for pat in ("t", "t0", "t1") for p in glob.glob(os.path.join(E["STORED"], f"gh200r_{wl}_{b}_{pat}_p*", "perreq_off_*_chat_j*.json.gz"))
             if "_psmoke" + os.sep not in p]
    def held(why):
        print("|".join(["HELD", piece, wl, b, "-", "-", "-", "-", "HELD: " + why]))
    if not os.path.isfile(f) or os.path.getsize(f) == 0:
        held(f"no {f}"); continue
    if len(files) != 1:
        held(f"expected one stored off-arm file under {E['STORED']}, found {len(files)}"); continue
    lens = [len(q["token_ids"]) for q in json.load(gzip.open(files[0], "rt"))]
    keep, counts = [], []
    for n in map(int, E["NS"].split()):
        c = sum(1 for x in lens if x >= n + REST)
        if c >= int(E["MINN"]):
            keep.append(n); counts.append(c)
    if not keep:
        held("no prefix length has enough long answers"); continue
    reqs = sum(counts)
    def minutes(load, slow):
        return sum(load + reqs * (PRE[b] + NEW * MS[a] * slow / 1000) / 60 for a in MS)
    worst, exp = minutes(2.25, 1.3), minutes(1.15, 0.8)
    wall = "00:20:00" if worst + 1.5 <= 17 else "00:30:00" if worst + 1.5 <= 27 else "TOOLONG"
    if wall == "TOOLONG":
        held(f"worst case {worst:.0f} min does not fit 30 minutes; lower NS"); continue
    print("|".join(["SUB", piece, wl, b, " ".join(map(str, keep)), "/".join(map(str, counts)), f"{worst:.0f}", f"{exp:.1f}", wall]))
EOF
}

PLAN=$(plan) || { echo "the planner failed (above); nothing submitted" >&2; exit 1; }
QUEUED=$(squeue -u "${USER:-$(id -un)}" -h -o "%j" 2>/dev/null | sort -u || true)
FMT='%-8s %-10s %-4s %-12s %-12s %6s %6s  %s\n'
# shellcheck disable=SC2059
printf "$FMT" piece workload len prefixes requests worst expect status
total=0; n=0; nsub=0
SUBMITTED=()
while IFS='|' read -r kind piece wl b ns counts worst exp wall; do
  [ -z "$kind" ] && continue
  if [ "$kind" = "HELD" ]; then
    # shellcheck disable=SC2059
    printf "$FMT" "$piece" "$wl" "$b" - - - - "$wall"; continue
  fi
  name="dtai5-${wl}_${b}-p$piece"
  if grep -qxF "$name" <<< "$QUEUED"; then
    # shellcheck disable=SC2059
    printf "$FMT" "$piece" "$wl" "$b" "$ns" "$counts" "$worst" "$exp" "already queued, skipped"; continue
  fi
  if [ -s "$LADDER_ROOT/results/gh200d5_${wl}_${b}_rs_p$piece/results.jsonl" ]; then
    # shellcheck disable=SC2059
    printf "$FMT" "$piece" "$wl" "$b" "$ns" "$counts" "$worst" "$exp" "results exist, skipped"; continue
  fi
  # shellcheck disable=SC2059
  printf "$FMT" "$piece" "$wl" "$b" "$ns" "$counts" "$worst" "$exp" "ok, walltime $wall"
  total=$(awk -v t="$total" -v e="$exp" 'BEGIN { print t + e }'); n=$((n + 1))
  if [ "$GO" = "1" ]; then
    if ! jid=$(cd "$HERE" && PIECE="$piece" WL="$wl" B="$b" NS="$ns" \
          env -u DEEPSEEK_API_KEY sbatch --parsable --partition="$PART" --account="$ACCOUNT" \
            --nodes=1 --gpus-per-node=1 --cpus-per-task=16 --mem=64g \
            --time="$wall" --job-name="$name" \
            --output="$LADDER_ROOT/logs/dtai5-$piece-%j.out" --export=ALL dtai5_job.sh); then
      echo "sbatch refused $piece; stopping. Submitted before it:" >&2
      for s in "${SUBMITTED[@]:-}"; do echo "  $s" >&2; done
      exit 1
    fi
    SUBMITTED+=("$jid $piece"); nsub=$((nsub + 1))
    sleep "${PACE:-0.5}"
  fi
done <<< "$PLAN"
echo
echo "$n pieces, about $(awk -v t="$total" 'BEGIN { printf "%d min", t }') of GPU time expected (each piece asks for 1 GPU)."
echo "requests = prompts with a stored answer of at least N + 64 tokens, per prefix length."
if [ "$GO" = "1" ]; then
  echo "submitted $nsub:"; for s in "${SUBMITTED[@]:-}"; do echo "  $s"; done
  echo "logs: $LADDER_ROOT/logs/dtai5-<piece>-<job>.out   results: $LADDER_ROOT/results/gh200d5_*"
else
  echo "plan only. Add GO=1 to submit."
fi
