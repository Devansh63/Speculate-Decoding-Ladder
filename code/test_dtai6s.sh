#!/bin/bash
# Offline tests for the per-step drafter's GPU test (dtai6s): dtai6s_job.sh,
# submit_dtai6s.sh, dtai6s_check.py, with run_step.py in the loop. No GPU, no
# Slurm, no vLLM.
#
#   cd code && bash test_dtai6s.sh
#
# The stub engine, stub Slurm and workload files are the ones test_dtai6.sh
# builds. This script runs that test first with KEEP=1 (so its 37 checks run
# too, and must pass), then works in the directory it leaves, which holds a
# finished dtai6 piece (codeedit 8K, piece t1). Deleted at the end unless
# KEEP=1.
#
# Groups:
#   S1 syntax of every new file
#   S2 dtai6s_job.sh end to end: beside a finished dtai6 piece only the two
#      step arms run; alone it runs its five arms; reruns skip; a run where no
#      drafter was built fails and says so
#   S3 submit_dtai6s.sh: the plan, what sbatch receives, and that arms a
#      queued dtai6 job will write are left to it
#   S4 dtai6s_check.py on the stub output, and on output tampered with
#
# What these tests cannot show: anything about the real engine. The stub
# engine builds no drafter; it records that the launcher's function was in
# place. Whether the per-step drafter runs is what the job itself is for.

set -u
CODE=$(cd "$(dirname "$0")" && pwd)
PASS=0; FAIL=0
ok () { PASS=$((PASS + 1)); echo "  ok    $1"; }
bad () { FAIL=$((FAIL + 1)); echo "  FAIL  $1"; }
check () { if eval "$2"; then ok "$1"; else bad "$1"; fi; }

echo "S0 test_dtai6.sh (builds the stub environment)"
BASE=$(KEEP=1 bash "$CODE/test_dtai6.sh" 2>&1)
W=$(printf '%s\n' "$BASE" | sed -n 's/^kept //p' | tail -1)
check "test_dtai6.sh still passes in full" "printf '%s\n' \"\$BASE\" | grep -q ' passed, 0 failed'"
[ -n "$W" ] && [ -d "$W" ] || { echo "no stub environment was kept; cannot go on"; exit 1; }
[ "${KEEP:-0}" = "1" ] && trap 'echo "kept $W"' EXIT || trap 'rm -rf "$W"' EXIT

export PATH="$W/bin:$PATH" PYTHONPATH="$W/stub" LADDER_TEST_HOST=1 USER=tester ACCOUNT=acct
export LADDER_ROOT="$W/root" LADDER_VENV="$W/venv" LADDER_HF="$W/hf" LADDER_CACHE="$W/cache" \
       LADDER_CAPS=90 LADDER_MRV2=1 STUB_LOG="$W/stub.log"
unset VLLM_ENABLE_V1_MULTIPROCESSING SLURM_SUBMIT_DIR ARMS LIM1 TAU ONLY SKIP GO STEP_T WALL PART
R=$W/root/results
printf '#!/bin/bash\necho "PIECE=$PIECE WL=$WL B=$B ARMS=$ARMS LIM1=$LIM1 TAU=$TAU STEP_T=$STEP_T $*" >> "%s/sbatch.log"; echo $((RANDOM + 500000))\n' "$W" > "$W/bin/sbatch"
rm -f "$W/sbatch.log" "$W/queued.txt"; : > "$W/stub.log"

echo "S1 syntax"
for f in dtai6s_job.sh submit_dtai6s.sh test_dtai6s.sh; do check "bash -n $f" "bash -n '$CODE/$f'"; done
for f in dtai6s_check.py step_drafter.py run_step.py; do check "py_compile $f" "python3 -m py_compile '$CODE/$f'"; done
check "dtai6's own files are unchanged in git" "(cd '$CODE' && git diff --quiet -- dtai6_job.sh submit_dtai6.sh dtai6_check.py combined_drafter.py run_combined.py)"

echo "S2 dtai6s_job.sh end to end (stub engine)"
job () { ( cd "$CODE" && PIECE=$1 WL=$2 B=$3 bash dtai6s_job.sh ) > "$W/sjob_$1.log" 2>&1; }
job t1 codeedit 8K; RC=$?
L=$W/sjob_t1.log
D=$R/gh200d6_codeedit_8K_combined_step_pt1
check "beside a finished dtai6 piece: exits 0, runs only the two step arms" "[ $RC = 0 ] && grep -q 'arms run: 2   failed: 0   already there: 3' '$L'"
check "the step arm writes one DFlash k 7 row in its own directory" \
      "[ \$(grep -c . '$D/results.jsonl') = 1 ] && grep -q '\"rung\": \"dflash\", \"bucket\": \"8K\", \"k\": 7' '$D/results.jsonl'"
check "and one drafter record with mode step, t 1, two off" "[ \$(grep -c '\"settings\": {\"mode\": \"step\", \"t\": 1, \"stay\": 1, \"two\": false' '$D/combined_drafter.jsonl') = 1 ]"
check "the step2 arm has its own directory and a record with two on" \
      "[ \$(grep -c . '${D/_step_/_step2_}/results.jsonl') = 1 ] && [ \$(grep -c '\"settings\": {\"mode\": \"step\", \"t\": 1, \"stay\": 1, \"two\": true' '${D/_step_/_step2_}/combined_drafter.jsonl') = 1 ]"
check "both step arms ran with the engine in-process" "[ \$(grep -c '\"multiproc\": \"0\"' '$W/stub.log') = 2 ] && ! grep -q '\"multiproc\": null' '$W/stub.log'"
check "the log names the check script for this job" "grep -q 'dtai6s_check.py --results' '$L'"
job t1 codeedit 8K; RC=$?
check "a rerun runs nothing and exits 0" "[ $RC = 0 ] && grep -q 'arms run: 0   failed: 0   already there: 5' '$L'"
job s2 qa 2K; RC=$?
check "alone: five arms run (off, ng, pass, step, step2), none failed" "[ $RC = 0 ] && grep -q 'arms run: 5   failed: 0   already there: 0' '$W/sjob_s2.log'"
check "alone: the stock arms and the two launcher arms each wrote their directory" \
      "[ \$(grep -c . '$R/gh200d6_qa_2K_inproc_ps2/results.jsonl') = 2 ] && [ -s '$R/gh200d6_qa_2K_combined_passthrough_ps2/results.jsonl' ] && [ -s '$R/gh200d6_qa_2K_combined_step_ps2/results.jsonl' ]"
( cd "$CODE" && STEP_T=2 ARMS="step" PIECE=s3 WL=qa B=2K bash dtai6s_job.sh ) > "$W/sjob_s3.log" 2>&1
check "STEP_T is passed to the launcher" "grep -q '\"settings\": {\"mode\": \"step\", \"t\": 2' '$R/gh200d6_qa_2K_combined_step_ps3/combined_drafter.jsonl'"
( cd "$CODE" && STUB_NO_BUILD=1 ARMS="off step" PIECE=s4 WL=qa B=2K bash dtai6s_job.sh ) > "$W/sjob_s4.log" 2>&1; RC=$?
check "a step arm whose drafter was never built fails the job, and says which" \
      "[ $RC = 1 ] && grep -q 'NO COMBINED DRAFTER WAS BUILT' '$W/sjob_s4.log' && grep -q 'FAILED  step' '$W/sjob_s4.log' && grep -q 'ok      off' '$W/sjob_s4.log'"
( cd "$CODE" && ARMS="step nope" PIECE=s5 WL=qa B=2K bash dtai6s_job.sh ) > "$W/sjob_s5.log" 2>&1; RC=$?
check "an unknown arm stops the job before anything runs" "[ $RC = 1 ] && grep -q \"ARMS has 'nope'\" '$W/sjob_s5.log' && [ ! -d '$R/gh200d6_qa_2K_combined_step_ps5' ]"
( cd "$CODE" && ARMS="router" PIECE=s6 WL=qa B=2K bash dtai6s_job.sh ) > "$W/sjob_s6.log" 2>&1; RC=$?
check "dtai6's arms still work from this job script (router)" "[ $RC = 0 ] && grep -q '\"mode\": \"router\"' '$R/gh200d6_qa_2K_combined_router_ps6/combined_drafter.jsonl'"

echo "S3 submit_dtai6s.sh"
bash "$CODE/submit_dtai6s.sh" > "$W/splan.log" 2>&1; RC=$?
check "the plan lists both pieces with five arms and submits nothing" \
      "[ $RC = 0 ] && [ \$(grep -c 'arms: off ng pass step step2' '$W/splan.log') = 2 ] && grep -q 'plan only' '$W/splan.log' && [ ! -e '$W/sbatch.log' ]"
bash "$CODE/submit_dtai6s.sh" GO=1 PACE=0 > "$W/sgo.log" 2>&1
check "GO=1 submits two jobs with the settings" \
      "[ \$(grep -c . '$W/sbatch.log') = 2 ] && grep -q 'PIECE=fmce8 WL=codeedit B=8K ARMS=off ng pass step step2 LIM1=30 TAU=2.75 STEP_T=1 ' '$W/sbatch.log' && grep -q -- '--job-name=dtai6s-qa_2K-pfmqa2' '$W/sbatch.log' && grep -q -- '--time=00:25:00' '$W/sbatch.log'"
check "only dtai6s_job.sh is submitted, logs are dtai6s-" "[ \$(grep -c 'dtai6s_job.sh\$' '$W/sbatch.log') = 2 ] && [ \$(grep -c 'logs/dtai6s-' '$W/sbatch.log') = 2 ]"
printf 'dtai6-codeedit_8K-pfmce8\ndtai6-qa_2K-pfmqa2\n' > "$W/queued.txt"; rm -f "$W/sbatch.log"
bash "$CODE/submit_dtai6s.sh" GO=1 PACE=0 > "$W/sgo2.log" 2>&1
check "with dtai6 jobs queued, only the two step arms are submitted for each piece" \
      "[ \$(grep -c . '$W/sbatch.log') = 2 ] && [ \$(grep -c 'ARMS=step step2 LIM1' '$W/sbatch.log') = 2 ] && grep -q 'its arms are left to it' '$W/sgo2.log'"
rm -f "$W/sbatch.log"
bash "$CODE/submit_dtai6s.sh" GO=1 PACE=0 ARMS="off pass" > "$W/sgo3.log" 2>&1
check "with dtai6 queued and no arm of its own left, nothing is submitted" "[ ! -e '$W/sbatch.log' ] && [ \$(grep -c 'nothing to run' '$W/sgo3.log') = 2 ]"
printf 'dtai6s-codeedit_8K-pfmce8\n' > "$W/queued.txt"; rm -f "$W/sbatch.log"
bash "$CODE/submit_dtai6s.sh" GO=1 PACE=0 > "$W/sgo4.log" 2>&1
check "a queued dtai6s piece is not submitted again" "grep -q 'already queued' '$W/sgo4.log' && [ \$(grep -c . '$W/sbatch.log') = 1 ] && grep -q 'PIECE=fmqa2' '$W/sbatch.log'"
rm -f "$W/queued.txt" "$W/sbatch.log"
bash "$CODE/submit_dtai6s.sh" GO=1 PACE=0 ONLY=fmce8 STEP_T=2 LIM1=15 WALL=00:20:00 PART=ghx4-interactive > "$W/sgo5.log" 2>&1
check "ONLY, STEP_T, LIM1, WALL and PART are passed on" \
      "[ \$(grep -c . '$W/sbatch.log') = 1 ] && grep -q 'PIECE=fmce8 .* LIM1=15 TAU=2.75 STEP_T=2 ' '$W/sbatch.log' && grep -q -- '--time=00:20:00' '$W/sbatch.log' && grep -q -- '--partition=ghx4-interactive' '$W/sbatch.log'"
bash "$CODE/submit_dtai6s.sh" ARMS="step what" > "$W/sgo6.log" 2>&1; RC=$?
check "an unknown arm is refused at submit time" "[ $RC = 1 ] && grep -q \"ARMS has 'what'\" '$W/sgo6.log'"

echo "S4 dtai6s_check.py"
chk () { python3 "$CODE/dtai6s_check.py" --results "$R" --wl codeedit --b 8K --piece t1 > "$W/scheck.log" 2>&1; }
chk; RC=$?
C=$W/scheck.log
check "reads the stub piece and exits 0" "[ $RC = 0 ] && grep -q 'no problems found' '$C'"
check "finds off, ng, pass, router, step and step2" "grep -q 'arms found: off ng pass router step step2   missing: none' '$C'"
check "every arm identical to off" "[ \$(grep -c '12 of 12 prompts identical' '$C') = 5 ]"
check "the result lines are printed: against pass, ng, hindsight and the window rule" \
      "grep -q 'step against always DFlash k 7 (pass): saves 0.0%' '$C' && grep -q 'step2 against always DFlash k 7 (pass): saves 0.0%' '$C' && [ \$(grep -c 'against always n-gram k 7 (ng): saves' '$C') = 2 ] && grep -q 'step2 against that' '$C' && [ \$(grep -c 'against the 32-token window rule (router): saves' '$C') = 2 ]"
check "step2 is compared with step" "grep -q 'step2 against step: saves 0.0%' '$C'"
check "the step cost lines are printed" "grep -q 'a step step takes +0.0% against a DFlash step' '$C' && grep -q 'a step2 step takes +0.0% against a DFlash step' '$C'"
cp -r "$D" "$W/keep_step"
python3 - "$D" <<'EOF'
import glob, gzip, json, sys
f = glob.glob(sys.argv[1] + "/perreq_*.json*")[0]
op = gzip.open if f.endswith(".gz") else open
d = json.load(op(f, "rt")); d[5]["token_ids"][4] += 1
json.dump(d, op(f, "wt"))
EOF
chk; RC=$?
check "a changed token is caught: exit 1, the prompt and position named" "[ $RC = 1 ] && grep -q 'step    11 of 12 prompts identical   1 DIFFER' '$C' && grep -q 'first difference at token 4' '$C'"
rm -rf "$D"; cp -r "$W/keep_step" "$D"
sed -i.bak 's/"dflash_pass_skipped": 0/"dflash_pass_skipped": 9/' "$D/combined_drafter.jsonl"
chk; RC=$?
check "a skipped drafting pass is caught: this mode never skips" "[ $RC = 1 ] && grep -q 'THESE COUNTS OR SETTINGS DO NOT FIT THE ARM' '$C' && grep -q 'step: counts or settings' '$C'"
rm -rf "$D"; cp -r "$W/keep_step" "$D"
sed -i.bak 's/"two": true/"two": false/' "${D/_step_/_step2_}/combined_drafter.jsonl"
chk; RC=$?
check "a step2 arm that ran the plain rule is caught" "[ $RC = 1 ] && grep -q 'step2: counts or settings do not fit the arm' '$C'"
python3 "$CODE/dtai6s_check.py" --results "$R" --wl qa --b 2K --piece s2 > "$W/scheck2.log" 2>&1; RC=$?
check "a piece run alone (no router arm) is read without complaint" "[ $RC = 0 ] && grep -q 'arms found: off ng pass step step2   missing: none' '$W/scheck2.log'"
python3 "$CODE/dtai6s_check.py" --results "$R" --wl qa --b 2K --piece s4 > "$W/scheck3.log" 2>&1
check "a piece whose step arm failed still reads, and says what is missing" "grep -q 'arms found: off' '$W/scheck3.log' && grep -q 'needs arms pass and step or step2' '$W/scheck3.log'"
python3 "$CODE/dtai6s_check.py" --results "$R" --wl qa --b 2K --piece none > "$W/scheck4.log" 2>&1; RC=$?
check "a piece that is not there exits with a message" "[ $RC != 0 ] && grep -q 'nothing found' '$W/scheck4.log'"

echo
echo "$PASS passed, $FAIL failed"
[ "$FAIL" = "0" ]
