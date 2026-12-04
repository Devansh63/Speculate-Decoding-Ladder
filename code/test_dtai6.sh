#!/bin/bash
# Offline tests for the combined-drafter forced-mode test (dtai6): dtai6_job.sh,
# submit_dtai6.sh, dtai6_check.py, with run_combined.py in the loop. No GPU,
# no Slurm, no vLLM. The engine and tokenizer stubs are the ones written out
# in test_dtai5.sh (read from that file, not copied), plus a stand-in for the
# engine module the launcher replaces things in. Everything is built in a
# temporary directory (deleted at the end; KEEP=1 keeps it).
#
#   cd code && bash test_dtai6.sh
#
# Groups:
#   T1 syntax of every new file
#   T2 dtai6_job.sh end to end: six arms, where each writes, in-process
#      engine for every arm, reruns skip finished arms, a failed arm is
#      reported and the others stand
#   T3 submit_dtai6.sh: the plan and what sbatch receives
#   T4 dtai6_check.py on the stub job's output, and on output tampered with
#
# What these tests cannot show: anything about the real engine. The stub
# engine does not build a drafter; it only records that the launcher's
# function was in place. Whether the combined drafter runs is what the job
# itself is for.

set -u
CODE=$(cd "$(dirname "$0")" && pwd)
W=$(mktemp -d "${TMPDIR:-/tmp}/dtai6test.XXXXXX")
PASS=0; FAIL=0
ok () { PASS=$((PASS + 1)); echo "  ok    $1"; }
bad () { FAIL=$((FAIL + 1)); echo "  FAIL  $1"; }
check () { if eval "$2"; then ok "$1"; else bad "$1"; fi; }
cleanup () { [ "${KEEP:-0}" = "1" ] && echo "kept $W" || rm -rf "$W"; }
trap cleanup EXIT

mkdir -p "$W"/{bin,stub/vllm/config,stub/vllm/v1/worker/gpu,stub/transformers,venv/bin,root/data/router,root/logs,root/results,hf,cache}
QWEN=$W/hf/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218
DFL=$W/hf/models--z-lab--Qwen3-8B-DFlash-b16/snapshots/9b41424b7109f9c5413454f481b09a82b85333f4
mkdir -p "$QWEN" "$DFL"
printf '{"architectures":["DFlashDraftModel"],"num_hidden_layers":5}\n' > "$DFL/config.json"

# The engine and tokenizer stubs of test_dtai5.sh, taken from its here-documents.
python3 - "$CODE/test_dtai5.sh" "$W/stub" <<'EOF'
import re, sys
src, out = open(sys.argv[1]).read(), sys.argv[2]
def block(path, tag):
    m = re.search(r'cat > "\$W/stub/' + re.escape(path) + r'" <<\'' + tag + r'\'\n(.*?)\n' + tag + r'\n', src, re.S)
    assert m, path
    return m.group(1) + "\n"
eng = block("vllm/__init__.py", "EOF")
eng += '''
# dtai6: record the engine mode, and stand in for "the model runner built its drafter"
_init = LLM.__init__
def _dtai6_init(self, **kw):
    _init(self, **kw)
    import sys
    open(LOG, "a").write(json.dumps({"multiproc": os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING")}) + "\\n")
    cd = sys.modules.get("combined_drafter")
    sc = kw.get("speculative_config") or {}
    if cd is None or sc.get("method") != "dflash" or os.environ.get("STUB_NO_BUILD") == "1":
        return
    import vllm.v1.worker.gpu.model_runner as mr
    if mr.init_speculator is not cd.init_speculator:
        return
    mode = cd.SETTINGS["mode"]
    n = 0 if mode == "passthrough" else 40
    skipped = {"ngram": n, "router": 15}.get(mode, 0)
    counts = {"rows_ngram": float(skipped), "rows_dflash": float(n - skipped), "accepted_ngram": 2.0 * skipped,
              "accepted_dflash": 1.0 * (n - skipped), "windows_ngram": 3.0, "windows_dflash": 5.0, "changes": 2.0,
              "ngram_drafts_scored": float(n), "ngram_score_sum": 50.0,
              "accepted_per_step_ngram": 2.0 if skipped else None,
              "accepted_per_step_dflash": 1.0 if n - skipped else None, "ngram_score_mean": 1.25}
    class D:
        def combined_stats(s):
            d = {"mode": mode, "steps": {"all": n, "dflash_pass_skipped": skipped, "passed_through": 4}}
            if mode != "passthrough":
                d.update(tau=cd.SETTINGS["tau"], window=cd.SETTINGS["window"], k=7, counts=counts)
            return d
    cd.BUILT.append(D())
LLM.__init__ = _dtai6_init
'''
open(out + "/vllm/__init__.py", "w").write(eng)
open(out + "/transformers/__init__.py", "w").write(block("transformers/__init__.py", "PYEOF"))
for sub in ("vllm/v1", "vllm/v1/worker", "vllm/v1/worker/gpu", "vllm/config"):
    open(f"{out}/{sub}/__init__.py", "w").close()
open(out + "/vllm/config/speculative.py", "w").write("XPRESS_ARCHITECTURES = frozenset()\n")
open(out + "/vllm/v1/worker/gpu/model_runner.py", "w").write(
    "def init_speculator(*a):\n    return 'stock'\n\ndef RequestState(*a, **kw):\n    return kw\n")
EOF
ln -s "$(command -v python3)" "$W/venv/bin/python3"
: > "$W/venv/bin/activate"; : > "$W/venv/ladder_modules"
cat > "$W/bin/nvidia-smi" <<'EOF'
#!/bin/bash
case "$*" in *compute_cap*) echo "9.0"; exit 0 ;; esac
echo "NVIDIA GH200 480GB, 97871 MiB, 570.00"
EOF
printf '#!/bin/bash\necho "PIECE=$PIECE WL=$WL B=$B ARMS=$ARMS LIM1=$LIM1 TAU=$TAU $*" >> "%s/sbatch.log"; echo $((RANDOM + 500000))\n' "$W" > "$W/bin/sbatch"
printf '#!/bin/bash\nexit 0\n' > "$W/bin/module"
printf '#!/bin/bash\ncat "%s/queued.txt" 2>/dev/null\n' "$W" > "$W/bin/squeue"
chmod +x "$W"/bin/*
python3 - "$W/root/data/router" <<'EOF'
import json, os, sys
for wl, b in (("codeedit", "8K"), ("qa", "2K")):
    os.makedirs(f"{sys.argv[1]}/{wl}", exist_ok=True)
    with open(f"{sys.argv[1]}/{wl}/{b}.jsonl", "w") as f:
        for i in range(14):
            f.write(json.dumps({"_id": f"p{i}", "context": f"Document {i}. " + "word " * 50}) + "\n")
EOF

export PATH="$W/bin:$PATH" PYTHONPATH="$W/stub" LADDER_TEST_HOST=1 USER=tester ACCOUNT=acct
export LADDER_ROOT="$W/root" LADDER_VENV="$W/venv" LADDER_HF="$W/hf" LADDER_CACHE="$W/cache" \
       LADDER_CAPS=90 LADDER_MRV2=1 STUB_LOG="$W/stub.log"
unset VLLM_ENABLE_V1_MULTIPROCESSING SLURM_SUBMIT_DIR ARMS LIM1 TAU ONLY SKIP GO
R=$W/root/results

echo "T1 syntax"
for f in dtai6_job.sh submit_dtai6.sh test_dtai6.sh; do check "bash -n $f" "bash -n '$CODE/$f'"; done
check "py_compile dtai6_check.py" "python3 -m py_compile '$CODE/dtai6_check.py'"
check "no existing file is named in a write position (results go to gh200d6_ only)" \
      "! grep -n 'gh200r_\|gh200d4\|gh200d5' '$CODE/dtai6_job.sh' '$CODE/submit_dtai6.sh' | grep -v '^.*#' | grep -q ."

echo "T2 dtai6_job.sh end to end (stub engine)"
job () { ( cd "$CODE" && PIECE=$1 WL=$2 B=$3 bash dtai6_job.sh ) > "$W/job_$1.log" 2>&1; }
job t1 codeedit 8K; RC=$?
L=$W/job_t1.log
check "the job exits 0" "[ $RC = 0 ]"
check "six arms run, none failed" "grep -q 'arms run: 6   failed: 0   already there: 0' '$L'"
check "stock arms share one directory: off and n-gram k 7" \
      "[ \$(grep -c . '$R/gh200d6_codeedit_8K_inproc_pt1/results.jsonl') = 2 ] && grep -q '\"rung\": \"ngram_gpu\", \"bucket\": \"8K\", \"k\": 7' '$R/gh200d6_codeedit_8K_inproc_pt1/results.jsonl'"
for m in passthrough dflash ngram router; do
  d=$R/gh200d6_codeedit_8K_combined_${m}_pt1
  check "mode $m: one DFlash k 7 row and one drafter record of that mode" \
        "[ \$(grep -c . '$d/results.jsonl') = 1 ] && grep -q '\"rung\": \"dflash\", \"bucket\": \"8K\", \"k\": 7' '$d/results.jsonl' && [ \$(grep -c '\"mode\": \"$m\"' '$d/combined_drafter.jsonl') = 1 ]"
done
check "the router arm got threshold 2.75" "grep -q '\"tau\": 2.75' '$R/gh200d6_codeedit_8K_combined_router_pt1/combined_drafter.jsonl'"
check "every arm ran with the engine in-process" "[ \$(grep -c '\"multiproc\": \"0\"' '$W/stub.log') = 6 ] && ! grep -q '\"multiproc\": null' '$W/stub.log'"
check "dtai3's settings: 1024 new tokens, chat, 40960, batch 1" \
      "grep -q '\"max_tokens\": 1024' '$W/stub.log' && grep -q '\"max_model_len\": 40960' '$W/stub.log' && grep -q '\"max_num_seqs\": 1' '$W/stub.log' && grep -q '\"prompt_format\": \"chat\"' '$R/gh200d6_codeedit_8K_inproc_pt1/results.jsonl'"
check "30 prompts asked for, capped by the file (14 rows, 12 read)" "grep -q 'reads 12 prompts' '$L'"
job t1 codeedit 8K; RC=$?
check "a rerun runs nothing and exits 0" "[ $RC = 0 ] && grep -q 'arms run: 0   failed: 0   already there: 6' '$W/job_t1.log'"
rm -rf "$R/gh200d6_codeedit_8K_combined_ngram_pt1"
job t1 codeedit 8K
check "a rerun runs only the missing arm" "grep -q 'arms run: 1   failed: 0   already there: 5' '$W/job_t1.log' && [ -s '$R/gh200d6_codeedit_8K_combined_ngram_pt1/results.jsonl' ]"
( cd "$CODE" && STUB_NO_BUILD=1 ARMS="off cng" PIECE=t2 WL=qa B=2K bash dtai6_job.sh ) > "$W/job_t2.log" 2>&1; RC=$?
check "an arm whose drafter was never built fails the job, and says which" \
      "[ $RC = 1 ] && grep -q 'NO COMBINED DRAFTER WAS BUILT' '$W/job_t2.log' && grep -q 'FAILED  cng' '$W/job_t2.log' && grep -q 'ok      off' '$W/job_t2.log'"
( cd "$CODE" && ARMS="off nope" PIECE=t3 WL=qa B=2K bash dtai6_job.sh ) > "$W/job_t3.log" 2>&1; RC=$?
check "an unknown arm stops the job before anything runs" "[ $RC = 1 ] && grep -q \"ARMS has 'nope'\" '$W/job_t3.log' && [ ! -d '$R/gh200d6_qa_2K_inproc_pt3' ]"
( cd "$CODE" && ARMS="df" PIECE=t4 WL=qa B=2K bash dtai6_job.sh ) > "$W/job_t4.log" 2>&1
check "the optional stock DFlash arm writes to the stock directory" "grep -q '\"rung\": \"dflash\"' '$R/gh200d6_qa_2K_inproc_pt4/results.jsonl'"

echo "T3 submit_dtai6.sh"
bash "$CODE/submit_dtai6.sh" > "$W/plan.log" 2>&1; RC=$?
check "the plan lists both pieces and submits nothing" "[ $RC = 0 ] && grep -q '^fmce8 ' '$W/plan.log' && grep -q '^fmqa2 ' '$W/plan.log' && grep -q 'plan only' '$W/plan.log' && [ ! -e '$W/sbatch.log' ]"
bash "$CODE/submit_dtai6.sh" GO=1 PACE=0 > "$W/go.log" 2>&1
check "GO=1 submits two jobs with the settings" \
      "[ \$(grep -c . '$W/sbatch.log') = 2 ] && grep -q 'PIECE=fmce8 WL=codeedit B=8K ARMS=off ng pass cdf cng router LIM1=30 TAU=2.75' '$W/sbatch.log' && grep -q -- '--job-name=dtai6-qa_2K-pfmqa2' '$W/sbatch.log' && grep -q -- '--time=00:30:00' '$W/sbatch.log'"
check "only dtai6_job.sh is submitted" "[ \$(grep -c 'dtai6_job.sh\$' '$W/sbatch.log') = 2 ]"
echo "dtai6-codeedit_8K-pfmce8" > "$W/queued.txt"; rm -f "$W/sbatch.log"
bash "$CODE/submit_dtai6.sh" GO=1 PACE=0 ONLY="fmce8 fmqa2" > "$W/go2.log" 2>&1
check "a queued piece is not submitted again" "grep -q 'already queued' '$W/go2.log' && [ \$(grep -c . '$W/sbatch.log') = 1 ] && grep -q 'PIECE=fmqa2' '$W/sbatch.log'"
rm -f "$W/queued.txt" "$W/sbatch.log"
bash "$CODE/submit_dtai6.sh" GO=1 PACE=0 ONLY=fmqa2 ARMS="off cng" TAU=3 > "$W/go3.log" 2>&1
check "ONLY, ARMS and TAU are passed on" "[ \$(grep -c . '$W/sbatch.log') = 1 ] && grep -q 'PIECE=fmqa2 WL=qa B=2K ARMS=off cng LIM1=30 TAU=3 ' '$W/sbatch.log'"
bash "$CODE/submit_dtai6.sh" ARMS="off what" > "$W/go4.log" 2>&1; RC=$?
check "an unknown arm is refused at submit time" "[ $RC = 1 ] && grep -q \"ARMS has 'what'\" '$W/go4.log'"

echo "T4 dtai6_check.py"
chk () { python3 "$CODE/dtai6_check.py" --results "$R" --wl codeedit --b 8K --piece t1 > "$W/check.log" 2>&1; }
chk; RC=$?
C=$W/check.log
check "reads the stub piece and exits 0" "[ $RC = 0 ] && grep -q 'no problems found' '$C'"
check "finds all six arms" "grep -q 'arms found: off ng pass cdf cng router   missing: none' '$C'"
check "every arm identical to off" "[ \$(grep -c '12 of 12 prompts identical' '$C') = 5 ]"
check "sync fraction from identical stub timings is 0" "grep -q 'sync fraction: 0.00' '$C' && grep -q -- '--sync-fraction 0.00' '$C'"
check "scan cost and router lines are printed" "grep -q 'scan cost: DFlash steps are +0.0% slower' '$C' && grep -q 'against always DFlash k 7 (pass): saves 0.0%' '$C'"
check "acceptance compared step for step" "grep -q 'cng against ng (n-gram drafts): accepted lengths identical step for step on 12 of 12' '$C'"
cp -r "$R/gh200d6_codeedit_8K_combined_ngram_pt1" "$W/keep_cng"
python3 - "$R/gh200d6_codeedit_8K_combined_ngram_pt1" <<'EOF'
import glob, gzip, json, sys
f = glob.glob(sys.argv[1] + "/perreq_*.json*")[0]
op = gzip.open if f.endswith(".gz") else open
d = json.load(op(f, "rt")); d[3]["token_ids"][2] += 1
json.dump(d, op(f, "wt"))
EOF
chk; RC=$?
check "a changed token is caught: exit 1, the prompt and position named" "[ $RC = 1 ] && grep -q 'cng     11 of 12 prompts identical   1 DIFFER' '$C' && grep -q 'first difference at token 2' '$C'"
rm -rf "$R/gh200d6_codeedit_8K_combined_ngram_pt1"; cp -r "$W/keep_cng" "$R/gh200d6_codeedit_8K_combined_ngram_pt1"
sed -i.bak 's/"dflash_pass_skipped": 40/"dflash_pass_skipped": 0/' "$R/gh200d6_codeedit_8K_combined_ngram_pt1/combined_drafter.jsonl"
chk; RC=$?
check "counts that contradict the mode are caught" "[ $RC = 1 ] && grep -q 'THESE COUNTS DO NOT FIT THE MODE' '$C' && grep -q 'cng: counts do not fit the mode' '$C'"
python3 "$CODE/dtai6_check.py" --results "$R" --wl qa --b 2K --piece t2 > "$W/check2.log" 2>&1; RC=$?
check "a piece with a failed arm is still read, and the failure shows" "grep -q 'arms found: off' '$W/check2.log' && grep -q 'sync fraction: needs arms' '$W/check2.log'"
python3 "$CODE/dtai6_check.py" --results "$R" --wl qa --b 2K --piece none > "$W/check3.log" 2>&1; RC=$?
check "a piece that is not there exits with a message" "[ $RC != 0 ] && grep -q 'nothing found' '$W/check3.log'"

echo
echo "$PASS passed, $FAIL failed"
[ "$FAIL" = "0" ]
