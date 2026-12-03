#!/bin/bash
# Offline tests for the dtai4 job set (dtai4_job.sh, submit_dtai4.sh,
# push_dtai4.sh, dtai4_check.py). No GPU, no Slurm, no vLLM: the engine,
# nvidia-smi, sbatch and module are the stubs of test_dtai3.sh, built in a
# temporary directory (deleted at the end; KEEP=1 keeps it).
#
#   cd code && bash test_dtai4.sh
#
# Groups:
#   T1 syntax of every new file
#   T2 dtai4_job.sh: what every cell type hands router_cell.sh, and the three
#      compile-cache modes (in place, fresh, copy)
#   T3 the raw control cell (kr) end to end through harness v5d (stub engine)
#   T4 submit_dtai4.sh: the plan for steps 1, 2 and 7, cache choices, limits,
#      what sbatch receives
#   T5 dtai4_check.py on the repository's own stored cells
#
# What these tests cannot show: how vLLM behaves under each cache. That is
# what step 1 measures. The chat cells go through router_cell.sh unchanged;
# its own tests are in test_dtai3.sh.

set -u
CODE=$(cd "$(dirname "$0")" && pwd)
W=$(mktemp -d "${TMPDIR:-/tmp}/dtai4test.XXXXXX")
PASS=0; FAIL=0; SKIPPED=0
ok () { PASS=$((PASS + 1)); echo "  ok    $1"; }
bad () { FAIL=$((FAIL + 1)); echo "  FAIL  $1"; }
check () { if eval "$2"; then ok "$1"; else bad "$1"; fi; }
skip () { SKIPPED=$((SKIPPED + 1)); echo "  skip  $1"; }
cleanup () { [ "${KEEP:-0}" = "1" ] && echo "kept $W" || rm -rf "$W"; }
trap cleanup EXIT

mkdir -p "$W"/{bin,stub/vllm/config,stub/torch,venv/bin,root/data/router,root/logs,root/results,hf,cache}
QWEN=$W/hf/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218
DFL=$W/hf/models--z-lab--Qwen3-8B-DFlash-b16/snapshots/9b41424b7109f9c5413454f481b09a82b85333f4
mkdir -p "$QWEN" "$DFL"
printf '{"architectures":["DFlashDraftModel"],"num_hidden_layers":5}\n' > "$DFL/config.json"
HAVE_TOK=0
if [ -n "${QWEN_TOK:-}" ] && [ -f "$QWEN_TOK/tokenizer.json" ] && [ -f "$QWEN_TOK/tokenizer_config.json" ] \
   && python3 -c "import transformers, jinja2" 2>/dev/null; then
  cp "$QWEN_TOK/tokenizer.json" "$QWEN_TOK/tokenizer_config.json" "$QWEN/"
  [ -f "$QWEN_TOK/config.json" ] && cp "$QWEN_TOK/config.json" "$QWEN/"
  HAVE_TOK=1
elif [ -n "${QWEN_TOK:-}" ]; then
  echo "NOTE: QWEN_TOK is set but python3 here cannot import transformers and jinja2"
  echo "      (chat templates need jinja2); the chat-template tests will be skipped."
fi

cat > "$W/stub/vllm/__init__.py" <<'EOF'
__version__ = "0.33.0-stub"
import os, json, types
LOG = os.environ.get("STUB_LOG", "/dev/null")
class SamplingParams:
    def __init__(self, temperature=0.0, max_tokens=256, seed=0, ignore_eos=False, stop_token_ids=None,
                 logprobs=None):
        self.max_tokens, self.ignore_eos, self.stop_token_ids = max_tokens, ignore_eos, stop_token_ids
        self.logprobs = logprobs
        open(LOG, "a").write(json.dumps({"sp": {"max_tokens": max_tokens, "ignore_eos": ignore_eos,
                                                "stop": stop_token_ids, "logprobs": logprobs}}) + "\n")
class _Spec:
    def __init__(self, d):
        self.method = d.get("method"); self.num_speculative_tokens = d.get("num_speculative_tokens")
        self.num_speculative_tokens_per_batch_size = d.get("num_speculative_tokens_per_batch_size")
class LLM:
    def __init__(self, **kw):
        self.kw = kw; sc = kw.get("speculative_config"); NS = types.SimpleNamespace
        open(LOG, "a").write(json.dumps({"llm": {k: v for k, v in kw.items() if k != "speculative_config"},
                                         "spec": sc}) + "\n")
        self.llm_engine = NS(vllm_config=NS(use_v2_model_runner=True,
            scheduler_config=NS(max_num_seqs=kw.get("max_num_seqs"), async_scheduling=True),
            cache_config=NS(enable_prefix_caching=kw.get("enable_prefix_caching", True)),
            speculative_config=_Spec(sc) if sc else None))
        self.n = 0
    def generate(self, prompts, sp, use_tqdm=True):
        NS = types.SimpleNamespace; out = []
        kinds = sorted({type(p).__name__ for p in prompts})
        first = prompts[0]
        open(LOG, "a").write(json.dumps({"gen": len(prompts), "kinds": kinds,
            "head": (first.get("prompt_token_ids")[:3] if isinstance(first, dict) else first[:30])}) + "\n")
        m = NS(arrival_time=1.7e9, queued_ts=10.0, scheduled_ts=10.5, first_token_ts=12.0, last_token_ts=15.0,
               first_token_latency=2.0)
        prs = self.kw.get("per_request_spec_decode_metrics")
        for p in prompts:
            ids = p["prompt_token_ids"] if isinstance(p, dict) else list(range(max(1, len(p) // 4)))
            toks = list(range(min(sp.max_tokens, 8)))
            sm = NS(num_drafts=3, num_accepted_tokens=4, per_step_accepted=[1, 2, 1]) if prs else None
            # vLLM's shape: per position {token_id: Logprob(logprob, rank)}, top-N plus the chosen token
            lp = ([{t: NS(logprob=-0.1, rank=1), 1000 + t: NS(logprob=-2.5, rank=2)} for t in toks]
                  if getattr(sp, "logprobs", None) else None)
            out.append(NS(prompt_token_ids=ids, metrics=m,
                          outputs=[NS(token_ids=toks, finish_reason="stop", spec_decode_metrics=sm, logprobs=lp)]))
        self.n += len(prompts); return out
    def get_metrics(self):
        sc = self.kw.get("speculative_config")
        if not sc: return []
        M = types.SimpleNamespace
        return [M(name="vllm:spec_decode_num_drafts", value=self.n * 3),
                M(name="vllm:spec_decode_num_draft_tokens", value=self.n * 9),
                M(name="vllm:spec_decode_num_accepted_tokens", value=self.n * 4)]
EOF
: > "$W/stub/vllm/config/__init__.py"
printf 'XPRESS_ARCHITECTURES = frozenset()\n' > "$W/stub/vllm/config/speculative.py"
printf '__version__ = "2.14.0-stub"\nclass cuda:\n    @staticmethod\n    def is_available(): return False\n' > "$W/stub/torch/__init__.py"
ln -s "$(command -v python3)" "$W/venv/bin/python3"
: > "$W/venv/bin/activate"; : > "$W/venv/ladder_modules"
cat > "$W/bin/nvidia-smi" <<'EOF'
#!/bin/bash
case "$*" in *"-l 5"*) echo "timestamp, clocks.sm"; while true; do echo "t, 1980 MHz"; sleep 1; done ;; esac
case "$*" in *compute_cap*) echo "9.0"; exit 0 ;; esac
echo "NVIDIA GH200 480GB, 97871 MiB, 570.00"
EOF
printf '#!/bin/bash\necho "PIECE=$PIECE WL=$WL B=$B CELLS=$CELLS LIM1=${LIM1:-} $*" >> "%s/sbatch.log"; echo $((RANDOM + 500000))\n' "$W" > "$W/bin/sbatch"
printf '#!/bin/bash\nexit 0\n' > "$W/bin/module"
printf '#!/bin/bash\ncat "%s/queued.txt" 2>/dev/null\n' "$W" > "$W/bin/squeue"
chmod +x "$W"/bin/*

# Small workload files in the builder's layout.
python3 - "$W/root/data/router" <<'EOF'
import json, os, sys
root = sys.argv[1]
def put(wl, b, rows):
    os.makedirs(os.path.join(root, wl), exist_ok=True)
    with open(os.path.join(root, wl, b + ".jsonl"), "w") as f:
        for r in rows: f.write(json.dumps(r) + "\n")
ctx = lambda i, n=200: {"_id": f"p{i}", "context": f"Document {i}. " + "word " * n + "\nQuestion: what?"}
for wl, b, n in [("qa", "2K", 130), ("qa", "8K", 60), ("qa", "16K", 66), ("qa", "32K", 50), ("ragquote", "2K", 64),
                 ("code", "16K", 27), ("mix", "mix", 66), ("codeedit", "nat", 52)]:
    put(wl, b, [ctx(i) for i in range(n)])
put("chat", "2K", [{"_id": f"c{i}", "messages": [{"role": "user", "content": f"hi {i}"},
                    {"role": "assistant", "content": "hello"}, {"role": "user", "content": "more please"}]}
                   for i in range(52)])
put("toolong", "2K", [ctx(i, 6000) for i in range(10)])
EOF

export PATH="$W/bin:$PATH" PYTHONPATH="$W/stub" LADDER_TEST_HOST=1 USER=tester ACCOUNT=acct
export LADDER_ROOT="$W/root" LADDER_VENV="$W/venv" LADDER_HF="$W/hf" LADDER_CACHE="$W/cache" \
       LADDER_CAPS=90 LADDER_MRV2=1 VLLM_USE_V2_MODEL_RUNNER=1 STUB_LOG="$W/stub.log"
D=$W/root/data/router
REPO=$(cd "$CODE/.." && pwd)
# Extra workload files this job set reads.
python3 - "$W/root/data" <<'PYEOF'
import json, os, sys
root = sys.argv[1]
def put(path, n):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for i in range(n):
            f.write(json.dumps({"_id": f"p{i}", "context": f"Document {i}. " + "word " * 200}) + "\n")
put(os.path.join(root, "router", "agent", "16K.jsonl"), 52)
put(os.path.join(root, "router", "codeedit", "8K.jsonl"), 52)
put(os.path.join(root, "router", "ragquote", "16K.jsonl"), 64)
put(os.path.join(root, "tasks", "summ", "longbench_v2_2K.jsonl"), 60)
PYEOF
mkdir -p "$W/sahilcache/torch_compile_cache/torch_aot_compile/aaaabbbbccccdddd"
echo graph > "$W/sahilcache/torch_compile_cache/torch_aot_compile/aaaabbbbccccdddd/model"
printf '#!/bin/bash\necho "PIECE=$PIECE WL=$WL B=$B CELLS=$CELLS LIM1=${LIM1:-} CACHE_FROM=${CACHE_FROM:-} CACHE_LABEL=${CACHE_LABEL:-} LADDER_CACHE=$LADDER_CACHE $*" >> "%s/sbatch.log"; echo $((RANDOM + 500000))\n' "$W" > "$W/bin/sbatch"
chmod +x "$W/bin/sbatch"

echo "T1 syntax"
for f in dtai4_job.sh submit_dtai4.sh push_dtai4.sh test_dtai4.sh; do
  check "bash -n $f" "bash -n '$CODE/$f'"
done
check "py_compile dtai4_check.py" "python3 -m py_compile '$CODE/dtai4_check.py'"
check "push_dtai4.sh writes results/gh200d4 only" "grep -q 'DST=results/gh200d4' '$CODE/push_dtai4.sh' && ! grep -q 'gh200r' '$CODE/push_dtai4.sh'"

echo "T2 dtai4_job.sh cell settings and compile cache"
cat > "$W/cell_stub.sh" <<'SHEOF'
#!/bin/bash
echo "$(basename "$LADDER_OUT")|$BUCKET|${CONC:-}|${LIMIT:-}|${SKIP_OFF:-}|${PERREQ:-}|${PC:-}|${K_NGRAM_GPU:-}|${K_DFLASH:-}|$(basename "$LADDER_DATA")|$LADDER_CACHE" >> "$CELLLOG"
SHEOF
chmod +x "$W/cell_stub.sh"
job () { (cd "$CODE" && env LADDER_CELL="$W/cell_stub.sh" CELLLOG="$W/cells.log" "$@" bash dtai4_job.sh) > "$W/job.log" 2>&1; }
R=$W/root/results
: > "$W/cells.log"; job PIECE=x1 WL=qa B=2K CELLS="kc a15 t15"
check "kc: batch 1, 50 prompts, off and DFlash 15 only" "grep -q '^gh200d4_qa_2K_kc_px1|2K|1|50|||||15|qa|$W/cache$' $W/cells.log"
check "a15: no off, detailed, DFlash 15 only" "grep -q '^gh200d4_qa_2K_a15_px1|2K|1|50|1|detailed|||15|qa|' $W/cells.log"
check "t15: no off, no per-request acceptance" "grep -q '^gh200d4_qa_2K_t15_px1|2K|1|50|1||||15|qa|' $W/cells.log"
check "in-place cache printed and written to setup.jsonl" "grep -q 'COMPILE CACHE: label=own mode=in-place path=$W/cache' $W/job.log && python3 -c \"
import json;r=json.loads(open('$R/gh200d4_qa_2K_kc_px1/setup.jsonl').readline())
exit(not(r['cache_label']=='own' and r['cache_mode']=='in-place' and r['cache_path']=='$W/cache' and r['cell']=='kc'))\""
: > "$W/cells.log"; job PIECE=x2 WL=agent B=16K CELLS="c8n c8d"
check "c8n: 8 requests, 50 prompts (52 rows), off and n-gram 5 11" "grep -q '^gh200d4_agent_16K_c8n_px2|16K|8|50||||5 11||agent|' $W/cells.log"
check "c8d: no off, DFlash 4 7 15" "grep -q '^gh200d4_agent_16K_c8d_px2|16K|8|50|1||||4 7 15|agent|' $W/cells.log"
: > "$W/cells.log"; job PIECE=x3 WL=ragquote B=16K CELLS="c4n"
check "ragquote under load: 62 prompts, prefix caching off" "grep -q '^gh200d4_ragquote_16K_c4n_px3|16K|4|62|||off|5 11||ragquote|' $W/cells.log"
job PIECE=x4 WL=agent B=16K CELLS="c8"
check "a whole load cell is refused (halves only)" "grep -q 'unknown cell c8' $W/job.log && grep -q INCOMPLETE $W/job.log"
: > "$W/cells.log"; job PIECE=x5 WL=qa B=2K CELLS="kc" CACHE_FROM=fresh CACHE_LABEL=fresh
check "fresh cache: a new empty directory, handed to the cell" "grep -q 'label=fresh mode=fresh path=$W/root/cache_trials/fresh-x5-nojob' $W/job.log && grep -q '0 files before the first arm' $W/job.log && grep -q '|$W/root/cache_trials/fresh-x5-nojob$' $W/cells.log"
job PIECE=x5 WL=qa B=2K CELLS="t15" CACHE_FROM=fresh CACHE_LABEL=fresh
check "fresh cache: an existing empty directory is accepted" "grep -q 'cell t15 exit=0' $W/job.log"
echo x > "$W/root/cache_trials/fresh-x5-nojob/used"
job PIECE=x5 WL=qa B=2K CELLS="a15" CACHE_FROM=fresh CACHE_LABEL=fresh
check "fresh cache: a non-empty directory is refused" "grep -q 'must start empty' $W/job.log"
BEFORE=$(find "$W/sahilcache" -type f | wc -l | tr -d ' ')
: > "$W/cells.log"; job PIECE=x6 WL=qa B=2K CELLS="kc" CACHE_FROM="copy:$W/sahilcache" CACHE_LABEL=sahil
check "copied cache: the job runs on a copy holding the source's graphs" "grep -q 'label=sahil mode=copy path=$W/root/cache_trials/copy-sahil-x6-nojob copied-from=$W/sahilcache' $W/job.log && [ -f $W/root/cache_trials/copy-sahil-x6-nojob/torch_compile_cache/torch_aot_compile/aaaabbbbccccdddd/model ] && grep -q 'compiled graphs: aaaabbbbcccc' $W/job.log"
check "copied cache: the source is not written" "[ \$(find $W/sahilcache -type f | wc -l | tr -d ' ') = $BEFORE ]"
check "copied cache: setup.jsonl names the source" "python3 -c \"
import json;r=json.loads(open('$R/gh200d4_qa_2K_kc_px6/setup.jsonl').readline())
exit(not(r['cache_label']=='sahil' and r['cache_mode']=='copy' and r['cache_source']=='$W/sahilcache' and r['cache_files_before']==1))\""
job PIECE=x7 WL=qa B=2K CELLS="kc" CACHE_FROM="copy:$W/nosuch" CACHE_LABEL=sahil
check "a cache that cannot be read is refused before any arm" "grep -q 'cannot read the cache to copy' $W/job.log && [ ! -d $R/gh200d4_qa_2K_kc_px7 ]"
job PIECE=x8 WL=qa B=2K CELLS="kc" CACHE_FROM=other
check "unknown CACHE_FROM refused" "grep -q \"CACHE_FROM='other'\" $W/job.log"
job PIECE=x9 WL=summ B=2K CELLS="kr kc"
check "kr cannot share a piece with a chat cell" "grep -q 'holds the kr cell only' $W/job.log"
mkdir -p "$R/gh200d4_qa_2K_kc_px10"; printf '{}\n{}\n' > "$R/gh200d4_qa_2K_kc_px10/results.jsonl"
: > "$W/cells.log"; job PIECE=x10 WL=qa B=2K CELLS="kc a15"
check "a rerun skips a cell that already has a row per arm" "grep -q 'cell kc already has 2 of 2 rows; skipped' $W/job.log && ! grep -q '_kc_px10' $W/cells.log && grep -q '_a15_px10' $W/cells.log"
job PIECE=x11 WL=nosuch B=2K CELLS="kc"
check "missing workload refused" "grep -q 'no workload' $W/job.log"
job PIECE=x-12 WL=qa B=2K CELLS="kc"
check "bad piece tag refused" "grep -q 'letters and digits only' $W/job.log"

echo "T3 the raw control cell (kr) through harness v5d"
: > "$W/stub.log"
(cd "$CODE" && PIECE=e2e WL=summ B=2K CELLS="kr" LIM1=3 CACHE_FROM=fresh CACHE_LABEL=fresh bash dtai4_job.sh) > "$W/kr.log" 2>&1
KR=$R/gh200d4_summ_2K_kr_pe2e
check "piece done, cell kr exit 0" "grep -q '^done' $W/kr.log && grep -q 'cell kr exit=0' $W/kr.log"
check "two rows: off then DFlash k 15, with the repeat cells' run ids" "python3 -c \"
import json;r=[json.loads(l) for l in open('$KR/results.jsonl')]
exit(not([x['run_id'] for x in r]==['off_2K_k0_n3_s1234_c1','dflash_2K_k15_n3_s1234_c1']))\""
check "raw format, 256 tokens, ignore-eos, context style, default model length" "python3 -c \"
import json;r=[json.loads(l) for l in open('$KR/results.jsonl')]
exit(not all(x['prompt_format']=='raw' and x['max_tokens']==256 and x['ignore_eos'] and x['prompt_style']=='context' for x in r))\" && grep -q '\"ignore_eos\": true' $W/stub.log && grep -q '\"max_model_len\": 33792' $W/stub.log"
check "the engine got text prompts, not token ids" "grep -q '\"kinds\": \\[\"str\"\\]' $W/stub.log"
check "warm-up prompts are outside the measured three" "python3 -c \"
import json;r=json.loads(open('$KR/results.jsonl').readline());exit(not(r['warmup']['ids']==['p3','p4'] and r['warmup']['measured_too']==[]))\""
check "setup.jsonl written for the raw cell" "grep -q '\"cell\":\"kr\"' $KR/setup.jsonl && grep -q '\"cache_mode\":\"fresh\"' $KR/setup.jsonl"
(cd "$CODE" && PIECE=e2e WL=summ B=2K CELLS="kr" LIM1=3 bash dtai4_job.sh) > "$W/kr2.log" 2>&1
check "a rerun of kr is skipped, rows unchanged" "grep -q 'cell kr already has 2 of 2 rows; skipped' $W/kr2.log && [ \$(grep -c . $KR/results.jsonl) = 2 ]"

echo "T4 submit_dtai4.sh"
sub () { (cd "$CODE" && env SAHIL_CACHE="$W/sahilcache" DEVANSH_CACHE="$W/cache" PACE=0 "$@" bash submit_dtai4.sh); }
sub STEP=1 > "$W/p1.log" 2>&1
check "step 1: six pieces, plan only" "[ \$(grep -c 'ok, walltime' $W/p1.log) = 6 ] && grep -q 'plan only' $W/p1.log && [ ! -f $W/sbatch.log ]"
check "step 1: the chat cell and the raw control under each of three caches" "[ \$(grep -c ' kc ' $W/p1.log) = 3 ] && [ \$(grep -c ' kr ' $W/p1.log) = 3 ] && grep -q 'k15S .* sahil ' $W/p1.log && grep -q 'r15D .* devansh ' $W/p1.log && grep -q 'k15F .* fresh ' $W/p1.log"
sub STEP=1 GO=1 > "$W/g1.log" 2>&1
check "step 1 GO: six sbatch calls" "[ \$(grep -c . $W/sbatch.log) = 6 ]"
check "a teammate's cache is copied, never used in place" "grep -q 'PIECE=k15S WL=qa B=2K CELLS=kc LIM1=50 CACHE_FROM=copy:$W/sahilcache CACHE_LABEL=sahil ' $W/sbatch.log"
check "this user's own cache is used in place" "grep -q 'PIECE=k15D .* CACHE_FROM=asis CACHE_LABEL=devansh LADDER_CACHE=$W/cache ' $W/sbatch.log"
check "fresh cache requested for the F pieces" "grep -q 'PIECE=r15F WL=summ B=2K CELLS=kr LIM1=50 CACHE_FROM=fresh CACHE_LABEL=fresh ' $W/sbatch.log"
check "one GPU, 16 cores, 64g, ghx4, dtai4 job name" "grep -q -- '--partition=ghx4 --account=acct --nodes=1 --gpus-per-node=1 --cpus-per-task=16 --mem=64g' $W/sbatch.log && grep -q 'job-name=dtai4-qa_2K-pk15S' $W/sbatch.log"
sub STEP=1 SAHIL_CACHE="$W/nosuch" > "$W/p1b.log" 2>&1
check "an unreadable cache holds its pieces, the rest still plan" "[ \$(grep -c 'HELD: cannot read the sahil cache' $W/p1b.log) = 2 ] && [ \$(grep -c 'ok, walltime' $W/p1b.log) = 4 ]"
: > "$W/sbatch.log"; sub STEP=2 GO=1 > "$W/g2.log" 2>&1
check "step 2: 18 pieces (3 workloads x 3 concurrencies x 2 halves)" "[ \$(grep -c 'ok, walltime' $W/g2.log) = 18 ] && [ \$(grep -c . $W/sbatch.log) = 18 ]"
check "step 2: both halves of every concurrency, own cache in place" "grep -q 'PIECE=ag16c4n WL=agent B=16K CELLS=c4n ' $W/sbatch.log && grep -q 'PIECE=rq16c16d WL=ragquote B=16K CELLS=c16d ' $W/sbatch.log && [ \$(grep -c 'CACHE_FROM=asis CACHE_LABEL=own' $W/sbatch.log) = 18 ]"
check "no piece of steps 1 and 2 asks for more than 30 minutes" "! grep -q -- '--time=0[1-9]:' $W/sbatch.log && ! grep -q 'does not fit' $W/g2.log $W/g1.log"
echo "dtai4-agent_16K-pag16c4n" > "$W/queued.txt"
mkdir -p "$R/gh200d4_agent_16K_c4d_pag16c4d" && echo '{}' > "$R/gh200d4_agent_16K_c4d_pag16c4d/results.jsonl"
: > "$W/sbatch.log"; sub STEP=2 ONLY="ag16c4n ag16c4d ag16c8n" GO=1 > "$W/r2.log" 2>&1
check "a rerun skips pieces queued or with results" "grep -q 'ag16c4n .*already queued, skipped' $W/r2.log && grep -q 'ag16c4d .*results exist, skipped' $W/r2.log && [ \$(grep -c . $W/sbatch.log) = 1 ] && grep -q 'PIECE=ag16c8n ' $W/sbatch.log"
rm -f "$W/queued.txt"
sub STEP=7 > "$W/p7.log" 2>&1
check "step 7 refuses to plan without CACHE" "grep -q 'STEP=7 needs CACHE' $W/p7.log"
: > "$W/sbatch.log"; sub STEP=7 CACHE=fresh GO=1 > "$W/g7.log" 2>&1
check "step 7: one a15 piece per batch-1 file present, the rest held" "grep -q 'PIECE=rqa2K WL=qa B=2K CELLS=a15 LIM1=50 CACHE_FROM=fresh CACHE_LABEL=fresh ' $W/sbatch.log && grep -q 'PIECE=rragquote16K WL=ragquote B=16K CELLS=a15 LIM1=62 ' $W/sbatch.log && grep -q 'HELD: no .*/summ/2K.jsonl' $W/g7.log"
check "step 7: 54 files planned or held, none over 30 minutes" "[ \$(grep -c ' a15 ' $W/g7.log) = 54 ] && ! grep -q 'does not fit' $W/g7.log"
sub STEP=7 CACHE=sahil ONLY=rqa2K > "$W/p7s.log" 2>&1
check "step 7 with CACHE=sahil plans a copy of that cache" "grep -q 'rqa2K .* sahil .*ok, walltime' $W/p7s.log"
sub STEP=3 > "$W/p3.log" 2>&1
check "an unknown step is refused" "grep -q \"STEP='3'\" $W/p3.log"

echo "T5 dtai4_check.py on stored cells"
if [ -d "$REPO/results/gh200r/gh200r_qa_2K_t1_pqa2s1" ] && [ -d "$REPO/results/gh200/gh200v2_tsumm_2K_psummrep" ]; then
  N=$W/new; mkdir -p "$N/gh200d4_qa_2K_kc_pk15D" "$N/gh200d4_summ_2K_kr_pr15S" "$N/gh200d4_qa_2K_a15_prqa2K"
  python3 - "$REPO" "$N" <<'PYEOF'
import json, os, shutil, sys
repo, new = sys.argv[1], sys.argv[2]
def take(src, dst, keep):
    for line in open(os.path.join(repo, src, "results.jsonl")):
        r = json.loads(line)
        if (r["rung"], r["k"]) in keep:
            open(os.path.join(new, dst, "results.jsonl"), "a").write(line)
            for ext in (".gz", ""):
                p = os.path.join(repo, src, r["perreq"] + ext)
                if os.path.exists(p):
                    shutil.copy(p, os.path.join(new, dst)); break
take("results/gh200r/gh200r_qa_2K_t1_pqa2s1", "gh200d4_qa_2K_kc_pk15D", {("off", 0)})
take("results/gh200r/gh200r_qa_2K_t2_pqa2s2", "gh200d4_qa_2K_kc_pk15D", {("dflash", 15)})
take("results/gh200/gh200v2_tsumm_2K_psummrep", "gh200d4_summ_2K_kr_pr15S", {("off", 0), ("dflash", 15)})
take("results/gh200r/gh200r_qa_2K_a_pqa2s3", "gh200d4_qa_2K_a15_prqa2K", {("dflash", 15)})
for d, lab in (("gh200d4_qa_2K_kc_pk15D", "devansh"), ("gh200d4_summ_2K_kr_pr15S", "sahil"), ("gh200d4_qa_2K_a15_prqa2K", "devansh")):
    open(os.path.join(new, d, "setup.jsonl"), "w").write(json.dumps({"cache_label": lab, "cache_mode": "in-place", "host": "gh001.x", "job": "1"}) + "\n")
PYEOF
  (cd "$REPO" && python3 code/dtai4_check.py --new "$N") > "$W/chk.log" 2>&1
  check "dtai3's own QA 2K cell: off anchored 50/50, k 15 reported not lossless" "grep -A6 'gh200d4_qa_2K_kc_pk15D' $W/chk.log | grep -q 'off arm equals the stored off arm:        50/50' && grep -A6 'gh200d4_qa_2K_kc_pk15D' $W/chk.log | grep -q 'NOT lossless here (cache devansh/in-place)'"
  check "the 18 Nov repeat cell: k 15 reported lossless, 50/50" "grep -A6 'gh200d4_summ_2K_kr_pr15S' $W/chk.log | grep -q 'DFlash k 15 writes this run.s off tokens: 50/50' && grep -A6 'gh200d4_summ_2K_kr_pr15S' $W/chk.log | grep -q 'LOSSLESS here (cache sahil/in-place)'"
  check "a15 cell scored against dtai3's stored off arm" "grep -A2 'gh200d4_qa_2K_a15_prqa2K' $W/chk.log | grep -q 'DFlash k 15 writes the stored off tokens: [0-9]*/50'"
  check "no problems on complete cells" "grep -q 'no problems found' $W/chk.log"
  rm "$N"/gh200d4_qa_2K_a15_prqa2K/perreq_*
  check "a missing per-request file is reported and the exit code is 1" "! (cd '$REPO' && python3 code/dtai4_check.py --new '$N' > '$W/chk2.log' 2>&1) && grep -q 'per-request file .* missing' $W/chk2.log"
else
  skip "dtai4_check.py (the stored dtai3 and dtai2 cells are not in this clone)"
fi

echo
echo "passed $PASS, failed $FAIL, skipped $SKIPPED"
[ "$FAIL" -eq 0 ]
