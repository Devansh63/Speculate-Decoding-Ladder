#!/bin/bash
# Offline tests for the DFlash resume test (dtai5): harness v5e, dtai5_job.sh,
# submit_dtai5.sh, push_dtai5.sh, dtai5_check.py. No GPU, no Slurm, no vLLM:
# the engine, nvidia-smi, sbatch and module are the stubs of test_dtai3.sh,
# built in a temporary directory (deleted at the end; KEEP=1 keeps it).
#
#   cd code && bash test_dtai5.sh
#
# The resume path needs chat mode, and chat mode needs a tokenizer. With
# QWEN_TOK pointing at the Qwen3-8B tokenizer directory (as test_dtai3.sh) the
# real template is used; without it a stub tokenizer stands in (one id per
# word), which tests the harness logic but not the template.
#
# Groups:
#   T1 syntax of every new file
#   T2 harness v5e without --resume-answers writes what v5d writes
#   T3 harness v5e resume mode: prefix appended, short answers skipped, ids,
#      guards
#   T4 dtai5_job.sh end to end (stub engine): three arms, settings, reruns
#   T5 submit_dtai5.sh: the plan, eligible counts, what sbatch receives
#   T6 dtai5_check.py on resumed runs synthesised from dtai3's stored cells
#
# What these tests cannot show: whether vLLM continues a half-written
# assistant turn the way an uninterrupted run would. The off arm of the job is
# that test.

set -u
CODE=$(cd "$(dirname "$0")" && pwd)
W=$(mktemp -d "${TMPDIR:-/tmp}/dtai5test.XXXXXX")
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
H5D=$CODE/run_benchmark.v5d.py; H5E=$CODE/run_benchmark.v5e.py
if [ "$HAVE_TOK" != "1" ]; then
  mkdir -p "$W/stub/transformers"
  cat > "$W/stub/transformers/__init__.py" <<'PYEOF'
class _Tok:
    chat_template = "stub-template"
    unk_token_id = 0
    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False):
        return " ".join("<|im_start|> " + m["role"] + " " + m["content"] + " <|im_end|>" for m in msgs) + " <|im_start|> assistant"
    def convert_tokens_to_ids(self, t):
        return {"<|im_end|>": 151645, "<|endoftext|>": 151643, "<|im_start|>": 151644}.get(t, 1000 + sum(map(ord, t)) % 5000)
    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [self.convert_tokens_to_ids(w) for w in text.split()]}
class AutoTokenizer:
    @staticmethod
    def from_pretrained(*a, **k):
        return _Tok()
PYEOF
  echo "NOTE: stub tokenizer in use (set QWEN_TOK for the real template)"
fi
# Workload files and a stored off-arm file in dtai3's layout: 12 prompts, answers of 20 to 240 tokens.
python3 - "$W" <<'PYEOF'
import gzip, json, os, sys
W = sys.argv[1]
for wl, b in (("qa", "2K"), ("codeedit", "8K")):
    os.makedirs(f"{W}/root/data/router/{wl}", exist_ok=True)
    with open(f"{W}/root/data/router/{wl}/{b}.jsonl", "w") as f:
        for i in range(14):
            f.write(json.dumps({"_id": f"p{i}", "context": f"Document {i}. " + "word " * 50}) + "\n")
    d = f"{W}/stored/gh200r_{wl}_{b}_t1_px"
    os.makedirs(d, exist_ok=True)
    reqs = [{"id": f"p{i}", "token_ids": [7000 + i * 1000 + j for j in range(20 * (i + 1))]} for i in range(12)]
    with gzip.open(f"{d}/perreq_off_{b}_k0_n12_s1234_c1_chat_j1.json.gz", "wt") as f:
        json.dump(reqs, f)
os.makedirs(f"{W}/stored/gh200r_qa_2K_t_psmoke", exist_ok=True)
with gzip.open(f"{W}/stored/gh200r_qa_2K_t_psmoke/perreq_off_2K_k0_n4_s1234_c1_chat_j0.json.gz", "wt") as f:
    json.dump([], f)
PYEOF
ANS=$W/stored/gh200r_qa_2K_t1_px/perreq_off_2K_k0_n12_s1234_c1_chat_j1.json.gz
printf '#!/bin/bash\necho "PIECE=$PIECE WL=$WL B=$B NS=${NS:-} $*" >> "%s/sbatch.log"; echo $((RANDOM + 500000))\n' "$W" > "$W/bin/sbatch"
chmod +x "$W/bin/sbatch"

echo "T1 syntax"
for f in dtai5_job.sh submit_dtai5.sh push_dtai5.sh test_dtai5.sh; do
  check "bash -n $f" "bash -n '$CODE/$f'"
done
for f in run_benchmark.v5e.py dtai5_check.py; do
  check "py_compile $f" "python3 -m py_compile '$CODE/$f'"
done
check "push_dtai5.sh writes results/gh200d5 only" "grep -q 'DST=results/gh200d5' '$CODE/push_dtai5.sh' && ! grep -q 'gh200d4\|gh200r_\|dtai4' '$CODE/push_dtai5.sh'"
check "v5e only adds lines to v5d" "[ \$(diff <(sed 's/v5d-2026-11-28/X/' '$H5D') <(sed 's/v5e-2026-12-04/X/' '$H5E') | grep -c '^<') = 0 ]"

echo "T2 harness v5e without resume == v5d"
for h in v5d v5e; do
  python3 "$CODE/run_benchmark.$h.py" --dataset "$D/qa/2K.jsonl" --model "$QWEN" --rung off --bucket 2K \
    --limit 3 --max-tokens 16 --max-num-seqs 1 --outdir "$W/t2_$h" --prompt-style context >/dev/null 2>&1
  python3 "$CODE/run_benchmark.$h.py" --dataset "$D/qa/2K.jsonl" --model "$QWEN" --rung off --bucket 2K \
    --limit 3 --max-tokens 16 --max-num-seqs 1 --outdir "$W/t2c_$h" --prompt-style context --prompt-format chat --max-model-len 40960 >/dev/null 2>&1
done
check "raw mode: same run_id, ids and prompt lengths; resume is null" "python3 -c \"
import json,glob
a=json.loads(open('$W/t2_v5d/results.jsonl').readline());b=json.loads(open('$W/t2_v5e/results.jsonl').readline())
qa=json.load(open(glob.glob('$W/t2_v5d/perreq_*')[0]));qb=json.load(open(glob.glob('$W/t2_v5e/perreq_*')[0]))
exit(not(a['run_id']==b['run_id'] and b['resume'] is None and b['harness'].startswith('v5e')
         and [(r['id'],r['prompt_tokens']) for r in qa]==[(r['id'],r['prompt_tokens']) for r in qb]))\""
check "chat mode: same run_id, ids and prompt lengths" "python3 -c \"
import json,glob
a=json.loads(open('$W/t2c_v5d/results.jsonl').readline());b=json.loads(open('$W/t2c_v5e/results.jsonl').readline())
qa=json.load(open(glob.glob('$W/t2c_v5d/perreq_*')[0]));qb=json.load(open(glob.glob('$W/t2c_v5e/perreq_*')[0]))
exit(not(a['run_id']==b['run_id'] and a['run_id'].endswith('_chat')
         and [(r['id'],r['prompt_tokens']) for r in qa]==[(r['id'],r['prompt_tokens']) for r in qb]))\""

echo "T3 harness v5e resume mode"
: > "$W/stub.log"
python3 "$H5E" --dataset "$D/qa/2K.jsonl" --model "$QWEN" --rung off --bucket 2K --limit 12 --max-tokens 256 \
  --max-num-seqs 1 --outdir "$W/t3" --prompt-style context --prompt-format chat --max-model-len 40960 \
  --no-prefix-caching --resume-answers "$ANS" --resume-n 32,128 > "$W/t3.log" 2>&1
python3 "$H5E" --dataset "$D/qa/2K.jsonl" --model "$QWEN" --rung off --bucket 2K --limit 12 --max-tokens 256 \
  --max-num-seqs 1 --outdir "$W/t3plain" --prompt-style context --prompt-format chat --max-model-len 40960 > /dev/null 2>&1
# answers are 20,40,...,240 tokens: N=32 needs 96 (p4..p11, 8 prompts), N=128 needs 192 (p9..p11, 3 prompts)
check "one request per eligible (prompt, N): 8 at N=32, 3 at N=128" "python3 -c \"
import json,glob
r=json.loads(open('$W/t3/results.jsonl').readline()); q=json.load(open(glob.glob('$W/t3/perreq_*')[0]))
exit(not(len(q)==11 and [x['id'] for x in q][:2]==['p4@32','p5@32'] and q[-1]['id']=='p11@128'
         and r['resume']['requests']==11 and r['resume']['skipped_per_n']=={'32':4,'128':9} and r['resume']['n']==[32,128]))\""
check "run_id ends _chat_rs32-128; requests carry base_id and resume_n" "python3 -c \"
import json,glob
r=json.loads(open('$W/t3/results.jsonl').readline()); q=json.load(open(glob.glob('$W/t3/perreq_*')[0]))
exit(not(r['run_id'].endswith('_chat_rs32-128') and q[0]['base_id']=='p4' and q[0]['resume_n']==32 and q[-1]['resume_n']==128))\""
check "each prompt is the templated prompt plus exactly N answer tokens" "python3 -c \"
import json,glob
p={x['id']:x['prompt_tokens'] for x in json.load(open(glob.glob('$W/t3plain/perreq_*')[0]))}
q=json.load(open(glob.glob('$W/t3/perreq_*')[0]))
exit(not all(x['prompt_tokens']==p[x['base_id']]+x['resume_n'] for x in q))\""
check "the engine got token-id prompts, prefix caching off, 256 new tokens" "grep -q '\"kinds\": \\[\"dict\"\\]' $W/stub.log && grep -q '\"enable_prefix_caching\": false' $W/stub.log && grep -q '\"max_tokens\": 256' $W/stub.log"
check "warm-up prompts are the two after the limit, without a prefix" "grep -q \"warmup (outside): \\['p12', 'p13'\\]\" $W/t3.log"
python3 "$H5E" --dataset "$D/qa/2K.jsonl" --model "$QWEN" --rung off --bucket 2K --limit 3 --max-num-seqs 1 \
  --outdir "$W/t3a" --prompt-style context --resume-answers "$ANS" --resume-n 32 > "$W/t3a.log" 2>&1
check "resume without chat format refused" "grep -q 'needs --prompt-format chat' $W/t3a.log && [ ! -f $W/t3a/results.jsonl ]"
python3 "$H5E" --dataset "$D/qa/2K.jsonl" --model "$QWEN" --rung off --bucket 2K --limit 3 --max-num-seqs 1 \
  --outdir "$W/t3b" --prompt-style context --prompt-format chat --resume-n 32 > "$W/t3b.log" 2>&1
check "--resume-n without --resume-answers refused" "grep -q 'needs --resume-answers' $W/t3b.log"
python3 "$H5E" --dataset "$D/qa/2K.jsonl" --model "$QWEN" --rung off --bucket 2K --limit 12 --max-num-seqs 1 \
  --outdir "$W/t3c" --prompt-style context --prompt-format chat --resume-answers "$ANS" --resume-n 512 > "$W/t3c.log" 2>&1
check "no eligible prompt: abort, no row" "grep -q 'no prompt has a stored answer' $W/t3c.log && [ ! -f $W/t3c/results.jsonl ]"
python3 "$H5E" --dataset "$D/qa/2K.jsonl" --model "$QWEN" --rung off --bucket 2K --limit 12 --max-num-seqs 1 \
  --outdir "$W/t3d" --prompt-style context --prompt-format chat \
  --resume-answers "$W/stored/gh200r_qa_2K_t_psmoke/perreq_off_2K_k0_n4_s1234_c1_chat_j0.json.gz" --resume-n 32 > "$W/t3d.log" 2>&1
check "an answers file that does not cover the prompts is refused" "grep -q 'held no requests\|have no stored answer' $W/t3d.log && [ ! -f $W/t3d/results.jsonl ]"
python3 "$H5E" --dataset "$D/qa/2K.jsonl" --model "$QWEN" --rung off --bucket 2K --limit 12 --max-tokens 256 --max-num-seqs 1 \
  --outdir "$W/t3e" --prompt-style context --prompt-format chat --max-model-len 300 --resume-answers "$ANS" --resume-n 32 > "$W/t3e.log" 2>&1
check "the length guard counts the prefix" "grep -q 'prompts too long' $W/t3e.log && grep -q '@32' $W/t3e.log"

echo "T4 dtai5_job.sh end to end (stub engine)"
job () { (cd "$CODE" && env LADDER_STORED="$W/stored" "$@" bash dtai5_job.sh) > "$W/job.log" 2>&1; }
R=$W/root/results
: > "$W/stub.log"; job PIECE=j1 WL=qa B=2K NS="32 128" LIM1=12
OUT=$R/gh200d5_qa_2K_rs_pj1
check "piece done, three rows in order off, n-gram 5, DFlash 7" "grep -q '^done' $W/job.log && python3 -c \"
import json;r=[json.loads(l) for l in open('$OUT/results.jsonl')]
exit(not([(x['rung'],x['k']) for x in r]==[('off',0),('ngram_gpu',5),('dflash',7)]))\""
check "all three: chat, prefix caching off, 256 tokens, same 11 requests, harness v5e" "python3 -c \"
import json;r=[json.loads(l) for l in open('$OUT/results.jsonl')]
exit(not all(x['prompt_format']=='chat' and x['resolved']['prefix_caching'] is False and x['max_tokens']==256
             and x['resume']['requests']==11 and x['harness'].startswith('v5e') and x['run_id'].endswith('_chat_rs32-128') or
             x['run_id'].endswith('_prsd_chat_rs32-128') for x in r))\""
check "per-step acceptance on the two speculative arms, none on off" "python3 -c \"
import json,glob
r=[json.loads(l) for l in open('$OUT/results.jsonl')]
q=[json.load(open('$OUT/'+x['perreq'])) for x in r]
exit(not('spec_decode_metrics' not in q[0][0] and all(y['spec_decode_metrics']['per_step_accepted']==[1,2,1] for y in q[1]+q[2])
         and r[0]['per_request_spec']=='none' and r[1]['per_request_spec']=='detailed'))\""
check "the stored answers came from the t1 cell, not the smoke piece" "grep -q 'stored answers: $W/stored/gh200r_qa_2K_t1_px/' $W/job.log"
check "compile cache printed" "grep -q 'COMPILE CACHE: in place, $W/cache' $W/job.log"
job PIECE=j1 WL=qa B=2K NS="32 128" LIM1=12
check "a rerun of a finished piece is skipped" "grep -q 'already has 3 of 3 rows; skipped' $W/job.log && [ \$(grep -c . $OUT/results.jsonl) = 3 ]"
mkdir -p "$R/gh200d5_qa_2K_rs_pj2" && echo '{}' > "$R/gh200d5_qa_2K_rs_pj2/results.jsonl"
job PIECE=j2 WL=qa B=2K NS="32" LIM1=12
check "a half-finished piece is refused, not appended to" "grep -q 'Move it aside and rerun' $W/job.log && [ \$(grep -c . $R/gh200d5_qa_2K_rs_pj2/results.jsonl) = 1 ]"
job PIECE=j3 WL=agent B=16K NS="32"
check "missing workload refused" "grep -q 'no workload' $W/job.log"
job PIECE=j4 WL=qa B=2K NS="32 x"
check "bad prefix list refused" "grep -q 'positive integers only' $W/job.log"
job PIECE=j5 WL=qa B=2K NS="32" LADDER_STORED="$W/nosuch"
check "no stored answers: refused before any arm" "grep -q 'expected one stored off-arm file' $W/job.log && [ ! -d $R/gh200d5_qa_2K_rs_pj5 ]"

echo "T5 submit_dtai5.sh"
sub () { (cd "$CODE" && env LADDER_STORED="$W/stored" PACE=0 "$@" bash submit_dtai5.sh); }
sub > "$W/p.log" 2>&1
check "plan: qa 2K and code edits 8K planned, agent 16K held (no file here), nothing submitted" "grep -q '^rsqa2 .*ok, walltime' $W/p.log && grep -q '^rsce8 .*ok, walltime' $W/p.log && grep -q '^rsag16 .*HELD: no ' $W/p.log && grep -q 'plan only' $W/p.log && [ ! -f $W/sbatch.log ]"
check "plan keeps only prefix lengths with enough long answers (32: 8 prompts; 128 and 512 dropped at MINN 5)" "grep -q '^rsqa2 *qa *2K *32 *8 ' $W/p.log"
sub MINN=3 GO=1 > "$W/g.log" 2>&1
check "MINN=3 keeps 128 (3 prompts); sbatch gets the piece, the prefixes and a dtai5 name" "grep -q 'PIECE=rsqa2 WL=qa B=2K NS=32 128 ' $W/sbatch.log && grep -q 'job-name=dtai5-qa_2K-prsqa2' $W/sbatch.log && grep -q 'logs/dtai5-rsqa2-%j.out' $W/sbatch.log && [ \$(grep -c . $W/sbatch.log) = 2 ]"
check "one GPU, 16 cores, 64g, at most 30 minutes" "grep -q -- '--nodes=1 --gpus-per-node=1 --cpus-per-task=16 --mem=64g' $W/sbatch.log && ! grep -q -- '--time=0[1-9]:' $W/sbatch.log"
check "nothing the dtai5 scripts execute names a dtai4 job, log or directory" "! grep -q 'dtai4\|gh200d4' $W/sbatch.log && ! grep -v '^ *#' '$CODE/submit_dtai5.sh' '$CODE/dtai5_job.sh' | grep -q 'dtai4\|gh200d4'"
echo "dtai5-qa_2K-prsqa2" > "$W/queued.txt"
: > "$W/sbatch.log"; sub GO=1 > "$W/r.log" 2>&1
check "a rerun skips a queued piece" "grep -q 'rsqa2 .*already queued, skipped' $W/r.log && ! grep -q 'PIECE=rsqa2' $W/sbatch.log"
rm -f "$W/queued.txt"

echo "T6 dtai5_check.py on resumed runs synthesised from stored cells"
if [ -d "$REPO/results/gh200r/gh200r_qa_2K_t1_pqa2s1" ] && [ -d "$REPO/results/gh200r/gh200r_qa_2K_a_pqa2s3" ]; then
  N=$W/new; mkdir -p "$N/gh200d5_qa_2K_rs_psyn" "$N/gh200d5_qa_2K_rs_pslow"
  python3 - "$REPO" "$N" <<'PYEOF'
import gzip, json, os, sys
sys.path.insert(0, os.path.join(sys.argv[1], "code"))
repo, new = sys.argv[1], sys.argv[2]
import importlib.util
spec = importlib.util.spec_from_file_location("chk", os.path.join(repo, "code", "dtai5_check.py")); chk = importlib.util.module_from_spec(spec); spec.loader.exec_module(chk)
g = chk.stored_cell(repo, "qa", "2K", ("t", "t0", "t1"), "off")
acc = {a: chk.stored_cell(repo, "qa", "2K", ("a", "a1", "a2"), a) for a in ("ng5", "df7")}
for piece, lose in (("syn", 0), ("slow", 1)):
    d = os.path.join(new, f"gh200d5_qa_2K_rs_p{piece}")
    for rung, k, arm in (("off", 0, "off"), ("ngram_gpu", 5, "ng5"), ("dflash", 7, "df7")):
        reqs = []
        for i, q in g.items():
            for n in (32, 128):
                if len(q["token_ids"]) < n + 64:
                    continue
                rec = {"id": f"{i}@{n}", "base_id": i, "resume_n": n, "token_ids": q["token_ids"][n:n + 256],
                       "gen_tokens": len(q["token_ids"][n:n + 256]),
                       "timing": {"prefill_s": 0.06 + (0.002 if arm == "df7" else 0), "decode_s": 1.0}}
                if arm != "off":
                    st = chk.steps_from(acc[arm][i]["spec_decode_metrics"]["per_step_accepted"], n + 1)
                    if lose and arm == "df7":       # a drafter that accepts nothing in its first two steps
                        st = [0, 0] + list(st)
                    rec["spec_decode_metrics"] = {"per_step_accepted": list(st)}
                reqs.append(rec)
        name = f"perreq_{arm}.json"
        json.dump(reqs, open(os.path.join(d, name), "w"))
        row = {"rung": rung, "k": k, "perreq": name, "resume": {"requests": len(reqs)}, "resolved": {"prefix_caching": False}}
        open(os.path.join(d, "results.jsonl"), "a").write(json.dumps(row) + "\n")
PYEOF
  (cd "$REPO" && python3 code/dtai5_check.py --new "$N" --csv "$W/resume.csv") > "$W/chk.log" 2>&1
  check "resumed off arm built from the stored answer matches on every request" "grep -A1 'gh200d5_qa_2K_rs_psyn' $W/chk.log | grep -q 'N=32: \\([0-9]*\\) requests. Resumed off arm writes the stored answer: \\1/\\1 over the next 64 tokens, \\1/\\1 over all'"
  check "a resumed run that is the stored run from N shows no deficit and no catch-up" "python3 -c \"
import csv
r=[x for x in csv.DictReader(open('$W/resume.csv')) if x['piece']=='syn']
exit(not(len(r)==4 and all(float(x['tokens_first1_diff'])==0 and float(x['tokens_first8_diff'])==0 and float(x['catch_up_plain_steps'])==0 and int(x['usable'])>=20 for x in r)))\""
  check "a drafter that accepts nothing in its first two steps needs 1 to 1.6 extra steps for 64 tokens (each lost step still yields one token), 1.3 to 2 plain steps of catch-up; the n-gram control stays at 0" "python3 -c \"
import csv
r={(x['arm'],x['n']):x for x in csv.DictReader(open('$W/resume.csv')) if x['piece']=='slow'}
d=r[('df7','32')]; n=r[('ng5','32')]
exit(not(float(d['tokens_first1_resumed'])==1.0 and float(d['tokens_first2_resumed'])==2.0 and float(d['tokens_first8_diff'])<0
         and 1.3<float(d['catch_up_plain_steps'])<2.0 and 1.0<float(d['extra_steps_for_64_tokens'])<1.6 and float(n['catch_up_plain_steps'])==0))\""
  check "start-up cost is the prefill difference in plain steps (0.002 s here, about a third of a step)" "python3 -c \"
import csv
r=[x for x in csv.DictReader(open('$W/resume.csv')) if x['piece']=='syn' and x['arm']=='df7']
exit(not all(0.2<float(x['startup_prefill_plain_steps'])<0.5 for x in r))\""
  check "no problems on complete pieces" "grep -q 'no problems found' $W/chk.log"
else
  skip "dtai5_check.py (the stored dtai3 cells are not in this clone)"
fi

echo
echo "passed $PASS, failed $FAIL, skipped $SKIPPED"
[ "$FAIL" -eq 0 ]
