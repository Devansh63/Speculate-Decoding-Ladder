#!/bin/bash
# Offline tests for the dtai7 job set: dtai7_cell.sh, dtai7_job.sh,
# dtai7_plan.py, submit_dtai7.sh, push_dtai7.sh, make_dflash_window.py,
# dtai7_check.py and ngram_replay_d7.py. No GPU, no Slurm, no vLLM: the engine,
# nvidia-smi, sbatch, squeue and module are stubs built in a temporary
# directory (deleted at the end; KEEP=1 keeps it).
#
#   cd code && bash test_dtai7.sh
#   QWEN_TOK=<dir with Qwen3-8B tokenizer.json> bash test_dtai7.sh     # adds the chat-format end-to-end groups
#   VLLM_DFLASH_SRC=<vllm v0.33.0 qwen3_dflash.py> bash test_dtai7.sh  # window checks against the real source
#
# Groups:
#   T1 syntax of every new file
#   T2 dtai7_cell.sh: bucket labels, temperature, default draft lengths
#   T3 dtai7_job.sh: what every cell type hands dtai7_cell.sh, call by call
#   T4 make_dflash_window.py: the copy, its links, and the check against the
#      engine's resolver (a stand-in, or the real v0.33.0 file)
#   T5 dtai7_plan.py: every step's pieces, walltimes, held files
#   T6 submit_dtai7.sh: plan, GO, window copies made and checked, reruns
#   T7 end to end through harness v5d in chat format (needs QWEN_TOK):
#      every cell type, then dtai7_check.py on what it wrote, then a rerun
#   T8 push_dtai7.sh into a scratch clone
#   T9 ngram_replay_d7.py on T7's cells (needs QWEN_TOK)
#
# What these tests cannot show: anything about vLLM itself, above all whether
# the windowed head runs on the GPU as the source says. The smoke step is the
# first test of that.

set -u
CODE=$(cd "$(dirname "$0")" && pwd)
W=$(mktemp -d "${TMPDIR:-/tmp}/dtai7test.XXXXXX")
PASS=0; FAIL=0; SKIPPED=0
ok () { PASS=$((PASS + 1)); echo "  ok    $1"; }
bad () { FAIL=$((FAIL + 1)); echo "  FAIL  $1"; }
check () { if eval "$2"; then ok "$1"; else bad "$1"; fi; }
skip () { SKIPPED=$((SKIPPED + 1)); echo "  skip  $1"; }
cleanup () { [ "${KEEP:-0}" = "1" ] && echo "kept $W" || rm -rf "$W"; }
trap cleanup EXIT

mkdir -p "$W"/{bin,stub/vllm/config,stub/vllm/model_executor/models,stub/torch,venv/bin,root/data/dtai7,root/data/router,root/logs,root/results,hf,cache}
QWEN=$W/hf/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218
DFL=$W/hf/models--z-lab--Qwen3-8B-DFlash-b16/snapshots/9b41424b7109f9c5413454f481b09a82b85333f4
mkdir -p "$QWEN" "$DFL"
# The DFlash head's real config.json fields that matter here (Hugging Face, revision 9b41424b).
cat > "$DFL/config.json" <<'EOF'
{"architectures": ["DFlashDraftModel"], "block_size": 16, "dflash_config": {"mask_token_id": 151669,
 "target_layer_ids": [1, 9, 17, 25, 33]}, "layer_types": ["full_attention", "full_attention", "full_attention",
 "full_attention", "full_attention"], "num_hidden_layers": 5, "sliding_window": null, "use_sliding_window": false,
 "model_type": "qwen3"}
EOF
echo weights > "$DFL/model.safetensors"
HAVE_TOK=0
if [ -n "${QWEN_TOK:-}" ] && [ -f "$QWEN_TOK/tokenizer.json" ] && python3 -c "import transformers, jinja2" 2>/dev/null; then
  cp "$QWEN_TOK"/tokenizer.json "$QWEN_TOK"/tokenizer_config.json "$QWEN/"
  [ -f "$QWEN_TOK/config.json" ] && cp "$QWEN_TOK/config.json" "$QWEN/"
  HAVE_TOK=1
fi

# ---- stubs
cat > "$W/stub/vllm/__init__.py" <<'EOF'
__version__ = "0.33.0-stub"
import os, json, types
LOG = os.environ.get("STUB_LOG", "/dev/null")
class SamplingParams:
    def __init__(self, temperature=0.0, max_tokens=256, seed=0, ignore_eos=False, stop_token_ids=None, logprobs=None):
        self.max_tokens, self.ignore_eos, self.stop_token_ids, self.logprobs = max_tokens, ignore_eos, stop_token_ids, logprobs
        self.temperature = temperature
        open(LOG, "a").write(json.dumps({"sp": {"max_tokens": max_tokens, "temperature": temperature,
                                                "logprobs": logprobs}}) + "\n")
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
        prs = self.kw.get("per_request_spec_decode_metrics")
        for j, p in enumerate(prompts):
            ids = p["prompt_token_ids"] if isinstance(p, dict) else list(range(max(1, len(p) // 4)))
            toks = list(range(min(sp.max_tokens, 9)))
            m = NS(arrival_time=1.7e9, queued_ts=10.0, scheduled_ts=10.0 + 0.01 * j, first_token_ts=12.0,
                   last_token_ts=15.0 + 0.01 * j, first_token_latency=2.0)
            sm = NS(num_drafts=4, num_accepted_tokens=4, per_step_accepted=[1, 2, 1, 0]) if prs else None
            lp = ([{t: NS(logprob=-0.1, rank=1), 1000 + t: NS(logprob=-2.5, rank=2)} for t in toks]
                  if getattr(sp, "logprobs", None) else None)
            out.append(NS(prompt_token_ids=ids, metrics=m,
                          outputs=[NS(token_ids=toks, finish_reason="stop", spec_decode_metrics=sm, logprobs=lp)]))
        self.n += len(prompts); return out
    def get_metrics(self):
        sc = self.kw.get("speculative_config")
        if not sc: return []
        M = types.SimpleNamespace
        return [M(name="vllm:spec_decode_num_drafts", value=self.n * 4),
                M(name="vllm:spec_decode_num_draft_tokens", value=self.n * 28),
                M(name="vllm:spec_decode_num_accepted_tokens", value=self.n * 4)]
EOF
: > "$W/stub/vllm/config/__init__.py"
printf 'XPRESS_ARCHITECTURES = frozenset()\n' > "$W/stub/vllm/config/speculative.py"
: > "$W/stub/vllm/model_executor/__init__.py"; : > "$W/stub/vllm/model_executor/models/__init__.py"
if [ -n "${VLLM_DFLASH_SRC:-}" ] && [ -f "$VLLM_DFLASH_SRC" ]; then
  cp "$VLLM_DFLASH_SRC" "$W/stub/vllm/model_executor/models/qwen3_dflash.py"; REAL_SRC=1
else
  # A stand-in with the same rules as v0.33.0's two resolvers (dflash_config.use_swa
  # forces a window on every layer; causal only where a layer is sliding by
  # layer_types or dflash_config.causal says so), written for this test.
  cat > "$W/stub/vllm/model_executor/models/qwen3_dflash.py" <<'EOF'
import torch  # never executed by make_dflash_window.py, which reads this file without importing it
_SLIDING_ATTENTION = "sliding_attention"
def _dflash_layer_causal(config: Qwen3Config, layer_idx: int) -> bool:
    c = getattr(config, "is_causal", None)
    if c is not None:
        return bool(c)
    o = (getattr(config, "dflash_config", None) or {}).get("causal")
    if o is not None:
        return bool(o)
    lt = getattr(config, "layer_types", None)
    return bool(lt) and lt[layer_idx] == _SLIDING_ATTENTION
def _resolve_layer_attention(config: Qwen3Config, layer_idx: int) -> tuple[int | None, bool]:
    dc = getattr(config, "dflash_config", None) or {}
    lt = getattr(config, "layer_types", None)
    use = dc.get("use_swa", False)
    anyw = bool(lt) and any(x == _SLIDING_ATTENTION for x in lt)
    slide = use if (lt is None or (use and not anyw)) else lt[layer_idx] == _SLIDING_ATTENTION
    w = dc.get("swa_window_size", getattr(config, "sliding_window", None)) if slide else None
    return w, _dflash_layer_causal(config, layer_idx)
EOF
  REAL_SRC=0
fi
printf '__version__ = "2.14.0-stub"\nclass cuda:\n    @staticmethod\n    def is_available(): return False\n' > "$W/stub/torch/__init__.py"
ln -s "$(command -v python3)" "$W/venv/bin/python3"
: > "$W/venv/bin/activate"; : > "$W/venv/ladder_modules"
cat > "$W/bin/nvidia-smi" <<'EOF'
#!/bin/bash
case "$*" in *"-l 5"*) echo "timestamp, clocks.sm"; while true; do echo "t, 1980 MHz"; sleep 1; done ;; esac
case "$*" in *compute_cap*) echo "9.0"; exit 0 ;; esac
echo "NVIDIA GH200 480GB, 97871 MiB, 570.00"
EOF
printf '#!/bin/bash\necho "PIECE=$PIECE WL=$WL SRC=$SRC B=$B CELLS=$CELLS LIM1=${LIM1:-} $*" >> "%s/sbatch.log"; echo $((RANDOM + 500000))\n' "$W" > "$W/bin/sbatch"
printf '#!/bin/bash\nexit 0\n' > "$W/bin/module"
printf '#!/bin/bash\ncat "%s/queued.txt" 2>/dev/null\n' "$W" > "$W/bin/squeue"
chmod +x "$W"/bin/*

# ---- small workload files in the builders' layout
python3 - "$W/root/data" <<'EOF'
import json, os, sys
root = sys.argv[1]
def put(sub, wl, b, n, extra=None):
    d = os.path.join(root, sub, wl); os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, b + ".jsonl"), "w") as f:
        for i in range(n):
            r = {"_id": f"{wl}-{b}-{i}", "context": f"Passage {i}. " + "word " * 40 + "\nQuestion: what?",
                 "domain": "Long-dialogue History Understanding" if wl == "qa" and i % 3 == 0 else "Single-Document QA"}
            f.write(json.dumps(r) + "\n")
for instr in ("explain", "quote"):
    for depth in ("end", "start"):
        for b in ("1K", "2K", "3K", "4K", "6K", "8K", "12K", "16K", "24K", "32K"):
            put("dtai7", f"lad_{instr}_{depth}", b, 52)
    for b in ("4K", "8K", "16K", "32K"):
        put("dtai7", f"lad_{instr}_mid", b, 52)
for wl, bs in (("fam_lb2dial", "2K 4K 8K 16K"), ("fam_lb2struct", "2K 8K"), ("fam_qmsum", "2K 4K 8K"),
               ("fam_mnews", "2K"), ("ext_qa", "4K 24K"), ("ext_code", "4K"), ("cg", "2K 4K 8K 16K 24K 32K")):
    for b in bs.split():
        put("dtai7", wl, b, 130 if wl == "cg" else (33 if wl == "fam_lb2struct" else 52))
json.dump({"files": {}}, open(os.path.join(root, "dtai7", "manifest.json"), "w"))
for wl, bs in (("qa", "2K 8K 16K 32K"), ("summ", "16K 32K"), ("code", "16K 32K"), ("codeedit", "2K 8K"),
               ("ragquote", "2K")):
    for b in bs.split():
        put("router", wl, b, 52)
EOF

export PATH="$W/bin:$PATH" PYTHONPATH="$W/stub" LADDER_TEST_HOST=1 USER=tester ACCOUNT=acct
export LADDER_ROOT="$W/root" LADDER_VENV="$W/venv" LADDER_HF="$W/hf" LADDER_CACHE="$W/cache" \
       LADDER_CAPS=90 LADDER_MRV2=1 VLLM_USE_V2_MODEL_RUNNER=1 STUB_LOG="$W/stub.log"
R=$W/root/results

echo "T1 syntax"
for f in dtai7_job.sh dtai7_cell.sh submit_dtai7.sh push_dtai7.sh test_dtai7.sh; do
  check "bash -n $f" "bash -n '$CODE/$f'"
done
for f in dtai7_plan.py dtai7_io.py dtai7_check.py make_dflash_window.py build_dtai7_workloads.py ngram_replay_d7.py test_build_dtai7.py; do
  check "py_compile $f" "python3 -m py_compile '$CODE/$f'"
done
check "the new scripts leave the dtai3 and dtai4 files alone" "! grep -q 'router_cell.sh' '$CODE/dtai7_job.sh' || grep -q 'dtai7_cell.sh' '$CODE/dtai7_job.sh'"
check "push_dtai7.sh writes results/gh200d7 only" "grep -q 'DST=results/gh200d7' '$CODE/push_dtai7.sh' && ! grep -q 'gh200d4_\\*\\|gh200r_\\*' '$CODE/push_dtai7.sh'"

echo "T2 dtai7_cell.sh refusals and settings"
cellrun () { (cd "$CODE" && env LADDER_OUT="$W/c2" LADDER_DATA="$W/root/data/dtai7/lad_explain_end" "$@" bash dtai7_cell.sh) > "$W/cell.log" 2>&1; }
cellrun BUCKET=4k LIMIT=3
check "a lower-case bucket is refused" "grep -q \"BUCKET='4k'\" $W/cell.log"
cellrun BUCKET=24 LIMIT=3
check "a bucket without K is refused" "grep -q \"BUCKET='24'\" $W/cell.log"
cellrun BUCKET=4K LIMIT=3 SAMPLE_T=hot
check "a temperature that is not a number is refused" "grep -q \"SAMPLE_T='hot'\" $W/cell.log"
cellrun BUCKET=24K LIMIT=60
check "more prompts than the file holds is refused" "grep -q 'LIMIT=60 needs 62 rows' $W/cell.log"
check "draft lengths default to 7 and 7" "grep -q 'K_NGRAM_GPU=\${K_NGRAM_GPU-7}' '$CODE/dtai7_cell.sh' && grep -q 'K_DFLASH=\${K_DFLASH-7}' '$CODE/dtai7_cell.sh'"
check "a non-zero SAMPLE_T reaches the harness as --temperature" "grep -q 'XARGS=\"\$XARGS --temperature \$SAMPLE_T\"' '$CODE/dtai7_cell.sh'"
TEMP=/tmp cellrun BUCKET=4K LIMIT=60
check "a TEMP already in the environment (a scratch path) is ignored" "! grep -q TEMP $W/cell.log"

echo "T3 dtai7_job.sh: each call of dtai7_cell.sh"
cat > "$W/cell_stub.sh" <<'SHEOF'
#!/bin/bash
echo "$(basename "$LADDER_OUT")|$BUCKET|${CONC:-}|${LIMIT:-}|${SKIP_OFF:-}|${PERREQ:-}|${K_NGRAM_GPU-unset}|${K_DFLASH-unset}|${MAXTOK:-}|${SAMPLE_T:-}|${LOGPROBS:-}|$(basename "${LADDER_DRAFT:-default}")|$(basename "$LADDER_DATA")" >> "$CELLLOG"
mkdir -p "$LADDER_OUT"
n=$(( ${SKIP_OFF:-0} == 1 ? 0 : 1 )); for k in ${K_NGRAM_GPU-7} ${K_DFLASH-7}; do n=$((n + 1)); done
for i in $(seq "$n"); do echo '{"run_id":"stub'$RANDOM'"}' >> "$LADDER_OUT/results.jsonl"; done
SHEOF
chmod +x "$W/cell_stub.sh"
job () { (cd "$CODE" && env LADDER_CELL="$W/cell_stub.sh" CELLLOG="$W/cells.log" LADDER_RESULTS="$R3" "$@" bash dtai7_job.sh) > "$W/job.log" 2>&1; }
R3=$W/r3
python3 "$CODE/make_dflash_window.py" --src "$DFL" --out-root "$W/root/drafters" --window 1024 3072 4096 > /dev/null
: > "$W/cells.log"; job PIECE=j1 WL=lad_explain_end SRC=d7 B=2K CELLS="l t a d w4096"
check "l: off with 5 log-probabilities, batch 1, 50 prompts" "grep -q '^gh200d7_lad_explain_end_2K_l_pj1|2K|1|50|||||||5|default|lad_explain_end$' $W/cells.log"
check "t: off alone, no acceptance" "grep -q '^gh200d7_lad_explain_end_2K_t_pj1|2K|1|50|||||||' $W/cells.log"
check "a: n-gram 7 and DFlash 7, detailed, no off arm" "grep -q '^gh200d7_lad_explain_end_2K_a_pj1|2K|1|50|1|detailed|7|7|||' $W/cells.log"
check "d: DFlash 7 alone, the plain head" "grep -q '^gh200d7_lad_explain_end_2K_d_pj1|2K|1|50|1|detailed||7||||default|' $W/cells.log"
check "w4096: DFlash 7 on the window-4096 copy" "grep -q '^gh200d7_lad_explain_end_2K_w4096_pj1|2K|1|50|1|detailed||7||||Qwen3-8B-DFlash-b16-swa4096|' $W/cells.log"
check "the window copy is checked before its cell" "grep -q 'verified: the installed vLLM gives this head a window of 4096' $W/job.log"
check "setup.jsonl names the source, the file's hash and the draft" "python3 -c \"
import json;r=json.loads(open('$R3/gh200d7_lad_explain_end_2K_w4096_pj1/setup.jsonl').readline())
exit(not(r['src']=='d7' and r['cell']=='w4096' and r['draft'].endswith('swa4096') and len(r['dataset_sha256_16'])==16 and r['rows']==52))\""
: > "$W/cells.log"; job PIECE=j2 WL=cg SRC=d7 B=8K CELLS="c4o c4n c4d c32w c1o"
check "c4o: 4 in flight, 8 prompts, 256 tokens, off" "grep -q '^gh200d7_cg_8K_c4o_pj2|8K|4|8|||||256|||default|cg$' $W/cells.log"
check "c4n / c4d: one drafter each, detailed" "grep -q '^gh200d7_cg_8K_c4n_pj2|8K|4|8|1|detailed|7||256|' $W/cells.log && grep -q '^gh200d7_cg_8K_c4d_pj2|8K|4|8|1|detailed||7|256|' $W/cells.log"
check "c32w: 64 prompts, DFlash 7 on the window-3072 copy" "grep -q '^gh200d7_cg_8K_c32w_pj2|8K|32|64|1|detailed||7|256|||Qwen3-8B-DFlash-b16-swa3072|' $W/cells.log"
check "c1o: at least 8 prompts" "grep -q '^gh200d7_cg_8K_c1o_pj2|8K|1|8|' $W/cells.log"
: > "$W/cells.log"; job PIECE=j3 WL=fam_lb2struct SRC=d7 B=8K CELLS="v4 v16"
check "v4: two calls into one directory, off first then both drafters detailed" "[ \$(grep -c '^gh200d7_fam_lb2struct_8K_v4_pj3|' $W/cells.log) = 2 ] && grep -q '^gh200d7_fam_lb2struct_8K_v4_pj3|8K|4|16|||||||' $W/cells.log && grep -q '^gh200d7_fam_lb2struct_8K_v4_pj3|8K|4|16|1|detailed|7|7|' $W/cells.log"
check "v16: capped at the file's 31 measured rows" "grep -q '^gh200d7_fam_lb2struct_8K_v16_pj3|8K|16|31|' $W/cells.log"
: > "$W/cells.log"; job PIECE=j4 WL=qa SRC=router B=2K CELLS="s07"
check "s07: router file, temperature 0.7, off then both drafters" "grep -q '^gh200d7_qa_2K_s07_pj4|2K|1|50||||||0.7||default|qa$' $W/cells.log && grep -q '^gh200d7_qa_2K_s07_pj4|2K|1|50|1|detailed|7|7||0.7|' $W/cells.log"
: > "$W/cells.log"; job PIECE=j1 WL=lad_explain_end SRC=d7 B=2K CELLS="l t a d w4096"
check "a rerun adds nothing where every call's rows are there" "[ ! -s $W/cells.log ] && [ \$(grep -c 'already there' $W/job.log) = 5 ]"
mkdir -p "$R3/gh200d7_fam_lb2struct_8K_v4_pj5" && echo '{"run_id":"x"}' > "$R3/gh200d7_fam_lb2struct_8K_v4_pj5/results.jsonl"
: > "$W/cells.log"; job PIECE=j5 WL=fam_lb2struct SRC=d7 B=8K CELLS="v4"
check "a v cell with its off row there reruns only the drafters' call" "[ \$(grep -c . $W/cells.log) = 1 ] && grep -q '|1|detailed|7|7|' $W/cells.log"
job PIECE=j6 WL=lad_explain_end SRC=d7 B=2K CELLS="w2048"
check "a window without a copy fails its cell, before any arm" "grep -q 'did not verify' $W/job.log && grep -q INCOMPLETE $W/job.log && [ ! -d $R3/gh200d7_lad_explain_end_2K_w2048_pj6 ]"
job PIECE=j7 WL=lad_explain_end SRC=d7 B=2K CELLS="x9"
check "an unknown cell fails the piece" "grep -q 'unknown cell x9' $W/job.log && grep -q INCOMPLETE $W/job.log"
job PIECE=j8 WL=lad_explain_end SRC=other B=2K CELLS="t"
check "an unknown SRC is refused" "grep -q \"SRC='other'\" $W/job.log"
job PIECE=j-9 WL=lad_explain_end SRC=d7 B=2K CELLS="t"
check "a bad piece tag is refused" "grep -q 'letters and digits only' $W/job.log"
LADDER_DRAFT=/elsewhere job PIECE=j10 WL=lad_explain_end SRC=d7 B=2K CELLS="d"
check "a LADDER_DRAFT in the environment does not leak into a plain-head cell" "grep -q '^gh200d7_lad_explain_end_2K_d_pj10|.*|default|' $W/cells.log"

echo "T4 make_dflash_window.py"
D3072=$W/root/drafters/Qwen3-8B-DFlash-b16-swa3072
check "the copy's config differs from the head's only in the window" "python3 -c \"
import json;a=json.load(open('$DFL/config.json'));b=json.load(open('$D3072/config.json'))
d=b.pop('dflash_config');e=a.pop('dflash_config')
exit(not(a==b and d=={**e,'use_swa':True,'swa_window_size':3072}))\""
check "weights are links to the head's files" "[ -L $D3072/model.safetensors ] && [ \"\$(readlink -f $D3072/model.safetensors)\" = \"\$(readlink -f $DFL/model.safetensors)\" ]"
check "making it again is a no-op" "python3 '$CODE/make_dflash_window.py' --src '$DFL' --out-root '$W/root/drafters' --window 3072 | grep -q 'exists and matches'"
python3 "$CODE/make_dflash_window.py" --verify "$D3072" --window 3072 > "$W/v.log" 2>&1
check "verify: (3072, non-causal) on all five layers, head (no window, non-causal)$([ "$REAL_SRC" = 1 ] && echo ', real v0.33.0 source')" \
  "grep -q 'variant_layers: \\[(3072, False), (3072, False), (3072, False), (3072, False), (3072, False)\\]' $W/v.log && grep -q 'source_layers: \\[(None, False)' $W/v.log"
python3 "$CODE/make_dflash_window.py" --verify "$D3072" --window 1024 > "$W/v2.log" 2>&1
check "verify refuses the wrong window" "grep -q 'made for window 3072, asked to check 1024' $W/v2.log"
cp -r "$D3072" "$W/root/drafters/broken"; rm "$W/root/drafters/broken/model.safetensors"
python3 "$CODE/make_dflash_window.py" --verify "$W/root/drafters/broken" > "$W/v3.log" 2>&1
check "verify finds a missing link" "grep -q 'model.safetensors of the source is missing' $W/v3.log"
python3 "$CODE/make_dflash_window.py" --src "$D3072" --out-root "$W/x" --window 1024 > "$W/v4.log" 2>&1
check "a windowed head is refused as a source" "grep -q 'already has a window' $W/v4.log"

echo "T5 dtai7_plan.py"
plan () { python3 "$CODE/dtai7_plan.py" --d7 "$W/root/data/dtai7" --router "$W/root/data/router" "$@"; }
plan --steps "smoke A B C C2 D E R" > "$W/plan.txt"
check "every piece tag is unique" "[ \$(cut -d'|' -f3 $W/plan.txt | sort | uniq -d | wc -l) = 0 ]"
check "no submitted piece asks for more than two hours" "! awk -F'|' '\$1==\"SUB\" && \$11==\"\"' $W/plan.txt | grep -q ."
check "step A: 40 ladder files, mid depth at 4 lengths x 2, 6 natural window files" "[ \$(grep -c '^SUB|A|.*|lad_[a-z]*_\\(end\\|start\\)|' $W/plan.txt) -ge 40 ] && [ \$(grep -c '^SUB|A|.*lad_[a-z]*_mid|' $W/plan.txt) = 8 ] && [ \$(grep -c '^SUB|A|.*|router|' $W/plan.txt) = 6 ]"
check "step A: each ladder file at 4K and up gets windows 1024 2048 3072 over its pieces" "[ \"\$(awk -F'|' '\$1==\"SUB\" && \$2==\"A\" && \$4==\"lad_quote_start\" && \$6==\"16K\" {print \$7}' $W/plan.txt | tr ' ' '\\n' | grep '^w' | sort | tr '\\n' ' ')\" = 'w1024 w2048 w3072 ' ]"
check "step A: the 1K and 2K files carry the window-4096 control" "grep -q '^SUB|A|.*|lad_explain_end|d7|1K|l t a w4096|' $W/plan.txt && grep -q '|lad_quote_start|d7|2K|l t a w4096 w1024|' $W/plan.txt"
check "step B: missing family files are left out, present ones planned" "grep -q '|fam_lb2dial|d7|16K|l t a|' $W/plan.txt && ! grep -q '|fam_lb2icl|' $W/plan.txt && grep -q 'HELD|B|.*|ext_summ|.*no workload file' $W/plan.txt"
check "step C: 18 pieces, one per length and arm, 32K up to 12 in flight" "[ \$(grep -c '^SUB|C|' $W/plan.txt) = 18 ] && grep -q '|cg|d7|32K|c1d c2d c4d c8d c12d|' $W/plan.txt"
check "step C2: windowed DFlash from 8K only" "[ \$(grep -c '^SUB|C2|' $W/plan.txt) = 4 ] && ! grep -q '^SUB|C2|.*|2K|' $W/plan.txt"
check "step D: v4 and v16 for each validation file present" "grep -q '|fam_lb2struct|d7|8K|v16|31|' $W/plan.txt && grep -q '|ext_qa|d7|24K|v4|' $W/plan.txt"
check "step E: eight sampled files, three of them dtai3's router files" "[ \$(grep -c '^SUB|E|' $W/plan.txt) = 8 ] && [ \$(grep -c '^SUB|E|.*|router|' $W/plan.txt) = 5 ]"
check "step R: repeats carry r2 in their tag" "[ \$(grep -c '^SUB|R|R[a-z0-9]*r2|' $W/plan.txt) = 4 ]"
plan --steps "C CR D DR" > "$W/plan3.txt"
check "steps CR and DR repeat C and D under their own tags" "[ \$(grep -c '^SUB|CR|.*r2|' $W/plan3.txt) = 18 ] && [ \$(grep -c '^SUB|DR|' $W/plan3.txt) = \$(grep -c '^SUB|D|' $W/plan3.txt) ] && [ \$(cut -d'|' -f3 $W/plan3.txt | sort | uniq -d | wc -l) = 0 ]"
plan --steps A --drafters "1024 4096" > "$W/plan2.txt"
check "pieces needing an unverified window are held, others not" "grep -q 'HELD|A|.*no verified drafter window 2048 3072' $W/plan2.txt && grep -q '^SUB|A|.*|1K|l t a w4096|' $W/plan2.txt"
plan --steps "A B C D" --table > "$W/table.txt"
check "the table prints totals" "grep -q 'GPU-hours' $W/table.txt"

echo "T6 submit_dtai7.sh"
rm -rf "$W/root/drafters"
sub () { (cd "$CODE" && env PACE=0 "$@" bash submit_dtai7.sh); }
sub STEP=smoke > "$W/s1.log" 2>&1
check "smoke: one piece, plan only, the window copies to be made named" "[ \$(grep -c 'ok, walltime' $W/s1.log) = 1 ] && grep -q 'plan only' $W/s1.log && grep -q 'will make the drafter-window copies on submission: 1024 4096' $W/s1.log && [ ! -d $W/root/drafters ] && [ ! -f $W/sbatch.log ]"
sub STEP=smoke GO=1 > "$W/s2.log" 2>&1
check "smoke GO: copies made and checked, one sbatch call" "[ -f $W/root/drafters/Qwen3-8B-DFlash-b16-swa1024/ladder_variant.json ] && grep -q 'verified' $W/s2.log && [ \$(grep -c . $W/sbatch.log) = 1 ]"
check "smoke GO: the piece's settings and resources" "grep -q 'WL=lad_explain_end SRC=d7 B=2K CELLS=l t a w4096 w1024 c4o c4n c4d LIM1=5 ' $W/sbatch.log && grep -q -- '--partition=ghx4 --account=acct --nodes=1 --gpus-per-node=1 --cpus-per-task=16 --mem=64g' $W/sbatch.log && grep -q 'job-name=dtai7-lad_explain_end_2K-psmokexe2' $W/sbatch.log"
: > "$W/sbatch.log"; sub STEP=A GO=1 > "$W/s3.log" 2>&1
check "step A GO: all window copies made, every piece submitted" "[ -d $W/root/drafters/Qwen3-8B-DFlash-b16-swa2048 ] && [ -d $W/root/drafters/Qwen3-8B-DFlash-b16-swa3072 ] && [ \$(grep -c . $W/sbatch.log) = \$(grep -c 'ok, walltime' $W/s3.log) ] && ! grep -q HELD $W/s3.log"
P1=$(awk '/ok, walltime/ { print $2; exit }' "$W/s3.log")
echo "dtai7-lad_explain_end_1K-p$P1" > "$W/queued.txt"
: > "$W/sbatch.log"; sub STEP=A ONLY="$P1" GO=1 > "$W/s4.log" 2>&1
check "a rerun skips a queued piece" "grep -q 'already queued, skipped' $W/s4.log && [ ! -s $W/sbatch.log ]"
rm -f "$W/queued.txt"
echo '{}' > "$W/root/drafters/Qwen3-8B-DFlash-b16-swa2048/config.json"
: > "$W/sbatch.log"; sub STEP=A GO=1 ONLY="$(plan --steps A | awk -F'|' '$6=="16K" && $4=="lad_quote_end" {print $3}')" > "$W/s5.log" 2>&1
check "a copy that no longer checks out holds its pieces" "grep -q 'does not check out' $W/s5.log && grep -q 'HELD: no verified drafter window 2048' $W/s5.log"

echo "T7 end to end through harness v5d, chat format"
if [ "$HAVE_TOK" = "1" ]; then
  rm -rf "$W/root/drafters"; python3 "$CODE/make_dflash_window.py" --src "$DFL" --out-root "$W/root/drafters" --window 1024 4096 > /dev/null
  : > "$W/stub.log"
  (cd "$CODE" && PIECE=e2e WL=lad_explain_end SRC=d7 B=2K CELLS="l t a d w4096 w1024 c4o c4n c4d v4 s07" LIM1=3 bash dtai7_job.sh) > "$W/e2e.log" 2>&1
  check "piece done, every cell exit 0" "grep -q '^done' $W/e2e.log && [ \$(grep -c 'exit=0' $W/e2e.log) = 11 ]"
  E=$R/gh200d7_lad_explain_end_2K
  check "run ids: chat, k 7, detailed where asked, T0p7 for s07" "python3 -c \"
import json
ids=lambda c:[json.loads(l)['run_id'] for l in open('${E}_'+c+'_pe2e/results.jsonl')]
ok = ids('l')==['off_2K_k0_n3_s1234_c1_chat_lp5'] and ids('t')==['off_2K_k0_n3_s1234_c1_chat']
ok &= ids('a')==['ngram_gpu_2K_k7_n3_s1234_c1_prsd_chat','dflash_2K_k7_n3_s1234_c1_prsd_chat']
ok &= ids('c4o')==['off_2K_k0_n8_s1234_c4_chat'] and ids('v4')==['off_2K_k0_n16_s1234_c4_chat','ngram_gpu_2K_k7_n16_s1234_c4_prsd_chat','dflash_2K_k7_n16_s1234_c4_prsd_chat']
ok &= ids('s07')==['off_2K_k0_n3_s1234_c1_T0p7_chat','ngram_gpu_2K_k7_n3_s1234_c1_T0p7_prsd_chat','dflash_2K_k7_n3_s1234_c1_T0p7_prsd_chat']
exit(not ok)\""
  check "the w cells ran on their copies, the d cell on the plain head" "python3 -c \"
import json
d=lambda c:json.loads(open('${E}_'+c+'_pe2e/results.jsonl').readline())['draft']
exit(not(d('w4096').endswith('swa4096') and d('w1024').endswith('swa1024') and d('d').endswith('9b41424b7109f9c5413454f481b09a82b85333f4')))\""
  check "the engine got the windowed head's path as the speculative model" "grep -q 'Qwen3-8B-DFlash-b16-swa1024' $W/stub.log"
  check "the sampled cell asked the engine for temperature 0.7" "grep -q '\"temperature\": 0.7' $W/stub.log"
  python3 "$CODE/dtai7_check.py" --root "$R" > "$W/chk.log" 2>&1
  check "dtai7_check.py: no problems on a complete piece" "grep -q ', 0 problem(s)' $W/chk.log"
  check "dtai7_check.py: the window control is read" "grep -q 'window control, per-step acceptance identical to the plain head on 3 of 3' $W/chk.log"
  check "dtai7_check.py: requests in flight read off the timestamps" "grep -q 'c4o pe2e) off: in flight peak 8, mean 7.9 (label 4, 8 prompts)' $W/chk.log"
  N=$(grep -c . "${E}_a_pe2e/results.jsonl")
  (cd "$CODE" && PIECE=e2e WL=lad_explain_end SRC=d7 B=2K CELLS="a v4" LIM1=3 bash dtai7_job.sh) > "$W/e2e2.log" 2>&1
  check "a rerun of finished cells adds no rows" "[ \$(grep -c . ${E}_a_pe2e/results.jsonl) = $N ] && grep -q 'already there' $W/e2e2.log"
  head -1 "${E}_a_pe2e/results.jsonl" > "$W/one" && mv "$W/one" "${E}_a_pe2e/results.jsonl"
  python3 "$CODE/dtai7_check.py" --root "$R" > "$W/chk2.log" 2>&1; rc=$?
  check "dtai7_check.py: a missing arm is a problem, exit 1" "[ $rc = 1 ] && grep -q \"missing arm(s) \\['df7'\\]\" $W/chk2.log"
else
  skip "T7 needs QWEN_TOK (the harness builds chat prompts with the real tokenizer)"
fi

echo "T8 push_dtai7.sh"
git init -q --bare "$W/remote.git"
git clone -q "$W/remote.git" "$W/clone" 2>/dev/null
mkdir -p "$W/clone/code" && cp "$CODE/push_dtai7.sh" "$W/clone/code/"
(cd "$W/clone" && git -c user.name=t -c user.email=t@t commit -q --allow-empty -m init && git push -q origin HEAD 2>/dev/null)
git -C "$W/clone" config user.name tester; git -C "$W/clone" config user.email t@t
mkdir -p "$R/gh200d7_cg_2K_c4o_ppush"; echo '{"run_id":"x","perreq":"perreq_x.json"}' > "$R/gh200d7_cg_2K_c4o_ppush/results.jsonl"
echo '[]' > "$R/gh200d7_cg_2K_c4o_ppush/perreq_x.json"; echo log > "$W/root/logs/dtai7-ppush-1.out"
mkdir -p "$W/root/drafters/Qwen3-8B-DFlash-b16-swa9999" && echo '{}' > "$W/root/drafters/Qwen3-8B-DFlash-b16-swa9999/config.json" && echo '{}' > "$W/root/drafters/Qwen3-8B-DFlash-b16-swa9999/ladder_variant.json"
ME=$(id -un)
(cd "$W/clone/code" && USER="$ME" REPO="$W/clone" bash push_dtai7.sh "results: test") > "$W/push.log" 2>&1
git -C "$W/remote.git" show --name-only --format= HEAD > "$W/pushed.txt"
check "results, gzipped per-request files, logs, manifest and window records pushed" "grep -q 'results/gh200d7/gh200d7_cg_2K_c4o_ppush/perreq_x.json.gz' $W/pushed.txt && grep -q 'results/gh200d7/logs/dtai7-ppush-1.out.gz' $W/pushed.txt && grep -q \"results/gh200d7/workload_manifest_dtai7_$ME.json\" $W/pushed.txt && grep -q 'results/gh200d7/drafters/Qwen3-8B-DFlash-b16-swa9999/ladder_variant.json' $W/pushed.txt"

echo "T9 ngram_replay_d7.py"
if [ "$HAVE_TOK" = "1" ] && [ -d "$R/gh200d7_lad_explain_end_2K_t_pe2e" ]; then
  (cd "$W" && python3 "$CODE/ngram_replay_d7.py" --results "$R" --d7 "$W/root/data/dtai7" --router "$W/root/data/router" \
     --tokenizer "$QWEN" --out "$W/replay") > "$W/rep.log" 2>&1
  check "every rebuilt prompt has the recorded length" "grep -q 'lad_explain_end/2K: 3/3 prompt lengths match' $W/rep.log"
  check "outputs written (the stub's steps do not reproduce, so validation says so)" "[ -f $W/replay/ngram_accept.json.gz ] && [ -f $W/replay/prompt_features.csv ] && [ -f $W/replay/prompt_meta.csv ] && grep -q 'VALIDATION FAILED\\|validation passed' $W/rep.log"
  check "prompt_meta.csv carries dtai3 qa domains" "grep -q 'dtai3,qa,2K,qa-2K-0,Long-dialogue History Understanding' $W/replay/prompt_meta.csv"
else
  skip "T9 needs QWEN_TOK and T7's cells"
fi

echo
echo "passed $PASS   failed $FAIL   skipped $SKIPPED"
[ "$FAIL" -eq 0 ]
