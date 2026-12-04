#!/usr/bin/env python3
"""Offline tests for code/combined_drafter.py and code/run_combined.py.

    python3 code/test_combined_drafter.py

No GPU and no vLLM. The DFlash drafter, the n-gram drafter, the request
state and the engine's step loop are stubs written here; torch runs on the
CPU. The stub n-gram drafter uses the kernel's rule as written out in
code/ngram_replay.py (draft_bruteforce).

Groups:
  T1 scoring of n-gram drafts: every score equals the draft's leading tokens
     that match the tokens finally produced, and the scored set and window
     sums equal a scalar reference written out here
  T2 the rule: the per-step choice equals the scalar reference on random
     streams, and on a stream with a copied part and a fresh part the drafter
     moves to n-gram and back
  T3 forced modes and pass-through: who is called with what, and whose draft
     comes back
  T4 DFlash is called on every step (drafting or context only), the drafting
     pass is skipped exactly when the flag allows, counts add up, and a slot
     handed to a new request starts clean
  T5 two requests in a batch that disagree: no skip, each row its own draft
  T6 the non-blocking read-back: nothing is used before it has arrived
  T7 the launcher: refusals, the threshold it reads, what it replaces in the
     engine module, and that a run where no combined drafter was built exits 1

What this cannot show: anything about vLLM itself. That the subclass builds,
that DFlash's zero-token call keeps it in step inside and outside CUDA
graphs, that the n-gram scan runs beside DFlash, that the read-back does not
block, and every timing need a GPU run.
"""
import json
import os
import random
import subprocess
import sys
import tempfile
import textwrap

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import combined_drafter as cd  # noqa: E402
import run_combined as rc  # noqa: E402
from ngram_replay import draft_bruteforce  # noqa: E402

K, L, R = 7, 2048, 4
WRONG = 10 ** 6
DEV = torch.device("cpu")
FAILS = []


def check(name, ok, detail=""):
    print(("  ok    " if ok else "  FAIL  ") + name + (f"   {detail}" if detail and not ok else ""))
    if not ok:
        FAILS.append(name)


# ---------------------------------------------------------------- stubs
class Staged:
    def __init__(self, t):
        self.gpu = t


class StubReq:
    """The parts of vLLM's RequestState the drafter touches."""

    def __init__(self):
        self.max_model_len = L
        self.total_len = Staged(torch.zeros(R, dtype=torch.int32))
        self.all_token_ids = Staged(torch.zeros(R, L, dtype=torch.int32))
        self.req_id_to_index = {}
        self.free = list(range(R))

    def add_request(self, req_id, prompt_len, all_token_ids, num_computed_tokens=0, max_tokens=0):
        i = self.free.pop()
        self.req_id_to_index[req_id] = i
        self.total_len.gpu[i] = len(all_token_ids)
        self.all_token_ids.gpu[i, :len(all_token_ids)] = torch.tensor(all_token_ids, dtype=torch.int32)

    def remove_request(self, req_id):
        self.free.append(self.req_id_to_index.pop(req_id))


class Batch:
    def __init__(self, slots):
        self.num_reqs = len(slots)
        self.idx_mapping = torch.tensor(slots, dtype=torch.int64)


class StubDFlash:
    """Stands in for DFlashSpeculator: drafts `good` right tokens then wrong ones."""

    def __init__(self, vllm_config=None, device=DEV):
        self.device = device
        self.max_num_reqs = R
        self.num_speculative_steps = K
        self.draft_tokens = torch.zeros(R, K, dtype=torch.int64)
        self.calls = []                       # (dummy_run, num_speculative_tokens)
        self.truth = None                     # set by the engine: slot -> list of right next tokens
        self.good = 3

    def propose(self, input_batch, *a, dummy_run=False, num_speculative_tokens=None, **kw):
        self.calls.append((dummy_run, num_speculative_tokens))
        n = input_batch.num_reqs
        if num_speculative_tokens == 0 or dummy_run:
            self.draft_tokens[:n] = -7        # stale rows: must never reach the engine as a draft
            return self.draft_tokens[:n]
        for b, slot in enumerate(input_batch.idx_mapping[:n].tolist()):
            nxt = self.truth(slot)
            self.draft_tokens[b] = torch.tensor([nxt[i] if i < self.good and i < len(nxt) else WRONG for i in range(K)])
        return self.draft_tokens[:n]


class StubNgram:
    def __init__(self, req):
        self.req = req
        self.calls = 0
        self.drafts = torch.zeros(R, K, dtype=torch.int64)

    def propose(self, input_batch, *a, **kw):
        self.calls += 1
        n = input_batch.num_reqs
        for b, slot in enumerate(input_batch.idx_mapping[:n].tolist()):
            s = int(self.req.total_len.gpu[slot])
            ctx = self.req.all_token_ids.gpu[slot, :s].tolist()
            self.drafts[b] = torch.tensor(draft_bruteforce(ctx, s, K))
        return self.drafts[:n]


def build(mode, tau=2.5, window=32):
    req = StubReq()
    d = cd.make_class(StubDFlash)()
    ng = None if mode == "passthrough" else StubNgram(req)
    d.attach(ng, req, {"mode": mode, "tau": tau, "window": window})
    return d, req, ng


class Engine:
    """vLLM's step loop, reduced: verify the last drafts, write the tokens, ask for new drafts."""

    def __init__(self, drafter, req, on_step=None):
        self.d, self.req, self.on_step = drafter, req, on_step
        self.live = {}                        # req_id -> dict(slot, prompt, answer, done, drafts)
        self.d.truth = self.truth
        self.log = []                         # per step and row: (req_id, source of the drafts used, accepted)
        self.returned = []                    # per step: the drafts handed back

    def truth(self, slot):
        for r in self.live.values():
            if r["slot"] == slot:
                return r["answer"][r["done"]:r["done"] + K]
        return []

    def add(self, req_id, prompt, answer):
        self.req.add_request(req_id, len(prompt), list(prompt), 0, len(answer))
        self.live[req_id] = {"slot": self.req.req_id_to_index[req_id], "prompt": list(prompt),
                             "answer": list(answer), "done": 0, "drafts": None}

    def step(self):
        ids = [i for i, r in self.live.items() if r["done"] < len(r["answer"])]
        if not ids:
            return False
        ns = []
        for i in ids:
            r = self.live[i]
            left = len(r["answer"]) - r["done"]
            a = 0
            if r["drafts"] is not None:
                while a < K and a + 1 < left and r["drafts"][a] == r["answer"][r["done"] + a]:
                    a += 1
                self.log.append((i, a))
            new = r["answer"][r["done"]:r["done"] + a + 1]
            s = int(self.req.total_len.gpu[r["slot"]])
            self.req.all_token_ids.gpu[r["slot"], s:s + len(new)] = torch.tensor(new, dtype=torch.int32)
            self.req.total_len.gpu[r["slot"]] = s + len(new)
            r["done"] += len(new)
            ns.append(len(new))
        slots = [self.live[i]["slot"] for i in ids]
        z = torch.zeros(1)
        out = self.d.propose(Batch(slots), None, None, z, None, torch.tensor(ns, dtype=torch.int32),
                             torch.zeros(len(ids), dtype=torch.int32), z, z, z, z)
        out = out.clone()
        self.returned.append(out)
        for b, i in enumerate(ids):
            self.live[i]["drafts"] = out[b].tolist()
        if self.on_step:
            self.on_step(self, ids, slots, ns)
        for i in ids:
            if self.live[i]["done"] >= len(self.live[i]["answer"]):
                self.req.remove_request(i)
        return True

    def run(self):
        while self.step():
            pass


def stream(rng, kind, n_prompt=160, n_answer=220):
    """A prompt and an answer. 'mixed': the answer copies a prompt span, then is fresh, then copies again."""
    prompt = [rng.randrange(5000) for _ in range(n_prompt)]
    if kind == "mixed":
        fresh = [5000 + rng.randrange(5000) for _ in range(90)]
        return prompt, prompt[10:100] + fresh + prompt[40:130]
    vocab = rng.choice([6, 12, 40, 5000])
    prompt = [rng.randrange(vocab) for _ in range(n_prompt)]
    return prompt, [rng.randrange(vocab) for _ in range(n_answer)]


class Reference:
    """The scoring and the rule, one request, written out with Python lists."""

    def __init__(self, tau, window, mode="router"):
        self.tau, self.window, self.mode = tau, window, mode
        self.pending, self.win_tok, self.acc_sum, self.acc_n = [], -1, 0, 0
        self.want = mode == "ngram"
        self.scores = []                      # (position, score) of every settled draft

    def step(self, hist, ns, ng_draft):
        total = len(hist)
        for item in list(self.pending):
            pos, d = item
            known = min(max(total - pos, 0), K)
            right = 0
            while right < known and hist[pos + right] == d[right]:
                right += 1
            if right < known or known == K:
                self.acc_sum += right
                self.acc_n += 1
                self.scores.append((pos, right))
                self.pending.remove(item)
        if ns > 0:
            self.pending.append((total, list(ng_draft)))
        wt = self.win_tok + ns
        if wt >= self.window:
            if self.mode == "router":
                self.want = self.acc_n > 0 and self.acc_sum / self.acc_n >= self.tau
            self.acc_sum = self.acc_n = 0
            self.win_tok = wt - self.window
        else:
            self.win_tok = wt


def run_against_reference(mode, tau, window, prompt, answer, good=3):
    d, req, ng = build(mode, tau, window)
    d.good = good
    ref = Reference(tau, window, mode)
    trace = {"want": [], "ref": [], "sums": [], "ref_sums": []}

    def on_step(e, ids, slots, ns):
        slot = slots[0]
        hist = req.all_token_ids.gpu[slot, :int(req.total_len.gpu[slot])].tolist()
        ref.step(hist, ns[0], ng.drafts[0].tolist())
        st = d._c_state
        trace["want"].append(bool(st.want_ng[slot])); trace["ref"].append(bool(ref.want))
        trace["sums"].append((float(st.acc_sum[slot]), float(st.acc_n[slot]), int(st.win_tok[slot])))
        trace["ref_sums"].append((float(ref.acc_sum), float(ref.acc_n), ref.win_tok))

    e = Engine(d, req, on_step)
    e.add("r0", prompt, answer)
    e.run()
    return d, e, ref, trace, prompt + answer


# ---------------------------------------------------------------- tests
def t1_t2():
    print("T1 scoring, T2 the rule against the scalar reference")
    rng = random.Random(7)
    ok_scores = ok_sums = ok_want = True
    scored = 0
    for trial in range(40):
        prompt, answer = stream(rng, "mixed" if trial % 4 == 0 else "random")
        tau = rng.choice([0.5, 1.0, 2.5, 2.75, 3.25])
        mode = "router" if trial % 3 else "dflash"
        d, e, ref, tr, full = run_against_reference(mode, tau, rng.choice([8, 32]), prompt, answer, good=rng.randrange(0, 8))
        c = d._c_state.stats_dict()
        ok_scores &= c["ngram_drafts_scored"] == len(ref.scores) and c["ngram_score_sum"] == sum(s for _, s in ref.scores)
        ok_sums &= tr["sums"] == tr["ref_sums"]
        ok_want &= tr["want"] == tr["ref"]
        scored += len(ref.scores)
    check("scored drafts and their sum equal the reference", ok_scores)
    check("per-step window sums equal the reference", ok_sums)
    check("per-step choice equals the reference", ok_want)
    check("enough drafts were scored to mean something", scored > 2000, str(scored))

    # each score against the finished text, independently of the reference's own loop
    prompt, answer = stream(random.Random(3), "mixed")
    d, e, ref, tr, full = run_against_reference("dflash", 2.5, 32, prompt, answer)
    d2, req2, ng2 = build("dflash")
    seen = []

    def grab(en, ids, slots, ns):
        seen.append((int(req2.total_len.gpu[slots[0]]), ng2.drafts[0].tolist(), ns[0]))

    e2 = Engine(d2, req2, grab); e2.add("r0", prompt, answer); e2.run()
    truth = {}
    for pos, dr, ns in seen:
        m = 0
        while m < K and pos + m < len(full) and dr[m] == full[pos + m]:
            m += 1
        truth[pos] = m
    bad = [(p, s, truth[p]) for p, s in ref.scores if truth[p] != s]
    check("every score equals the draft's match with the finished text", not bad, str(bad[:3]))
    check("a draft is scored only once its result cannot change",
          all(s < K and p + s < len(full) or p + K <= len(full) for p, s in ref.scores))

    # the copied / fresh / copied stream: n-gram, then DFlash, then n-gram again
    d, e, ref, tr, full = run_against_reference("router", 2.5, 32, prompt, answer)
    w = tr["want"]
    third = len(w) // 3
    c = d._c_state.stats_dict()
    check("starts on DFlash", not w[0] and not any(w[:3]))
    check("moves to n-gram in the copied part", any(w[:third]))
    check("moves back to DFlash in the fresh part", c["changes"] >= 2 and c["windows_dflash"] >= 1, str(c))
    check("windows counted", c["windows_ngram"] + c["windows_dflash"] == (len(answer) - 1) // 32, str(c))


def t3():
    print("T3 forced modes and pass-through")
    prompt, answer = stream(random.Random(11), "mixed")
    for mode in ("ngram", "dflash", "passthrough"):
        d, req, ng = build(mode)
        e = Engine(d, req); e.add("r0", prompt, answer); e.run()
        kinds = {c[1] for c in d.calls}
        steps = len(e.returned)
        if mode == "ngram":
            check("ngram: DFlash is called every step, for context only", kinds == {0} and len(d.calls) == steps)
            check("ngram: no stale DFlash row is ever returned", all((o != -7).all() for o in e.returned))
            check("ngram: the n-gram draft is what comes back", d._c_steps["dflash_pass_skipped"] == steps and ng.calls == steps)
            c = d._c_state.stats_dict()
            check("ngram: all credited rows are n-gram rows", c["rows_dflash"] == 0 and c["rows_ngram"] == len(e.log))
            check("ngram: accepted tokens equal what the engine accepted", c["accepted_ngram"] == sum(a for _, a in e.log))
        elif mode == "dflash":
            check("dflash: DFlash drafts every step", kinds == {None} and len(d.calls) == steps)
            check("dflash: the scan still runs every step", ng.calls == steps and d._c_steps["dflash_pass_skipped"] == 0)
            c = d._c_state.stats_dict()
            check("dflash: accepted tokens equal what the engine accepted",
                  c["rows_ngram"] == 0 and c["accepted_dflash"] == sum(a for _, a in e.log))
        else:
            check("passthrough: DFlash untouched, no n-gram, no state",
                  kinds == {None} and ng is None and d._c_state is None and d._c_steps["all"] == 0)
    d, req, ng = build("router")
    req.add_request("r0", 3, [1, 2, 3])
    d.truth = lambda slot: []
    z = torch.zeros(1)
    args = (Batch([req.req_id_to_index["r0"]]), None, None, z, None, torch.tensor([1], dtype=torch.int32),
            torch.tensor([0], dtype=torch.int32), z, z, z, z)
    d.propose(*args, dummy_run=True)
    d.propose(*args, is_profile=True)
    d.propose(*args, num_speculative_tokens=3)
    d.propose(*args, num_speculative_tokens=0)
    check("warm-up, profiling and other draft lengths go straight to DFlash",
          d.calls == [(True, None), (False, None), (False, 3), (False, 0)] and ng.calls == 0 and d._c_steps["all"] == 0)


def t4():
    print("T4 every step reaches DFlash; skips; counts; a reused slot")
    prompt, answer = stream(random.Random(5), "mixed")
    d, req, ng = build("router", 2.5, 32)
    flags = []
    e = Engine(d, req, lambda en, ids, slots, ns: flags.append(d._c_flag.value))
    e.add("r0", prompt, answer); e.run()
    steps = len(e.returned)
    kinds = [c[1] for c in d.calls]
    check("DFlash is called once per step", len(kinds) == steps)
    check("some steps skip the drafting pass and some do not", 0 < kinds.count(0) < steps, str(kinds.count(0)))
    check("skipped steps counted", d._c_steps["dflash_pass_skipped"] == kinds.count(0))
    check("no stale DFlash row is ever returned", all((o != -7).all() for o in e.returned))
    c = d._c_state.stats_dict()
    check("credited rows equal verified steps", c["rows_ngram"] + c["rows_dflash"] == len(e.log), str(c))
    check("accepted tokens equal what the engine accepted",
          c["accepted_ngram"] + c["accepted_dflash"] == sum(a for _, a in e.log))
    check("n-gram's steps did better than DFlash's 3 on this stream",
          c["rows_ngram"] > 0 and c["accepted_per_step_ngram"] > 3, str(c))
    # the same slot, a new request: it must start on DFlash with nothing left over
    slot = e.live["r0"]["slot"]
    st = d._c_state
    st.want_ng[slot] = True; d._c_flag.value = True
    p2, a2 = stream(random.Random(6), "random")
    before = len(d.calls)
    e.add("r1", p2, a2)
    check("the new request got the same slot", e.live["r1"]["slot"] == slot)
    e.step()
    check("a reused slot starts on DFlash", d.calls[before][1] is None and not bool(st.want_ng[slot]))
    check("a reused slot has one waiting draft, its own", int((st.pend_pos[slot] >= 0).sum()) == 1
          and int(st.pend_pos[slot].max()) == len(p2) + 1)
    check("a reused slot's window is empty", int(st.win_tok[slot]) == 0 and float(st.acc_n[slot]) == 0)


def t5():
    print("T5 two requests that disagree")
    rng = random.Random(9)
    prompt, _ = stream(rng, "mixed")
    copy_answer = prompt[10:150]
    fresh = [5000 + rng.randrange(5000) for _ in range(140)]
    d, req, ng = build("router", 2.5, 32)
    rows = []

    def on_step(en, ids, slots, ns):
        st = d._c_state
        rows.append((d.calls[-1][1], [bool(st.want_ng[s]) for s in slots], en.returned[-1].clone(),
                     ng.drafts[:len(slots)].clone(), len(ids)))

    e = Engine(d, req, on_step)
    e.add("copy", prompt, copy_answer); e.add("fresh", prompt, fresh); e.run()
    mixed = [r for r in rows if r[4] == 2 and r[1][0] != r[1][1]]
    check("the two requests did disagree for a while", len(mixed) > 5, str(len(mixed)))
    check("no skip while they disagree", all(r[0] is None for r in mixed))
    ok = True
    for kind, want, out, ngd, n in mixed:
        for b in range(2):
            if want[b]:
                ok &= bool((out[b] == ngd[b]).all())
            else:                             # the stub DFlash draft: wrong from its 4th token on
                ok &= bool((out[b][3:] == WRONG).all())
    check("each row gets the draft of the arm it chose", ok)
    check("the drafting pass runs on every step where a row had chosen DFlash",
          all(r[0] is None for r in rows if not all(r[1])))


def t6():
    print("T6 the read-back")
    rb = cd.Readback(DEV, initial=False)
    rb.post(torch.tensor(True)); check("on the CPU a posted flag is used at once", rb.value is True)

    class Ev:
        def __init__(self): self.ready = False
        def query(self): return self.ready

    rb = cd.Readback(DEV, initial=False)
    rb._cpu = torch.tensor([True]); rb._event = ev = Ev()      # as if a copy were in flight
    rb.poll(); check("a flag that has not arrived is not used", rb.value is False)
    ev.ready = True; rb.poll()
    check("a flag that has arrived is used", rb.value is True and rb._event is None)
    rb._event = Ev(); rb.clear(False); rb.poll()
    check("clearing drops what is in flight", rb.value is False and rb._event is None)


def t7():
    print("T7 the launcher")
    base = ["--rung", "dflash", "--k", "7", "--outdir", "/x/combined_test", "--dataset", "d"]

    def refuses(argv):
        try:
            own, rest = rc.parse(argv); rc.settings(own, rest)
        except SystemExit as e:
            return isinstance(e.code, str)
        return False

    check("refuses a rung other than dflash", refuses(["--combined-mode", "router", "--rung", "ngram_gpu", "--outdir", "/x/combined"]))
    check("refuses a temperature above 0", refuses(["--combined-mode", "ngram"] + base + ["--temperature", "0.7"]))
    check("refuses an outdir without 'combined'", refuses(["--combined-mode", "ngram", "--rung", "dflash", "--outdir", "/x/dtai3/t"]))
    check("refuses k other than the trained 7 in router mode", refuses(["--combined-mode", "router", "--rung", "dflash", "--k", "15", "--outdir", "/x/combined"]))
    check("refuses an unknown scenario", refuses(["--combined-mode", "router", "--combined-scenario", "nope"] + base))
    own, rest = rc.parse(["--combined-mode", "router"] + base)
    s, outdir = rc.settings(own, rest)
    m = json.load(open(rc.DEFAULT_MODEL))
    check("reads the threshold of scenario 'sync 0' from the trained router's model.json",
          s["tau"] == m["scenarios"]["sync 0"]["rule_threshold_ng_prev"] and s["window"] == m["window_tokens"], str(s))
    check("hands the harness its arguments unchanged", rest == base and outdir == "/x/combined_test")
    own, rest = rc.parse(["--combined-mode", "router", "--combined-tau", "3.25", "--combined-window", "8"] + base
                         + ["--prompt-lookup-min=2", "--prompt-lookup-max", "4"])
    s, _ = rc.settings(own, rest)
    check("command-line threshold, window and lookup sizes are used",
          (s["tau"], s["window"], s["lookup_min"], s["lookup_max"]) == (3.25, 8, 2, 4), str(s))

    # the launcher end to end, with a made-up vllm package and made-up harnesses
    with tempfile.TemporaryDirectory() as tmp:
        pkg = os.path.join(tmp, "fake", "vllm", "v1", "worker", "gpu")
        os.makedirs(pkg)
        d = os.path.join(tmp, "fake")
        for sub in ("vllm", "vllm/v1", "vllm/v1/worker", "vllm/v1/worker/gpu"):
            open(os.path.join(d, sub, "__init__.py"), "w").close()
        with open(os.path.join(pkg, "model_runner.py"), "w") as f:
            f.write("def init_speculator(*a):\n    return 'stock'\n\n"
                    "def RequestState(*a, use_dense_all_token_ids=False, **kw):\n    return use_dense_all_token_ids\n")
        harness = os.path.join(tmp, "harness.py")
        with open(harness, "w") as f:
            f.write(textwrap.dedent("""
                import json, os, sys
                import vllm.v1.worker.gpu.model_runner as mr
                import combined_drafter as cd
                out = sys.argv[sys.argv.index("--outdir") + 1]
                os.makedirs(out, exist_ok=True)
                json.dump({"argv": sys.argv[1:], "multiproc": os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING"),
                           "replaced": mr.init_speculator is cd.init_speculator, "dense": mr.RequestState(1),
                           "settings": cd.SETTINGS}, open(os.path.join(out, "seen.json"), "w"))
                if "--build" in sys.argv:
                    class D:
                        def combined_stats(self): return {"mode": cd.SETTINGS["mode"], "steps": {"all": 5}}
                    cd.BUILT.append(D())
                if "--fail" in sys.argv:
                    sys.exit("harness failed")
            """))
        env = dict(os.environ, PYTHONPATH=d, LADDER_RUN=harness)
        env.pop("VLLM_ENABLE_V1_MULTIPROCESSING", None)

        def launch(name, mode, extra):
            out = os.path.join(tmp, name)
            r = subprocess.run([sys.executable, os.path.join(HERE, "run_combined.py"), "--combined-mode", mode,
                                "--rung", "dflash", "--k", "7", "--outdir", out] + extra,
                               env=env, capture_output=True, text=True)
            seen = json.load(open(os.path.join(out, "seen.json"))) if os.path.exists(os.path.join(out, "seen.json")) else None
            rec = [json.loads(x) for x in open(os.path.join(out, "combined_drafter.jsonl"))] \
                if os.path.exists(os.path.join(out, "combined_drafter.jsonl")) else []
            return r, seen, rec

        r, seen, rec = launch("combined_a", "router", ["--build"])
        check("a run that built the drafter exits 0", r.returncode == 0, r.stderr[-300:])
        check("the engine is put in-process", seen and seen["multiproc"] == "0")
        check("the drafter factory is replaced", seen and seen["replaced"])
        check("the token history is made dense", seen and seen["dense"] is True)
        check("the harness sees only its own arguments",
              seen and "--combined-mode" not in seen["argv"] and seen["argv"][:2] == ["--rung", "dflash"])
        check("the drafter gets the mode and threshold", seen and seen["settings"]["mode"] == "router" and seen["settings"]["tau"] == 2.5)
        check("one record is written with the drafter's counts",
              len(rec) == 1 and rec[0]["drafters_built"] == 1 and rec[0]["drafter"]["steps"]["all"] == 5, str(rec))
        r, seen, rec = launch("combined_b", "ngram", [])
        check("a run where no combined drafter was built exits 1 and says so",
              r.returncode == 1 and "NO COMBINED DRAFTER WAS BUILT" in r.stderr and rec and rec[0]["drafters_built"] == 0)
        r, seen, rec = launch("combined_c", "passthrough", ["--build", "--fail"])
        check("the harness's failure is passed on", r.returncode == 1 and "harness failed" in r.stderr and rec[0]["harness_exit"] == 1)
        check("passthrough leaves the token history as the engine had it", seen and seen["dense"] is False)
        r, seen, rec = launch("stock_d", "ngram", ["--build"])
        check("a refused command line never starts the harness", r.returncode != 0 and seen is None)


if __name__ == "__main__":
    t1_t2(); t3(); t4(); t5(); t6(); t7()
    print()
    if FAILS:
        print(f"{len(FAILS)} FAILED: " + "; ".join(FAILS)); sys.exit(1)
    print("all passed.")
