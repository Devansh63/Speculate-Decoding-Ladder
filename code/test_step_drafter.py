#!/usr/bin/env python3
"""Offline tests for code/step_drafter.py and code/run_step.py.

    python3 code/test_step_drafter.py

No GPU and no vLLM. The stubs (DFlash drafter, n-gram drafter, request state,
the engine's step loop) are the ones in code/test_combined_drafter.py, imported
from that file; torch runs on the CPU.

Groups:
  S1 the rule: at every step and for every row, the choice equals a scalar
     reference written out here (leading tokens of the last n-gram draft that
     the history confirms, against t), and the draft handed to the engine is
     that drafter's draft. One request and two requests in a batch; t 1 to 3.
  S2 on an answer that copies, then is fresh, then copies again, the drafter
     uses n-gram in the copied parts and DFlash in the fresh part, and takes
     fewer steps than DFlash alone
  S3 DFlash's drafting pass runs on every step (never the zero-token call),
     n-gram is asked once per step, a request's first step is DFlash's, the
     counts add up, and warm-up calls pass straight through
  S4 a slot handed to a new request starts clean
  S5 the launcher: refusals, what it replaces in the engine module, and that
     combined_drafter's own modes are untouched

What this cannot show: anything about vLLM itself, and every timing.
"""
import os
import random
import sys
import types

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import combined_drafter as cd  # noqa: E402
import run_step as rs  # noqa: E402
import step_drafter as sd  # noqa: E402
import test_combined_drafter as tc  # noqa: E402

K = tc.K
FAILS = []


def check(name, ok, detail=""):
    print(("  ok    " if ok else "  FAIL  ") + name + (f"   {detail}" if detail and not ok else ""))
    if not ok:
        FAILS.append(name)


def build(t=1, good=3, stay=None, two=False):
    sd.SETTINGS.update(t=t, stay=stay, two=two)
    req = tc.StubReq()
    d = sd.make_class(tc.StubDFlash)()
    d.good = good
    ng = tc.StubNgram(req)
    d.attach(ng, req, {"mode": "dflash", "tau": 0.0, "window": 32})
    return d, req, ng


def run(t, requests, good=3, stagger=0, stay=None, two=False):
    """requests: list of (id, prompt, answer). Returns the drafter, the engine and a per-step trace."""
    d, req, ng = build(t, good, stay, two)
    stay_ = t if stay is None else stay
    last = {}                                # req id -> (position, n-gram draft) of its last step
    on_ng, conf_before = {}, {}              # req id -> drafted with n-gram last step; confirmed count seen last step
    trace = []                               # (req id, answer tokens done before the step's drafts, chose n-gram, reference)
    wrong = []

    def on_step(e, ids, slots, ns):
        st = d._c_state
        for b, (i, slot) in enumerate(zip(ids, slots)):
            total = int(req.total_len.gpu[slot])
            hist = req.all_token_ids.gpu[slot, :total].tolist()
            ref, conf = False, None
            if i in last:
                pos, draft = last[i]
                known = min(total - pos, K)
                conf = 0
                while conf < known and hist[pos + conf] == draft[conf]:
                    conf += 1
                if on_ng.get(i, False):
                    ref = conf >= stay_
                else:
                    ref = conf >= t and (not two or (conf_before.get(i) is not None and conf_before[i] >= 1))
            on_ng[i], conf_before[i] = ref, conf
            got = bool(st.want_ng[slot])
            mine = ng.drafts[b].tolist()
            theirs = [x if j < d.good and j < len(e.truth(slot)) else tc.WRONG
                      for j, x in enumerate((e.truth(slot) + [0] * K)[:K])]
            handed = e.returned[-1][b].tolist()
            if got != ref or handed != (mine if ref else theirs):
                wrong.append((i, total, got, ref))
            trace.append((i, e.live[i]["done"], got, ref))
            last[i] = (total, mine)

    e = tc.Engine(d, req, on_step)
    pending = list(requests)
    i0, p0, a0 = pending.pop(0)
    e.add(i0, p0, a0)
    steps = 0
    while True:
        if pending and steps >= stagger:
            i, p, a = pending.pop(0)
            e.add(i, p, a)
        if not e.step() and not pending:
            break
        steps += 1
    return d, e, trace, wrong


def s1():
    print("S1 the rule against a scalar reference")
    rng = random.Random(7)
    bad, steps, ng_steps = [], 0, 0
    for t in (1, 2, 3):
        for kind in ("mixed", "random", "random", "random"):
            p, a = tc.stream(rng, kind)
            d, e, trace, wrong = run(t, [("r0", p, a)])
            bad += wrong; steps += len(trace); ng_steps += sum(x[2] for x in trace)
    check("one request: every step's choice and draft equal the reference", not bad, str(bad[:3]))
    check("the streams exercise both drafters", ng_steps > 50 and steps - ng_steps > 200, f"{ng_steps} of {steps}")
    bad, steps = [], 0
    for t in (1, 2):
        for seed in range(4):
            r = random.Random(100 + seed)
            p1, a1 = tc.stream(r, "mixed"); p2, a2 = tc.stream(r, "random")
            d, e, trace, wrong = run(t, [("a", p1, a1), ("b", p2, a2)], stagger=seed)
            bad += wrong; steps += len(trace)
            both = {}
            for i, done, got, ref in trace:
                both.setdefault(i, []).append(got)
    check("two requests in a batch: each row follows its own reference", not bad and steps > 300, str(bad[:3]))


def s1b():
    print("S1b the general rule: separate enter and stay, and two drafts in a row")
    rng = random.Random(21)
    for label, kw in (("enter 2, stay 1", dict(t=2, stay=1)), ("enter 3, stay 1", dict(t=3, stay=1)),
                      ("two in a row, enter 1, stay 1", dict(t=1, two=True)), ("two in a row, enter 2, stay 1", dict(t=2, stay=1, two=True))):
        bad, steps, ngs = [], 0, 0
        for kind in ("mixed", "random", "random", "mixed"):
            p, a = tc.stream(rng, kind)
            d, e, trace, wrong = run(kw["t"], [("r0", p, a)], stay=kw.get("stay"), two=kw.get("two", False))
            bad += wrong; steps += len(trace); ngs += sum(x[2] for x in trace)
        check(f"{label}: every step equals the reference", not bad and ngs > 10 and steps > 200, f"{len(bad)} wrong, {ngs} of {steps}")
    bad = []
    for seed in range(4):
        r = random.Random(300 + seed)
        p1, a1 = tc.stream(r, "mixed"); p2, a2 = tc.stream(r, "random")
        bad += run(1, [("a", p1, a1), ("b", p2, a2)], stagger=seed, two=True)[3]
    check("two in a row, two requests in a batch: each row follows its own reference", not bad, str(bad[:3]))
    # two in a row is never earlier than one, and changes drafter less on a noisy answer
    r = random.Random(41)
    prompt = [r.randrange(12) for _ in range(160)]; answer = [r.randrange(12) for _ in range(400)]
    one = run(1, [("r0", prompt, answer)])
    two = run(1, [("r0", prompt, answer)], two=True)
    c1, c2 = one[0].combined_stats()["counts"], two[0].combined_stats()["counts"]
    check("on a small-vocabulary answer (chance matches), two in a row changes drafter less often",
          c2["changes"] < c1["changes"] and c1["changes"] >= 4, f"{c2['changes']} against {c1['changes']}")
    check("and chooses n-gram on fewer steps", c2["rows_chose_ngram"] < c1["rows_chose_ngram"], f"{c2['rows_chose_ngram']} against {c1['rows_chose_ngram']}")
    p, a = tc.stream(random.Random(3), "mixed")
    first = lambda tr: next(done for _, done, got, _ in tr if got)
    check("on a copied span it moves to n-gram exactly one step later than the plain rule",
          first(run(1, [("r0", p, a)], two=True)[2]) > first(run(1, [("r0", p, a)])[2]))
    st = two[0].combined_stats()
    check("the record carries the rule's settings", (st["t"], st["stay"], st["two"]) == (1, 1, True), str(st))


def s2():
    print("S2 an answer that copies, is fresh, then copies")
    rng = random.Random(3)
    p, a = tc.stream(rng, "mixed")           # 90 copied, 90 fresh, 90 copied
    d, e, trace, wrong = run(1, [("r0", p, a)])
    part = lambda lo, hi: [got for _, done, got, _ in trace if lo <= done < hi]
    c1, fr, c2 = part(12, 88), part(100, 178), part(192, 268)
    check("n-gram drafts most steps of the first copied part", sum(c1) >= 0.8 * len(c1) and len(c1) > 3, f"{sum(c1)}/{len(c1)}")
    check("DFlash drafts the fresh part", sum(fr) <= 1 and len(fr) > 10, f"{sum(fr)}/{len(fr)}")
    check("n-gram comes back in the second copied part", sum(c2) >= 0.8 * len(c2) and len(c2) > 3, f"{sum(c2)}/{len(c2)}")
    d2, req2, _ = tc.build("dflash"); d2.good = 3
    e2 = tc.Engine(d2, req2); e2.add("r0", p, a); e2.run()
    check("fewer steps than DFlash alone on the same answer", len(e.returned) < len(e2.returned),
          f"{len(e.returned)} against {len(e2.returned)}")
    c = d.combined_stats()["counts"]
    check("the drafter's counts agree with the trace",
          c["rows_chose_ngram"] == sum(x[2] for x in trace) and c["rows_chose_ngram"] + c["rows_chose_dflash"] == len(trace), str(c))
    check("accepted tokens per n-gram step beat DFlash's on this answer",
          (c["accepted_per_step_ngram"] or 0) > (c["accepted_per_step_dflash"] or 0), str(c))


def s3():
    print("S3 what is called")
    rng = random.Random(11)
    p, a = tc.stream(rng, "mixed")
    d, e, trace, wrong = run(1, [("r0", p, a)])
    steps = len(e.returned)
    check("DFlash's drafting pass runs on every step, never the zero-token call",
          len(d.calls) == steps and all(c == (False, None) for c in d.calls), str(set(d.calls)))
    check("n-gram is asked exactly once per step", d._c_ngram.calls == steps)
    check("no stale DFlash row is ever handed to the engine", all((-7 not in r.tolist()[0]) for r in e.returned))
    check("a request's first step is DFlash's", trace[0][2] is False)
    st = d.combined_stats()
    check("counts: mode step, no skipped pass, every step counted",
          st["mode"] == "step" and st["t"] == 1 and st["steps"]["all"] == steps and st["steps"]["dflash_pass_skipped"] == 0, str(st["steps"]))
    d, req, ng = build(1)
    z = torch.zeros(1)
    args = (tc.Batch([0]), None, None, z, None, torch.tensor([1], dtype=torch.int32), torch.zeros(1, dtype=torch.int32), z, z, z, z)
    d.truth = lambda slot: []
    d.propose(*args, dummy_run=True)
    d.propose(*args, num_speculative_tokens=3)
    check("warm-up and other draft lengths pass straight to DFlash, n-gram not asked",
          d.calls == [(True, None), (False, 3)] and ng.calls == 0 and d._c_steps["passed_through"] == 2 and d._c_steps["all"] == 0)
    try:
        sd.make_class(tc.StubDFlash)().attach(None, tc.StubReq(), {"mode": "dflash", "tau": 0.0, "window": 32})
        ok = False
    except RuntimeError:
        ok = True
    check("refuses to build without the n-gram drafter", ok)


def s4():
    print("S4 a slot handed to a new request")
    rng = random.Random(5)
    p, a = tc.stream(rng, "mixed")
    d, req, ng = build(1)
    seen = []

    def on_step(e, ids, slots, ns):
        seen.append((ids[0], slots[0], bool(d._c_state.want_ng[slots[0]]), int(d._c_state.last_pos[slots[0]])))

    e = tc.Engine(d, req, on_step)
    e.add("first", p, a[:60]); e.run()
    slot = seen[-1][1]
    check("the first request ends on n-gram (so the slot is left 'wanting' n-gram)", seen[-1][2] is True, str(seen[-1]))
    e.add("second", [9000 + i for i in range(50)], [9500 + i for i in range(40)])
    n = len(seen); e.run()
    check("the new request took the same slot", seen[n][1] == slot and seen[n][0] == "second")
    check("and its first step is DFlash's, not the old request's choice", seen[n][2] is False, str(seen[n]))
    check("and it never chooses n-gram on an answer with nothing to copy", not any(s[2] for s in seen[n:]))


def s5():
    print("S5 the launcher")
    base = ["--rung", "dflash", "--k", "7", "--outdir", "/x/combined_step_test", "--dataset", "d"]

    def refuses(argv):
        try:
            own, rest = rs.parse(argv); rs.settings(own, rest)
        except SystemExit as e:
            return isinstance(e.code, str)
        return False

    check("refuses a rung other than dflash", refuses(["--rung", "ngram_gpu", "--outdir", "/x/combined"]))
    check("refuses a temperature above 0", refuses(base + ["--temperature", "0.7"]))
    check("refuses an outdir without 'combined'", refuses(["--rung", "dflash", "--outdir", "/x/dtai3/t"]))
    check("refuses t below 1", refuses(["--step-t", "0"] + base))
    check("refuses stay below 1", refuses(["--step-stay", "0"] + base))
    o, _ = rs.parse(["--step-two", "--step-stay", "1", "--step-t", "2"] + base)
    check("reads --step-two and --step-stay", (o.step_t, o.step_stay, o.step_two) == (2, 1, True))
    o, _ = rs.parse(base)
    check("defaults: t 1, stay as t, two off", (o.step_t, o.step_stay, o.step_two) == (1, None, False))
    check("refuses run_combined's options", refuses(["--combined-mode", "router"] + base))
    own, rest = rs.parse(["--step-t", "2"] + base)
    s, outdir = rs.settings(own, rest)
    check("hands the harness its arguments unchanged", rest == base and outdir == "/x/combined_step_test" and own.step_t == 2)
    check("builds on run_combined's mode 'dflash' (n-gram built, dense history)", s["mode"] == "dflash")

    # install against a made-up engine module
    names = ["vllm", "vllm.v1", "vllm.v1.worker", "vllm.v1.worker.gpu", "vllm.v1.worker.gpu.model_runner"]
    saved = {n: sys.modules.get(n) for n in names}
    env = os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING")
    stock_make, stock_settings = cd.make_class, dict(cd.SETTINGS)
    try:
        for n in names:
            sys.modules[n] = types.ModuleType(n)
        for parent, child in zip(names, names[1:]):
            setattr(sys.modules[parent], child.rsplit(".", 1)[1], sys.modules[child])
        mr = sys.modules[names[-1]]
        mr.init_speculator = lambda *a: "stock"
        seen = {}
        mr.RequestState = lambda *a, **kw: seen.update(kw) or kw
        got = rs.install(s, 2, 1, True)
        mr.RequestState()
        check("the engine runs in this process", os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING") == "0")
        check("the model runner's drafter builder is combined_drafter's", mr.init_speculator is cd.init_speculator and got is cd)
        check("and what it builds is the per-step drafter, with t as given",
              cd.make_class is sd.make_class and sd.SETTINGS == {"t": 2, "stay": 1, "two": True} and cd.SETTINGS["mode"] == "dflash")
        check("the token history is kept as a GPU tensor", seen.get("use_dense_all_token_ids") is True)
        cls = cd.make_class(tc.StubDFlash)
        check("the class built is a per-step drafter on top of the combined one",
              issubclass(cls, sd.StepMixin) and issubclass(cls, cd.CombinedMixin) and issubclass(cls, tc.StubDFlash))
    finally:
        cd.make_class = stock_make
        cd.SETTINGS.clear(); cd.SETTINGS.update(stock_settings)
        for n in names:
            if saved[n] is None:
                sys.modules.pop(n, None)
            else:
                sys.modules[n] = saved[n]
        if env is None:
            os.environ.pop("VLLM_ENABLE_V1_MULTIPROCESSING", None)
        else:
            os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = env
    d, req, ng = tc.build("router")
    check("combined_drafter's own modes still build their own class",
          not isinstance(d, sd.StepMixin) and type(d._c_state) is cd.RouterState)


if __name__ == "__main__":
    s1(); s1b(); s2(); s3(); s4(); s5()
    print()
    print(f"{'ALL PASSED' if not FAILS else str(len(FAILS)) + ' FAILED: ' + '; '.join(FAILS)}")
    sys.exit(1 if FAILS else 0)
