#!/usr/bin/env python3
"""Run the benchmark harness with the combined n-gram + DFlash drafter.

Not run on a GPU yet; see the header of code/combined_drafter.py.

    python3 code/run_combined.py --combined-mode router \
        <the harness's own arguments, with --rung dflash --k 7 --draft ...>

It takes its own --combined-* options out of the command line and hands the
rest to the harness unchanged (run_benchmark.v5e.py, or $LADDER_RUN). vLLM's
files and the harness are not edited. What it does before the harness starts:

  1. sets VLLM_ENABLE_V1_MULTIPROCESSING=0, so the engine runs in this
     process (vllm/envs.py:163; vllm/v1/engine/llm_engine.py:186). Without
     that the engine is built in a child process and step 2 never reaches it.
  2. replaces vllm.v1.worker.gpu.model_runner.init_speculator, the function
     the model runner calls to build its drafter (model_runner.py:158, 302),
     with combined_drafter.init_speculator.
  3. makes the engine keep the token history as an ordinary GPU tensor, as it
     does when the method is n-gram (model_runner.py:281; states.py:37-42).
     The n-gram scan reads that history every step.

Options
  --combined-mode      passthrough | dflash | ngram | router   (required)
  --combined-tau       the rule's threshold on ng_prev. Default: read from
                       --combined-model for --combined-scenario.
  --combined-scenario  which scenario's threshold to read; default "sync 0".
                       The source check found DFlash's context step to be
                       light (no attention layers), so sync 0 is the nearest
                       scenario. That is a reading of code, not a measurement.
  --combined-model     model.json of the trained router; default
                       analysis/offline-router/router_live_v2/model.json
  --combined-window    answer tokens per window; default from model.json (32)

Guards, each a refusal with a message:
  - the harness arguments must have --rung dflash and temperature 0
  - --outdir must have "combined" in its last path component, so a run can
    never land in a directory of stock cells
  - after the harness returns, if no combined drafter was built in this
    process the run was stock DFlash; the launcher says so and exits 1

Every arm compared against a run of this launcher must be run in-process too
(mode passthrough for DFlash; for the others set
VLLM_ENABLE_V1_MULTIPROCESSING=0 on the stock harness). The dtai3 timings
came from the background-process engine and are not a fair baseline.

At the end it appends one line to <outdir>/combined_drafter.jsonl: the mode,
the settings, the harness arguments, and the drafter's own counts (steps,
steps whose drafting pass was skipped, rows and accepted tokens per drafter,
windows per arm, changes of arm). The counts include the harness's warm-up
prompts.
"""
import argparse
import datetime
import json
import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
DEFAULT_MODEL = os.path.join(REPO, "analysis", "offline-router", "router_live_v2", "model.json")
DEFAULT_SCENARIO = "sync 0"


def parse(argv):
    p = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    p.add_argument("--combined-mode", required=True, choices=["passthrough", "dflash", "ngram", "router"])
    p.add_argument("--combined-tau", type=float, default=None)
    p.add_argument("--combined-scenario", default=DEFAULT_SCENARIO)
    p.add_argument("--combined-model", default=DEFAULT_MODEL)
    p.add_argument("--combined-window", type=int, default=None)
    own, rest = p.parse_known_args(argv)
    return own, rest


def harness_value(rest, flag, default=None):
    """The value the harness will see for --flag (also --flag=value); last one wins."""
    val = default
    for i, a in enumerate(rest):
        if a == flag and i + 1 < len(rest):
            val = rest[i + 1]
        elif a.startswith(flag + "="):
            val = a.split("=", 1)[1]
    return val


def settings(own, rest):
    """Check the command line and return (settings for the drafter, outdir). Exits with a message."""
    if harness_value(rest, "--rung") != "dflash":
        sys.exit("run_combined: the harness arguments must have --rung dflash (the drafter is built on DFlash).")
    if float(harness_value(rest, "--temperature", "0.0")) != 0.0:
        sys.exit("run_combined: temperature 0 only. Verification reads draft logits when sampling, "
                 "and n-gram rows have none.")
    outdir = harness_value(rest, "--outdir")
    if not outdir or "combined" not in os.path.basename(os.path.normpath(outdir)):
        sys.exit('run_combined: --outdir must have "combined" in its last path component, '
                 "so these runs cannot land among stock cells.")
    tau, window, k_trained, source = own.combined_tau, own.combined_window, None, "command line"
    if own.combined_mode == "router" or window is None:
        try:
            m = json.load(open(own.combined_model))
        except OSError as e:
            if own.combined_mode == "router" and tau is None:
                sys.exit(f"run_combined: cannot read {own.combined_model} ({e}); give --combined-tau.")
            m = None
        if m is not None:
            k_trained = m.get("draft_length")
            if window is None:
                window = m["window_tokens"]
            if tau is None:
                if own.combined_scenario not in m["scenarios"]:
                    sys.exit(f"run_combined: no scenario {own.combined_scenario!r} in {own.combined_model}; "
                             f"it has {sorted(m['scenarios'])}.")
                tau = m["scenarios"][own.combined_scenario]["rule_threshold_ng_prev"]
                source = f"{os.path.relpath(own.combined_model, REPO)} scenario {own.combined_scenario!r}"
    k = harness_value(rest, "--k")
    if own.combined_mode == "router" and k_trained is not None and str(k) != str(k_trained):
        sys.exit(f"run_combined: the rule was trained for k {k_trained}; the harness arguments have --k {k}.")
    s = {"mode": own.combined_mode, "tau": 0.0 if tau is None else float(tau), "window": int(window or 32),
         "lookup_min": int(harness_value(rest, "--prompt-lookup-min", 3)),
         "lookup_max": int(harness_value(rest, "--prompt-lookup-max", 5)), "tau_source": source}
    return s, outdir


def install(s):
    """Steps 1 to 3 of the header. Imports vLLM."""
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    sys.path.insert(0, HERE)
    import combined_drafter as cd
    import vllm.v1.worker.gpu.model_runner as mr

    cd.SETTINGS.update({k: s[k] for k in ("mode", "tau", "window", "lookup_min", "lookup_max")})
    for name in ("init_speculator", "RequestState"):
        if not hasattr(mr, name):
            sys.exit(f"run_combined: vllm.v1.worker.gpu.model_runner has no {name}; "
                     "this launcher was written against vLLM 0.33.0.")
    mr.init_speculator = cd.init_speculator
    if s["mode"] != "passthrough":
        stock = mr.RequestState

        def dense_request_state(*a, **kw):
            kw["use_dense_all_token_ids"] = True
            return stock(*a, **kw)

        mr.RequestState = dense_request_state
    return cd


def main():
    own, rest = parse(sys.argv[1:])
    s, outdir = settings(own, rest)
    harness = os.environ.get("LADDER_RUN") or os.path.join(HERE, "run_benchmark.v5e.py")
    cd = install(s)
    print(f"[run_combined] mode={s['mode']} tau={s['tau']} ({s['tau_source']}) window={s['window']} "
          f"harness={harness}", flush=True)
    sys.argv = [harness] + rest
    code = 0
    try:
        runpy.run_path(harness, run_name="__main__")
    except SystemExit as e:
        code = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
        if code and not isinstance(e.code, int):
            print(e.code, file=sys.stderr)
    record = {"when": datetime.datetime.now().isoformat(timespec="seconds"), "settings": s,
              "harness": os.path.basename(harness), "harness_args": rest, "harness_exit": code,
              "drafters_built": len(cd.BUILT)}
    for d in cd.BUILT[-1:]:
        try:
            record["drafter"] = d.combined_stats()
        except Exception as e:                      # the engine may already be torn down
            record["drafter_error"] = repr(e)
    try:
        os.makedirs(outdir, exist_ok=True)
        with open(os.path.join(outdir, "combined_drafter.jsonl"), "a") as f:
            f.write(json.dumps(record) + "\n")
    except OSError as e:
        print(f"[run_combined] could not write the drafter record: {e}", file=sys.stderr)
    print("[run_combined] " + json.dumps({k: record[k] for k in record if k != "harness_args"}), flush=True)
    if not cd.BUILT:
        print("[run_combined] NO COMBINED DRAFTER WAS BUILT in this process. The engine ran its stock "
              "drafter; do not use this run's rows as combined-drafter results.", file=sys.stderr)
        sys.exit(code or 1)
    sys.exit(code)


if __name__ == "__main__":
    main()
