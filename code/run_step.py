#!/usr/bin/env python3
"""Run the benchmark harness with the per-step n-gram + DFlash drafter.

Not run on a GPU yet; see the header of code/step_drafter.py.

    python3 code/run_step.py [--step-t 1] [--step-stay N] [--step-two] \
        <the harness's own arguments, with --rung dflash --k 7 --draft ...>

It does what code/run_combined.py does (engine in this process, the model
runner's drafter replaced, token history kept as a GPU tensor), using that
file's own functions, and then makes the drafter it builds the per-step one.
run_combined.py and combined_drafter.py are not edited.

Options
  --step-t     tokens of the last n-gram draft that must be confirmed before
               a request moves from DFlash to n-gram. Default 1, the value
               every held-out fold picked in analysis/drafter-designs/step_sim.py.
  --step-stay  tokens that must be confirmed to keep drafting with n-gram.
               Default: the same as --step-t.
  --step-two   moving to n-gram also needs the draft before the last one to
               have had a token confirmed: two drafts in a row. This is the
               best rule of analysis/drafter-designs/rule_variants.py.

Guards are run_combined.py's: --rung dflash, temperature 0, and an --outdir
with "combined" in its last path component. If no drafter was built in this
process the run was stock DFlash; the launcher says so and exits 1.

At the end it appends one line to <outdir>/combined_drafter.jsonl, the same
file and layout run_combined.py writes, with mode "step" and the extra counts
rows_chose_ngram, rows_chose_dflash and changes.
"""
import argparse
import datetime
import json
import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_combined as rc  # noqa: E402


def parse(argv):
    p = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    p.add_argument("--step-t", type=int, default=1)
    p.add_argument("--step-stay", type=int, default=None)
    p.add_argument("--step-two", action="store_true")
    own, rest = p.parse_known_args(argv)
    if own.step_t < 1 or (own.step_stay is not None and own.step_stay < 1):
        sys.exit("run_step: --step-t and --step-stay must be at least 1.")
    for a in rest:
        if a.startswith("--combined-"):
            sys.exit(f"run_step: {a.split('=')[0]} belongs to run_combined.py; this launcher takes --step-* options only.")
    return own, rest


def settings(own, rest):
    """run_combined's checks, with the settings of its mode 'dflash' (n-gram built, nothing skipped)."""
    base = argparse.Namespace(combined_mode="dflash", combined_tau=0.0, combined_scenario=rc.DEFAULT_SCENARIO,
                              combined_model=rc.DEFAULT_MODEL, combined_window=32)
    s, outdir = rc.settings(base, rest)
    return s, outdir


def install(s, t, stay=None, two=False):
    cd = rc.install(s)
    import step_drafter as sd
    sd.install(cd, t, stay, two)
    return cd


def main():
    own, rest = parse(sys.argv[1:])
    s, outdir = settings(own, rest)
    harness = os.environ.get("LADDER_RUN") or os.path.join(HERE, "run_benchmark.v5e.py")
    cd = install(s, own.step_t, own.step_stay, own.step_two)
    print(f"[run_step] per-step rule, t={own.step_t} stay={own.step_stay} two={own.step_two} harness={harness}", flush=True)
    sys.argv = [harness] + rest
    code = 0
    try:
        runpy.run_path(harness, run_name="__main__")
    except SystemExit as e:
        code = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
        if code and not isinstance(e.code, int):
            print(e.code, file=sys.stderr)
    record = {"when": datetime.datetime.now().isoformat(timespec="seconds"),
              "settings": {"mode": "step", "t": own.step_t, "stay": own.step_t if own.step_stay is None else own.step_stay, "two": own.step_two, "lookup_min": s["lookup_min"], "lookup_max": s["lookup_max"]},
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
        print(f"[run_step] could not write the drafter record: {e}", file=sys.stderr)
    print("[run_step] " + json.dumps({k: record[k] for k in record if k != "harness_args"}), flush=True)
    if not cd.BUILT:
        print("[run_step] NO COMBINED DRAFTER WAS BUILT in this process. The engine ran its stock "
              "drafter; do not use this run's rows as per-step drafter results.", file=sys.stderr)
        sys.exit(code or 1)
    sys.exit(code)


if __name__ == "__main__":
    main()
