#!/usr/bin/env python3
"""Make, and check, a copy of the DFlash head whose attention sees only the
last W tokens: the drafter-window test of the dtai7 job set.

Why a copy and not a code change. vLLM 0.33.0's Qwen3 DFlash drafter takes a
sliding window from its own config (vllm/model_executor/models/qwen3_dflash.py,
_resolve_layer_attention, at the v0.33.0 tag, commit 4ba787ec):

    dflash_config.use_swa = true        sliding attention on every layer, even
                                        when layer_types says full attention
    dflash_config.swa_window_size = W   the window

and the DFlash speculator handles a windowed drafter (it switches off
FlashAttention's ahead-of-time split schedule for it and keeps evicted window
blocks out of the context writes; vllm/v1/worker/gpu/spec_decode/dflash/
speculator.py). Causality is not touched: with layer_types all
"full_attention" and no is_causal or dflash_config.causal, every layer stays
non-causal, as in the unmodified head. So the only difference between the
copy and the original is how far back the drafter's attention reaches. The
target model, its KV cache and the verification are unchanged; greedy output
must not change (the drafter only proposes).

The copy is a directory of symbolic links to the original snapshot's files
(weights included, resolved to their real paths) plus a rewritten
config.json and a ladder_variant.json saying what changed. Nothing in the
Hugging Face cache is modified.

    # on a DeltaAI login node, after source deltaai_env.sh
    python3 make_dflash_window.py --window 1024 2048 3072 4096
    python3 make_dflash_window.py --verify $LADDER_ROOT/drafters/Qwen3-8B-DFlash-b16-swa3072 --window 3072

--verify reads the copy, checks every link, and then runs the installed
vLLM's own _resolve_layer_attention and _dflash_layer_causal on both configs,
without importing vLLM (the two functions are taken from the installed
source file and run alone), and prints what each layer resolves to. It
exits 1 unless the copy resolves to (W, non-causal) on every layer and the
original to (no window, non-causal).

Written 24 Dec 2026. Tested offline against the v0.33.0 source file
(test_dtai7.sh); never run on a GPU before dtai7.
"""
import argparse
import ast
import hashlib
import importlib.util
import json
import os
import sys
import time
import types

DFLASH_SNAPSHOT = "models--z-lab--Qwen3-8B-DFlash-b16/snapshots/9b41424b7109f9c5413454f481b09a82b85333f4"
NAME = "Qwen3-8B-DFlash-b16-swa{w}"
WANT_FUNCS = ("_dflash_layer_causal", "_resolve_layer_attention")


def sha256(p):
    with open(p, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def variant_config(src_cfg, w):
    c = json.loads(json.dumps(src_cfg))
    dc = dict(c.get("dflash_config") or {})
    dc["use_swa"] = True
    dc["swa_window_size"] = int(w)
    c["dflash_config"] = dc
    return c


def make(src, out_root, w, force=False):
    src = os.path.abspath(src)
    cfg_p = os.path.join(src, "config.json")
    if not os.path.isfile(cfg_p):
        raise SystemExit(f"no config.json in {src}")
    src_cfg = json.load(open(cfg_p))
    if "DFlashDraftModel" not in (src_cfg.get("architectures") or []):
        raise SystemExit(f"{src} is not a DFlash head (architectures {src_cfg.get('architectures')})")
    if (src_cfg.get("dflash_config") or {}).get("use_swa"):
        raise SystemExit(f"{src} already has a window; start from the unmodified head")
    want = variant_config(src_cfg, w)
    out = os.path.join(out_root, NAME.format(w=w))
    if os.path.isdir(out):
        try:
            have = json.load(open(os.path.join(out, "config.json")))
        except (OSError, ValueError):
            have = None
        if have == want and not force and not check_links(out, src)[0]:
            print(f"{out}: exists and matches; nothing to do")
            return out
        if not force:
            raise SystemExit(f"{out} exists and differs from what would be made; pass --force to rebuild it")
        for e in os.listdir(out):
            p = os.path.join(out, e)
            if os.path.islink(p) or os.path.isfile(p):
                os.remove(p)
    os.makedirs(out, exist_ok=True)
    linked = []
    for e in sorted(os.listdir(src)):
        if e == "config.json":
            continue
        os.symlink(os.path.realpath(os.path.join(src, e)), os.path.join(out, e))
        linked.append(e)
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(want, f, indent=2)
    with open(os.path.join(out, "ladder_variant.json"), "w") as f:
        json.dump({"made_by": "make_dflash_window.py", "made": time.strftime("%Y-%m-%dT%H:%M:%S"),
                   "source": src, "source_config_sha256": sha256(cfg_p), "window": int(w),
                   "changes": {"dflash_config.use_swa": True, "dflash_config.swa_window_size": int(w)},
                   "linked": linked}, f, indent=1)
    print(f"{out}: made ({len(linked)} files linked, window {w})")
    return out


def check_links(out, src=None):
    """(problems, n_links): every entry but config.json and ladder_variant.json
    must be a link that resolves; with src, to the same file as src's entry."""
    probs, n = [], 0
    for e in sorted(os.listdir(out)):
        if e in ("config.json", "ladder_variant.json"):
            continue
        p = os.path.join(out, e)
        n += 1
        if not os.path.islink(p):
            probs.append(f"{e} is not a link")
        elif not os.path.exists(p):
            probs.append(f"{e} is a broken link")
        elif src and os.path.realpath(p) != os.path.realpath(os.path.join(src, e)):
            probs.append(f"{e} points elsewhere than the source's {e}")
    if src:
        for e in os.listdir(src):
            if e != "config.json" and not os.path.lexists(os.path.join(out, e)):
                probs.append(f"{e} of the source is missing")
    return probs, n


def vllm_dflash_file(explicit=None):
    if explicit:
        return explicit
    spec = importlib.util.find_spec("vllm")   # locates the package without importing it
    if spec is None or not spec.submodule_search_locations:
        return None
    return os.path.join(list(spec.submodule_search_locations)[0], "model_executor", "models", "qwen3_dflash.py")


def load_resolvers(path):
    """The installed vLLM's _resolve_layer_attention and _dflash_layer_causal,
    lifted out of its source and run with two stand-ins: the config class used
    only in annotations, and get_current_vllm_config (read only for mixed
    sliding and full layers; the stand-in says Model Runner V2, as the jobs run)."""
    src = open(path, encoding="utf-8").read()
    tree = ast.parse(src)
    keep = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in WANT_FUNCS:
            keep.append(node)
        elif isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "_SLIDING_ATTENTION"
                                                   for t in node.targets):
            keep.append(node)
    names = {n.name for n in keep if isinstance(n, ast.FunctionDef)}
    if names != set(WANT_FUNCS):
        raise RuntimeError(f"{path} does not define {sorted(set(WANT_FUNCS) - names)}: "
                           "not the vLLM build these jobs were written against")
    mod = ast.Module(body=keep, type_ignores=[])
    ns = {"Qwen3Config": object,
          "get_current_vllm_config": lambda: types.SimpleNamespace(use_v2_model_runner=True)}
    exec(compile(mod, path, "exec"), ns)
    return ns["_resolve_layer_attention"], src


def resolve_all(resolve, cfg):
    c = types.SimpleNamespace(**cfg)
    return [tuple(resolve(c, i)) for i in range(int(cfg.get("num_hidden_layers", 0)))]


def verify(out, w=None, vllm_file=None):
    probs = []
    meta_p = os.path.join(out, "ladder_variant.json")
    if not os.path.isfile(meta_p):
        return [f"{out}: no ladder_variant.json (not made by this script)"], {}
    meta = json.load(open(meta_p))
    cfg = json.load(open(os.path.join(out, "config.json")))
    dc = cfg.get("dflash_config") or {}
    if w is not None and int(meta.get("window", -1)) != int(w):
        probs.append(f"made for window {meta.get('window')}, asked to check {w}")
    if dc.get("use_swa") is not True or int(dc.get("swa_window_size", -1)) != int(meta.get("window", -2)):
        probs.append(f"config.json dflash_config is {dc}, not use_swa with window {meta.get('window')}")
    src = meta.get("source")
    lp, n = check_links(out, src if src and os.path.isdir(src) else None)
    probs += lp
    src_cfg = None
    if src and os.path.isfile(os.path.join(src, "config.json")):
        src_cfg = json.load(open(os.path.join(src, "config.json")))
        if sha256(os.path.join(src, "config.json")) != meta.get("source_config_sha256"):
            probs.append("the source's config.json changed since the copy was made")
        if variant_config(src_cfg, meta["window"]) != cfg:
            probs.append("config.json differs from the source's in more than the window")
    info = {"links": n, "window": meta.get("window")}
    vf = vllm_dflash_file(vllm_file)
    if not vf or not os.path.isfile(vf):
        probs.append(f"cannot find the installed vLLM's qwen3_dflash.py ({vf}); is the venv active?")
        return probs, info
    try:
        resolve, text = load_resolvers(vf)
    except Exception as e:  # noqa: BLE001  any failure here means the check could not run
        probs.append(f"could not load the resolver from {vf}: {e!r}")
        return probs, info
    info["vllm_file"] = vf
    info["vllm_file_sha256"] = hashlib.sha256(text.encode()).hexdigest()
    got = resolve_all(resolve, cfg)
    info["variant_layers"] = got
    if not got or any(x != (int(meta["window"]), False) for x in got):
        probs.append(f"the installed vLLM resolves the copy's layers to {got}, "
                     f"not (window {meta['window']}, non-causal) on every layer")
    if src_cfg is not None:
        base = resolve_all(resolve, src_cfg)
        info["source_layers"] = base
        if any(x != (None, False) for x in base):
            probs.append(f"the installed vLLM resolves the unmodified head to {base}, not (no window, non-causal)")
    return probs, info


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", help="the DFlash head snapshot (default the pinned one under $LADDER_HF)")
    ap.add_argument("--out-root", help="where the copies go (default $LADDER_ROOT/drafters)")
    ap.add_argument("--window", type=int, nargs="+", help="window sizes in tokens")
    ap.add_argument("--force", action="store_true", help="rebuild a copy that exists and differs")
    ap.add_argument("--verify", metavar="DIR", help="check one copy and exit")
    ap.add_argument("--vllm-file", help="qwen3_dflash.py to check against (default: the installed vLLM's)")
    a = ap.parse_args()
    if a.verify:
        probs, info = verify(a.verify, a.window[0] if a.window else None, a.vllm_file)
        for k, v in info.items():
            print(f"{k}: {v}")
        if probs:
            for p in probs:
                print("PROBLEM:", p)
            sys.exit(1)
        print("verified: the installed vLLM gives this head a window of "
              f"{info['window']} tokens on every layer and leaves causality as in the original")
        return
    if not a.window:
        sys.exit("--window W [W ...] is required")
    src = a.src or os.path.join(os.environ.get("LADDER_HF", ""), DFLASH_SNAPSHOT)
    root = a.out_root or os.path.join(os.environ.get("LADDER_ROOT", ""), "drafters")
    if not os.environ.get("LADDER_ROOT") and not a.out_root:
        sys.exit("LADDER_ROOT is not set: source deltaai_env.sh, or pass --out-root")
    for w in a.window:
        if w < 64:
            sys.exit(f"window {w} is too small to be meant")
        make(src, root, w, a.force)


if __name__ == "__main__":
    main()
