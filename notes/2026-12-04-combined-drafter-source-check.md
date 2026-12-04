# Can a drafter of our own switch between n-gram and DFlash inside vLLM? (4 Dec 2026)

A reading of vLLM v0.33.0's source (tag `v0.33.0`, commit `4ba787e`), to
answer the open points before anyone writes a combined drafter. Nothing was
run. Every claim names the file and line it was read from; "expect" marks an
inference from code that only a GPU run can confirm.

## In short

- A combined drafter is feasible as a subclass of the DFlash drafter with the
  n-gram drafter inside it, loaded by a small launcher. vLLM's own plug-in
  point for custom drafters does not work on the model runner we use.
- Keeping DFlash warm while n-gram drafts is an existing code path and looks
  cheap. The "catch up later" design simulated as the `lazy` scenarios is
  **not** available without extra buffering, so the `sync` rows of
  `analysis/offline-router/router_live_v2/REPORT_CARD.md` are the ones that
  apply (4.0% to 6.6%, and the code suggests the upper end).
- The saving only exists when every request in the batch drafts with n-gram
  on that step. At batch 1 that is always so. Under load it is not, which
  limits what this drafter can gain on a busy server.
- Three engine risks need a GPU to settle; they are listed at the end.

## 1. How a drafter of our own gets loaded

| Point | Finding | Where |
|---|---|---|
| The harness's engine | `vllm.LLM`, the offline class | `code/run_benchmark.v5e.py:210, 790` |
| Engine process | a background process by default; in-process when `VLLM_ENABLE_V1_MULTIPROCESSING=0` | `vllm/envs.py:163, 1444`; `vllm/v1/engine/llm_engine.py:186`; `core_client.py:128-136` |
| Where the drafter is built | `init_speculator(vllm_config, device, req_states)`, imported by name into the model runner | `vllm/v1/worker/gpu/model_runner.py:158, 302` |
| The built-in plug-in point | `method="custom_class"` exists, but only on the old model runner, and it hands the proposer CPU token lists with no hidden states. On Model Runner V2 it is listed as unsupported | `vllm/v1/worker/gpu_model_runner.py:610, 4744`; `vllm/v1/spec_decode/custom_class_proposer.py`; `vllm/config/vllm.py:3067` |

So: a launcher sets `VLLM_ENABLE_V1_MULTIPROCESSING=0`, replaces
`vllm.v1.worker.gpu.model_runner.init_speculator` with a function that
returns our drafter, then builds `LLM(...)` with `method="dflash"`. vLLM's
files are not edited.

Consequence: every arm compared against the combined drafter must be rerun
in-process too. The dtai3 timings came from the background-process mode and
are not a fair baseline for it.

## 2. What the drafter sees, and per-request state

- One drafter, one `propose()` per step, returning a grid of draft tokens,
  one row per request in the batch. n-gram and DFlash return the same shape
  (`model_runner.py:2308`; `ngram/speculator.py:202`, "same contract as the
  model-based speculators").
- Requests live in numbered slots; `input_batch.idx_mapping` maps batch rows
  to slots. Per-slot tensors of size `max_num_reqs` are the pattern
  (`states.py:9-135`; the acceptance estimator in
  `spec_decode/speculator.py:483-506` is a precedent).
- `propose()` receives `num_sampled` and `num_rejected` per row, so the
  accepted length of the active draft is known every step with no extra
  work.
- Nothing tells a drafter that a slot has been given to a new request
  (`states.py:91`, `add_request` has no hook). The drafter must notice it,
  for example from the slot's token count, and reset its counters.
- The n-gram scan reads the token history on the GPU. The engine keeps that
  history dense on the GPU only when the method is n-gram
  (`model_runner.py:281`). With `method="dflash"` it is held another way;
  whether the scan still works at speed there is **not checked**.
- **Draft length is one number per step for the whole batch**, set by the
  scheduler, optionally from a table by batch size
  (`vllm/v1/core/sched/scheduler.py:1710`; `config/speculative.py:524`).
  It cannot differ per request. The live router's fixed k 7 stands.

## 3. Keeping DFlash warm

DFlash drafts from its own cache of keys and values, one entry per context
token, computed from the target's hidden states for that token.

- **Sync exists.** Called with zero draft tokens, DFlash stores the hidden
  states, writes the context keys and values, and skips the drafting pass
  (`dflash/speculator.py:546-552`). The engine already uses this path when it
  skips drafts.
- **Sync looks cheap.** That step is a projection, a norm, a rotary
  embedding and a cache write, with no attention layers
  (`vllm/model_executor/models/qwen3_dflash.py:633-680`). The drafting pass
  it skips is a forward through the draft model for 1 + k tokens plus
  sampling. Expect the sync fraction to be near the low end of the 0 to 1
  range simulated. Not measured.
- **Lazy is not available as simulated.** The target's hidden states for a
  token exist only in the step that computed them (`_store_hidden_states`,
  `dflash/speculator.py:397-423`). Skip the sync and they are gone; DFlash's
  cache then has holes that cannot be filled without running the target
  again. A lazy design would have to keep its own copy of the hidden states,
  positions and cache slots per request and write them on return. That is
  more code and more risk than sync, for little gain if sync is cheap.
- The dtai5 resume test therefore does not measure this drafter's switching
  cost. It still shows whether DFlash started mid-answer accepts as it does
  from the start.

## 4. What limits the saving

- **The skip is per batch, not per request.** The drafting pass runs for all
  rows or none. If one request in the batch wants DFlash, the pass runs, and
  rows that chose n-gram save nothing. At batch 1 this does not matter. At
  concurrency 8 or 32 it means the drafter saves time only when all requests
  agree, unless the drafting pass is rebuilt to take a subset of rows, which
  touches CUDA graph capture.
- **Skipping needs a decision on the CPU.** The choice (which rows use
  n-gram) is computed from GPU tensors, but skipping the pass is a Python
  branch. Reading the tensor back blocks on the GPU, which the engine avoids
  on purpose (`dflash/speculator.py:473-476`). The decision would be copied
  back without blocking and applied a step or a window late.

## 5. Risks only a GPU run settles

1. **Verification with draft logits.** The verifier is handed
   `speculator.draft_logits` (`model_runner.py:1687-1692`). n-gram has none;
   DFlash has a buffer. When our drafter returns n-gram rows, the buffer
   holds logits from an earlier step. At temperature 0 this should not
   matter; it has not been checked in `rejection_sampler.py`.
2. **CUDA graphs.** DFlash's drafting pass runs from a captured graph that
   also performs the sync (`_prepare_graph_forward`,
   `dflash/speculator.py:190-206`). Alternating graph steps with eager
   sync-only steps is the existing skip-drafts behaviour, so it should hold,
   but our use would alternate far more often.
3. **The n-gram scan under `method="dflash"`** (section 2).

## What this changes in the plan

- Design: sync every step; start with the threshold rule on `ng_prev`
  (`router_live_v2/model.json`).
- First GPU test, before any router: forced modes. Always-DFlash and
  always-n-gram through the combined drafter against the stock drafters, all
  in-process. That measures the sync fraction and the drafter's own
  overhead, and settles risks 1 to 3.
- Expectation to carry into the report: this drafter's gain is a batch-1
  gain. The load cells will show whether routing matters more on a busy
  server, but collecting that gain needs per-row skipping, which this design
  does not have.
