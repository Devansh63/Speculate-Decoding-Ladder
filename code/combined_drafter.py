#!/usr/bin/env python3
"""A combined n-gram + DFlash drafter for vLLM 0.33.0 (Model Runner V2).

Not run on a GPU yet. Built from the source reading in
notes/2026-12-04-combined-drafter-source-check.md and tested against stubs
only (code/test_combined_drafter.py). Start it with code/run_combined.py.

What it is
  A DFlash drafter with the GPU n-gram drafter inside it. The engine sees one
  drafter and one draft length (k, 7 for the trained router). Each step this
  drafter fills the draft rows from n-gram or from DFlash.

  DFlash is kept in step on every step. When n-gram drafts, DFlash is called
  with zero draft tokens, which is vLLM's own "store the context, skip the
  drafting pass" path (dflash/speculator.py:546-552). So DFlash can take over
  on any later step with nothing to catch up.

Modes (run_combined.py --combined-mode)
  passthrough   DFlash untouched. Shows what the launcher itself costs.
  dflash        DFlash drafts every step; the n-gram scan and its scoring
                still run. This is the DFlash arm as the simulation priced it.
  ngram         n-gram drafts every step; DFlash only stores context.
  router        the threshold rule of analysis/offline-router/router_live_v2:
                DFlash in the first window of 32 answer tokens, then n-gram
                for a window when n-gram's accepted tokens per draft over the
                previous window were at least tau, else DFlash.

How the rule is fed (differences from the simulation, all stated)
  ng_prev   The simulation used accepted tokens per step along n-gram's own
            chain of steps. Here the n-gram draft is made at every step the
            engine takes, whichever arm drafted, and scored against the
            tokens the target then produced. A draft is scored as soon as it
            is settled: at its first wrong token, or when all k are known.
            The mean of those scores over a window is ng_prev. It samples
            n-gram at the steps actually taken, so it is close to but not the
            same number the threshold was tuned on.
  Lag       Whether DFlash's drafting pass can be skipped is a Python branch,
            and the choice lives on the GPU. Reading it back blocks, which
            the engine avoids, so it is copied back without blocking and
            used when it has arrived: one or two steps late.
  Batches   The drafting pass is skipped only when every request in the
            batch chose n-gram. Otherwise it runs for all rows, and rows that
            chose n-gram still get n-gram's draft but save no time.

What stays true whatever the router does: every draft is verified by the
target, so the output cannot change. Temperature 0 only (run_combined.py
refuses anything else): verification reads the drafter's draft logits when
sampling, and n-gram rows have none.

Untested here, needs a GPU: everything that touches vLLM (the subclassing,
the zero-token call inside and outside CUDA graphs, the n-gram scan beside
DFlash, the non-blocking read-back), and all timing.
"""
import copy

import torch

MODES = ("passthrough", "dflash", "ngram", "router")

# Filled by run_combined.py before the engine is built.
SETTINGS = {"mode": "router", "tau": 2.75, "window": 32, "lookup_min": 3, "lookup_max": 5}
BUILT = []          # the drafters built in this process; run_combined.py checks it

STAT_NAMES = ("rows_ngram", "rows_dflash", "accepted_ngram", "accepted_dflash",
              "windows_ngram", "windows_dflash", "changes", "ngram_drafts_scored", "ngram_score_sum")
_NONE, _NG, _DF = 0, 1, 2


class RouterState:
    """Per-request counters and the rule. Plain torch; knows nothing of vLLM.

    Indexed by request slot (the engine's req_state index), sized max_reqs.
    """

    def __init__(self, max_reqs, k, window, tau, mode, max_len, device):
        assert mode in MODES and mode != "passthrough"
        self.k, self.window, self.tau, self.mode, self.max_len = k, int(window), float(tau), mode, max_len
        self.depth = k + 1                                    # drafts kept waiting for their tokens
        z = lambda *s, dt=torch.int64: torch.zeros(*s, dtype=dt, device=device)
        self.pend_tok = z(max_reqs, self.depth, k)            # n-gram drafts not yet scored
        self.pend_pos = z(max_reqs, self.depth) - 1           # where each starts in the history; -1 = empty
        self.win_tok = z(max_reqs) - 1                        # answer tokens in the open window
        self.acc_sum = z(max_reqs, dt=torch.float32)
        self.acc_n = z(max_reqs, dt=torch.float32)
        self.want_ng = torch.full((max_reqs,), mode == "ngram", dtype=torch.bool, device=device)
        self.source = z(max_reqs, dt=torch.int8)              # who drafted this slot's last step
        self.stats = z(len(STAT_NAMES), dt=torch.float64)
        self.ar_k = torch.arange(k, device=device)
        self.ring = 0

    def reset(self, slots):
        """A new request took these slots."""
        if not slots:
            return
        s = torch.as_tensor(slots, dtype=torch.int64, device=self.pend_pos.device)
        self.pend_pos[s] = -1
        self.win_tok[s] = -1          # the first token comes out of prefill and belongs to no window
        self.acc_sum[s] = 0
        self.acc_n[s] = 0
        self.want_ng[s] = self.mode == "ngram"
        self.source[s] = _NONE

    def no_draft(self, idx):
        """The engine asked for no drafts this step."""
        self.source[idx] = _NONE

    def step(self, idx, total_len, token_ids, num_sampled, ng_drafts):
        """One engine step, after the sampled tokens were written to the history.

        idx          [B] slot of each batch row
        total_len    [max_reqs] tokens in each slot's history (prompt + answer)
        token_ids    [max_reqs, max_len] the history
        num_sampled  [B] tokens this step added (0 while a prompt is still being read)
        ng_drafts    [B, k] n-gram's draft for the next step
        """
        k = self.k
        total = total_len[idx].long()
        ns = num_sampled.long()
        st = self.stats

        # 1. credit the step that just finished to whoever drafted it
        src = self.source[idx]
        had = (ns > 0)
        for code, rows, acc in ((_NG, 0, 2), (_DF, 1, 3)):
            m = (had & (src == code)).double()
            st[rows] += m.sum()
            st[acc] += (m * (ns - 1).clamp(min=0)).sum()

        # 2. score the waiting n-gram drafts that are now settled
        pos = self.pend_pos[idx]                                             # [B, depth]
        live = pos >= 0
        known = (total[:, None] - pos).clamp(0, k)                           # tokens of the draft's span now in the history
        cols = (pos.clamp(min=0)[:, :, None] + self.ar_k).clamp(max=self.max_len - 1)
        hist = token_ids[idx[:, None, None], cols].long()                    # [B, depth, k]
        inside = self.ar_k < known[:, :, None]
        right = ((hist == self.pend_tok[idx]) & inside).long().cumprod(-1).sum(-1)
        settled = live & ((right < known) | (known == k))
        s = settled.float()
        self.acc_sum[idx] += (right.float() * s).sum(1)
        self.acc_n[idx] += s.sum(1)
        st[7] += s.sum()
        st[8] += (right.float() * s).sum()
        pos = torch.where(settled, torch.full_like(pos, -1), pos)

        # 3. keep this step's n-gram draft for scoring (a row still reading its prompt has none)
        pos[:, self.ring] = torch.where(had, total, torch.full_like(total, -1))
        self.pend_pos[idx] = pos
        self.pend_tok[idx, self.ring] = ng_drafts
        self.ring = (self.ring + 1) % self.depth

        # 4. windows of answer tokens; the rule fires when one closes
        wt = self.win_tok[idx] + ns
        done = wt >= self.window
        if self.mode == "router":
            n = self.acc_n[idx]
            pick = (n > 0) & (self.acc_sum[idx] / n.clamp(min=1) >= self.tau)
            old = self.want_ng[idx]
            new = torch.where(done, pick, old)
            self.want_ng[idx] = new
            d = done.double()
            st[4] += (d * new.double()).sum()
            st[5] += (d * (~new).double()).sum()
            st[6] += (new != old).double().sum()
        keep = (~done).float()
        self.acc_sum[idx] *= keep
        self.acc_n[idx] *= keep
        self.win_tok[idx] = torch.where(done, wt - self.window, wt)

    def drafted(self, idx, by_ngram):
        """Record who drafted the step about to run. by_ngram: bool, or [B] bool."""
        if isinstance(by_ngram, bool):
            self.source[idx] = _NG if by_ngram else _DF
        else:
            self.source[idx] = torch.where(by_ngram, _NG, _DF).to(torch.int8)

    def stats_dict(self):
        v = self.stats.tolist()          # blocks; call at the end of a run only
        d = dict(zip(STAT_NAMES, v))
        d["accepted_per_step_ngram"] = d["accepted_ngram"] / d["rows_ngram"] if d["rows_ngram"] else None
        d["accepted_per_step_dflash"] = d["accepted_dflash"] / d["rows_dflash"] if d["rows_dflash"] else None
        d["ngram_score_mean"] = d["ngram_score_sum"] / d["ngram_drafts_scored"] if d["ngram_drafts_scored"] else None
        return d


class Readback:
    """A GPU flag read on the CPU without blocking: posted now, usable a step or two later."""

    def __init__(self, device, initial=False):
        self.device, self.value = device, bool(initial)
        self._event = None
        self._cpu = None
        if device.type == "cuda":
            self._cpu = torch.zeros(1, dtype=torch.bool).pin_memory()

    def poll(self):
        if self._event is not None and self._event.query():
            self.value = bool(self._cpu[0])
            self._event = None

    def post(self, flag):
        """flag: 0-dim bool tensor on the device."""
        if self._cpu is None:                 # CPU device (tests): nothing to wait for
            self.value = bool(flag)
            return
        if self._event is not None:           # the last one has not arrived; try again next step
            return
        self._cpu.copy_(flag.reshape(1), non_blocking=True)
        self._event = torch.cuda.Event()
        self._event.record()

    def clear(self, value=False):
        """Drop whatever is in flight and fall back to a safe value."""
        self._event = None
        self.value = bool(value)


class CombinedMixin:
    """The combined drafter's step. Mixed in front of the DFlash drafter class."""

    def attach(self, ngram, req_states, settings):
        self._c_mode = settings["mode"]
        assert self._c_mode in MODES
        self._c_ngram = ngram
        self._c_req = req_states
        self._c_new = []                       # slots handed to new requests since the last step
        self._c_steps = {"all": 0, "dflash_pass_skipped": 0, "passed_through": 0}
        self._c_state = None
        self._c_flag = None
        if self._c_mode == "passthrough":
            return
        self._c_state = RouterState(self.max_num_reqs, self.num_speculative_steps, settings["window"],
                                    settings["tau"], self._c_mode, req_states.max_model_len, self.device)
        self._c_flag = Readback(self.device, initial=self._c_mode == "ngram")
        add = req_states.add_request

        def add_request(req_id, *a, **kw):     # the engine has no hook for "slot reused"; this is one
            out = add(req_id, *a, **kw)
            self._c_new.append(req_states.req_id_to_index[req_id])
            return out

        req_states.add_request = add_request

    def propose(self, input_batch, attn_metadata, slot_mappings, last_hidden_states, aux_hidden_states,
                num_sampled, num_rejected, last_sampled, next_prefill_tokens, temperature, seeds,
                dp_sync_state=None, dummy_run=False, skip_attn_for_dummy_run=False, mm_inputs=None,
                is_profile=False, num_speculative_tokens=None):
        a = (input_batch, attn_metadata, slot_mappings, last_hidden_states, aux_hidden_states,
             num_sampled, num_rejected, last_sampled, next_prefill_tokens, temperature, seeds)
        kw = dict(dp_sync_state=dp_sync_state, dummy_run=dummy_run,
                  skip_attn_for_dummy_run=skip_attn_for_dummy_run, mm_inputs=mm_inputs, is_profile=is_profile)
        k = self.num_speculative_steps
        st = self._c_state
        # Warm-up, capture and profiling runs, and any step with a draft length other than k, go
        # straight to DFlash.
        plain = st is None or dummy_run or is_profile or num_speculative_tokens not in (None, k)
        if plain:
            if st is not None and not dummy_run and not is_profile:
                st.no_draft(input_batch.idx_mapping[:input_batch.num_reqs])
            self._c_steps["passed_through"] += 1
            return super().propose(*a, num_speculative_tokens=num_speculative_tokens, **kw)

        self._c_steps["all"] += 1
        n = input_batch.num_reqs
        idx = input_batch.idx_mapping[:n]
        flag = self._c_flag
        if self._c_new:
            st.reset(self._c_new)
            self._c_new = []
            if self._c_mode == "router":
                flag.clear(False)              # a new request starts on DFlash
        flag.poll()

        ng = self._c_ngram.propose(*a, num_speculative_tokens=num_speculative_tokens, **kw)
        st.step(idx, self._c_req.total_len.gpu, self._c_req.all_token_ids.gpu, num_sampled[:n], ng)

        skip = self._c_mode == "ngram" or (self._c_mode == "router" and flag.value)
        if skip:
            out = super().propose(*a, num_speculative_tokens=0, **kw)        # store context, no drafting pass
            out.copy_(ng)
            st.drafted(idx, True)
            self._c_steps["dflash_pass_skipped"] += 1
        else:
            out = super().propose(*a, num_speculative_tokens=num_speculative_tokens, **kw)
            if self._c_mode == "router":
                use = st.want_ng[idx]
                out.copy_(torch.where(use[:, None], ng, out))
                st.drafted(idx, use)
            else:
                st.drafted(idx, False)
        if self._c_mode == "router":
            flag.post(st.want_ng[idx].all())
        return out

    def combined_stats(self):
        d = {"mode": self._c_mode, "steps": dict(self._c_steps)}
        if self._c_state is not None:
            d.update(tau=self._c_state.tau, window=self._c_state.window, k=self._c_state.k)
            d["counts"] = self._c_state.stats_dict()
        return d


def make_class(dflash_class):
    return type("CombinedDrafter", (CombinedMixin, dflash_class), {})


def _ngram_config(vllm_config, lo, hi):
    """A copy of the engine config whose speculative settings carry n-gram's lookup sizes."""
    cfg, spec = copy.copy(vllm_config), copy.copy(vllm_config.speculative_config)
    object.__setattr__(spec, "prompt_lookup_min", lo)
    object.__setattr__(spec, "prompt_lookup_max", hi)
    object.__setattr__(cfg, "speculative_config", spec)
    return cfg


def init_speculator(vllm_config, device, req_states):
    """Stands in for vllm.v1.worker.gpu.spec_decode.init_speculator."""
    from vllm.config.speculative import XPRESS_ARCHITECTURES
    from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator
    from vllm.v1.worker.gpu.spec_decode.ngram.speculator import NgramGPUSpeculator

    spec = vllm_config.speculative_config
    if spec is None or spec.method != "dflash":
        raise RuntimeError("the combined drafter needs speculative method 'dflash' (harness: --rung dflash)")
    arch = set(spec.draft_model_config.architectures)
    other = arch & (set(XPRESS_ARCHITECTURES) | {"LiLiCorrDraftModel", "DFlash2DraftModel", "DFlash2BeamDraftModel"})
    if other:
        raise RuntimeError(f"the combined drafter wraps the plain DFlash drafter only, not {sorted(other)}")
    s = dict(SETTINGS)
    drafter = make_class(DFlashSpeculator)(vllm_config, device)
    ngram = None
    if s["mode"] != "passthrough":
        ngram = NgramGPUSpeculator(_ngram_config(vllm_config, s["lookup_min"], s["lookup_max"]), device, req_states)
    drafter.attach(ngram, req_states, s)
    BUILT.append(drafter)
    print(f"[combined drafter] built: mode={s['mode']} k={drafter.num_speculative_steps} "
          f"tau={s['tau']} window={s['window']} n-gram lookup {s['lookup_min']}-{s['lookup_max']}", flush=True)
    return drafter
