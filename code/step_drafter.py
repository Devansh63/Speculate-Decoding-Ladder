#!/usr/bin/env python3
"""A per-step mode for the combined n-gram + DFlash drafter (vLLM 0.33.0, Model Runner V2).

Not run on a GPU yet. Tested against stubs only (code/test_step_drafter.py).
Start it with code/run_step.py. New file: code/combined_drafter.py is not
changed, and its four modes behave as before.

The rule (analysis/drafter-designs/README.md, "Per-step GPU rule, select only")
  At each step, for each request: draft with n-gram if the n-gram draft made
  at the previous step had at least t of its leading tokens confirmed by the
  tokens the target has written since. Otherwise draft with DFlash. DFlash on
  a request's first step. t is the only setting (1 in every held-out fold of
  the simulation).

  The general form (analysis/drafter-designs/rule_variants.py) has three
  settings. "Confirmed" is the count above, for the last step's n-gram draft.
    t      confirmed tokens needed to move from DFlash to n-gram ("enter")
    stay   confirmed tokens needed to keep drafting with n-gram; when not
           given it equals t, so t alone is one threshold for both
    two    if set, moving to n-gram also needs the draft before the last one
           to have had at least one token confirmed (two drafts in a row)
  Defaults t 1, stay 1, two off are the rule of the first paragraph.
  t 1, stay 1, two on is rule_variants.py's best: 7.6% against 7.2%, half the
  changes of drafter, and no loss on DFlash-friendly workloads in simulation.

How it differs from mode "router" of combined_drafter.py
  - The choice is made every step, not every 32 answer tokens.
  - DFlash's drafting pass runs on every step. Nothing is skipped, so there is
    no zero-token call to DFlash and no flag read back on the CPU. The choice
    stays on the GPU: one torch.where over the two drafts, per row.
  - So a row that chose n-gram saves no drafting time. What it gains is
    n-gram's longer accepted runs while the answer copies. The simulation
    prices exactly this (f = 1) at 7.2% of decode time against always DFlash
    k 7, one request at a time.
  - Each row decides for itself; rows in a batch need not agree.

What is reused from combined_drafter.py: the n-gram drafter beside DFlash, the
request-slot bookkeeping, the scoring of n-gram drafts and the counts. This
file adds the per-step signal and the selection.

What stays true whatever the rule does: every draft is verified by the target,
so the output cannot change. Temperature 0 only, as for combined_drafter.py.

Untested here, needs a GPU: everything that touches vLLM, and all timing.
"""
import torch

import combined_drafter as cd

SETTINGS = {"t": 1, "stay": None, "two": False}          # filled by run_step.py before the engine is built
STEP_STAT_NAMES = ("rows_chose_ngram", "rows_chose_dflash", "changes")


class StepState(cd.RouterState):
    """RouterState's scoring and counts, with the choice made every step."""

    def __init__(self, max_reqs, k, t, max_len, device, stay=None, two=False):
        # Mode "dflash" keeps the parent from ever touching want_ng; a window
        # that never closes keeps its window sums out of the way.
        super().__init__(max_reqs, k, 1 << 40, 0.0, "dflash", max_len, device)
        self.t, self.stay, self.two = int(t), int(t if stay is None else stay), bool(two)
        self.last_conf = torch.full((max_reqs,), -1, dtype=torch.int64, device=device)  # confirmed count seen at the last step; -1 = none
        self.last_tok = torch.zeros(max_reqs, k, dtype=torch.int64, device=device)   # n-gram's draft at the last step
        self.last_pos = torch.full((max_reqs,), -1, dtype=torch.int64, device=device)  # where it starts; -1 = none
        self.step_stats = torch.zeros(len(STEP_STAT_NAMES), dtype=torch.float64, device=device)

    def reset(self, slots):
        super().reset(slots)
        if slots:
            s = torch.as_tensor(slots, dtype=torch.int64, device=self.last_pos.device)
            self.last_pos[s] = -1
            self.last_conf[s] = -1

    def step(self, idx, total_len, token_ids, num_sampled, ng_drafts):
        k = self.k
        total = total_len[idx].long()
        ns = num_sampled.long()
        # How many leading tokens of the last step's n-gram draft the history now confirms.
        pos = self.last_pos[idx]
        live = pos >= 0
        known = (total - pos).clamp(0, k)
        cols = (pos.clamp(min=0)[:, None] + self.ar_k).clamp(max=self.max_len - 1)
        hist = token_ids[idx[:, None], cols].long()
        inside = self.ar_k < known[:, None]
        right = ((hist == self.last_tok[idx]) & inside).long().cumprod(-1).sum(-1)
        old = self.want_ng[idx]                      # what this row drafted with at the last step
        enter = right >= self.t
        if self.two:
            enter = enter & (self.last_conf[idx] >= 1)
        want = live & torch.where(old, right >= self.stay, enter)
        self.last_conf[idx] = torch.where(live, right, torch.full_like(right, -1))

        super().step(idx, total_len, token_ids, num_sampled, ng_drafts)   # credit, scoring, counts

        self.want_ng[idx] = want
        w = want.double()
        self.step_stats[0] += w.sum()
        self.step_stats[1] += (1 - w).sum()
        self.step_stats[2] += (want != old).double().sum()
        # A row still reading its prompt (nothing sampled) has no draft to judge next time.
        self.last_pos[idx] = torch.where(ns > 0, total, torch.full_like(total, -1))
        self.last_tok[idx] = ng_drafts.long()

    def stats_dict(self):
        d = super().stats_dict()
        d.update(zip(STEP_STAT_NAMES, self.step_stats.tolist()))
        return d


class StepMixin(cd.CombinedMixin):
    """The per-step drafter's step. Mixed in front of the DFlash drafter class."""

    def attach(self, ngram, req_states, settings):
        if ngram is None:
            raise RuntimeError("the per-step drafter needs the n-gram drafter (launcher mode must not be passthrough)")
        super().attach(ngram, req_states, dict(settings, mode="dflash"))   # slot bookkeeping, counters
        self._c_mode = "step"
        self._c_state = StepState(self.max_num_reqs, self.num_speculative_steps, SETTINGS["t"],
                                  req_states.max_model_len, self.device, SETTINGS["stay"], SETTINGS["two"])
        st = self._c_state
        print(f"[step drafter] per-step rule in place: move to n-gram at >= {st.t} confirmed token(s)"
              f"{' on two drafts in a row' if st.two else ''}, stay at >= {st.stay}; "
              f"DFlash's drafting pass runs every step", flush=True)

    def propose(self, input_batch, attn_metadata, slot_mappings, last_hidden_states, aux_hidden_states,
                num_sampled, num_rejected, last_sampled, next_prefill_tokens, temperature, seeds,
                dp_sync_state=None, dummy_run=False, skip_attn_for_dummy_run=False, mm_inputs=None,
                is_profile=False, num_speculative_tokens=None):
        a = (input_batch, attn_metadata, slot_mappings, last_hidden_states, aux_hidden_states,
             num_sampled, num_rejected, last_sampled, next_prefill_tokens, temperature, seeds)
        kw = dict(dp_sync_state=dp_sync_state, dummy_run=dummy_run,
                  skip_attn_for_dummy_run=skip_attn_for_dummy_run, mm_inputs=mm_inputs, is_profile=is_profile)
        dflash = super(cd.CombinedMixin, self).propose          # the DFlash drafter's own propose
        k = self.num_speculative_steps
        st = self._c_state
        if dummy_run or is_profile or num_speculative_tokens not in (None, k):
            if not dummy_run and not is_profile:
                st.no_draft(input_batch.idx_mapping[:input_batch.num_reqs])
            self._c_steps["passed_through"] += 1
            return dflash(*a, num_speculative_tokens=num_speculative_tokens, **kw)

        self._c_steps["all"] += 1
        n = input_batch.num_reqs
        idx = input_batch.idx_mapping[:n]
        if self._c_new:
            st.reset(self._c_new)
            self._c_new = []
        ng = self._c_ngram.propose(*a, num_speculative_tokens=num_speculative_tokens, **kw)
        st.step(idx, self._c_req.total_len.gpu, self._c_req.all_token_ids.gpu, num_sampled[:n], ng)
        out = dflash(*a, num_speculative_tokens=num_speculative_tokens, **kw)
        use = st.want_ng[idx]
        out.copy_(torch.where(use[:, None], ng, out))
        st.drafted(idx, use)
        return out

    def combined_stats(self):
        d = super().combined_stats()
        d["mode"] = "step"
        d["t"], d["stay"], d["two"] = self._c_state.t, self._c_state.stay, self._c_state.two
        return d


def make_class(dflash_class):
    return type("StepDrafter", (StepMixin, dflash_class), {})


def install(combined_module, t, stay=None, two=False):
    """Make combined_drafter.init_speculator build the per-step drafter. Its own
    checks (method dflash, plain DFlash architecture) and its n-gram set-up are kept."""
    if int(t) < 1 or (stay is not None and int(stay) < 1):
        raise ValueError("t and stay must be at least 1")
    SETTINGS.update(t=int(t), stay=None if stay is None else int(stay), two=bool(two))
    combined_module.make_class = make_class
