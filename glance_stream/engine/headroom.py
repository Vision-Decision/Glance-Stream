"""Optional single-owner stress experiment, priced after writer reservation."""

import json
import math

import torch

from glance_stream.engine.admission import LIFETIME
from glance_stream.engine.state import window_bucket


class StressHeadroom:
    def __init__(self, device, table=None):
        self.calibrating = table is None
        self.ranks = torch.arange(17, device=device)
        self.deferred = []
        self.prices = {}
        self.unknown = torch.full((17,), torch.inf, device=device, dtype=torch.float64)
        if table is not None:
            guard = table["guard_ms"]
            if not math.isfinite(guard) or guard < 0:
                raise ValueError("invalid headroom guard")
            for key, costs in table["classes"].items():
                if len(costs) != 17 or any(c is not None and (not math.isfinite(c) or c < 0) for c in costs):
                    raise ValueError("invalid headroom price row")
                values = [torch.inf if c is None else c + guard for c in costs]
                self.prices[key] = self.unknown.new_tensor(values).cummax(0).values

    def select(self, h, frame, plan, compact, judgements, boxes, requests):
        if h.st.B != 1 or h.rows.timeout_from != "origin":
            raise ValueError("stress headroom is calibrated for B=1 and origin timeouts")
        previous = [(deadline, work) for deadline, work in self.deferred if frame < deadline]
        previous.extend((frame + LIFETIME, work) for work in h.previous)
        layout = [(list(map(len, seqs)), reuse, getattr(bank, "generation", 0))
                  for _, (seqs, _, reuse, bank, _) in previous]
        key = json.dumps([window_bucket(len(h.st.live)), bool(plan.stamps[0]), bool(plan.shift),
                          list(map(len, judgements)), list(map(len, boxes)), [(len(r.prompt), r.kind) for r in requests],
                          layout, [(end - frame, n) for end, _, n, _ in h.horizon]], separators=(",", ":"))
        checkpoint = torch.cuda.Event(enable_timing=True) if compact.is_cuda else None
        if checkpoint is not None:
            checkpoint.record()
        if self.calibrating:
            cap, base_miss = frame % 17, compact.new_zeros((), dtype=torch.bool)
        else:
            remaining = 1000 * frame / h.clock.fps + 33.0 - h.clock.elapsed_ns().double() / 1e6
            prices = self.prices.get(key, self.unknown)
            cap = torch.where(prices < remaining, self.ranks, 0).amax()
            base_miss = prices[0] >= remaining
        selected = torch.where(self.ranks[:len(compact)] < cap, compact, 0)
        allowed = torch.zeros_like(h.rows.active)
        allowed[selected] = selected != 0
        # Preserve immutable prompt/ticket descriptors for parked firsts.
        # A recycled slot cannot consume an earlier ticket's prompt.
        first, pending = [], []
        for deadline, (seqs, slots, reuse, bank, tickets) in previous:
            live = h.rows.active[slots] & (h.rows.ticket[slots] == tickets) & (h.rows.length[slots] == 0)
            first.append((seqs, torch.where(live & allowed[slots], slots, 0), reuse, bank, tickets))
            pending.append((deadline, (seqs, torch.where(live & ~allowed[slots], slots, 0), reuse, bank, tickets)))
        parked = h.rows.active & ~allowed
        wait_since = torch.maximum(h.rows.origin, h.rows.last_frame)
        count = (selected != 0).sum()
        stats = dict(price_class=key, checkpoint=checkpoint, selected=count, deferred=parked.sum(),
                     oldest_wait=torch.where(parked, frame - wait_since, 0).amax(), base_miss=base_miss)
        return selected, first, pending, stats
