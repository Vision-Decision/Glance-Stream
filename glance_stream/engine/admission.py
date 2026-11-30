"""Candidate admission and FIFO ownership. The request and stop contract lives in gated."""

from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass

import torch

from glance_stream.engine.gated import CAPS, LiveRows, ResultRing, Status, stage

LIFETIME = 2 * max(CAPS.values())


class AnswerRing(ResultRing):
    def __init__(self, device, capacity):
        super().__init__(device, capacity)
        # Owner FIFO depth including this request, frames waited, paced nanoseconds
        # waited (negative enqueue timestamp until settled), deployment head frame.
        # Admission frame is -1 until assigned or -2 for a FIFO closed at clip end.
        self.queue_stats = self.data.new_zeros((capacity + 1, 5))
        self.timeout_from = "origin"

    def reserve(self, requests, frame):
        rec = super().reserve(requests, frame)
        self.queue_stats[rec] = 0
        self.queue_stats[rec, 2:] = -1
        return rec

    def drain(self):
        first = self.read
        rows = super().drain()
        ids = torch.arange(first, self.read, device=self.data.device) % self.capacity
        stats = self.queue_stats[ids].cpu().tolist()
        stats.extend([(0, 0, -1, -1, -1)] * (len(rows) - len(stats)))  # result-ring overflow or skip
        for r, (depth, frames, ns, head_frame, admission) in zip(rows, stats, strict=True):
            if self.timeout_from == "admission" and admission < 0:
                frames, ns = None, -1
                if admission == -2:
                    r["status"] = "unavailable"
            r.update(queue_length=depth, queue_delay_frames=frames, queue_delay_ns=None if ns < 0 else ns,
                     queue_delay_ms=ns / 1e6 if ns >= 0 else (0.0 if admission == r["origin"] else None),
                     admission_frame=None if admission < 0 else admission, timeout_from=self.timeout_from,
                     deployment_head_frame=head_frame)
        return rows


@dataclass
class Waiting:
    owner: int
    frame: int
    origins: torch.Tensor
    indices: list
    record: torch.Tensor
    ticket: torch.Tensor
    cap: torch.Tensor
    view: torch.Tensor
    mask: torch.Tensor
    deadline: int
    seeds: torch.Tensor
    cursor: torch.Tensor
    generations: torch.Tensor
    prompt_width: int
    groups: list
    deployment: bool


class AdmissionRows(LiveRows):
    def __init__(self, views, ring, stop_ids, timeout_from="origin"):
        super().__init__(views, ring, stop_ids)
        if timeout_from not in ("origin", "admission"):
            raise ValueError("timeout_from must be origin or admission")
        self.timeout_from = ring.timeout_from = timeout_from
        self.waiting = []
        # Host upper bounds avoid reserving any spill payload for uncontended offers.
        self.offers = []
        self.carriers = 0

    def carrier_committed(self, frame):
        self.carriers += 1
        frame = self.retention_frame(frame)
        self.offers = [(o, n, end, service) for o, n, end, service in self.offers
                       if end > frame and service > self.carriers]

    def retention_frame(self, frame):
        # An outstanding spill can still need its seed, view, bank and carrier
        # reservation after the old deadline. Ring collection advances in ticket
        # order, giving a conservative host watermark without a device sync.
        if self.timeout_from == "admission" and self.waiting and self.ring.pending:
            oldest = max(self.waiting[0].frame, self.ring.pending[0][1])
            return min(frame, oldest)
        return frame

    def assign(self, owner, eligible, origin, cap, record, ticket, view):
        rows = self.slots[owner * self.limit:(owner + 1) * self.limit]
        busy = self.active[rows]
        order = rows[busy.int().argsort(stable=True)]
        rank = eligible.long().cumsum(0) - 1
        ok = eligible & (rank < (~busy).sum())
        slots = torch.where(ok, order[rank.clamp(0, self.limit - 1)], 0)
        dst = torch.where(ok, slots, len(self.active) - 1)
        self.origin[dst], self.cap[dst], self.record[dst] = origin, cap, record
        self.ticket[dst], self.view[dst], self.active[dst] = ticket, view, ok
        self.cursor[dst], self.length[dst], self.last_id[dst], self.last_frame[dst] = 0, 0, 0, -1
        return slots

    def capture(self, requests, opened, frame, post, position, epoch, banks, sources, deployment):
        first = self.ring.write
        rec = self.ring.reserve(requests, frame)
        n = len(rec)
        if n < len(requests):
            excess = self.ring.data.new_zeros((len(requests) - n, self.ring.data.size(1)))
            excess[:, -2] = opened[n:].long() * 3
            excess[:, 0] = torch.where(opened[n:], int(Status.overflow), int(Status.skipped))
            excess[:, 2:4] = stage([frame, -1], rec.device)
            if self.timer is not None:
                excess[:, -1] = self.timer()
            self.ring.excess.append((requests[n:], frame, excess))
        admitted = torch.zeros_like(opened, dtype=torch.long)
        queued = []
        offers = []
        for owner in range(self.views.batch):
            indices = [i for i, r in enumerate(requests[:n]) if r.owner == owner]
            if not indices:
                continue
            ix = stage(indices, rec.device)
            mask, record, ticket = opened[ix], rec[ix], first + ix
            caps = [CAPS[requests[i].kind] for i in indices]
            cap = stage(caps, rec.device)
            view = self.views.acquire(owner, post, mask.sum(), position, epoch)
            slots = self.assign(owner, mask, frame, cap, record, ticket, view)
            admitted[ix] = slots
            self.ring.queue_stats[record, 4] = torch.where(slots != 0, frame, -1)
            self.ring.data[record, 0] = torch.where(mask, int(Status.live), int(Status.skipped))
            self.ring.data[record, 2] = torch.where(mask, -1, frame)
            if self.timer is not None:
                self.ring.data[record, -1] = self.timer()
                self.ring.queue_stats[record, 2] = 0

            deadline = frame + 2 * max(caps)
            possible = sum(count for o, count, _, _ in self.offers if o == owner) + len(indices) > self.limit
            if possible:
                wait = mask & (slots == 0)
                older = [w.mask for w in self.waiting if w.owner == owner]
                ahead = torch.cat(older).sum() if older else 0
                self.ring.queue_stats[record, 0] = torch.where(wait, ahead + wait.long().cumsum(0), 0)
                if self.timer is not None:
                    self.ring.queue_stats[record, 2] = torch.where(wait, -self.timer(), 0)
                groups = defaultdict(list)
                for j, i in enumerate(indices):
                    groups[banks[i], sources[i] is not None].append(j)
                lengths = [len(requests[i].prompt) if sources[i] is not None else 0 for i in indices]
                queued.append(Waiting(
                    owner=owner, frame=frame, origins=torch.full_like(ix, frame), indices=indices, record=record,
                    ticket=ticket, cap=cap, view=view.expand_as(ix), mask=wait, deadline=deadline,
                    seeds=torch.zeros_like(ix), cursor=stage(lengths, rec.device),
                    generations=stage([getattr(banks[i], "generation", 0) for i in indices], rec.device),
                    prompt_width=max(lengths), deployment=deployment,
                    groups=[(bank, reuse, stage(js, rec.device), [requests[indices[j]].prompt for j in js])
                            for (bank, reuse), js in groups.items()],
                ))
            # With a free row on origin, each successful carrier advances by one.
            # For a possible spill only the absolute deadline bounds its occupancy.
            service = float("inf") if possible else self.carriers + max(caps) - int(deployment)
            offers.append((owner, len(indices), deadline, service))
        return admitted, queued, offers

    def observe(self):
        self.high_water.copy_(torch.maximum(self.high_water, torch.stack((
            self.active[self.slots].sum(), (self.views.pins > 0).sum()))))

    def by_owner(self):
        groups = defaultdict(list)
        for w in self.waiting:
            groups[w.owner].append(w)
        return groups.items()

    @contextmanager
    def admission(self, frame):
        first = self.ring.write
        try:
            with super().admission(frame):
                yield
        except Exception:
            rec = torch.arange(first, self.ring.write, device=self.active.device) % self.ring.capacity
            self.ring.queue_stats[rec, 4] = -1
            raise

    @contextmanager
    def promotion(self):
        # Installation touches only free private rows. A failed seed restore can
        # discard those writes, leave the FIFO intact and retry on the next call.
        active = self.active.clone()
        masks = [w.mask for w in self.waiting]
        records = torch.cat([w.record for w in self.waiting])
        saved = self.ring.queue_stats[records]
        try:
            yield
        except Exception:
            self.active.copy_(active)
            self.ring.queue_stats[records] = saved
            for w, mask in zip(self.waiting, masks):
                w.mask = mask
            raise

    def settle(self, records, mask, origins, now):
        rec = torch.where(mask, records, self.ring.capacity)
        self.ring.queue_stats[rec, 1] = now - origins
        if self.timer is not None:
            self.ring.queue_stats[rec, 2] += self.timer()

    def promote(self, frame):
        promoted = []
        for owner, cohorts in self.by_owner():
            def cat(field):
                return torch.cat([getattr(w, field) for w in cohorts])

            records, waiting = cat("record"), cat("mask")
            origins = torch.cat([w.origins for w in cohorts])
            # LiveRows.origin is the clock used by both expiry and publication.
            # The immutable origin stays in the result ring and the frozen view.
            start = frame if self.timeout_from == "admission" else origins
            slots = self.assign(owner, waiting, start, cat("cap"), records, cat("ticket"), cat("view"))
            self.ring.queue_stats[torch.where(slots != 0, records, self.ring.capacity), 4] = frame
            self.settle(records, slots != 0, origins, frame)
            sizes = [len(w.indices) for w in cohorts]
            masks = (waiting & (slots == 0)).split(sizes)
            for w, dst, mask in zip(cohorts, slots.split(sizes), masks):
                w.mask = mask
                promoted.append((w, dst))
        return promoted

    def expire(self, now, cancel=False):
        super().expire(now, cancel)
        if self.timeout_from == "admission" and not cancel:
            return
        for owner, cohorts in self.by_owner():
            records = torch.cat([w.record for w in cohorts])
            waiting = torch.cat([w.mask for w in cohorts])
            origins = torch.cat([w.origins for w in cohorts])
            caps = torch.cat([w.cap for w in cohorts])
            late = waiting & ((now >= origins + 2 * caps) | cancel)
            rec = torch.where(late, records, self.ring.capacity)
            if cancel and self.timeout_from == "admission":
                self.ring.queue_stats[rec, 4] = -2
            self.ring.data[rec, 0] = int(Status.cancelled if cancel else Status.timed_out)
            self.ring.data[rec, 2] = now
            if self.timer is not None:
                self.ring.data[rec, -1] = self.timer()
            self.views.release(owner, torch.cat([w.view for w in cohorts]), late)
            self.settle(records, late, origins, now)
            masks = (waiting & ~late).split([len(w.indices) for w in cohorts])
            for w, mask in zip(cohorts, masks):
                w.mask = mask
        if cancel:
            self.waiting.clear()
