"""Device admission, stable compaction, stopping and batched result collection."""

from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass
from enum import IntEnum
import math

import torch

CAPS = {"time": 13, "count": 4, "none": 1}
BUCKETS = (0, 1, 2, 4, 8, 16)


class Status(IntEnum):
    live = 0
    skipped = 1
    overflow = 2
    eos = 3
    im_end = 4
    cap = 5
    timed_out = 6
    cancelled = 7


@dataclass(frozen=True)
class Request:
    key: object
    gate: int
    prompt: tuple
    kind: str
    owner: int = 0
    threshold: float = 0.5
    bank: object = "session"  # None selects base, a registered handle selects its weights.

    def validate(self, owners, vocab):
        if (
            self.kind not in CAPS
            or not 0 <= self.gate < len(owners)
            or owners[self.gate] != self.owner
            or not self.prompt
            or any(not 0 <= i < vocab for i in self.prompt)
            or not math.isfinite(self.threshold)
            or not 0 <= self.threshold <= 1
        ):
            raise ValueError("invalid detail request, gate owner, token or threshold")


class ResultRing:
    # status, accepted length, final frame, last accepted frame, predictions (including observed EOS)
    def __init__(self, device, capacity):
        self.capacity = capacity
        self.data = torch.zeros((capacity + 1, 6 + max(CAPS.values())), device=device, dtype=torch.long)
        self.read = self.write = 0
        self.pending = deque()
        self.excess = []

    def reserve(self, requests, frame):
        n = min(len(requests), self.capacity - (self.write - self.read))
        buf = torch.arange(self.write, self.write + n, device=self.data.device) % self.capacity
        self.data[buf] = 0
        self.data[buf, 2:4] = -1
        self.pending.extend((r, frame) for r in requests[:n])
        self.write += n
        return buf

    def drain(self):
        n = self.write - self.read
        ids = torch.arange(self.read, self.write, device=self.data.device) % self.capacity
        batch = self.data.index_select(0, ids)
        overflow = [x for _, _, x in self.excess]
        host = torch.cat([batch, *overflow]).cpu().tolist()
        rows = []

        def emit(req, origin, values):
            reason, length, final, last = values[:4]
            size = length + int(reason in (Status.eos, Status.im_end))
            rows.append(
                dict(
                    key=req.key,
                    origin=origin,
                    owner=req.owner,
                    kind=req.kind,
                    end=final,
                    last=last,
                    status=Status(reason).name,
                    ids=values[4 : 4 + length],
                    trace=values[4 : 4 + size],
                    overflow_reason=(None, "live_cap", "writer_reservation", "result_ring")[values[-2]],
                    publication_ns=values[-1],
                )
            )

        for values in host[:n]:
            if values[0] == Status.live:
                break
            emit(*self.pending.popleft(), values)
            self.read += 1
        for requests, origin, _ in self.excess:
            for r, values in zip(requests, host[n : n + len(requests)]):
                emit(r, origin, values)
            n += len(requests)
        self.excess.clear()
        return rows


class LiveRows:
    """Persistent slots are numbered 1..B*limit. All selections have fixed device shapes."""

    def __init__(self, views, ring, stop_ids):
        self.views, self.ring, self.stop_ids = views, ring, stop_ids
        self.limit = views.limit
        n = views.batch * self.limit
        z = views.pins.new_zeros(n + 2)
        self.active = z.bool()
        self.origin, self.cap, self.record, self.view, self.length, self.cursor, self.last_id, self.ticket = (
            z.clone() for _ in range(8)
        )
        self.record.fill_(ring.capacity)
        self.slots = torch.arange(1, n + 1, device=z.device)
        self.bank_generation = z.clone()
        self.last_frame = z - 1
        self.timer = None
        self.high_water = z.new_zeros(2)

    def pack(self):
        rank = torch.where(self.active[self.slots], self.ticket[self.slots], torch.iinfo(torch.long).max)
        order = self.slots[rank.argsort(stable=True)]
        return torch.where(self.active[order], order, 0)

    def entry(self, frame, now=None):
        self.expire(frame if now is None else now)
        return self.pack()

    def release(self, slots, mask):
        slots = torch.where(mask, slots, 0)
        for owner in range(self.views.batch):
            mine = (slots > owner * self.limit) & (slots <= (owner + 1) * self.limit)
            self.views.release(owner, self.view[slots], mine)
        self.active[slots] = False

    def expire(self, now, cancel=False):
        slots = self.slots
        mask = self.active[slots] & ((now >= self.origin[slots] + 2 * self.cap[slots]) | cancel)
        rec = torch.where(mask, self.record[slots], self.ring.capacity)
        self.ring.data[rec, 0] = int(Status.cancelled if cancel else Status.timed_out)
        self.ring.data[rec, 2] = now
        if self.timer is not None:
            self.ring.data[rec, -1] = self.timer()
        self.release(slots, mask)

    @contextmanager
    def admission(self, frame):
        # Only free private rows and free directory handles can receive a handoff.
        # Save the ownership metadata, never their KV or recurrent payloads.
        first = self.ring.write
        undo = [(t, t.clone()) for t in (self.active, self.views.readers, self.views.width, self.views.pins)]
        try:
            yield
        except Exception:
            for buf, saved in undo:
                buf.copy_(saved)
            rec = torch.arange(first, self.ring.write, device=self.active.device) % self.ring.capacity
            self.ring.data[rec, 0] = int(Status.cancelled)
            self.ring.data[rec, 2] = frame
            raise

    def admit(self, requests, opened, frame, post, position, epoch, room):
        ring = self.ring
        first_ticket = ring.write
        rec = ring.reserve(requests, frame)
        n = len(rec)
        if n < len(requests):
            data = ring.data.new_zeros((len(requests) - n, ring.data.size(1)))
            data[:, -2] = opened[n:].long() * 3
            data[:, 0] = torch.where(opened[n:], int(Status.overflow), int(Status.skipped))
            if self.timer is not None:
                data[:, -1] = self.timer()
            data[:, 2:4] = stage([frame, -1], data.device)
            ring.excess.append((requests[n:], frame, data))
        out = torch.zeros_like(opened, dtype=torch.long)
        for owner in range(self.views.batch):
            indices = [i for i, r in enumerate(requests[:n]) if r.owner == owner]
            if not indices:
                continue
            ix = stage(indices, rec.device)
            rows = self.slots[owner * self.limit : (owner + 1) * self.limit]
            free = ~self.active[rows]
            order = rows[(~free).int().argsort(stable=True)]
            rank = opened[ix].long().cumsum(0) - 1
            ok = opened[ix] & (rank < free.sum()) & room
            slot = torch.where(ok, order[rank.clamp(0, self.limit - 1)], 0)
            # Failed admissions write only the final scratch slot.
            dst = torch.where(ok, slot, len(self.active) - 1)
            handle = self.views.acquire(owner, post, ok.sum(), position, epoch)
            self.origin[dst], self.cap[dst] = (
                frame,
                stage([CAPS[requests[i].kind] for i in indices], rec.device),
            )
            self.record[dst], self.view[dst], self.ticket[dst] = (
                rec[ix],
                handle.expand_as(ix),
                first_ticket + ix,
            )
            self.active[dst] = ok
            self.last_frame[dst] = -1
            self.length[dst], self.cursor[dst], self.last_id[dst] = 0, 0, 0
            ring.data[rec[ix], 0] = torch.where(
                ok, int(Status.live), torch.where(opened[ix], int(Status.overflow), int(Status.skipped))
            )
            ring.data[rec[ix], -2] = torch.where(opened[ix] & ~ok, torch.where(room, 1, 2), 0)
            ring.data[rec[ix], 2] = torch.where(ok, -1, frame)
            if self.timer is not None:
                ring.data[rec[ix], -1] = self.timer()
            out[ix] = slot
        self.high_water.copy_(
            torch.maximum(
                self.high_water, torch.stack((self.active[self.slots].sum(), (self.views.pins > 0).sum()))
            )
        )
        return out

    def publish(self, slots, prediction, frame, now=None, generation=None):
        now = frame if now is None else now
        active = (slots > 0) & self.active[slots] & (self.last_frame[slots] < frame)
        if generation is not None:
            active &= generation == self.ticket[slots]
        late = now >= self.origin[slots] + 2 * self.cap[slots]
        accept = active & ~late
        eos, end = self.stop_ids
        stop = (prediction == eos) | (prediction == end)
        count = self.length[slots]
        reason = torch.where(
            late,
            int(Status.timed_out),
            torch.where(
                prediction == eos,
                int(Status.eos),
                torch.where(
                    prediction == end,
                    int(Status.im_end),
                    torch.where(count + 1 >= self.cap[slots], int(Status.cap), int(Status.live)),
                ),
            ),
        )
        rec = torch.where(accept, self.record[slots], self.ring.capacity)
        self.ring.data[rec, 4 + count.clamp_max(12)] = prediction
        self.ring.data[rec, 1] = count + (~stop).long()
        self.ring.data[rec, 3] = frame
        dst = torch.where(accept, slots, len(self.active) - 1)
        self.last_id[dst], self.last_frame[dst], self.length[dst] = prediction, frame, count + (~stop).long()
        done = active & (reason != Status.live)
        rec = torch.where(done, self.record[slots], self.ring.capacity)
        self.ring.data[rec, 0] = reason
        self.ring.data[rec, 2] = torch.where(late, now, frame)
        if self.timer is not None:
            self.ring.data[rec, -1] = self.timer()
        self.release(slots, done)


def stage(values, device, dtype=torch.long):
    """Stage host metadata on the ordered service stream without a blocking H2D copy."""
    device = torch.device(device)
    if isinstance(values, torch.Tensor):
        return values.to(device=device, dtype=dtype, non_blocking=True)
    host = torch.as_tensor(values, dtype=dtype, device="cpu")
    if device.type == "cuda":
        return host.pin_memory().to(device, non_blocking=True)
    return host
