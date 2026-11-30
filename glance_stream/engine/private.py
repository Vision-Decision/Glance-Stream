"""True-length decoder regions and the answer-owned recurrent and KV arenas."""

from dataclasses import dataclass, field

import torch

from glance_stream.engine import bounds
from glance_stream.engine.overhead import DecodeFixes


@dataclass
class Block:
    """A padded region with staged true lengths and a common seed source."""

    embeddings: torch.Tensor
    owners: torch.Tensor
    positions: torch.Tensor
    lengths: torch.Tensor
    slots: torch.Tensor | None = None  # None starts at the post-frame state
    cursor: torch.Tensor | None = None
    views: torch.Tensor | None = None
    export: bool = False
    source: torch.Tensor | None = None
    destination: torch.Tensor | None = None
    terminal: dict = field(default_factory=dict)
    prompt_kv: dict = field(default_factory=dict)

    @property
    def shape(self):
        return self.embeddings.shape[:2]


class PrivateCache:
    def __init__(self, stream, rows, width, fixes=DecodeFixes()):
        # Slot zero is an immutable finite dummy. Masked writes land in the
        # final scratch slot, which no active or inactive read ever selects.
        self.logical_width = None  # set for pre-sized paced storage
        self.width = width
        self.rows = rows
        self.fixes = fixes
        self.stride = rows + 2
        count = self.stride * (2 if fixes.state_slots else 1)
        self.states = {
            i: tuple(x.new_zeros((count, *x.shape[1:])) for x in pair) for i, pair in stream.states.items()
        }
        self.next_states = self.states if fixes.state_slots else {
            i: tuple(torch.empty_like(x) for x in pair) for i, pair in self.states.items()
        }
        self.kv = {
            i: tuple(x.new_zeros((rows + 2, width, x.size(1), x.size(3))) for x in pair)
            for i, pair in stream.kv.items()
        }

    def grow(self, width):
        if width > self.width:
            self.kv = {
                i: tuple(torch.nn.functional.pad(x, (0, 0, 0, 0, 0, width - self.width)) for x in pair)
                for i, pair in self.kv.items()
            }
            self.width = width

    def destinations(self, slots):
        return torch.where(slots != 0, slots, self.rows + 1)

    def seed_address(self, slots, prefilled):
        # A reused prompt terminal is ready for prediction 1. A deferred
        # prompt starts in plane 0 and writes its first terminal to plane 1.
        if self.fixes.state_slots:
            return slots + ((slots != 0) & prefilled) * self.stride
        return slots

    def committed_address(self, slots, rows):
        if self.fixes.state_slots:
            phase = torch.maximum(rows.length[slots], (rows.cursor[slots] > 0).long()) % 2
            return slots + (slots != 0) * phase * self.stride
        return slots

    def commit_states(self, slots):
        if self.fixes.state_slots:
            return  # rows.publish selects the successor by incrementing the accepted length
        dst = self.destinations(slots)
        for li, pair in self.next_states.items():
            for old, new in zip(self.states[li], pair):
                old.index_copy_(0, dst, new.index_select(0, dst))

    def store_state(self, layer, slots, pair, *, pending=False, address=None):
        dst = self.destinations(slots if address is None else address).long()
        for buf, value in zip((self.next_states if pending else self.states)[layer], pair):
            buf.index_copy_(0, dst, value)

    def store_kv(self, layer, slots, cursor, pair):
        dst = self.destinations(slots) * self.width + cursor
        idx = dst[:, None] + torch.arange(pair[0].size(1), device=dst.device)
        for buf, local in zip(self.kv[layer], pair):
            buf.flatten(0, 1).index_copy_(0, idx.flatten(), local.flatten(0, 1))

    def recurrence(self, li, module, projections, frame_shape, frame_state, blocks, frame_lengths, raw_start, split=None):
        from glance_stream.engine.kernels import continuation

        shapes = [frame_shape, *(b.shape for b in blocks)]
        sizes = [n * q for n, q in shapes]
        groups = [x.split(sizes) for x in projections]
        if raw_start is not None:
            from glance_stream.engine.kernels import fused_gdn_gates
            # Activate the contiguous carrier/prefill prefix once. Single-token
            # blocks read raw projection views, even between ragged bank groups.
            end = sum(sizes[:raw_start])
            b_all, d_all = fused_gdn_gates(projections[2][:end], projections[3][:end], module.A_log, module.dt_bias)
            beta = b_all.split(sizes[:raw_start])
            decay = d_all.split(sizes[:raw_start])
        outputs = []
        regions = zip(shapes, zip(*groups))
        if split is not None:
            regions = split.time_detail_regions(regions)
        for i, ((n, q), parts) in enumerate(regions):
            block = blocks[i - 1] if i else None
            single = block is not None and block.slots is not None and q == 1
            if raw_start is not None and not single:
                parts = (*parts[:2], beta[i], decay[i])
            parts = [x.unflatten(0, (n, q)) for x in parts]
            if i == 0:
                out, state, tail = continuation(module, *parts, *frame_state, True, fp32_reference=True,
                                                lengths=frame_lengths)
                frame_terminal = state, tail
            else:
                if block.slots is None:
                    source, take = frame_terminal, block.owners
                else:
                    source, take = self.states[li], block.source
                if single and (self.fixes.one_token or self.fixes.state_slots):
                    from glance_stream.engine.one_token import one_token

                    fused = self.fixes.one_token
                    if self.fixes.state_slots:
                        out = one_token(module, parts, source, self.states[li], block.slots,
                                        take, block.destination, raw_gates=fused)
                    else:
                        # Isolate the math ablation with the item-3 gather and commit.
                        seed = tuple(x.index_select(0, take) for x in source)
                        pending = tuple(torch.empty_like(x) for x in seed)
                        local = torch.arange(n, device=take.device, dtype=torch.int32)
                        out = one_token(module, parts, seed, pending, block.slots, local, local, raw_gates=fused)
                        self.store_state(li, block.slots, pending, pending=True)
                    outputs.append(out)
                    continue
                seed, hist = (x.index_select(0, take) for x in source)
                keep = block.export or block.slots is not None
                out, state, tail = continuation(module, *parts, seed, hist, keep,
                                                fp32_reference=True, bucket_gdn=True, lengths=block.lengths,
                                                split=split if block.export else None)
                if block.slots is not None:
                    self.store_state(li, block.slots, (state, tail), pending=True, address=block.destination)
                elif block.export:
                    block.terminal[li] = state, tail
            outputs.append(out.flatten(0, 1))
        return torch.cat(outputs), frame_terminal


class MixedLayers:
    def __init__(self, cache, views, frame_shape, blocks, frame_lengths, rows, schedule=None, old_epoch=None, split=None):
        self.split = split
        self.cache, self.views = cache, views
        self.frame_lengths = frame_lengths
        self.frame_shape, self.blocks = frame_shape, blocks

        self.raw_start = None
        self.schedule = schedule
        handles = []
        for block in blocks:
            slots = block.slots
            if slots is None:
                continue
            if bounds.ENABLED:
                bounds.indices(slots, cache.rows + 1, "answer slot")
                bounds.indices(block.owners, views.batch, "answer owner")
                bounds.indices(block.views, views.readers.size(1), "frozen handle")
            if cache.fixes.state_slots:
                # Only publication advances length. Warmups, graph capture and
                # failed forwards overwrite the same non-authoritative plane.
                plane = rows.length[slots] % 2
                block.source = (slots + plane * cache.stride).int()
                block.destination = torch.where(slots != 0, slots + (1 - plane) * cache.stride, 0).int()
            else:
                block.source = slots
            if schedule is not None:
                owner, view = block.owners, block.views
                handle = owner * views.readers.size(1) + view
                same = (views.position[owner, view] == old_epoch[0]) & (views.epoch[owner, view] == old_epoch[1])
                handle = torch.where(same, -1 - owner, handle)
                handle = torch.where(slots != 0, handle, 0).int()
                handles.append(handle if block.shape[1] == 1 else handle.repeat_interleave(block.shape[1]))
        if cache.fixes.one_token and any(b.slots is not None and b.shape[1] == 1 for b in blocks):
            self.raw_start = 1 + max((i for i, b in enumerate(blocks, 1)
                                      if b.slots is None or b.shape[1] != 1), default=0)
        self.handles = torch.cat(handles) if len(handles) > 1 else next(iter(handles), None)

    def recurrence(self, li, module, projections, frame_state):
        return self.cache.recurrence(li, module, projections, self.frame_shape, frame_state, self.blocks,
                                     self.frame_lengths, self.raw_start, self.split)

    def attention(self, li, main, q, k, v, slabs, scale, prefix=None, packed=None):
        from glance_stream.engine.frozen_attention import frozen_attention, private_suffix

        offset = self.frame_shape[0] * self.frame_shape[1]
        outputs = [main]
        for block in self.blocks:
            n, length = block.shape
            sl = slice(offset, offset + n * length)
            if block.slots is not None and packed is not None:
                private_suffix(q[sl], k[sl], v[sl], block, self.cache, li, scale,
                               prefix[0][sl], prefix[1][sl], packed[sl])
            elif block.slots is not None:
                outputs.append(
                    frozen_attention(q[sl], k[sl], v[sl], slabs, block, self.views, self.cache, li, scale)
                )
            elif block.export:
                block.prompt_kv[li] = tuple(x[sl].unflatten(0, (n, length)) for x in (k, v))
            offset = sl.stop
        if packed is not None:
            return packed.flatten(1)
        return torch.cat(outputs) if len(outputs) > 1 else main


class WaitingForks:
    """Immutable origin seeds for potential FIFO spills. Siblings can share a seed.

    Addresses are host reservations, recycled only after the last possible deadline.
    These tensors never enter a captured graph. Decode rows are writable and disjoint.
    """

    def __init__(self, stream):
        self.stream = stream
        self.capacity = self.width = 0
        self.free = []
        self.leases = []
        self.states, self.kv = {}, {}
        self.hidden = None

    def expire(self, frame):
        alive = []
        for deadline, ids in self.leases:
            if deadline <= frame:
                self.free.extend(ids)
            else:
                alive.append((deadline, ids))
        self.leases = alive

    def reserve(self, count, deadline, width):
        needed = self.capacity + max(0, count - len(self.free))
        cap = max(self.capacity, 1 << (needed - 1).bit_length())
        width = max(width, self.width)
        if cap != self.capacity or width != self.width:
            def resize(old, template, shape):
                new = template.new_zeros((cap + 1, *shape))
                if old is not None:
                    new[tuple(slice(n) for n in old.shape)].copy_(old)
                return new

            for li, pair in self.stream.states.items():
                if cap != self.capacity:
                    old = self.states.get(li, (None, None))
                    self.states[li] = tuple(resize(t, x, x.shape[1:]) for t, x in zip(old, pair))
            for li, pair in self.stream.kv.items():
                old = self.kv.get(li, (None, None))
                self.kv[li] = tuple(resize(t, x, (width, x.size(1), x.size(3))) for t, x in zip(old, pair))
            if cap != self.capacity:
                emb = self.stream.emb
                self.hidden = resize(self.hidden, emb.weight, (emb.embedding_dim,))
            self.free.extend(range(cap, self.capacity, -1))
            self.capacity, self.width = cap, width
        ids = [self.free.pop() for _ in range(count)]
        self.leases.append((deadline, ids))
        return ids

    def restore(self, cache, hiddens, slots, seeds, prompt_width, cursors):
        # Compact once across origins. At most one live batch moves, regardless of FIFO depth.
        take = (slots == 0).int().argsort(stable=True)[:cache.rows]
        slots = slots[take]
        seeds = torch.where(slots != 0, seeds[take], 0)
        state_slots = cache.seed_address(slots, cursors[slots] > 0) if cache.fixes.state_slots else slots

        def copy(source, dest, width, addresses):
            if slots.is_cuda:
                from glance_stream.engine.frozen_attention import restore_fork

                # Waiting masks can all be false. Skip the large GDN/KV transfers
                # entirely for dummy rows without reading the promotion count on host.
                restore_fork[((width + 255) // 256, len(slots))](
                    source, dest, seeds, addresses, source.stride(0), dest.stride(0), width, 256)
            else:
                dst = cache.destinations(addresses)
                dest.flatten(1)[:, :width].index_copy_(0, dst, source.flatten(1)[:, :width].index_select(0, seeds))

        for li, pair in self.states.items():
            for source, dest in zip(pair, cache.states[li]):
                copy(source, dest, source.stride(0), state_slots)
        if prompt_width:
            for li, pair in self.kv.items():
                for source, dest in zip(pair, cache.kv[li]):
                    copy(source, dest, prompt_width * source.stride(1), slots)
            copy(self.hidden, hiddens, hiddens.size(1), slots)
