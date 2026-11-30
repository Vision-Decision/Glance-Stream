"""Conditional deployment prompt reads, followed by the existing first-ID head."""
from contextlib import nullcontext
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from glance_stream.engine.gated import stage
from glance_stream.engine.paced_buckets import power_bucket
from glance_stream.engine.private import Block


class DetailOffers:
    """Host-only interning. A promoted cohort has its own immutable origin."""
    def __init__(self):
        self.rows = []
        self.sources = {}
        self.groups = {}

    @property
    def fresh(self):
        return bool(self.sources)

    def add(self, prompt, bank, reuse, *, owner=0, cohort=None):
        if reuse:
            self.rows.append((0, 0, ()))
            return
        seq = tuple(prompt)
        source = self.sources.setdefault((cohort, owner, bank, seq), len(self.sources) + 1)
        group = self.groups.setdefault((bank, cohort is None), len(self.groups))
        self.rows.append((source, group, seq))

    def extend(self, prompts, bank, reused, *, cohort=None):
        for prompt, reuse in zip(prompts, reused, strict=True):
            self.add(prompt, bank, reuse, cohort=cohort)

    def table(self, device):
        width = power_bucket(max(len(seq) for _, _, seq in self.rows))
        return stage([(uid, group, len(seq), *seq, *(0,) * (width - len(seq)))
                      for uid, group, seq in self.rows], device)


if torch.cuda.is_available():
    import triton
    import triton.language as tl

    @triton.jit(do_not_specialize=["N"], do_not_specialize_on_alignment=["N"])
    def _select(SLOTS, ORDER, META, TABLE, FLAGS, N, M: tl.constexpr, COLS: tl.constexpr,
                LEVELS: tl.constexpr, TILE: tl.constexpr):
        # Replace the head's compact/gather, sum and graph bucket lookup in one
        # launch. Negative source IDs are siblings of a preceding active row.
        tile = tl.program_id(0)
        r = tl.arange(0, M)
        ix = tl.load(ORDER + r, r < N, 0)
        slot = tl.load(SLOTS + ix, r < N, 0)
        uid = tl.load(META + ix * COLS, slot != 0, 0)
        older = (uid[:, None] == uid[None, :]) & (r[:, None] > r[None, :])
        first = (uid != 0) & (tl.sum(older.to(tl.int32), 1) == 0)
        if tile == 0:
            n = tl.sum((slot != 0).to(tl.int32), 0)
            u = tl.sum(first.to(tl.int32), 0)
            for i in tl.static_range(LEVELS):
                width = 1 << i
                tl.store(FLAGS + i, (u > width // 2) & (u <= width))
                tl.store(FLAGS + LEVELS + 1 + i, (n > width // 2) & (n <= width))
            tl.store(FLAGS + LEVELS, n == 0)
            tl.store(TABLE + r * (COLS + 1), slot)
            tl.store(TABLE + r * (COLS + 1) + 1, tl.where(first, uid, -uid))
        c = 1 + tile * TILE + tl.arange(0, TILE)
        value = tl.load(META + ix[:, None] * COLS + c[None, :],
                        (uid[:, None] != 0) & (c[None, :] < COLS), 0)
        tl.store(TABLE + r[:, None] * (COLS + 1) + c[None, :] + 1, value, c[None, :] < COLS)

    @triton.jit(do_not_specialize=["FRAME"], do_not_specialize_on_alignment=["FRAME"])
    def _publish_head(TABLE, RECORD, STATS, CURSOR, FRAME, STRIDE: tl.constexpr, COLS: tl.constexpr, M: tl.constexpr):
        i = tl.arange(0, M) * COLS
        slot = tl.load(TABLE + i)
        fresh = tl.load(TABLE + i + 1) != 0
        rec = tl.load(RECORD + slot)
        tl.store(STATS + rec * STRIDE + 3, FRAME, slot != 0)
        tl.store(CURSOR + slot, tl.load(TABLE + i + 3), fresh)

    @triton.jit(do_not_specialize=["SRC_STRIDE", "DST_STRIDE", "WIDTH"],
                do_not_specialize_on_alignment=["SRC_STRIDE", "DST_STRIDE", "WIDTH"])
    def _copy_payload(SRC, DST, TAKE, SLOTS, LENGTH, SRC_STRIDE, DST_STRIDE, WIDTH,
                      TOKEN: tl.constexpr, TILE: tl.constexpr):
        row = tl.program_id(1)
        dst = tl.load(SLOTS + row)
        if dst != 0:
            src = tl.load(TAKE + row)
            width = WIDTH
            if TOKEN:
                width = tl.load(LENGTH + row) * TOKEN
            c = tl.program_id(0) * TILE + tl.arange(0, TILE)
            v = tl.load(SRC + src * SRC_STRIDE + c, c < width, 0)
            tl.store(DST + dst * DST_STRIDE + c, v, c < width)


def select(slots, order, metadata, maximum):
    """Compact admitted tickets and select both graph stages without a host read."""
    levels = maximum.bit_length()
    if slots.is_cuda and maximum <= 64:
        table = slots.new_empty((maximum, metadata.size(1) + 1))
        flags = slots.new_empty(2 * levels + 1, dtype=torch.bool)
        _select[(triton.cdiv(metadata.size(1) - 1, 16),)](
            slots, order, metadata, table, flags, len(order), maximum, metadata.size(1), levels, 16)
        return table, flags
    # Reference and large multi-owner overflow use the same stable layout.
    ix = order[:maximum]
    s = F.pad(slots[ix], (0, maximum - len(ix)))
    meta = F.pad(metadata[ix], (0, 0, 0, maximum - len(ix))).masked_fill(s[:, None] == 0, 0)
    uid = meta[:, 0]
    first = (uid != 0) & ~(uid[:, None] == uid[None, :]).tril(-1).any(1)
    n, u = (s != 0).sum(), first.sum()
    widths = 2 ** torch.arange(levels, device=s.device)
    flags = torch.cat(((widths // 2 < u) & (u <= widths), (n == 0).view(1),
                       (widths // 2 < n) & (n <= widths)))
    meta[:, 0] = torch.where(first, uid, -uid)
    return torch.cat((s[:, None], meta), 1), flags


@dataclass
class Fanout:
    take: torch.Tensor
    slots: torch.Tensor
    lengths: torch.Tensor
    split: object = None

    def copy(self, source, target, *, token=0, addresses=None):
        with self.split.span("handoff") if self.split is not None else nullcontext():
            self._copy(source, target, token, addresses)

    def _copy(self, source, target, token, addresses):
        source = source.contiguous()
        slots = self.slots if addresses is None else addresses
        width = source[0].numel()
        if slots.is_cuda:
            _copy_payload[(triton.cdiv(width, 256), len(slots))](
                source, target, self.take, slots, self.lengths, source.stride(0), target.stride(0), width, token, 256)
        else:
            for i, slot in enumerate(slots.tolist()):
                if slot:
                    count = int(self.lengths[i]) * token if token else width
                    target[slot].view(-1)[:count].copy_(source[self.take[i]].reshape(-1)[:count])


class DetailLayers:
    """Read-only prompt regions. Only admitted answer slots receive payloads."""
    schedule = raw_start = split = None

    def __init__(self, hy, blocks, fanouts, direct):
        self.hy, self.blocks, self.fanouts, self.direct = hy, blocks, fanouts, direct

    def recurrence(self, li, module, projections, frame_state):
        from glance_stream.engine.kernels import continuation

        start, outputs = 0, []
        for block, fan, direct in zip(self.blocks, self.fanouts, self.direct, strict=True):
            n, q = block.shape
            end = start + n * q
            parts = [x[start:end].unflatten(0, (n, q)) for x in projections]
            seed = frame_state if direct else self.hy.cache.states[li]
            take = block.owners if direct else block.slots
            out, state, tail = continuation(module, *parts, *(x.index_select(0, take) for x in seed),
                                            True, fp32_reference=True, bucket_gdn=True, lengths=block.lengths)
            cache = self.hy.cache
            dest = cache.seed_address(fan.slots, True)
            for value, arena in zip((state, tail), (cache.states if direct else cache.next_states)[li], strict=True):
                fan.copy(value, arena, addresses=dest)
            outputs.append(out.flatten(0, 1))
            start = end
        return torch.cat(outputs), ()

    def attention(self, li, main, q, k, v, slabs, scale, prefix, packed):
        from glance_stream.engine.frozen_attention import frozen_prefix
        from glance_stream.engine.kernels import step_attention
        from glance_stream.engine.state import SharedConfig

        start, outputs = 0, []
        for block, fan in zip(self.blocks, self.fanouts, strict=True):
            n, length = block.shape
            end = start + n * length
            qb, kb, vb = q[start:end], k[start:end], v[start:end]
            p, log = frozen_prefix(qb, slabs, block, self.hy.views, scale)
            outputs.append(step_attention(qb, kb, vb, slabs, None, None, None, [(n, length)],
                                          None, None, None, SharedConfig(512, 64, 32, 4), scale,
                                          prefix_result=(p.to(q.dtype), log)))
            for local, arena in zip((kb, vb), self.hy.cache.kv[li], strict=True):
                fan.copy(local.unflatten(0, (n, length)), arena, token=k.size(1) * k.size(2))
            start = end
        return torch.cat(outputs)


def detail_head(hy, slots, order, offers, frame, capture_only, split):
    from glance_stream.engine.frozen_attention import greedy

    st, rows = hy.st, hy.rows
    maximum = power_bucket(min(len(slots), st.B * 16))
    table, flags = select(slots, order, offers.table(st.dev), maximum)
    if split is not None:
        split.end()
    groups = tuple(offers.groups)
    width = table.size(1) - 4
    key = ("detail_head", maximum, width, groups, hy.views.logical_width or hy.views.directory.size(-1),
           hy.cache.logical_width or hy.cache.width)
    if maximum > 32 or width > 256 or key[-2] > 32768 or key[-1] > 512:
        key = None
    prepared = {}

    def prepare(k, capture):
        if k >= 0:
            return 0
        size = -k * width
        routes = [(slice(i * size, (i + 1) * size), hy.weights[bank])
                  for i, (bank, _) in enumerate(groups) if hy.weights[bank]]
        prepared[k] = st.decoder.prepare_routes(routes, size * len(groups), tuned=True, capture=capture)
        return getattr(prepared[k], "nbytes", 0)

    def prefill(k, t):
        blocks, fanouts = [], []
        slots, uid, group, lengths = t[:, :4].T
        for i in range(len(groups)):
            first = (uid > 0) & (group == i)
            take = (~first).int().argsort(stable=True)[:k]
            valid = first[take]
            src = torch.where(valid, slots[take], 0)
            owners = (src - 1).clamp_min(0) // 16
            views = rows.view[src]
            pos = hy.views.position[owners, views, None] + torch.arange(width, device=t.device)
            tokens = torch.where(valid[:, None], t[take, 4:], 0)
            blocks.append(Block(st.emb(tokens), owners, pos, torch.where(valid, lengths[take], 1),
                                src, None, views))
            match = (uid.abs()[:, None] == uid[take]) & first[take]
            fanouts.append(Fanout(match.int().argmax(1), torch.where(match.any(1), slots, 0), lengths.contiguous(), split))
        mixed = DetailLayers(hy, blocks, fanouts, [direct for _, direct in groups])
        x = torch.cat([b.embeddings.flatten(0, 1) for b in blocks])
        pos = torch.cat([b.positions.flatten() for b in blocks]).expand(3, 1, -1)
        # No main regions, frame, writer append, frame tap or frame publication.
        h, _ = st.decoder.packed(x, pos, None, None, None, None, None, [], False, None, None,
                                  st.kv, st.states, lambda *_: None, prepared[-k], "shared", None, mixed=mixed)
        for b, fan, part in zip(blocks, fanouts, h.split(k * width), strict=True):
            last = torch.arange(k, device=t.device) * width + b.lengths - 1
            fan.copy(st.lm.norm(part[last]), hy.hiddens)

    def body(k, t):
        if k < 0:
            with split.span("prefill") if split is not None else nullcontext():
                prefill(-k, t)
            return ()
        if k:
            with split.span("handoff") if split is not None else nullcontext():
                s = t[:k, 0].contiguous()
                hidden = hy.hiddens[s]
            with split.span("first_head") if split is not None else nullcontext():
                ids = greedy(st.m.lm_head, hidden, s)
            if split is not None:
                split.head_width = k
            return (F.pad(ids, (0, maximum - k)),)
        return (t.new_zeros(maximum),)

    end = None
    if hy.timing:
        end = hy.first_end = torch.cuda.Event(enable_timing=True)
    pred, = hy.graphs.run(key, flags, maximum, body, (table,), prepare=prepare,
                          forward_end=end, split=split, detail_first=True, precapture=capture_only)
    compact = table[:, 0]
    # Preflight uses only slot zero, so this also warms the stamp's launch ABI.
    if compact.is_cuda:
        _publish_head[(1,)](table, rows.record, hy.ring.queue_stats, rows.cursor, frame,
                            hy.ring.queue_stats.stride(0), table.size(1), maximum)
    if not capture_only:
        if not hy.fixes.state_slots:
            for i, (_, direct) in enumerate(groups):
                if not direct:
                    promoted = (table[:, 1] != 0) & (table[:, 2] == i)
                    hy.cache.commit_states(torch.where(promoted, compact, 0))
        # Publish cursors only after the entire tail has succeeded. Combine this
        # with the normal deployment-head frame stamp, including at zero opens.
        if not compact.is_cuda:
            active = compact != 0
            hy.ring.queue_stats[rows.record[compact[active]], 3] = frame
            fresh = table[:, 1] != 0
            rows.cursor[compact[fresh]] = table[fresh, 3]
        rows.publish(compact, pred, frame, hy.now(frame), rows.ticket[compact])
