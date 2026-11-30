"""Mixed frame, readout and frozen-answer traversal. Instantiated only on opt-in."""

from collections import defaultdict

import torch
import torch.nn.functional as F

from glance_stream.engine import bounds
from glance_stream.engine.admission import AdmissionRows, AnswerRing, LIFETIME
from glance_stream.engine.gated import BUCKETS, CAPS, stage
from glance_stream.engine.graphs import ConditionalBuckets
from glance_stream.engine.overhead import DecodeFixes
from glance_stream.engine.paced_buckets import group_prompts, power_bucket
from glance_stream.engine.private import Block, MixedLayers, PrivateCache, WaitingForks
from glance_stream.engine.state import OwnerConfig, SharedConfig, bucket, shared_window, window_bucket, writer_capacity
from glance_stream.engine.views import VersionedSlots
from glance_stream.model.stream import p_yes


def padded_rows(t):
    return F.pad(t, (0, power_bucket(len(t)) - len(t)))


def prompt_batch(seqs, device):
    width = power_bucket(max(map(len, seqs)))
    tokens = [tuple(seq) + (0,) * (width - len(seq)) for seq in seqs]
    return stage(tokens, device), stage(list(map(len, seqs)), device)


class CarrierRoutes:
    """Padded region sizes with swappable weight descriptors for the carrier."""

    def __init__(self, decoder, frame_rows, blocks, shapes, weights, reuse_count, device):
        self.decoder, self.frame_rows, self.blocks = decoder, frame_rows, blocks
        self.private = [private for _, private, _ in shapes]
        self.banks = tuple(bank for bank, _, _ in shapes)
        self.weights = [weights[bank] for bank in self.banks]
        self.reuse_count, self.device = reuse_count, device
        self.prepared = {}
        self.head_slots = {}

    def routes(self, k, capture):
        offset, routes = self.frame_rows, []
        count = min(self.reuse_count, k)
        for (n, length), private, weights in zip(self.blocks, self.private, self.weights, strict=True):
            if private:
                n = min(n, k)
                count += n
            end = offset + n * length
            if end > offset and weights:
                routes.append((slice(offset, end), weights))
            offset = end
        return self.decoder.prepare_routes(routes, offset, tuned=True, capture=capture), count

    def prepare(self, k, capture):
        if not capture:
            self.prepared.clear()
            self.head_slots.clear()
        routes, count = self.routes(k, capture)
        self.prepared[k] = routes
        slots = self.head_slots[k] = torch.empty(count, device=self.device, dtype=torch.long)
        return getattr(routes, "nbytes", 0) + slots.nbytes

    def rebind(self, incoming):
        if self.banks == incoming.banks:
            return True
        for k, old in self.prepared.items():
            new, _ = incoming.routes(k, False)
            if old or new:
                if not hasattr(old, "rebind") or not old.rebind(new):
                    return False
        self.banks, self.weights = incoming.banks, incoming.weights
        return True


class Hybrid:
    def __init__(self, st, bank, ring_capacity=8192):
        from glance_stream.engine.static import directory

        self.st, self.bank = st, bank
        self.logical_capacity = st.capacity
        self.views = VersionedSlots(
            st.capacity, directory(st.window.runs, st.dev, asynchronous=True), st.live, st.B, descriptors=LIFETIME
        )
        self.retired = []
        self.forks = WaitingForks(st)
        self.ring = AnswerRing(st.dev, ring_capacity)
        self.rows = AdmissionRows(
            self.views, self.ring, (st.tok.eos_token_id, st.tok.convert_tokens_to_ids("<|im_end|>")),
            timeout_from=st.timeout_from,
        )
        self.fixes = st.decode_fixes or DecodeFixes()
        self.cache = PrivateCache(st, st.B * 16, 16, self.fixes)
        self.hiddens = st.emb.weight.new_zeros((st.B * 16 + 2, st.emb.embedding_dim))
        if st.decode_graphs is None:
            st.decode_graphs = ConditionalBuckets(st.dev, st.graphs.limit, st.hybrid_graph_bytes,
                                                  counts=st.decode_graph_counts)
        self.graphs = st.decode_graphs
        self.previous = []
        self.horizon = []
        self.weights = {}
        self.frame = -1
        self.clock = None
        self.headroom = None
        self.timing = False
        self.wake = None

    def now(self, frame):
        return frame if self.clock is None else self.clock(frame)

    def expire(self, frame, cancel=False):
        self.rows.expire(self.now(frame), cancel)
        frame = self.rows.retention_frame(frame)
        self.rows.waiting = [w for w in self.rows.waiting if w.deadline > frame]
        self.forks.expire(frame)

    def writer(self, vis, times, grid, frame, attention):
        from glance_stream.engine.static import directory

        st = self.st
        plan, x, pos, append, post = st._frame(vis, times, grid, logical_capacity=self.logical_capacity)
        old = directory(st.window.runs, st.dev, asynchronous=True)
        rot = (
            directory([r for r in st.window.runs if r.time >= 0], st.dev, asynchronous=True)
            if plan.shift
            else old[:0]
        )
        self.logical_capacity = plan.capacity
        patches = grid[0] * grid[1]
        stamp = len(append) - patches - 2
        stride = power_bucket(patches) + 2 + max(8, power_bucket(stamp))
        # Every non-member pin belonged to a previous writer. Charge each
        # transition for the versions it retired, until its oldest reader expires.
        earliest = self.rows.retention_frame(frame) - LIFETIME + 1
        self.retired = [(f, n) for f, n in self.retired if f > earliest]
        cap = writer_capacity(plan.capacity, len(old), sum(n for _, n in self.retired), len(rot), stride)
        width = power_bucket(window_bucket(len(post)))
        if cap > st.capacity or width > self.views.directory.size(-1):
            self.graphs.clear()
        if cap > st.capacity:
            st._grow(cap)
        self.views.grow(st.capacity, width)
        if self.views.logical_width is not None:
            self.views.logical_width = max(self.views.logical_width, width)
        write = self.views.stage(old, append, post, rot, stride - len(append))
        if plan.shift:
            from glance_stream.engine.kernels import rotate_slots

            for pair in st.kv.values():
                for buf in pair:
                    buf.index_copy_(2, write.copy_to, buf.index_select(2, write.copy_from))
            rotate_slots(
                [pair[0] for pair in st.kv.values()], write.copy_to, st.inv_freq, plan.shift, st.attention
            )
        expired, fresh = shared_window(st.window, plan)
        end = write.translation[directory(expired, st.dev, asynchronous=True)]
        union = torch.cat((write.post, end))
        cuts = [len(post) - fresh, len(post), len(union)]
        if attention and (self.previous or self.horizon):
            # An (epoch, position) pair uniquely identifies the preceding post
            # view. Rotated keys always need their own pinned directory.
            cuts.extend((-1 if plan.shift else st.window.pos, st.window.rebases))
        cuts = stage(cuts, st.dev, torch.int32)
        retiring = len(rot) if plan.shift else len(end)
        return plan, write, x, pos, F.pad(union, (0, power_bucket(window_bucket(len(union))) - len(union))), cuts, retiring

    def step(
        self,
        vis,
        times,
        grid,
        *,
        requests,
        placement,
        frame,
        judgements,
        judgement_rows,
        boxes,
        box_rows,
        box_head,
        judgement_bank,
        box_bank,
        full_rows,
        sel_idx,
        gate_mask,
        capture_only=False,
        split=None,
    ):
        from glance_stream.engine.frozen_attention import greedy

        st = self.st
        if len(times) != 1 or placement not in ("stress", "deployment") or frame <= self.frame:
            raise ValueError("expected one new carrier frame and a valid placement")
        if st.attention != "shared":
            raise ValueError("gated decoding requires shared attention")
        jowners = [0] * len(judgements) if judgement_rows is None else list(judgement_rows)
        bowners = [0] * len(boxes) if box_rows is None else list(box_rows)
        if (
            len(jowners) != len(judgements)
            or len(bowners) != len(boxes)
            or any(o not in range(st.B) for o in jowners + bowners)
            or any(i not in range(len(judgements)) for i in full_rows)
        ):
            raise ValueError("invalid readout owner or full-logit row")
        if boxes and (box_head is None or box_head.layer != st.vis_layer):
            raise ValueError("missing matching B1 head/visual tap")
        if sel_idx is not None and (
            len(sel_idx) != len(boxes) or any(i not in range(grid[0] * grid[1]) for i in sel_idx)
        ):
            raise ValueError("invalid selected B1 patch")

        def ids(q):
            seq = tuple(st.question_ids(q) if isinstance(q, str) else q)
            if not seq or any(i not in range(st.emb.num_embeddings) for i in seq):
                raise ValueError("empty prompt or token outside vocabulary")
            return seq

        jids, bids = list(map(ids, judgements)), list(map(ids, boxes))
        for r in requests:
            r.validate(jowners, st.emb.num_embeddings)
        if gate_mask is not None:
            gate_mask = stage(gate_mask, st.dev, torch.bool)
            if gate_mask.shape != (len(requests),):
                raise ValueError("one forced mask entry required per request")
        banks = [self.bank if r.bank == "session" else r.bank for r in requests]
        # Previous stress cohorts still own their banks until their last carrier.
        retained = {handle for _, handle, _, _ in self.horizon} | {handle for _, _, _, handle, _ in self.previous}
        if self.headroom is not None:
            retained.update(work[3] for _, work in self.headroom.deferred)
        self.weights = {h: w for h, w in self.weights.items() if h in retained}
        for handle in dict.fromkeys((judgement_bank, box_bank, *banks)):
            self.weights[handle] = st._weights(handle)
        if requests:
            width = power_bucket(max(len(r.prompt) + CAPS[r.kind] for r in requests))
            if width > self.cache.width:
                self.graphs.clear()
                self.cache.grow(width)
            if self.cache.logical_width is not None:
                self.cache.logical_width = max(self.cache.logical_width, width)
        # Exact reuse includes owner, IDs, bank and the current post-write epoch.
        specs = [(o, seq, judgement_bank, False) for o, seq in zip(jowners, jids)]
        specs += [(o, seq, box_bank, True) for o, seq in zip(bowners, bids)]
        details = ((r.owner, tuple(r.prompt), bank) for r, bank in zip(requests, banks))
        deployment = placement == "deployment"
        open_only = deployment and st.open_only_detail
        attention = self.fixes.attention and (deployment or not st.stress_attention_off)
        sources, export, groups = group_prompts(specs, details, deployment,
                                                [r.kind == "count" for r in requests] if open_only else None)
        self.expire(frame)
        # An asynchronous deadline or a gap in carriers can free rows before entry.
        self.previous.extend(self.promote(frame, split=split))
        compact = self.rows.pack()
        live_entry = self.rows.active[self.rows.slots].sum()
        plan, write, f, pos, union, cuts, retiring = self.writer(vis, times, grid, frame, attention)

        previous, dispatch_count, experiment = self.previous, live_entry, {}
        if self.headroom is not None:
            if placement != "stress":
                raise ValueError("headroom applies only to stress frames")
            compact, previous, deferred, experiment = self.headroom.select(
                self, frame, plan, compact, jids, bids, requests)
            dispatch_count = experiment["selected"]

        def tensor(values):
            return stage(values, st.dev)

        frame_lengths = tensor([f.size(1)] * st.B)
        padding = len(write.decoder_append) - f.size(1)
        f = F.pad(f, (0, 0, 0, padding))
        pos = F.pad(pos, (0, padding))
        shapes, args, map_to, main_regions = [], [], {}, [(st.B, f.size(1))]
        segments = [(r * f.size(1), (r + 1) * f.size(1), r, 0) for r in range(st.B)]
        offset = f.size(0) * f.size(1)
        prompt_groups = groups.items()
        if split is not None:
            base = len(jids) + len(bids)
            split.detail_regions = {i for i, ix in enumerate(groups.values(), 1) if all(j >= base for j in ix)}
            prompt_groups = split.time_detail_regions(prompt_groups, start=1)
        for (bank, latent, keep), ix in prompt_groups:
            by_owner = [[] for _ in range(st.B)]
            for i in ix:
                by_owner[specs[i][0]].append(i)
            count = power_bucket(max(map(len, by_owner)))
            order = [i for group in by_owner for i in group + [None] * (count - len(group))]
            seqs = [(0,) if i is None else specs[i][1] for i in order]
            # Include the B1 latent at the real end, before right padding.
            tokens, lengths = prompt_batch([seq + (0,) if latent else seq for seq in seqs], st.dev)
            e = st.emb(tokens)
            n, q = tokens.shape
            if latent:
                e[torch.arange(n, device=st.dev), lengths - 1] = box_head.latent.to(e.dtype)
            owners = [j // count for j in range(n)]
            for j, i in enumerate(order):
                segments.append((offset, offset + q, owners[j], 1))
                if i is not None:
                    map_to[i] = (len(shapes), j, offset + len(seqs[j]) + int(latent) - 1)
                offset += q
            p = (plan.window.pos + torch.arange(q, device=st.dev)).expand(n, -1)
            shapes.append((bank, False, keep))
            args.extend((e, tensor(owners), p, lengths))
            main_regions.append((n, q))
        # Group stress forks by bank, irrespective of their true prompt lengths.
        first_slots, reused, prompt_slots = [], [], []
        fresh = defaultdict(list)
        for seqs, slots, reuse, handle, tickets in previous:
            slots = torch.where(self.rows.active[slots] & (self.rows.ticket[slots] == tickets), slots, 0)
            if reuse:
                reused.append(slots)
            else:
                fresh[handle].append((seqs, slots))
        for handle, cohorts in fresh.items():
            seqs = [seq for group, _ in cohorts for seq in group]
            slots = padded_rows(torch.cat([s for _, s in cohorts]))
            seqs.extend([(0,)] * (len(slots) - len(seqs)))
            tokens, lengths = prompt_batch(seqs, st.dev)
            order = (slots == 0).int().argsort(stable=True)[:len(compact)]
            slots, lengths = slots[order], lengths[order]
            first_slots.append(slots)
            prompt_slots.append((slots, lengths, tokens.size(1)))
            self.add_private(shapes, args, slots, st.emb(tokens[order]), lengths, handle, advance=False)
        retention = self.rows.retention_frame(frame)
        self.horizon = [cohort for cohort in self.horizon if cohort[0] >= retention]
        capacity_by_bank = defaultdict(int)
        offered = 0
        for _, handle, n, deferred_from in self.horizon:
            offered += n
            # A stress cohort on its first carrier has its own prompt or
            # reused head. It cannot also supply one-token continuations.
            if deferred_from != self.frame:
                capacity_by_bank[handle] += n
        maximum = bucket(min(len(compact), offered), BUCKETS)
        contenders = self.rows.active[compact] & (self.rows.length[compact] > 0)
        continuation_slots = []
        for handle, n in capacity_by_bank.items():
            selected = contenders & (self.rows.bank_generation[compact] == getattr(handle, "generation", 0))
            order = (~selected).int().argsort(stable=True)
            slots = torch.where(selected[order], compact[order], 0)[: min(maximum, bucket(n, BUCKETS))]
            self.add_private(
                shapes, args, slots, st.emb(self.rows.last_id[slots, None]), torch.ones_like(slots), handle, advance=True
            )
            continuation_slots.append(slots)
        slots = torch.cat(continuation_slots) if continuation_slots else compact[:0]
        ns_main = len(main_regions) - 1
        spec, indices, tuning = st._schedule(segments, "shared", len(union), asynchronous=True)
        full_rows = tuple(full_rows)
        tap_layer = None if st.vis_layer is None else st.vis_layer % (len(st.lm.layers) + 1)
        start, end = plan.spans[0]
        ji = tensor([map_to[i][2] for i in range(len(jids))]).long()
        bi = tensor([map_to[len(jids) + i][2] for i in range(len(bids))]).long()
        saved_idx = tensor([map_to[i][2] for i in sorted(export - {None})]).long()
        reuse_slots = padded_rows(torch.cat(reused)) if reused else slots[:0]
        reuse_slots = reuse_slots[(reuse_slots == 0).int().argsort(stable=True)[:len(compact)]]
        fresh_slots = torch.cat(first_slots) if first_slots else slots[:0]
        ji, bi, saved_idx = map(padded_rows, (ji, bi, saved_idx))
        # The owner-major attention schedule depends only on padded regions.
        # True ends, selected rows, positions and publication addresses are staged.
        block_sizes = [*main_regions[1:], *((len(s), q) for s, _, q in prompt_slots),
                       *((len(s), 1) for s in continuation_slots)]
        roles = tuple((bool(self.weights[bank]), private, keep) for bank, private, keep in shapes)
        key = ("carrier", main_regions[0], tuple(block_sizes), roles, tuning, len(union),
               len(ji), len(bi), len(saved_idx), tap_layer, len(reuse_slots), maximum)
        if st.stress_attention_off:
            key += (attention,)
        cache_width = self.cache.logical_width or self.cache.width
        if self.views.logical_width is not None:
            key += (self.views.logical_width, cache_width)
        # Outside production frame/prompt/window capacities use the same padded eager path.
        # Overflow input must never introduce additional capture buckets.
        if (f.size(1) > 256 or len(union) > 32768 or cache_width > 512
                or len(shapes) > 8 or maximum > 32
                or any(n > 64 or q > 256 for n, q in block_sizes)):
            key = None
        adapters = CarrierRoutes(st.decoder, f.size(0) * f.size(1), block_sizes, shapes,
                                 self.weights, len(reuse_slots), st.dev)

        schedules = {}

        def prepare(k, capture):
            retained = adapters.prepare(k, capture)
            if not attention or not k:
                return retained
            nprivate = sum(min(k, n) * length for (n, length), private in
                           zip(block_sizes, adapters.private, strict=True) if private)
            if nprivate and tuning is not None:
                # Owner-flash cannot select a different pinned directory for each lane.
                config = SharedConfig(512, 64, 32, 4) if isinstance(tuning, OwnerConfig) else tuning
                repeat = st.lm.config.num_attention_heads // st.lm.config.num_key_value_heads
                combined = (*segments, *((offset, offset + nprivate, owner, 0) for owner in range(st.B)))
                _, schedule = st._cached_schedule(combined, repeat, config.rows, st.dev, "shared", True, True)
                schedules[k] = schedule, config
                retained += sum(x.nbytes for x in schedule)
            return retained

        # Each private group is compacted live-first. Apply the selected live
        # bucket before packing, keeping fixed sizes only for publication.
        def body(k, f, frame_lengths, pos, union, cuts, dst, reuse_slots, ji, bi, si, *fields):
            fields = iter(fields)
            blocks = []
            sizes = [len(reuse_slots)]
            reuse_slots = reuse_slots[:k]
            for _, private, keep in roles:
                e, owners, p, lengths = (next(fields) for _ in range(4))
                extra = [next(fields) for _ in range(3)] if private else []
                if private:
                    sizes.append(len(e))
                    if k == 0:
                        continue
                    e, owners, p, lengths = e[:k], owners[:k], p[:k], lengths[:k]
                    extra = [t[:k] for t in extra]
                blocks.append(Block(e, owners, p, lengths, *extra, export=keep))
            x = torch.cat([f.flatten(0, 1), *(b.embeddings.flatten(0, 1) for b in blocks)])
            p = torch.cat([pos.reshape(3, -1), *(b.positions.flatten().expand(3, -1) for b in blocks)], 1)
            visual, hq = x[:0], x[:0]

            def tap(layer, h):
                nonlocal visual, hq
                if layer == tap_layer:
                    visual = h[: f.size(0) * f.size(1)].view_as(f)
                    hq = h.index_select(0, bi)
                    if layer == len(st.lm.layers):
                        visual, hq = st.lm.norm(visual), st.lm.norm(hq)

            mixed = MixedLayers(self.cache, self.views, f.shape[:2], blocks, frame_lengths, self.rows,
                                schedules.get(k), cuts[3:], split=split)
            # Shared projections/prefix attention have no event boundary by prompt.
            if split is not None:
                split.begin("packed_remainder")
            h, pending = st.decoder.packed(
                x,
                p[:, None],
                union,
                union[:0],
                cuts[:3],
                dst,
                ji[:0],
                main_regions,
                True,
                spec,
                indices,
                st.kv,
                st.states,
                tap,
                adapters.prepared[k],
                "shared",
                tuning,
                mixed=mixed,
            )
            if split is not None:
                split.end()
            tap(len(st.lm.layers), h)
            hfirst = self.hiddens[reuse_slots]
            offset = f.size(0) * f.size(1)
            last = []
            for block in blocks:
                n, q = block.shape
                if block.slots is not None:
                    last.append(offset + torch.arange(n, device=f.device) * q + block.lengths - 1)
                offset += n * q
            if last:
                hfirst = torch.cat((hfirst, st.lm.norm(h.index_select(0, torch.cat(last)))))
            head_slots = adapters.head_slots[k]
            torch.cat([reuse_slots, *(b.slots for b in blocks if b.slots is not None)], out=head_slots)
            if len(head_slots) > k:
                # Bank and prompt groups have independent padding. The shared
                # vocabulary head needs at most one bucket for all of them.
                take = (head_slots == 0).int().argsort(stable=True)[:k]
                ids = greedy(st.m.lm_head, hfirst[take], head_slots[take])
                pred = torch.zeros_like(head_slots).scatter_(0, take, ids)
            else:
                pred = greedy(st.m.lm_head, hfirst, head_slots)
            chunks = pred.split([min(k, n) for n in sizes])
            pred = torch.cat([F.pad(part, (0, n - len(part))) for part, n in zip(chunks, sizes)])
            judgement_hidden = st.lm.norm(h[ji])
            if split is None:
                saved_hidden = st.lm.norm(h[si])
            else:
                with split.span("export"):
                    saved_hidden = st.lm.norm(h[si])
            outputs = [judgement_hidden, hq, visual, saved_hidden, pred, *pending]
            for block in blocks[:ns_main]:
                if block.export:
                    for li in range(len(st.lm.layers)):
                        outputs.extend((block.prompt_kv if li in st.kv else block.terminal)[li])
            return tuple(outputs)

        if bounds.ENABLED:
            self.views.check()
            bounds.indices(union, st.capacity, "hybrid frame union")
            bounds.indices(write.append, st.capacity, "hybrid append")
            torch._assert_async(
                ((self.views.pins[write.append] == 0) & ~self.views.members[write.append]).all(),
                "append overlaps a reader or stream member",
            )
        publishing = torch.cat((reuse_slots, fresh_slots, slots))
        tickets = self.rows.ticket[publishing]
        packed_args = (
            f,
            frame_lengths,
            pos,
            union,
            cuts if maximum else cuts[:3],
            write.decoder_append,
            reuse_slots,
            ji,
            bi,
            saved_idx,
            *args,
        )
        # Multi-owner batch can exceed sixteen total continuations; its last bucket is B*16.
        timing = {}
        if self.timing:
            self.carrier_end = torch.cuda.Event(enable_timing=True)
            self.first_end = self.carrier_end
            timing["forward_end"] = self.carrier_end
        if split is not None:
            timing["split"] = split
        if open_only and requests:
            # Terminal KV/GDN pairs are consumed by handoff on this same stream.
            # The public hiddens, visual tap and committed states keep normal ownership.
            timing["borrow_from"] = 5 + 2 * len(st.states)
        result = iter(self.graphs.run(key, dispatch_count, maximum, body, packed_args, prepare=prepare, bindings=adapters, **timing))
        hj, hq, visual, saved_hidden, predictions = (next(result) for _ in range(5))
        hj, hq = hj[:len(jids)], hq[:len(bids)]
        if tap_layer is not None:
            visual = visual[:, start:end].contiguous()
        pending = [next(result) for _ in range(2 * len(st.states))]
        terminal = {}
        for i, (_, _, keep) in enumerate(shapes[:ns_main]):
            if keep:
                terminal[i] = {li: (next(result), next(result)) for li in range(len(st.lm.layers))}
        prob = p_yes(F.linear(hj, st.yn_weight, st.yn_bias).float(), *st.yn_map)
        logits = (
            st.m.lm_head(hj[tensor(full_rows).long()]).float()
            if full_rows
            else hj.new_empty((0, st.m.lm_head.out_features)).float()
        )
        boxes_out = (
            box_head.apply_heads(
                hq, visual[tensor(bowners)], grid, None if sel_idx is None else tensor(sel_idx)
            )
            if boxes
            else {}
        )
        if capture_only:
            return  # Synthetic staged inputs have no publication or admission.
        # All forwards and public readout heads have succeeded. The ordered
        # commit consumes this frame number even if a new admission later fails.
        self.frame = frame
        self.cache.commit_states(publishing[len(reuse_slots):])
        for dst, q, _ in prompt_slots:
            self.rows.cursor[dst] = q
        self.rows.cursor[slots] += (slots != 0).long()
        self.rows.cursor[0] = 0
        self.rows.publish(publishing, predictions, frame, self.now(frame), tickets)
        self.views.commit(write)
        st._commit(plan, write.post, pending, visual if tap_layer is not None else None, grid)
        if retiring:
            self.retired.append((frame, retiring))
        self.rows.carrier_committed(frame)
        if self.headroom is not None:
            self.headroom.deferred = deferred
        self.previous = []
        if self.clock is not None:
            self.expire(frame)
        # Rows that finished on this carrier go to older tickets before new gates.
        ready_heads = []
        self.previous.extend(self.promote(frame, ready_heads, split=split))
        # Keep these firsts retryable if a later origin handoff or head fails.
        start_heads = len(self.previous)
        self.previous.extend(ready_heads)
        head_slots = [work[1] for work in ready_heads]
        detail = None
        if st.open_only_detail and (ready_heads or (open_only and requests)):
            from glance_stream.engine.detail_prefill import DetailOffers

            detail = DetailOffers()
            for cohort, (prompts, _, reuse, bank, _) in enumerate(ready_heads):
                detail.extend(prompts, bank, [reuse] * len(prompts), cohort=cohort)
        if requests:
            opened = prob[tensor([r.gate for r in requests])] >= stage(
                [r.threshold for r in requests], st.dev, prob.dtype
            )
            if gate_mask is not None:
                opened = gate_mask
            if self.rows.timeout_from == "admission":
                # One descriptor per queued origin plus at most limit live-only
                # origins and this write. Preserve all handle indices on growth.
                needed = len(self.rows.waiting) + self.views.limit + 1
                if needed >= self.views.readers.size(1):
                    self.graphs.clear()
                    self.views.grow_descriptors(power_bucket(needed))
            with self.rows.admission(frame):
                admitted, queued, offers = self.rows.capture(
                    requests, opened, frame, write.post, plan.window.pos, plan.window.rebases,
                    banks, sources, placement == "deployment"
                )
                admissions = (admitted != 0).sum() + sum(w.mask.sum() for w in queued)
                if split is not None:
                    split.begin("handoff")
                first = self.handoff(
                    requests, banks, sources, saved_hidden, map_to, terminal, admitted, placement, queued
                )
                if split is not None:
                    split.end()
                if placement == "deployment":
                    head_slots.append(admitted)
                    if open_only:
                        for r, bank, src in zip(requests, banks, sources, strict=True):
                            detail.add(r.prompt, bank, src is not None, owner=r.owner)
                    elif detail is not None and detail.fresh:
                        detail.extend([r.prompt for r in requests], None, [True] * len(requests))
                self.rows.observe()
                if head_slots:
                    self.first_head(torch.cat(head_slots), frame, split=split, detail=detail)
            self.previous.extend(first)
            self.rows.waiting.extend(queued)
            self.rows.offers.extend(offers)
            for handle in dict.fromkeys(banks):
                caps = [CAPS[r.kind] for r, b in zip(requests, banks) if b is handle]
                deferred_from = frame if placement == "stress" else None
                self.horizon.append((frame + 2 * max(caps) - 1, handle, len(caps), deferred_from))
        else:
            opened = slots[:0].bool()
            admissions = opened.sum()
            if head_slots:
                self.first_head(torch.cat(head_slots), frame, split=split, detail=detail)
        del self.previous[start_heads:start_heads + len(ready_heads)]
        if self.clock is not None and requests:
            self.expire(frame)
        if self.wake is not None and requests:
            self.wake(frame, [CAPS[r.kind] for r in requests])
        return dict(
            **experiment,
            p_yes=prob,
            logits=logits,
            greedy=logits.argmax(-1),
            boxes=boxes_out,
            opened=opened,
            admissions=admissions,
            extra_prompts=len(specs) - len(jids) - len(bids),
            live_entry=live_entry,
            continuations=contenders.sum(),
            first_carrier=(fresh_slots != 0).sum() + (reuse_slots != 0).sum(),
        )

    def add_private(self, shapes, args, slots, e, lengths, handle, advance):
        owners = (slots - 1).clamp_min(0) // 16
        views = self.rows.view[slots]
        cursor = self.rows.cursor[slots] if advance else torch.zeros_like(slots)
        p = self.views.position[owners, views] + cursor
        positions = p[:, None] + torch.arange(e.size(1), device=e.device)
        shapes.append((handle, True, False))
        args.extend((e, owners, positions, lengths, slots, cursor, views))

    def handoff(self, requests, banks, sources, hidden, mapping, terminal, slots, placement, queued):
        st, rows = self.st, self.rows

        def idx(values):
            return stage(values, slots.device)

        first_carrier = []
        # Save one immutable seed per owner/frame or exact prefilled terminal.
        # A deferred stress prompt needs only its owner's recurrent and conv seed.
        spill = {}
        for w in queued:
            keys = [sources[i] for i in w.indices]
            unique = list(dict.fromkeys(keys))
            ids = self.forks.reserve(len(unique), w.deadline, w.prompt_width)
            by_source = dict(zip(unique, ids))
            w.seeds = idx([by_source[k] for k in keys])
            for k, address in by_source.items():
                spill[w.indices[keys.index(k)]] = address
        saved = {i: n for n, i in enumerate(sorted(set(sources) - {None}))}
        groups = defaultdict(list)
        for i, src in enumerate(sources):
            length = 0 if src is None and placement == "deployment" else len(requests[i].prompt)
            groups[None if src is None else mapping[src][0], length, banks[i]].append(i)
        for (block, length, handle), indices in groups.items():
            ix = idx(indices)
            dst = slots[ix]
            rows.bank_generation[self.cache.destinations(dst)] = getattr(handle, "generation", 0)
            archived = [j for j, i in enumerate(indices) if i in spill]
            if archived:
                select = idx(archived)
                archive = idx([spill[indices[j]] for j in archived])
            if placement == "deployment" and block is None:
                # Direct admissions read the committed frame inside the selected child.
                # Only a possible FIFO spill needs an immutable copy past this frame.
                if archived:
                    owner = idx([requests[indices[j]].owner for j in archived])
                    for li, pair in st.states.items():
                        for target, value in zip(self.forks.states[li], pair, strict=True):
                            target.index_copy_(0, archive, value.index_select(0, owner))
                continue
            take = idx([requests[i].owner if block is None else mapping[sources[i]][1] for i in indices])
            state_dest = self.cache.seed_address(dst, block is not None)
            seed = st.states if block is None else terminal[block]
            masked_state = None
            if placement == "deployment" and st.open_only_detail:
                from glance_stream.engine.detail_prefill import Fanout

                # Reused/count terminals can have many closed siblings. Copy each
                # live payload directly, without gathering an offered-width tensor.
                masked_state = Fanout(take, dst, ix)
            for li, pair in seed.items():
                if masked_state is not None and li in st.states:
                    for src, target in zip(pair, self.cache.states[li], strict=True):
                        masked_state.copy(src, target, addresses=state_dest)
                    if archived:
                        for src, target in zip(pair, self.forks.states[li], strict=True):
                            target.index_copy_(0, archive, src.index_select(0, take[select]))
                    continue
                selected = tuple(t.index_select(0, take) for t in pair)
                if archived:
                    dest = self.forks.states[li] if li in st.states else self.forks.kv[li]
                    for target, value in zip(dest, selected):
                        if li not in st.states:
                            target, value = target[:, :length], value[:, :length]
                        target.index_copy_(0, archive, value.index_select(0, select))
                if li in st.states:
                    self.cache.store_state(li, dst, selected, address=state_dest)
                else:
                    self.cache.store_kv(li, dst, torch.zeros_like(dst), tuple(t[:, :length] for t in selected))
            if block is not None:
                values = hidden[idx([saved[sources[i]] for i in indices])]
                self.hiddens.index_copy_(0, self.cache.destinations(dst), values)
                if archived:
                    self.forks.hidden.index_copy_(0, archive, values.index_select(0, select))
                rows.cursor[self.cache.destinations(dst)] = length
            if placement == "stress":
                first_carrier.append(([requests[i].prompt for i in indices], dst, block is not None, handle, rows.ticket[dst]))
        return first_carrier

    def promote(self, frame, ready_heads=None, *, split=None):
        rows = self.rows
        if not rows.waiting:
            return []
        first, slots, seeds, lengths, generations = [], [], [], [], []
        prompt_width = 0
        with rows.promotion():
            for w, dst in rows.promote(frame):
                slots.append(dst)
                seeds.append(w.seeds)
                lengths.append(w.cursor)
                generations.append(w.generations)
                prompt_width = max(prompt_width, w.prompt_width)
                work = ready_heads if ready_heads is not None and w.deployment else first
                for bank, reuse, ix, prompts in w.groups:
                    work.append((prompts, dst[ix], reuse, bank, w.ticket[ix]))
            slots = torch.cat(slots)
            addresses = self.cache.destinations(slots)
            rows.cursor[addresses] = torch.cat(lengths)
            rows.bank_generation[addresses] = torch.cat(generations)
            if split is not None:
                split.begin("handoff")
            self.forks.restore(self.cache, self.hiddens, slots, torch.cat(seeds), prompt_width, rows.cursor)
            if split is not None:
                split.end()
        if self.wake is not None and rows.timeout_from == "admission":
            # The promoted cap is device-owned. Schedule each possible deadline
            # so expiry also runs if this is the producer's final carrier.
            self.wake(frame, CAPS.values())
        return first

    def first_head(self, slots, frame, *, capture_only=False, split=None, detail=None):
        from glance_stream.engine.frozen_attention import greedy

        st, rows = self.st, self.rows
        with_detail = detail is not None and detail.fresh
        if not capture_only and not with_detail:
            rec = torch.where(slots != 0, rows.record[slots], self.ring.capacity)
            self.ring.queue_stats[rec, 3] = frame
        if split is not None:
            split.begin("handoff")
        active = slots != 0
        order = (~active).int().argsort(stable=True)
        if with_detail:
            from glance_stream.engine.detail_prefill import detail_head
            return detail_head(self, slots, order, detail, frame, capture_only, split)
        compact = padded_rows(slots[order][:st.B * 16])
        if split is not None:
            split.end()
        maximum = len(compact)

        def head(k, s):
            if split is not None and k:
                split.head_width = k
                with split.span("handoff"):
                    hidden = self.hiddens[s[:k]]
                with split.span("first_head"):
                    ids = greedy(st.m.lm_head, hidden, s[:k])
            else:
                ids = greedy(st.m.lm_head, self.hiddens[s[:k]], s[:k])
            return (F.pad(ids, (0, maximum - k)),)

        timing = {}
        if self.timing:
            self.first_end = torch.cuda.Event(enable_timing=True)
            timing["forward_end"] = self.first_end
        if split is not None:
            timing["split"] = split
        (pred,) = self.graphs.run(("head", maximum) if maximum <= 32 else None, active.sum(), maximum, head, (compact,), **timing)
        if not capture_only:
            rows.publish(compact, pred, frame, self.now(frame), rows.ticket[compact])
