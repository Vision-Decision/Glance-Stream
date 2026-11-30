"""Indexed snapshot attention and masked full-vocabulary reduction."""

import torch
from glance_stream.engine.state import prefix_partition

if torch.cuda.is_available():
    import triton
    import triton.language as tl
    from glance_stream.engine.kernels import _reduce_prefix

    @triton.jit(do_not_specialize=['QLEN', 'ROWS', 'STRIDE', 'CAP', 'CHUNK'],
                do_not_specialize_on_alignment=['QLEN', 'ROWS', 'STRIDE', 'CAP', 'CHUNK', 'Q'])
    def _frozen(
        Q,
        K,
        V,
        DIR,
        WIDTH,
        OWNER,
        VIEW,
        P,
        L,
        QLEN,
        H: tl.constexpr,
        G: tl.constexpr,
        D: tl.constexpr,
        ROWS,
        STRIDE,
        CAP,
        VIEWS: tl.constexpr,
        SCALE: tl.constexpr,
        M: tl.constexpr,
        N: tl.constexpr,
        CHUNK,
    ):
        tile, batch_head, split = tl.program_id(0), tl.program_id(1), tl.program_id(2)
        b, head = batch_head // H, batch_head % H
        owner = tl.load(OWNER + b)
        view = owner * VIEWS + tl.load(VIEW + b)
        width = tl.load(WIDTH + view)
        r = tile * M + tl.arange(0, M)
        row = ((b * QLEN + r // G) * H + head) * G + r % G
        d = tl.arange(0, D)
        q = tl.load(Q + row[:, None] * D + d[None, :], r[:, None] < QLEN * G, 0)
        acc = tl.full((M, D), 0, tl.float32)
        peak = tl.full((M,), -float("inf"), tl.float32)
        mass = tl.full((M,), 0, tl.float32)
        for tile_k in range(tl.cdiv(tl.minimum(CHUNK, tl.maximum(width - split * CHUNK, 0)), N)):
            j = split * CHUNK + tile_k * N + tl.arange(0, N)
            slot = tl.load(DIR + view * STRIDE + j, j < width, 0)
            addr = ((owner * H + head) * CAP + slot[:, None]) * D + d[None, :]
            k = tl.load(K + addr, j[:, None] < width, 0)
            v = tl.load(V + addr, j[:, None] < width, 0)
            score = tl.where(
                j[None, :] < width, tl.dot(q, tl.trans(k), input_precision="ieee") * SCALE, -float("inf")
            )
            new = tl.maximum(peak, tl.max(score, 1))
            weight = tl.exp(score - new[:, None])
            correction = tl.exp(peak - new)
            mass = mass * correction + tl.sum(weight, 1)
            acc = acc * correction[:, None] + tl.dot(weight.to(v.dtype), v)
            peak = new
        idx = split * ROWS * H * G + row
        denom = tl.maximum(mass, 1.0)
        tl.store(P + idx[:, None] * D + d[None, :], acc / denom[:, None], r[:, None] < QLEN * G)
        tl.store(L + idx, peak + tl.log(denom), r < QLEN * G)

    @triton.jit(do_not_specialize=['N'],
                do_not_specialize_on_alignment=['N', 'SLOTS'])
    def _head(
        HIDDEN,
        W,
        BIAS,
        SLOTS,
        MAX,
        IDS,
        N,
        D: tl.constexpr,
        V: tl.constexpr,
        B: tl.constexpr,
        BK: tl.constexpr,
        BV: tl.constexpr,
        HAS_BIAS: tl.constexpr,
    ):
        row = tl.program_id(0) * B + tl.arange(0, B)
        tile = tl.program_id(1)
        v = tile * BV + tl.arange(0, BV)
        live = tl.load(SLOTS + row, row < N, 0) != 0
        if tl.sum(live.to(tl.int32), 0) > 0:
            acc = tl.full((B, BV), 0, tl.float32)
            for chunk in range(tl.cdiv(D, BK)):
                d = chunk * BK + tl.arange(0, BK)
                x = tl.load(HIDDEN + row[:, None] * D + d[None, :], live[:, None] & (d[None, :] < D), 0)
                w = tl.load(W + v[:, None] * D + d[None, :], (v[:, None] < V) & (d[None, :] < D), 0)
                acc += tl.dot(x, tl.trans(w), input_precision="ieee")
            if HAS_BIAS:
                acc += tl.load(BIAS + v, v < V, 0)[None, :]
            logits = tl.where(v[None, :] < V, acc.to(HIDDEN.dtype.element_ty).to(tl.float32), -float("inf"))
            mx = tl.max(logits, 1)
            token = tl.min(tl.where(logits == mx[:, None], v[None, :], V), 1)
        else:
            mx = tl.full((B,), 0, tl.float32)
            token = tl.full((B,), 0, tl.int32)
        addr = row * tl.cdiv(V, BV) + tile
        tl.store(MAX + addr, mx, row < N)
        tl.store(IDS + addr, token, row < N)

    @triton.jit
    def read_timer(dst):
        now = tl.inline_asm_elementwise(
            "mov.u64 $0, %globaltimer;",
            constraints="=l,r",
            args=[tl.full((), 0, tl.int32)],
            dtype=tl.int64,
            is_pure=False,
            pack=1,
        )
        tl.store(dst, now)

    @triton.jit(do_not_specialize=["SRC_STRIDE", "DST_STRIDE", "WIDTH"])
    def restore_fork(SRC, DST, SEEDS, SLOTS, SRC_STRIDE, DST_STRIDE, WIDTH, BLOCK: tl.constexpr):
        row = tl.program_id(1)
        dst = tl.load(SLOTS + row).to(tl.int64)
        if dst != 0:
            src = tl.load(SEEDS + row).to(tl.int64)
            col = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
            value = tl.load(SRC + src * SRC_STRIDE + col, col < WIDTH, 0)
            tl.store(DST + dst * DST_STRIDE + col, value, col < WIDTH)

    @triton.jit(do_not_specialize=['STRIDE'],
                do_not_specialize_on_alignment=['STRIDE', 'DIR', 'WIDTH'])
    def unpin(DIR, WIDTH, LAST, PINS, STRIDE, BLOCK: tl.constexpr):
        handle = tl.program_id(0)
        if tl.load(LAST + handle):
            j = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
            valid = j < tl.load(WIDTH + handle)
            slot = tl.load(DIR + handle * STRIDE + j, valid, 0)
            tl.atomic_add(PINS + slot, -1, valid, sem="relaxed")


def frozen_prefix(q, slab, block, views, scale):
    rows, heads, dim = q.shape
    n, length = block.shape
    kh = slab[0].size(1)
    repeat = heads // kh
    chunk, splits = prefix_partition(views.logical_width or views.directory.size(-1), rows, heads, dim, 512, 32)
    p = q.new_empty((splits, rows, heads, dim), dtype=torch.float32)
    l = p.new_empty(p.shape[:-1])
    _frozen[(triton.cdiv(length * repeat, 16), n * kh, splits)](
        q.contiguous(),
        *slab,
        views.directory,
        views.width,
        block.owners,
        block.views,
        p,
        l,
        length,
        kh,
        repeat,
        dim,
        rows,
        views.directory.size(-1),
        slab[0].size(2),
        views.readers.size(1),
        scale,
        16,
        32,
        chunk,
        enable_fp_fusion=False,
    )
    prefix, log = p.new_empty(p.shape[1:]), l.new_empty(l.shape[1:])
    _reduce_prefix[(rows * heads,)](
        p, l, prefix, log, rows * heads, dim, splits, triton.next_power_of_2(splits)
    )
    return prefix, log


def frozen_attention(q, k, v, slab, block, views, cache, li, scale):
    from glance_stream.engine import bounds

    n, length = block.shape
    if bounds.ENABLED:
        bounds.indices(block.slots, cache.rows + 1, "answer slot")
        bounds.indices(block.owners, views.batch, "answer owner")
        bounds.indices(block.views, views.readers.size(1), "frozen handle")
        torch._assert_async(
            ((block.cursor >= 0) & (block.cursor + length <= cache.width)).all(), "private KV cursor"
        )
    rows, heads, dim = q.shape
    kh = k.size(1)
    repeat = heads // kh
    prefix, log = frozen_prefix(q, slab, block, views, scale)
    # The private part is short. Mask stale slots before either matrix product.
    k, v = (t.unflatten(0, (n, length)) for t in (k, v))
    cache.store_kv(li, block.slots, block.cursor, (k, v))
    key, val = (t.index_select(0, block.slots) for t in cache.kv[li])
    width = cache.logical_width or cache.width
    if width < cache.width:
        key, val = key[:, :width], val[:, :width]
    j = torch.arange(width, device=q.device)
    real = j < (block.cursor + length)[:, None]
    key, val = (x.masked_fill(~real[:, :, None, None], 0).transpose(1, 2).float() for x in (key, val))
    queries = q.reshape(n, length, kh, repeat, dim).permute(0, 2, 3, 1, 4)
    score = queries.flatten(2, 3).float() @ key.transpose(-2, -1) * scale
    causal = j <= (block.cursor[:, None] + torch.arange(length, device=q.device))[:, :, None]
    score = score.unflatten(2, (repeat, length)).masked_fill(~causal[:, None, None], -torch.inf)
    local_log = score.logsumexp(-1).permute(0, 3, 1, 2).reshape(rows, heads)
    local = (score.flatten(2, 3).softmax(-1) @ val).reshape_as(queries).permute(0, 3, 1, 2, 4).reshape_as(q)
    total = torch.logaddexp(local_log, log)
    return (
        (prefix * (log - total).exp()[..., None] + local * (local_log - total).exp()[..., None])
        .to(q.dtype)
        .flatten(1)
    )


def greedy(head, h, slots):
    n, d = h.shape
    if not n:
        return slots.clone()
    v = head.weight.size(0)
    scores = h.new_empty((n, triton.cdiv(v, 64)), dtype=torch.float32)
    ids = torch.empty_like(scores, dtype=torch.int32)
    _head[(triton.cdiv(n, 16), scores.size(1))](
        h.contiguous(), head.weight, head.bias, slots, scores, ids, n, d, v, 16, 32, 64, head.bias is not None
    )
    return ids.gather(1, scores.argmax(1, keepdim=True)).flatten().long()


if torch.cuda.is_available():

    @triton.jit(do_not_specialize=['LEN', 'WIDTH', 'QR', 'QH', 'KR', 'KH', 'VR', 'VH'],
            do_not_specialize_on_alignment=['LEN', 'WIDTH', 'QR', 'QH', 'KR', 'KH', 'VR', 'VH', 'Q', 'K', 'V', 'PREFIX', 'LOG', 'OUT'])
    def _private_suffix(
        Q,
        K,
        V,
        CK,
        CV,
        SLOTS,
        CURSOR,
        LENGTHS,
        PREFIX,
        LOG,
        OUT,
        LEN,
        H: tl.constexpr,
        G: tl.constexpr,
        D: tl.constexpr,
        WIDTH,
        SCALE: tl.constexpr,
        QR,
        QH,
        KR,
        KH,
        VR,
        VH,
        N: tl.constexpr,
    ):
        row, head = tl.program_id(0), tl.program_id(1)
        b, t, kh = row // LEN, row % LEN, head // G
        slot, cursor = tl.load(SLOTS + b), tl.load(CURSOR + b)
        d = tl.arange(0, D)
        index = (row * H * G + head) * D + d
        if (slot != 0) & (t < tl.load(LENGTHS + b)):
            query = tl.load(Q + row * QR + head * QH + d).to(tl.float32)
            peak = tl.load(LOG + row * H * G + head)
            mass = tl.where(peak == -float("inf"), 0.0, 1.0)
            acc = tl.load(PREFIX + index).to(tl.float32) * mass
            for tile in range(tl.cdiv(cursor + t + 1, N)):
                j = tile * N + tl.arange(0, N)
                history = j < cursor
                local = (~history) & (j <= cursor + t)
                cp = ((slot * WIDTH + j[:, None]) * H + kh) * D + d[None, :]
                pos = (b * LEN + j - cursor)[:, None]
                k = tl.load(CK + cp, history[:, None], 0) + tl.load(
                    K + pos * KR + kh * KH + d[None, :], local[:, None], 0
                )
                v = tl.load(CV + cp, history[:, None], 0) + tl.load(
                    V + pos * VR + kh * VH + d[None, :], local[:, None], 0
                )
                score = tl.where(
                    j <= cursor + t, tl.sum(k.to(tl.float32) * query[None, :], 1) * SCALE, -float("inf")
                )
                nxt = tl.maximum(peak, tl.max(score, 0))
                weights = tl.exp(score - nxt)
                acc = acc * tl.exp(peak - nxt) + tl.sum(v.to(tl.float32) * weights[:, None], 0)
                mass = mass * tl.exp(peak - nxt) + tl.sum(weights, 0)
                peak = nxt
            if head % G == 0:
                dst = ((slot * WIDTH + cursor + t) * H + kh) * D + d
                tl.store(CK + dst, tl.load(K + row * KR + kh * KH + d))
                tl.store(CV + dst, tl.load(V + row * VR + kh * VH + d))
            tl.store(OUT + index, acc / mass)
        else:
            tl.store(OUT + index, tl.full((D,), 0, tl.float32))


def private_suffix(q, k, v, block, cache, li, scale, prefix, log, out):
    from glance_stream.engine import bounds

    if bounds.ENABLED:
        bounds.indices(block.slots, cache.rows + 1, "private KV slot")
        torch._assert_async(
            ((block.cursor >= 0) & (block.cursor + block.shape[1] <= cache.width)).all(), "private KV cursor"
        )
    _private_suffix[(len(q), q.size(1))](
        q,
        k,
        v,
        *cache.kv[li],
        block.slots,
        block.cursor,
        block.lengths,
        prefix,
        log,
        out,
        block.shape[1],
        k.size(1),
        q.size(1) // k.size(1),
        q.size(2),
        cache.width,
        scale,
        *q.stride()[:2],
        *k.stride()[:2],
        *v.stride()[:2],
        16,
        enable_fp_fusion=False,
    )
