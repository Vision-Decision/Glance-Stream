"""Owner-grouped BF16 split-key attention for a shared old/post KV slab."""
import torch
try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except Exception:
    _HAS_TRITON = False
    class _Stub:
        constexpr = object
        def jit(self, *a, **kw):
            return (lambda fn: fn) if not a or not callable(a[0]) else a[0]
    triton = tl = _Stub()

from glance_stream.engine.state import checked_shared_config, prefix_partition


@triton.jit(do_not_specialize=['ROWS', 'CAP', 'QR', 'QH', 'CHUNK'],
            do_not_specialize_on_alignment=['ROWS', 'CAP', 'QR', 'QH', 'CHUNK'])
def _shared_prefix(Q, K, V, DIR, WIDTHS, OWNERS, TOKENS, P, L,
                   ROWS, H: tl.constexpr, G: tl.constexpr, D: tl.constexpr,
                   CAP, QR, QH, SCALE: tl.constexpr,
                   DUAL: tl.constexpr, M: tl.constexpr, N: tl.constexpr, CHUNK):
    # Adjacent CTAs working on other query passes request the same key split in L2.
    tile, head, split = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    owner = tl.load(OWNERS + tile)
    lane = tl.arange(0, M)
    token = tl.load(TOKENS + tile * (M // G) + lane // G)
    row = token // 2
    qh = head * G + lane % G
    d = tl.arange(0, D)
    q = tl.load(Q + (row * QR + qh * QH)[:, None] + d[None, :], token[:, None] >= 0, 0)
    common = tl.load(WIDTHS)
    if DUAL:
        post = tl.load(WIDTHS + 1)
        width = tl.load(WIDTHS + 2)
    else:
        width = common
    peak = tl.full((M,), -float("inf"), tl.float32)
    mass = tl.full((M,), 0, tl.float32)
    acc = tl.full((M, D), 0, tl.float32)
    for block in range(tl.cdiv(tl.minimum(CHUNK, tl.maximum(width - split * CHUNK, 0)), N)):
        j = split * CHUNK + block * N + tl.arange(0, N)
        slot = tl.load(DIR + j, j < width, 0)
        address = ((owner * H + head) * CAP + slot[:, None]) * D + d[None, :]
        k = tl.load(K + address, j[:, None] < width, 0)
        v = tl.load(V + address, j[:, None] < width, 0)
        valid = j[None, :] < width
        if DUAL:
            # Union order is shared, post-only, old-only.
            in_old = (j < common) | (j >= post)
            valid = valid & tl.where(token[:, None] % 2 == 1, j[None, :] < post, in_old[None, :])
        score = tl.where(valid, tl.dot(q, tl.trans(k)) * SCALE, -float("inf"))
        new = tl.maximum(peak, tl.max(score, 1))
        finite = tl.where(new == -float("inf"), 0., new)
        p = tl.exp(score - finite[:, None])
        correction = tl.exp(peak - finite)
        mass = mass * correction + tl.sum(p, 1)
        acc = acc * correction[:, None] + tl.dot(p.to(v.dtype), v)
        peak = new
    out = (split * ROWS + row) * H * G + qh
    denom = tl.maximum(mass, 1.)
    tl.store(P + out[:, None] * D + d[None, :], acc / denom[:, None], token[:, None] >= 0)
    tl.store(L + out, peak + tl.log(denom), token >= 0)


def launch(q, keys, values, directory, widths, schedule, config, scale, *, resources=None):
    from glance_stream.engine.kernels import _reduce_prefix
    rows, heads, dim = q.shape
    kh = keys.size(1)
    owners, tokens = schedule
    chunk, m, n, warps = checked_shared_config(config)
    chunk, splits = prefix_partition(len(directory), rows, heads, dim, chunk, n)
    part = q.new_empty((splits, rows, heads, dim), dtype=torch.float32)
    logs = part.new_empty((splits, rows, heads))
    kernel = _shared_prefix[(len(owners), kh, splits)](
        q, keys, values, directory, widths, owners, tokens, part, logs, rows, kh, heads // kh,
        dim, keys.size(2), q.stride(0), q.stride(1), scale, widths.numel() == 3, m, n, chunk,
        num_warps=warps, num_stages=1)
    if resources is not None:
        resources.update(registers=kernel.n_regs, spills=kernel.n_spills,
                         shared_bytes=kernel.metadata.shared, effective_split=chunk, splits=splits)
    out = torch.empty_like(q, memory_format=torch.contiguous_format)
    lse = q.new_empty((rows, heads), dtype=torch.float32)
    _reduce_prefix[(rows * heads,)](part, logs, out, lse, rows * heads, dim,
                                    splits, triton.next_power_of_2(splits))
    return out, lse


@triton.jit(do_not_specialize=['MAIN', 'ROWS', 'CAP', 'STRIDE', 'VIEWS', 'QR', 'QH', 'CHUNK'],
            do_not_specialize_on_alignment=['MAIN', 'ROWS', 'CAP', 'STRIDE', 'VIEWS', 'QR', 'QH', 'CHUNK'])
def _mixed_prefix(
    Q,
    K,
    V,
    UNION,
    CUTS,
    DIR,
    WIDTH,
    HANDLE,
    OWNERS,
    TOKENS,
    P,
    L,
    MAIN,
    ROWS,
    H: tl.constexpr,
    G: tl.constexpr,
    D: tl.constexpr,
    CAP,
    STRIDE,
    VIEWS,
    QR,
    QH,
    SCALE: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    CHUNK,
):
    tile, head, split = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    owner = tl.load(OWNERS + tile)
    lane = tl.arange(0, M)
    token = tl.load(TOKENS + tile * (M // G) + lane // G)
    row, qh = token // 2, head * G + lane % G
    d = tl.arange(0, D)
    query = tl.load(Q + (row * QR + qh * QH)[:, None] + d[None, :], token[:, None] >= 0, 0)
    descriptor = tl.load(HANDLE + row - MAIN, row >= MAIN, 0)
    private_owner = tl.where(descriptor < 0, -1 - descriptor, descriptor // VIEWS)
    owned = (token >= 0) & ((row < MAIN) | (private_owner == owner))
    # The schedule includes private rows in each owner's old lanes. Exactly one
    # owner accumulates and publishes each real query. Descriptor zero is finite padding.
    handle = tl.where((row < MAIN) | (descriptor < 0), -1, descriptor)
    remaining = tl.where(owned, handle, 0)
    acc = tl.full((M, D), 0, tl.float32)
    peak = tl.full((M,), -float("inf"), tl.float32)
    mass = tl.full((M,), 0, tl.float32)
    while tl.sum((remaining != 0).to(tl.int32), 0) > 0:
        group = tl.min(tl.where(remaining != 0, remaining, 2147483647), 0)
        active = remaining == group
        frozen = group > 0
        source = tl.where(frozen, group // VIEWS, owner)
        width = tl.load(WIDTH + group, frozen, 0)
        common, post = tl.load(CUTS), tl.load(CUTS + 1)
        width = tl.where(frozen, width, tl.load(CUTS + 2))
        for kb in range(tl.cdiv(tl.minimum(CHUNK, tl.maximum(width - split * CHUNK, 0)), N)):
            j = split * CHUNK + kb * N + tl.arange(0, N)
            addr = tl.where(frozen, DIR + group * STRIDE + j, UNION + j)
            slot = tl.load(addr, j < width, 0)
            kv = ((source * H + head) * CAP + slot[:, None]) * D + d[None, :]
            k = tl.load(K + kv, j[:, None] < width, 0)
            v = tl.load(V + kv, j[:, None] < width, 0)
            member = frozen | tl.where(
                token[:, None] % 2 == 1, j[None, :] < post, (j[None, :] < common) | (j[None, :] >= post)
            )
            score = tl.where(
                active[:, None] & member & (j[None, :] < width),
                tl.dot(query, tl.trans(k), input_precision="ieee") * SCALE,
                -float("inf"),
            )
            nxt = tl.maximum(peak, tl.max(score, 1))
            origin = tl.where(nxt == -float("inf"), 0.0, nxt)
            weight = tl.exp(score - origin[:, None])
            adj = tl.exp(peak - origin)
            mass = mass * adj + tl.sum(weight, 1)
            acc = acc * adj[:, None] + tl.dot(weight.to(v.dtype), v)
            peak = nxt
        remaining = tl.where(active, 0, remaining)
    index = (split * ROWS + row) * H * G + qh
    denom = tl.maximum(mass, 1.0)
    tl.store(P + index[:, None] * D + d[None, :], acc / denom[:, None], owned[:, None])
    tl.store(L + index, peak + tl.log(denom), owned)


def launch_mixed(q, slabs, union, cuts, views, handles, schedule, config, scale):
    from glance_stream.engine.kernels import _reduce_prefix

    rows, heads, dim = q.shape
    kh = slabs[0].size(1)
    chunk, m, n, warps = config
    width = max(len(union), views.logical_width or views.directory.size(-1))
    chunk, splits = prefix_partition(width, rows, heads, dim, chunk, n)
    part = q.new_empty((splits, rows, heads, dim), dtype=torch.float32)
    logs = part.new_empty(part.shape[:-1])
    _mixed_prefix[(len(schedule[0]), kh, splits)](
        q,
        *slabs,
        union,
        cuts,
        views.directory,
        views.width,
        handles,
        *schedule,
        part,
        logs,
        rows - len(handles),
        rows,
        kh,
        heads // kh,
        dim,
        slabs[0].size(2),
        views.directory.size(-1),
        views.readers.size(1),
        q.stride(0),
        q.stride(1),
        scale,
        m,
        n,
        chunk,
        num_warps=warps,
        num_stages=1,
    )
    out = part.new_empty(part.shape[1:])
    log = logs.new_empty(logs.shape[1:])
    _reduce_prefix[(rows * heads,)](
        part, logs, out, log, rows * heads, dim, splits, triton.next_power_of_2(splits)
    )
    return out, log
