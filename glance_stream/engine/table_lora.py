"""Grouped LoRA for hybrid sessions with device-resident work ranges and bank addresses."""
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

from glance_stream.engine.grouped_lora import _hidden, _tf32_rn
from glance_stream.engine.lora_layout import pack_layout, stage_layouts
from glance_stream.engine.state import DEFAULT_LORA_TILE


@triton.jit
def _rank_partial(X, A, row, split, END, K: tl.constexpr, XROW: tl.constexpr,
                  BK: tl.constexpr):
    rank = tl.arange(0, 16)
    k = split * BK + tl.arange(0, BK)
    x = tl.load(X + row[:, None] * XROW + k[None, :],
                (row[:, None] < END) & (k[None, :] < K), 0)
    ptr = A + rank[:, None] * K + k[None, :]
    a = tl.load(ptr, k[None, :] < K, 0)
    if A.dtype.element_ty == tl.bfloat16:
        hi = a
        lo = tl.load(ptr + 16*K, k[None, :] < K, 0)
        tail = tl.load(ptr + 32*K, k[None, :] < K, 0)
    else:
        # Active wrappers can be mutated by their owner between replays.
        hi = a.to(tl.bfloat16)
        rem = a - hi.to(tl.float32)
        lo = rem.to(tl.bfloat16)
        tail = (rem - lo.to(tl.float32)).to(tl.bfloat16)
    small = tl.dot(x, tl.trans(tail)) + tl.dot(x, tl.trans(lo))
    return small + tl.dot(x, tl.trans(hi))


@triton.jit
def _descriptor(TABLE, work, SLOTS: tl.constexpr, END_COLUMN: tl.constexpr):
    ends = tl.load(TABLE + END_COLUMN * SLOTS + tl.arange(0, SLOTS))
    return TABLE + tl.sum((work >= ends).to(tl.int32), 0)


@triton.jit
def _address(desc, SLOTS: tl.constexpr, COL: tl.constexpr):
    lo = tl.load(desc + COL * SLOTS).to(tl.uint32).to(tl.uint64)
    hi = tl.load(desc + (COL + 1) * SLOTS).to(tl.uint32).to(tl.uint64)
    return lo | (hi << 32)


@triton.jit
def _partial(X, desc, row, split, end, SLOTS: tl.constexpr, FORMAT: tl.constexpr,
             K: tl.constexpr, XROW: tl.constexpr, BK: tl.constexpr):
    addr = _address(desc, SLOTS, 14)
    if FORMAT == 1 or (FORMAT == -1 and tl.load(desc + 12 * SLOTS) != 0):
        part = _rank_partial(X, addr.to(tl.pointer_type(tl.bfloat16)), row, split, end, K, XROW, BK)
    else:
        part = _rank_partial(X, addr.to(tl.pointer_type(tl.float32)), row, split, end, K, XROW, BK)
    return part


@triton.jit
def _produce(X, PART, desc, pid, split, SLOTS: tl.constexpr, FORMAT: tl.constexpr,
             M: tl.constexpr, K: tl.constexpr, XROW: tl.constexpr, SPLITS: tl.constexpr, BK: tl.constexpr):
    begin = tl.load(desc + 3 * SLOTS)
    lo = tl.load(desc + 4 * SLOTS)
    first = tl.load(desc + 6 * SLOTS)
    end = tl.load(desc + 7 * SLOTS)
    r = (pid - lo) * M + tl.arange(0, M)
    part = _partial(X, desc, first + r, split, end, SLOTS, FORMAT, K, XROW, BK)
    dst = ((begin + r // 16) * SPLITS + split) * 256 + r % 16 * 16
    tl.store(PART + dst[:, None] + tl.arange(0, 16)[None, :], part,
             r[:, None] < tl.cdiv(end - first, 16) * 16)


@triton.jit
def _grouped_lora_rank(X, PART, TABLE, SLOTS: tl.constexpr, FORMAT: tl.constexpr,
                       RANK_ROWS: tl.constexpr, K: tl.constexpr, XROW: tl.constexpr,
                       SPLITS: tl.constexpr, BK: tl.constexpr):
    pid, split = tl.program_id(0), tl.program_id(1)
    desc = _descriptor(TABLE, pid, SLOTS, 1)
    if RANK_ROWS != 16 and tl.load(desc + 11 * SLOTS) != 16:
        _produce(X, PART, desc, pid, split, SLOTS, FORMAT, RANK_ROWS, K, XROW, SPLITS, BK)
    else:
        _produce(X, PART, desc, pid, split, SLOTS, FORMAT, 16, K, XROW, SPLITS, BK)


@triton.jit
def _output_tile(Y, B, RES, hh, hl, tile, stripe, FIRST, END,
                 OFFSET, N, SCALE, YROW: tl.constexpr,
                 BN: tl.constexpr, PACKED, RESROW: tl.constexpr):
    rank = tl.arange(0, 16)
    col = stripe * BN + tl.arange(0, BN)
    p = B + col[:, None] * 16 + rank[None, :]
    b = tl.load(p, col[:, None] < N, 0)
    # Two rounded TF32 components per operand, retaining the cross products.
    # The residual x residual term matters for FP32 accuracy near cancellation.
    if PACKED:
        bh = b
        bl = tl.load(p + N * 16, col[:, None] < N, 0)
    else:
        bh = _tf32_rn(b)
        bl = _tf32_rn(b - bh)
    small = tl.dot(hl, tl.trans(bl), input_precision="tf32")
    small += tl.dot(hl, tl.trans(bh), input_precision="tf32")
    small += tl.dot(hh, tl.trans(bl), input_precision="tf32")
    delta = small + tl.dot(hh, tl.trans(bh), input_precision="tf32")
    dtype: tl.constexpr = Y.dtype.element_ty
    scaled = (delta.to(dtype).to(tl.float32) * SCALE).to(dtype)
    row = FIRST + tile * 16 + tl.arange(0, 16)
    ptr = Y + row[:, None] * YROW + OFFSET + col[None, :]
    valid = (row[:, None] < END) & (col[None, :] < N)
    val = tl.load(ptr, valid, 0).to(tl.float32) + scaled.to(tl.float32)
    if RESROW:
        residual = tl.load(RES + row[:, None] * RESROW + col[None, :], valid, 0)
        # Preserve the BF16 store boundary between the adapter and residual add.
        val = residual.to(tl.float32) + val.to(dtype).to(tl.float32)
    tl.store(ptr, val, valid)


@triton.jit
def _output_group(Y, RES, h, desc, tile, stripe, SLOTS: tl.constexpr, YROW: tl.constexpr,
                  BN: tl.constexpr, STRIPES: tl.constexpr, PACKED: tl.constexpr, RESROW: tl.constexpr):
    first = tl.load(desc + 6 * SLOTS)
    end = tl.load(desc + 7 * SLOTS)
    offset = tl.load(desc + 8 * SLOTS)
    n = tl.load(desc + 9 * SLOTS)
    scale = tl.load(desc + 10 * SLOTS).to(tl.float32, bitcast=True)
    b = _address(desc, SLOTS, 16).to(tl.pointer_type(tl.float32))
    packed = PACKED or tl.load(desc + 13 * SLOTS) != 0
    hh = _tf32_rn(h)
    hl = _tf32_rn(h - hh)
    for j in range(STRIPES):
        if (stripe + j) * BN < n:
            _output_tile(Y, b, RES, hh, hl, tile, stripe + j, first, end, offset, n,
                         scale, YROW, BN, packed, RESROW)


@triton.jit
def _grouped_lora_add(Y, PART, TABLE, SLOTS: tl.constexpr, YROW: tl.constexpr,
                      SPLITS: tl.constexpr, PAD: tl.constexpr, BN: tl.constexpr):
    pid, stripe = tl.program_id(0), tl.program_id(1)
    desc = _descriptor(TABLE, pid, SLOTS, 0)
    if stripe * BN < tl.load(desc + 9 * SLOTS):
        h = _hidden(PART, pid, SPLITS, PAD)
        _output_group(Y, Y, h, desc, pid - tl.load(desc + 3 * SLOTS), stripe,
                      SLOTS, YROW, BN, 1, False, 0)


@triton.jit
def _add_residual_gap(Y, RES, local, first, end, n, YROW: tl.constexpr, RESROW: tl.constexpr):
    element = local * 1024 + tl.arange(0, 1024)
    row = first + element // n
    dst = Y + row * YROW + element % n
    residual = tl.load(RES + row * RESROW + element % n, row < end, 0)
    base = tl.load(dst, row < end, 0)
    tl.store(dst, residual.to(tl.float32) + base.to(tl.float32), row < end)


@triton.jit
def _grouped_lora_add_packed(X, Y, PART, RES, TABLE, SLOTS: tl.constexpr,
                             RESROW: tl.constexpr, YROW: tl.constexpr, SPLITS: tl.constexpr,
                             PAD: tl.constexpr, BN: tl.constexpr, STRIPES: tl.constexpr,
                             FUSED: tl.constexpr, FORMAT: tl.constexpr, K: tl.constexpr,
                             XROW: tl.constexpr, BK: tl.constexpr):
    work = tl.program_id(0)
    desc = _descriptor(TABLE, work, SLOTS, 2)
    local = work - tl.load(desc + 5 * SLOTS)
    if RESROW != 0 and tl.load(desc + 11 * SLOTS) == 0:
        _add_residual_gap(Y, RES, local, tl.load(desc + 6 * SLOTS), tl.load(desc + 7 * SLOTS),
                          tl.load(desc + 9 * SLOTS), YROW, RESROW)
    else:
        begin = tl.load(desc + 3 * SLOTS)
        count = tl.load(desc) - begin
        tile = local % count
        stripe = local // count * STRIPES
        if FUSED:
            row = tl.load(desc + 6 * SLOTS) + tile * 16 + tl.arange(0, 16)
            end = tl.load(desc + 7 * SLOTS)
            part = tl.full((PAD, 256), 0, tl.float32)
            split_ids = tl.arange(0, PAD)
            for split in range(SPLITS):
                p = _partial(X, desc, row, split, end, SLOTS, FORMAT, K, XROW, BK)
                part = tl.where(split_ids[:, None] == split, tl.reshape(p, (1, 256)), part)
            h = tl.reshape(tl.sum(part, 0), (16, 16))
        else:
            h = _hidden(PART, begin + tile, SPLITS, PAD)
        _output_group(Y, RES, h, desc, tile, stripe, SLOTS, YROW, BN, STRIPES, True, RESROW)


def launch(x, y, layout, residual, tiling):
    bk, bn = 256, 128
    k = x.size(1)
    splits = triton.cdiv(k, bk)
    pad = triton.next_power_of_2(splits)
    fused = layout.packed and tiling.fused and k <= 4096
    partial = x
    if not fused:
        partial = x.new_empty((layout.tiles, splits, 16, 16), dtype=torch.float32)
        _grouped_lora_rank[(layout.producers, splits)](
            x, partial, layout.table, layout.slots, layout.a_format, tiling.rank_rows, k,
            x.stride(0), splits, bk, num_stages=1, enable_fp_fusion=False)
    if layout.packed:
        _grouped_lora_add_packed[(layout.work,)](
            x, y, partial, y if residual is None else residual, layout.table, layout.slots,
            0 if residual is None else residual.stride(0), y.stride(0),
            splits, pad, bn, tiling.stripes, fused, layout.a_format, k, x.stride(0), bk,
            num_stages=1, enable_fp_fusion=False)
    else:
        _grouped_lora_add[(layout.tiles, layout.stripes)](
            y, partial, layout.table, layout.slots, y.stride(0), splits, pad, bn,
            num_stages=1, enable_fp_fusion=False)


def update(x, y, pairs, residual=None, tiling=DEFAULT_LORA_TILE):
    """Standalone eager invocation. Graph callers prepare and retain the layout before capture."""
    layout = pack_layout(pairs, len(y), y.size(1), residual is not None, tiling)
    if layout is not None:
        stage_layouts([layout], x.device)
        launch(x, y, layout, residual, tiling)
