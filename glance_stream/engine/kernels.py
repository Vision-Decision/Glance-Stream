"""Indexed chronological prefix, causal suffix, fused elementwise ops, and continuation primitives."""
from functools import lru_cache
import logging
import os
import torch
import torch.nn.functional as F

from glance_stream.engine.state import OwnerConfig, SharedConfig, owner_tiles, prefix_partition, prefix_tiles
if torch.cuda.is_available():
    import triton
    import triton.language as tl
    from glance_stream.model.attn import window_attention

log = logging.getLogger(__name__)
_WARNED_SLOW_CONV1D = False


if torch.cuda.is_available():
    @triton.jit
    def _triton_causal_conv1d_silu_kernel(
        X, W, BIAS, OUT,
        BATCH, CHANNELS, SEQ_IN, SEQ_OUT,
        STRIDE_XB, STRIDE_XC, STRIDE_XT,
        STRIDE_WC, STRIDE_WK,
        STRIDE_OB, STRIDE_OC, STRIDE_OT,
        K_WIDTH: tl.constexpr, HAS_BIAS: tl.constexpr, APPLY_SILU: tl.constexpr,
        BT: tl.constexpr,
    ):
        bc = tl.program_id(0)
        b = bc // CHANNELS
        c = bc % CHANNELS
        t_out = tl.program_id(1) * BT + tl.arange(0, BT)
        mask = t_out < SEQ_OUT
        # `X` already has `K_WIDTH - 1` causal history prepended (`SEQ_IN >= SEQ_OUT + K_WIDTH - 1`)
        t_base = (SEQ_IN - SEQ_OUT - K_WIDTH + 1) + t_out
        x_base = X + b * STRIDE_XB + c * STRIDE_XC
        acc = tl.zeros((BT,), dtype=tl.float32)
        if HAS_BIAS:
            acc += tl.load(BIAS + c).to(tl.float32)
        for k in tl.static_range(0, K_WIDTH):
            wk = tl.load(W + c * STRIDE_WC + k * STRIDE_WK).to(tl.float32)
            xk = tl.load(x_base + (t_base + k) * STRIDE_XT, mask, 0.0).to(tl.float32)
            acc += wk * xk
        if APPLY_SILU:
            acc = acc * tl.sigmoid(acc)
        out_ptr = OUT + b * STRIDE_OB + c * STRIDE_OC + t_out * STRIDE_OT
        tl.store(out_ptr, acc, mask)


def triton_causal_conv1d_fn(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None,
                            activation: str | None = "silu") -> torch.Tensor:
    """Zero-build-dependency Triton depthwise causal conv1d + SiLU matching `causal_conv1d_fn`.

    Accepts `x` of shape `(B, C, L_in)` and `weight` of shape `(C, K)` (`K in {2, 3, 4}`),
    returning `(B, C, L_in)` so caller's `[..., -bt:]` slice matches `causal_conv1d` semantics!
    """
    b, c, l_in = x.shape
    k_width = weight.size(-1)
    x_pad = F.pad(x, (k_width - 1, 0))
    out = torch.empty_like(x, memory_format=torch.contiguous_format)
    bt = 64
    apply_silu = activation in ("silu", "swish")
    _triton_causal_conv1d_silu_kernel[(b * c, triton.cdiv(l_in, bt))](
        x_pad, weight, bias if bias is not None else out, out,
        b, c, x_pad.size(-1), l_in,
        x_pad.stride(0), x_pad.stride(1), x_pad.stride(2),
        weight.stride(0), weight.stride(1),
        out.stride(0), out.stride(1), out.stride(2),
        k_width, bias is not None, apply_silu, bt,
    )
    return out


@lru_cache(maxsize=1)
def _load_causal_conv1d_fn():
    try:
        from causal_conv1d import causal_conv1d_fn
        return causal_conv1d_fn
    except Exception:
        if torch.cuda.is_available():
            return triton_causal_conv1d_fn
        return None


def resolve_causal_conv1d_fn(m, *, is_cuda=False, strict=None):
    """Resolve compiled causal_conv1d_fn and enforce build lock when requested."""
    global _WARNED_SLOW_CONV1D
    fn = getattr(m, "causal_conv1d_fn", None)
    if fn is None and is_cuda:
        fn = _load_causal_conv1d_fn()
    if fn is None and is_cuda:
        if strict is None:
            strict = os.environ.get("GLANCE_REQUIRE_CAUSAL_CONV1D", "0") == "1"
        if strict:
            raise RuntimeError(
                "causal_conv1d CUDA extension is missing (GLANCE_REQUIRE_CAUSAL_CONV1D=1); "
                "refusing silent regression to slow F.conv1d"
            )
        if not _WARNED_SLOW_CONV1D:
            _WARNED_SLOW_CONV1D = True
            log.warning("causal_conv1d_fn unavailable on CUDA; falling back to slow F.conv1d")
    return fn


if torch.cuda.is_available():
    @triton.jit
    def _fused_gdn_gates_kernel(BETA_IN, DECAY_IN, A_LOG, DT_BIAS, BETA_OUT, DECAY_OUT,
                                ROWS, H: tl.constexpr, BLOCK: tl.constexpr):
        idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        total = ROWS * H
        mask = idx < total
        h = idx % H
        b_in = tl.load(BETA_IN + idx, mask, 0.0).to(tl.float32)
        d_in = tl.load(DECAY_IN + idx, mask, 0.0).to(tl.float32)
        a_log = tl.load(A_LOG + h, mask, 0.0).to(tl.float32)
        dt_bias = tl.load(DT_BIAS + h, mask, 0.0).to(tl.float32)
        beta = tl.sigmoid(b_in)
        x = d_in + dt_bias
        # Numerically stable softplus: x > 20 -> x, else log(1 + exp(x))
        sp = tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(x)))
        decay = -tl.exp(a_log) * sp
        tl.store(BETA_OUT + idx, beta, mask)
        tl.store(DECAY_OUT + idx, decay, mask)

    @triton.jit
    def _fused_silu_mul_kernel(GATE, UP, OUT, N, BLOCK: tl.constexpr):
        idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = idx < N
        g = tl.load(GATE + idx, mask, 0.0).to(tl.float32)
        u = tl.load(UP + idx, mask, 0.0).to(tl.float32)
        val = (g * tl.sigmoid(g)) * u
        tl.store(OUT + idx, val, mask)

    @triton.jit
    def _fused_sigmoid_mul_kernel(X, GATE, OUT, N, BLOCK: tl.constexpr):
        idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = idx < N
        x = tl.load(X + idx, mask, 0.0).to(tl.float32)
        g = tl.load(GATE + idx, mask, 0.0).to(tl.float32)
        tl.store(OUT + idx, x * tl.sigmoid(g), mask)


def fused_gdn_gates(beta_raw, decay_raw, a_log, dt_bias):
    """Single-pass GDN gate & log-decay computation (collapses 6 elementwise launches into 1)."""
    if (beta_raw.is_cuda and torch.cuda.is_available()
            and beta_raw.is_contiguous() and decay_raw.is_contiguous()):
        rows, heads = beta_raw.shape[0], beta_raw.shape[-1]
        total = beta_raw.numel()
        beta_out = torch.empty_like(beta_raw)
        decay_out = torch.empty(decay_raw.shape, dtype=torch.float32, device=decay_raw.device)
        block = 256
        _fused_gdn_gates_kernel[(triton.cdiv(total, block),)](
            beta_raw, decay_raw, a_log.contiguous(), dt_bias.contiguous(),
            beta_out, decay_out, total // heads, heads, block
        )
        return beta_out, decay_out
    decay = -a_log.float().exp() * F.softplus(decay_raw.float() + dt_bias.float())
    beta = beta_raw.sigmoid()
    return beta, decay


def fused_silu_mul(gate, up):
    """Single-pass SwiGLU elementwise activation (F.silu(gate) * up)."""
    if gate.is_cuda and torch.cuda.is_available() and gate.is_contiguous() and up.is_contiguous():
        out = torch.empty_like(gate)
        n = gate.numel()
        block = 512
        _fused_silu_mul_kernel[(triton.cdiv(n, block),)](gate, up, out, n, block)
        return out
    return F.silu(gate) * up


def fused_sigmoid_mul(x, gate):
    """Single-pass attention output gating (x * sigmoid(gate))."""
    gate_view = gate.reshape_as(x)
    if x.is_cuda and torch.cuda.is_available() and x.is_contiguous() and gate_view.is_contiguous():
        out = torch.empty_like(x)
        n = x.numel()
        block = 512
        _fused_sigmoid_mul_kernel[(triton.cdiv(n, block),)](x, gate_view, out, n, block)
        return out
    return (x.float() * gate_view.float().sigmoid()).to(x.dtype)


if torch.cuda.is_available():
    @triton.jit(do_not_specialize=['FRAME'],
                do_not_specialize_on_alignment=['FRAME', 'TOKENS'])
    def _pack_step_embeddings(F, TOKENS, W, LATENT, OUT, FRAME, D: tl.constexpr,
                              FR: tl.constexpr, FC: tl.constexpr, WR: tl.constexpr, WC: tl.constexpr,
                              HAS_LATENT: tl.constexpr, LC: tl.constexpr, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        d = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        if row < FRAME:
            value = tl.load(F + row * FR + d * FC, d < D, 0)
            tl.store(OUT + row * D + d, value, d < D)
        else:
            token = tl.load(TOKENS + row - FRAME)
            if HAS_LATENT and token == -1:
                tl.store(OUT + row * D + d, tl.load(LATENT + d * LC, d < D, 0), d < D)
            else:
                tl.store(OUT + row * D + d, tl.load(W + token * WR + d * WC, d < D, 0), d < D)


def pack_step_embeddings(frame, tokens, weight, latent):
    rows, dim = frame.shape
    x = frame.new_empty((rows + len(tokens), dim))
    _pack_step_embeddings[(len(x), triton.cdiv(dim, 256))](
        frame, tokens, weight, latent, x, rows, dim, *frame.stride(), *weight.stride(),
        latent.numel() != 0, latent.stride(-1), 256)
    return x


if torch.cuda.is_available():
    @triton.jit(do_not_specialize=['ROWS', 'W', 'CAP', 'SPLITS'],
                do_not_specialize_on_alignment=['ROWS', 'W', 'CAP', 'SPLITS'])
    def _prefix(Q, K, V, DIR, OWNER, O, LSE, ROWS, H: tl.constexpr,
                W, CAP, D: tl.constexpr, SPLITS,
                SCALE: tl.constexpr, M: tl.constexpr, N: tl.constexpr, CHUNK: tl.constexpr):
        mi = tl.program_id(0) * M + tl.arange(0, M)
        branch_head = tl.program_id(1)
        split = tl.program_id(2)
        owner = tl.load(OWNER + branch_head // H)
        head = branch_head % H
        di = tl.arange(0, D)
        q = tl.load(Q + (branch_head * ROWS + mi[:, None]) * D + di[None, :],
                    mi[:, None] < ROWS, other=0)
        m = tl.full((M,), -float("inf"), tl.float32)
        z = tl.full((M,), 0, tl.float32)
        acc = tl.full((M, D), 0, tl.float32)
        # All launched splits contain at least one key.
        for tile in range(tl.cdiv(CHUNK, N)):
            logical = split * CHUNK + tile * N + tl.arange(0, N)
            slot = tl.load(DIR + logical, logical < W, other=0)
            ptr = (((owner * H + head) * CAP + slot[:, None]) * D + di[None, :])
            k = tl.load(K + ptr, logical[:, None] < W, other=0)
            v = tl.load(V + ptr, logical[:, None] < W, other=0)
            scores = tl.dot(q, tl.trans(k)) * SCALE
            scores = tl.where(logical[None, :] < W, scores, -float("inf"))
            new_m = tl.maximum(m, tl.max(scores, axis=1))
            w = tl.exp(scores - new_m[:, None])
            correction = tl.exp(m - new_m)
            z = z * correction + tl.sum(w, axis=1)
            acc = acc * correction[:, None] + tl.dot(w.to(v.dtype), v)
            m = new_m
        row = (branch_head * SPLITS + split) * ROWS + mi
        tl.store(O + row[:, None] * D + di[None, :], acc / z[:, None], mi[:, None] < ROWS)
        tl.store(LSE + row, m + tl.log(z), mi < ROWS)


    @triton.jit(do_not_specialize=['ROWS', 'CAP', 'SPLITS'],
                do_not_specialize_on_alignment=['ROWS', 'CAP', 'SPLITS', 'W_PTR'])
    def _prefix_wptr(Q, K, V, DIR, W_PTR, OWNER, O, LSE, ROWS, H: tl.constexpr,
                     CAP, D: tl.constexpr, SPLITS,
                     SCALE: tl.constexpr, M: tl.constexpr, N: tl.constexpr, CHUNK: tl.constexpr):
        W = tl.load(W_PTR)
        mi = tl.program_id(0) * M + tl.arange(0, M)
        branch_head = tl.program_id(1)
        split = tl.program_id(2)
        owner = tl.load(OWNER + branch_head // H)
        head = branch_head % H
        di = tl.arange(0, D)
        q = tl.load(Q + (branch_head * ROWS + mi[:, None]) * D + di[None, :],
                    mi[:, None] < ROWS, other=0)
        m = tl.full((M,), -float("inf"), tl.float32)
        z = tl.full((M,), 0, tl.float32)
        acc = tl.full((M, D), 0, tl.float32)
        for tile in range(tl.cdiv(tl.minimum(CHUNK, tl.maximum(W - split * CHUNK, 0)), N)):
            logical = split * CHUNK + tile * N + tl.arange(0, N)
            slot = tl.load(DIR + logical, logical < W, other=0)
            ptr = (((owner * H + head) * CAP + slot[:, None]) * D + di[None, :])
            k = tl.load(K + ptr, logical[:, None] < W, other=0)
            v = tl.load(V + ptr, logical[:, None] < W, other=0)
            scores = tl.dot(q, tl.trans(k)) * SCALE
            scores = tl.where(logical[None, :] < W, scores, -float("inf"))
            new_m = tl.maximum(m, tl.max(scores, axis=1))
            finite = tl.where(new_m == -float("inf"), 0.0, new_m)
            w = tl.exp(scores - finite[:, None])
            correction = tl.exp(m - finite)
            z = z * correction + tl.sum(w, axis=1)
            acc = acc * correction[:, None] + tl.dot(w.to(v.dtype), v)
            m = new_m
        row = (branch_head * SPLITS + split) * ROWS + mi
        denom = tl.maximum(z, 1.0)
        tl.store(O + row[:, None] * D + di[None, :], acc / denom[:, None], mi[:, None] < ROWS)
        tl.store(LSE + row, tl.where(z > 0, m + tl.log(denom), -float("inf")), mi < ROWS)


def indexed_prefix(q, keys, values, slots, owners, scale):
    b, h, rows, d = q.shape
    width, chunk = slots.numel(), 512
    splits = triton.cdiv(width, chunk)
    partial = torch.empty((b, h, splits, rows, d), dtype=torch.float32, device=q.device)
    lse = torch.empty(partial.shape[:-1], dtype=torch.float32, device=q.device)
    _prefix[(triton.cdiv(rows, 16), b * h, splits)](
        q.contiguous(), keys, values, slots, owners, partial, lse, rows, h, width,
        keys.size(2), d, splits, scale, 16, 32, chunk)
    total = lse.logsumexp(2)
    mass = (lse - total.unsqueeze(2)).exp()
    return (partial * mass.unsqueeze(-1)).sum(2).to(q.dtype), total


def gathered_prefix(q, keys, values, slots, groups, scratch, scale):
    """Gather once per owner and layer. Fold all of an owner's queries into flash rows."""
    n, h, rows, d = q.shape
    output, lse = torch.empty_like(q), q.new_empty((n, h, rows), dtype=torch.float32)
    k, v = scratch
    for owner, branches in groups:
        torch.index_select(keys[owner:owner + 1], 2, slots, out=k)
        torch.index_select(values[owner:owner + 1], 2, slots, out=v)
        folded = q.index_select(0, branches).transpose(0, 1).reshape(1, h, -1, d)
        o, l = window_attention(folded, k, v, scale)
        output.index_copy_(0, branches, o.reshape(h, -1, rows, d).transpose(0, 1))
        l = l[..., :folded.size(2)]
        lse.index_copy_(0, branches, l.reshape(h, -1, rows).transpose(0, 1))
    return output, lse


def inplace_slot_prefix(q, keys, values, slots, valid_width, owners, scale, page_size=256):
    """Zero-full-gather-copy ring-KV reader using in-place slot/page table indexing.

    On CUDA, executes split-K in-place Triton slot loads directly from `(keys, values)`
    with device-side `valid_width` loading (zero `.item()` host sync, 100% CUDA Graph safe!).
    On CPU / fallback, tiles over `slots[:valid_width]` in bounded pages (`page_size`),
    updating online FlashAttention `(m, z, acc)` statistics without ever materializing
    a full 30k `(W, kh, D)` temporary KV copy or touching unreferenced NaN ring slots.
    """
    b, kh, rows, d = q.shape
    if slots.numel() == 0:
        return (
            torch.zeros_like(q),
            torch.full((b, kh, rows), -float("inf"), dtype=torch.float32, device=q.device),
        )
    if q.is_cuda and torch.cuda.is_available():
        w_ptr = (valid_width.reshape(1).to(torch.int32)
                 if isinstance(valid_width, torch.Tensor)
                 else torch.tensor([int(valid_width)], device=q.device, dtype=torch.int32))
        chunk = 512
        splits = triton.cdiv(slots.numel(), chunk)
        partial = torch.empty((b, kh, splits, rows, d), dtype=torch.float32, device=q.device)
        lse = torch.empty(partial.shape[:-1], dtype=torch.float32, device=q.device)
        _prefix_wptr[(triton.cdiv(rows, 16), b * kh, splits)](
            q.contiguous(), keys, values, slots, w_ptr, owners, partial, lse,
            rows, kh, keys.size(2), d, splits, scale, 16, 32, chunk)
        total = lse.logsumexp(2)
        finite_total = torch.where(torch.isinf(total), torch.zeros_like(total), total)
        mass = torch.where(torch.isinf(lse), torch.zeros_like(lse), (lse - finite_total.unsqueeze(2)).exp())
        return (partial * mass.unsqueeze(-1)).sum(2).to(q.dtype), total

    w = int(valid_width.item()) if isinstance(valid_width, torch.Tensor) else int(valid_width)
    if w <= 0:
        return (
            torch.zeros_like(q),
            torch.full((b, kh, rows), -float("inf"), dtype=torch.float32, device=q.device),
        )
    active_slots = slots[:w]

    qf = q.float()
    m = torch.full((b, kh, rows), -float("inf"), dtype=torch.float32, device=q.device)
    z = torch.zeros((b, kh, rows), dtype=torch.float32, device=q.device)
    acc = torch.zeros((b, kh, rows, d), dtype=torch.float32, device=q.device)
    owners_list = owners.tolist()
    unique_owners = sorted(set(owners_list))
    owner_rows = {
        ow: torch.tensor([ idx for idx, x in enumerate(owners_list) if x == ow ], dtype=torch.long, device=q.device)
        for ow in unique_owners
    }
    for start in range(0, w, page_size):
        page_slots = active_slots[start : min(w, start + page_size)]
        for ow in unique_owners:
            b_ix = owner_rows[ow]
            # Page-bounded view (<= page_size slots, never the 30k window)
            k_page = keys[ow].index_select(1, page_slots).float()    # (kh, P, d)
            v_page = values[ow].index_select(1, page_slots).float()  # (kh, P, d)
            q_ow = qf.index_select(0, b_ix)                          # (nb, kh, rows, d)
            scores = torch.einsum("bhrd,hpd->bhrp", q_ow, k_page) * scale
            m_old = m.index_select(0, b_ix)
            m_new = torch.maximum(m_old, scores.amax(dim=-1))
            finite = torch.where(torch.isinf(m_new), torch.zeros_like(m_new), m_new)
            weights = torch.exp(scores - finite.unsqueeze(-1))
            corr = torch.exp(m_old - finite)
            z_new = z.index_select(0, b_ix) * corr + weights.sum(dim=-1)
            acc_new = acc.index_select(0, b_ix) * corr.unsqueeze(-1) + torch.einsum("bhrp,hpd->bhrd", weights, v_page)
            m.index_copy_(0, b_ix, m_new)
            z.index_copy_(0, b_ix, z_new)
            acc.index_copy_(0, b_ix, acc_new)
    denom = z.clamp_min(1e-30)
    out = (acc / denom.unsqueeze(-1)).to(q.dtype)
    lse = torch.where(z > 0, m + torch.log(denom), torch.full_like(m, -float("inf")))
    return out, lse


def attention(q, k, v, keys, values, slots, owners, groups, scratch, backend, scale):
    b, h, length, d = q.shape
    kh = k.size(1)
    repeat = h // kh
    if not slots.numel():
        return F.scaled_dot_product_attention(q, k.repeat_interleave(repeat, 1),
                                              v.repeat_interleave(repeat, 1),
                                              is_causal=True, scale=scale)
    folded = q.reshape(b, kh, repeat * length, d)
    if backend == "inplace":
        prefix, lw = inplace_slot_prefix(folded, keys, values, slots, slots.numel(), owners, scale)
    elif backend == "indexed":
        prefix, lw = indexed_prefix(folded, keys, values, slots, owners, scale)
    else:
        prefix, lw = gathered_prefix(folded, keys, values, slots, groups, scratch, scale)
    i = torch.arange(length, device=q.device)
    scores = (folded.float() @ k.float().transpose(-2, -1)) * scale
    scores.masked_fill_(i[None] > i.repeat(repeat)[:, None], -torch.inf)
    ll = scores.logsumexp(-1)
    local = (scores - ll.unsqueeze(-1)).exp() @ v.float()
    total = torch.logaddexp(lw, ll)
    out = prefix.float() * (lw - total).exp().unsqueeze(-1) + local * (ll - total).exp().unsqueeze(-1)
    return out.to(q.dtype).reshape_as(q)


if torch.cuda.is_available():
    @triton.jit(do_not_specialize=['W', 'CAP'],
                do_not_specialize_on_alignment=['W', 'CAP', 'DIR'])
    def _rotate(K, DIR, COS, SIN, W, CAP, D: tl.constexpr, HALF: tl.constexpr,
                BLOCK: tl.constexpr):
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        valid = i < W * HALF
        slot = tl.load(DIR + i // HALF, valid, other=0)
        freq = i % HALF
        ptr = K + (tl.program_id(1) * CAP + slot) * D + freq
        a = tl.load(ptr, valid, other=0).to(tl.float32)
        b = tl.load(ptr + HALF, valid, other=0).to(tl.float32)
        c, s = tl.load(COS + freq), tl.load(SIN + freq)
        tl.store(ptr, a * c - b * s, valid)
        tl.store(ptr + HALF, b * c + a * s, valid)


def rotate_slots(keys, slots, inv_freq, shift, backend):
    angle = -shift * inv_freq
    if backend == "indexed" and slots.is_cuda and torch.cuda.is_available():
        c, s = angle.cos(), angle.sin()
        if slots.numel():
            for key in keys:
                _rotate[(triton.cdiv(slots.numel()*c.numel(), 256), key.size(0)*key.size(1))](
                    key, slots, c, s, slots.numel(), key.size(2), key.size(3), c.numel(), 256,
                    enable_fp_fusion=False)
        return
    cos, sin = angle.cos().repeat(2), angle.sin().repeat(2)
    for key in keys:
        part = key[..., :cos.numel()]
        x = part.index_select(2, slots).float()
        a, b = x.chunk(2, -1)
        part.index_copy_(2, slots, (x * cos + torch.cat((-b, a), -1) * sin).to(key.dtype))


if torch.cuda.is_available():
    @triton.jit(do_not_specialize=['LENGTH', 'SB', 'SC', 'ST', 'ZB', 'ZT', 'ZC'],
                do_not_specialize_on_alignment=['LENGTH', 'SB', 'SC', 'ST', 'ZB', 'ZT', 'ZC', 'CONV', 'Z'])
    def _pack_read_qkv(CONV, Z, Q, K, V, ZOUT, LENGTH, KH: tl.constexpr, VH: tl.constexpr,
                       KD: tl.constexpr, VD: tl.constexpr, SB, SC,
                       ST, ZB, ZT, ZC,
                       BT: tl.constexpr, BC: tl.constexpr):
        b = tl.program_id(2)
        t = tl.program_id(0) * BT + tl.arange(0, BT)
        c = tl.program_id(1) * BC + tl.arange(0, BC)
        base = CONV + b * SB + t[:, None] * ST
        row = b * LENGTH + t
        if tl.program_id(1) * BC < VH * KD:
            src = c // KD // (VH // KH) * KD + c % KD
            mask = (t[:, None] < LENGTH) & (c[None, :] < VH * KD)
            ptr = base + src[None, :] * SC
            dst = row[:, None] * (VH * KD) + c[None, :]
            tl.store(Q + dst, tl.load(ptr, mask, 0), mask)
            tl.store(K + dst, tl.load(ptr + KH * KD * SC, mask, 0), mask)
        if tl.program_id(1) * BC < VH * VD:
            mask = (t[:, None] < LENGTH) & (c[None, :] < VH * VD)
            dst = row[:, None] * (VH * VD) + c[None, :]
            tl.store(V + dst, tl.load(base + (2 * KH * KD + c[None, :]) * SC, mask, 0), mask)
            tl.store(ZOUT + dst, tl.load(Z + b * ZB + t[:, None] * ZT + c[None, :] * ZC, mask, 0), mask)


def pack_read_qkv(conv, z, kh, vh, kd, vd):
    """Pack FLA operands and its norm gate, replicating grouped key heads."""
    batch, _, length = conv.shape
    q, k, v = (conv.new_empty((batch, length, vh, dim)) for dim in (kd, kd, vd))
    gate = z.new_empty(z.shape)
    _pack_read_qkv[(triton.cdiv(length, 16), triton.cdiv(vh * max(kd, vd), 64), batch)](
        conv, z, q, k, v, gate, length, kh, vh, kd, vd, *conv.stride(), *z.stride(), 16, 64)
    return q, k, v, gate


def _callable_on_tensor(kernel_obj, is_cuda: bool) -> bool:
    """True if `kernel_obj` exists and is either running on CUDA or is a non-Triton test spy."""
    if kernel_obj is None:
        return False
    return bool(is_cuda or not hasattr(kernel_obj, "src"))


def _cpu_safe_recurrent_gdn():
    from transformers.models.qwen3_5.modeling_qwen3_5 import torch_recurrent_gated_delta_rule
    # Unwrap `@use_kernel_func_from_hub_with_fallback("fused_recurrent_gated_delta_rule", "fla")`
    # so CPU unit tests inside GPU containers never dispatch CPU tensors into FLA Triton kernels!
    fn = torch_recurrent_gated_delta_rule
    while hasattr(fn, "__wrapped__"):
        fn = fn.__wrapped__
    return fn


def continuation(m, mixed, z, beta, g, seed, tail, write, pack_read=False, fp32_reference=False,
                 bucket_gdn=False, lengths=None, split=None):
    """One write batch or one bounded read tile. HF caches raw pre-convolution x."""
    if fp32_reference and mixed.dtype == torch.float32:
        chunk_gated_delta_rule = _cpu_safe_recurrent_gdn()
    else:
        try:
            from fla.ops.gated_delta_rule import chunk_gated_delta_rule
            if not mixed.is_cuda and getattr(chunk_gated_delta_rule, "__module__", "").startswith("fla."):
                chunk_gated_delta_rule = _cpu_safe_recurrent_gdn()
        except ModuleNotFoundError:
            chunk_gated_delta_rule = _cpu_safe_recurrent_gdn()
    batch, length, _ = mixed.shape
    bn, bt = batch, length
    if (bucket_gdn or (not write and length > 65)) and mixed.dtype != torch.float32:
        bn = 1 << (batch - 1).bit_length()
        bt = 1 << (length - 1).bit_length()
    padded = (bn, bt) != (batch, length)
    raw = mixed.transpose(1, 2)
    width = m.conv_kernel_size
    fused_conv = resolve_causal_conv1d_fn(m, is_cuda=mixed.is_cuda)
    pack_read = pack_read and not write and _callable_on_tensor(globals().get("_pack_read_qkv"), mixed.is_cuda)
    if pack_read and fused_conv is not None:
        # Directly build the contiguous argument the fast convolution consumes.
        x = torch.cat((tail[..., tail.size(-1) - width + 1:], raw), -1)
    else:
        history = torch.cat((tail, raw), -1)
        x = history[..., history.size(-1) - length - width + 1:]
    if fused_conv is not None:
        # The installed HF fast path fuses SiLU before the BF16 store.
        if padded:
            x = F.pad(x, (0, bt - length, 0, 0, 0, bn - batch))
        conv = fused_conv(x.contiguous(), m.conv1d.weight.squeeze(1), m.conv1d.bias,
                          activation=getattr(m, "activation", "silu"))[..., -bt:]
        if padded:
            conv = conv[:batch, :, :length]
    else:
        conv = F.silu(F.conv1d(x, m.conv1d.weight, m.conv1d.bias, groups=x.size(1)))
    if lengths is not None:
        # Trailing rows in the captured bucket must be exact recurrent no-ops.
        padding = torch.arange(length, device=mixed.device)[None, :] >= lengths[:, None]
        beta = beta.masked_fill(padding[..., None], 0)
        g = g.masked_fill(padding[..., None], 0)
        conv = conv.masked_fill(padding[:, None, :], 0)
    if pack_read:
        q, k, v, z = pack_read_qkv(conv, z, m.key_dim // m.head_k_dim, m.value_dim // m.head_v_dim,
                                   m.head_k_dim, m.head_v_dim)
    else:
        q, k, v = conv.transpose(1, 2).split((m.key_dim, m.key_dim, m.value_dim), -1)
        q = q.reshape(batch, length, -1, m.head_k_dim)
        k = k.reshape_as(q)
        v = v.reshape(batch, length, -1, m.head_v_dim)
        repeat = v.size(2) // q.size(2)
        if repeat > 1:
            q, k = q.repeat_interleave(repeat, 2), k.repeat_interleave(repeat, 2)
    # FLA owns its own Triton specializers. Submit only bucket shapes at this
    # boundary. A zero log-decay and zero update leave the terminal state intact.
    if padded:
        def pad(t):
            return F.pad(t, (0, 0) * (t.ndim - 2) + (0, bt - length, 0, bn - batch))
        q, k, v, g, beta, z = map(pad, (q, k, v, g, beta, z))
        if bn != batch:
            seed = F.pad(seed, (0, 0) * (seed.ndim - 1) + (0, bn - batch))
    o, state = chunk_gated_delta_rule(q.contiguous(), k.contiguous(), v.contiguous(),
                                      g=g.contiguous(), beta=beta.contiguous(), initial_state=seed,
                                      output_final_state=write, use_qk_l2norm_in_kernel=True)
    o = m.norm(o.reshape(-1, m.head_v_dim), z.reshape(-1, m.head_v_dim))
    if padded:
        o = o.reshape(bn, bt, -1)[:batch, :length]
        if state is not None:
            state = state[:batch]
    final_tail = None
    if write:
        if lengths is None:
            final_tail = history[..., -tail.size(-1):].contiguous()
        else:
            if split is not None:
                split.begin("export")
            end = lengths[:, None] + torch.arange(tail.size(-1), device=tail.device)
            final_tail = history.gather(2, end[:, None].expand_as(tail))
            if split is not None:
                split.end()
    return o.reshape(batch, length, -1), state, final_tail


def prefix_schedule(segments, repeat, tile, device, backend, fixed_spans=True, asynchronous=False):
    def tensor(rows, dtype):
        if asynchronous:
            from glance_stream.engine.gated import stage
            return stage(rows, device, dtype)
        return torch.tensor(rows, device=device, dtype=dtype)
    if backend == "shared":
        schedule = owner_tiles(segments, repeat, tile)
        return (), tuple(tensor(v, torch.int32) for v in schedule)
    spec, schedule = prefix_tiles(segments, repeat, tile, backend, fixed_spans)
    dtype = torch.int32 if (backend == "indexed" and torch.cuda.is_available()) else torch.long
    return spec, tuple(tensor(rows, dtype) for rows in schedule)


if torch.cuda.is_available():
    @triton.jit(do_not_specialize=['ROWS', 'QROW', 'QHEAD', 'CAP', 'CHUNK'],
                do_not_specialize_on_alignment=['ROWS', 'QROW', 'QHEAD', 'CAP', 'CHUNK'])
    def _dual_prefix(Q, K, V, OLD, POST, WIDTHS, TILES, OUT, LSE,
                     ROWS, H: tl.constexpr, G: tl.constexpr,
                     QROW, QHEAD, CAP, D: tl.constexpr,
                     SCALE: tl.constexpr, M: tl.constexpr, N: tl.constexpr, CHUNK):
        desc = TILES + tl.program_id(0) * 4
        r = tl.load(desc) + tl.arange(0, M)
        end = tl.load(desc + 1)
        owner = tl.load(desc + 2)
        view = tl.load(desc + 3)
        w = tl.load(WIDTHS + view)
        head, split = tl.program_id(1), tl.program_id(2)
        d = tl.arange(0, D)
        q = tl.load(Q + ((r // G) * QROW + (head * G + r % G) * QHEAD)[:, None] + d[None, :],
                    r[:, None] < end, other=0)
        acc = tl.full((M, D), 0, tl.float32)
        mass = tl.full((M,), 0, tl.float32)
        peak = tl.full((M,), -float("inf"), tl.float32)
        directory = tl.where(view == 0, OLD, POST)
        for tile in range(tl.cdiv(tl.minimum(tl.maximum(w - split * CHUNK, 0), CHUNK), N)):
            j = split * CHUNK + tile * N + tl.arange(0, N)
            slot = tl.load(directory + j, j < w, other=0)
            addr = (((owner * H + head) * CAP + slot[:, None]) * D + d[None, :])
            k = tl.load(K + addr, j[:, None] < w, other=0)
            v = tl.load(V + addr, j[:, None] < w, other=0)
            logits = tl.where(j[None, :] < w, tl.dot(q, tl.trans(k)) * SCALE, -float("inf"))
            new = tl.maximum(peak, tl.max(logits, 1))
            weights = tl.exp(logits - new[:, None])
            corr = tl.exp(peak - new)
            mass = mass * corr + tl.sum(weights, 1)
            acc = acc * corr[:, None] + tl.dot(weights.to(v.dtype), v)
            peak = new
        idx = ((split * ROWS + r // G) * H + head) * G + r % G
        tl.store(OUT + idx[:, None] * D + d[None, :], acc / tl.maximum(mass, 1.)[:, None], r[:, None] < end)
        tl.store(LSE + idx, peak + tl.log(tl.maximum(mass, 1.)), r < end)


    @triton.jit(do_not_specialize=['ROWS', 'S'],
                do_not_specialize_on_alignment=['ROWS', 'S'])
    def _reduce_prefix(P, L, O, LOG, ROWS, D: tl.constexpr,
                       S, PAD: tl.constexpr):
        row = tl.program_id(0)
        s = tl.arange(0, PAD)
        d = tl.arange(0, D)
        idx = s * ROWS + row
        l = tl.load(L + idx, s < S, other=-float("inf"))
        mx = tl.max(l, 0)
        weights = tl.exp(l - tl.where(mx == -float("inf"), 0., mx))
        z = tl.sum(weights, 0)
        p = tl.load(P + idx[:, None] * D + d[None, :], s[:, None] < S, other=0)
        tl.store(O + row * D + d, tl.sum(weights[:, None] * p, 0) / tl.maximum(z, 1.))
        tl.store(LOG + row, mx + tl.log(tl.maximum(z, 1.)))


    @triton.jit(do_not_specialize=['OWNER', 'CAP'],
                do_not_specialize_on_alignment=['OWNER', 'CAP', 'W'])
    def _gather_view(K, V, DIR, W, KO, VO, OWNER, H: tl.constexpr,
                     CAP, D: tl.constexpr, TILE: tl.constexpr):
        j = tl.program_id(0) * TILE + tl.arange(0, TILE)
        h = tl.program_id(1)
        d = tl.arange(0, D)
        live = j < tl.load(W)
        slot = tl.load(DIR + j, live, other=0)
        src = ((OWNER * H + h) * CAP + slot[:, None]) * D + d[None, :]
        dst = (j[:, None] * H + h) * D + d[None, :]
        # Only the empty-prefix flash call consumes the dummy at j=0.
        store = (live | (j == 0))[:, None]
        tl.store(KO + dst, tl.load(K + src, live[:, None], other=0), store)
        tl.store(VO + dst, tl.load(V + src, live[:, None], other=0), store)


def prefix_scratch(q, keys, width, spec, indices, widths):
    shape = (width, keys.size(1), keys.size(-1))
    # Build flash offsets once for the decoder traversal, outside the layer loop.
    cu_k = [F.pad(w.clamp_min(1), (1, 0)) for w in widths.split(1)]
    ends = torch.arange(2, device=q.device, dtype=torch.int32)
    cu_q = {n: ends*n for n in {len(ix) for ix in indices}}
    sequences = [(cu_q[len(ix)], cu_k[view]) for (_, view, _), ix in zip(spec, indices)]
    return q.new_empty(shape), q.new_empty(shape), sequences


def packed_prefix(q, keys, values, old, post, widths, spec, indices, scratch, tuning, scale, backend=None):
    if backend == "inplace" or (not q.is_cuda and scratch is None and not isinstance(tuning, (OwnerConfig, SharedConfig))):
        rows, heads, dim = q.shape
        kh = keys.size(1)
        repeat = heads // kh
        out = torch.empty_like(q, memory_format=torch.contiguous_format)
        lse = q.new_empty((rows, heads), dtype=torch.float32)
        for (owner, view, start), ix in zip(spec, indices):
            slots = (old, post)[view]
            w = widths[view]
            span = slice(start, start + len(ix))
            query = q[span] if start >= 0 else q.index_select(0, ix)
            folded = query.reshape(len(ix), kh, repeat, dim).permute(1, 2, 0, 3).reshape(1, kh, repeat * len(ix), dim)
            owners_t = torch.tensor([owner], dtype=torch.long, device=q.device)
            p_out, p_lse = inplace_slot_prefix(folded, keys, values, slots, w, owners_t, scale)
            o_view = p_out.reshape(kh, repeat, len(ix), dim).flatten(0, 1).transpose(0, 1)
            l_view = p_lse.reshape(heads, len(ix)).transpose(0, 1)
            if start >= 0:
                out[span].copy_(o_view)
                lse[span].copy_(l_view)
            else:
                out.index_copy_(0, ix, o_view)
                lse.index_copy_(0, ix, l_view)
        return out, lse
    if isinstance(tuning, OwnerConfig):
        from glance_stream.engine.owner_prefix import launch
        return launch(q, keys, values, old, widths, spec, indices, tuning, scale, scratch)
    if isinstance(tuning, SharedConfig):
        if not q.is_cuda:
            rows, heads, dim = q.shape
            kh = keys.size(1)
            repeat = heads // kh
            dual = widths.numel() == 3
            common = int(widths[0].item())
            post_w = int(widths[1].item()) if dual else common
            width = int(widths[2].item()) if dual else common
            live_slots = old[:width]
            owners_t, tokens_t = indices
            out = torch.zeros_like(q, memory_format=torch.contiguous_format)
            lse = torch.full((rows, heads), -float("inf"), device=q.device, dtype=torch.float32)
            j_idx = torch.arange(width, device=q.device)
            for tile_idx in range(owners_t.numel()):
                ow = int(owners_t[tile_idx].item())
                tok_row = tokens_t[tile_idx]
                for local_i in range(tok_row.numel()):
                    tk = int(tok_row[local_i].item())
                    if tk < 0:
                        continue
                    r = tk // 2
                    view = tk % 2
                    valid = (j_idx < post_w) if (dual and view == 1) else (((j_idx < common) | (j_idx >= post_w)) if dual else (j_idx < width))
                    if not valid.any():
                        continue
                    vs = live_slots[valid]
                    k_f = keys[ow, :, vs, :].float()
                    v_f = values[ow, :, vs, :].float()
                    q_r = q[r].float().view(kh, repeat, dim)
                    scores = torch.einsum("hrd,hsd->hrs", q_r, k_f) * scale
                    m_r = scores.amax(dim=-1)
                    p = (scores - m_r.unsqueeze(-1)).exp()
                    l_r = p.sum(dim=-1)
                    o_r = torch.einsum("hrs,hsd->hrd", p / l_r.unsqueeze(-1), v_f)
                    out[r] = o_r.reshape(heads, dim).to(q.dtype)
                    lse[r] = (m_r + l_r.log()).reshape(heads)
            return out, lse
        from glance_stream.engine.shared_prefix import launch
        return launch(q, keys, values, old, widths, indices, tuning, scale)
    rows, heads, dim = q.shape
    kh = keys.size(1)
    repeat = heads // kh
    single_span = len(spec) == 1 and spec[0][2] == 0
    if not single_span:
        out = torch.empty_like(q, memory_format=torch.contiguous_format)
        lse = q.new_empty((rows, heads), dtype=torch.float32)
    if scratch is None:
        chunk, m, n = tuning
        # Limit split workspace to ~64 MiB or a single full partial for large B/N.
        chunk, splits = prefix_partition(old.numel(), rows, heads, dim, chunk, n)
        part = q.new_empty((splits, rows, heads, dim), dtype=torch.float32)
        log = q.new_empty(part.shape[:-1], dtype=torch.float32)
        tiles, = indices
        _dual_prefix[(len(tiles), kh, splits)](
            q, keys, values, old, post, widths, tiles, part, log, rows, kh, repeat,
            q.stride(0), q.stride(1), keys.size(2), dim, scale, m, n, chunk)
        _reduce_prefix[(rows * heads,)](part, log, out, lse, rows * heads, dim,
                                         splits, triton.next_power_of_2(splits))
    else:
        k, v, sequences = scratch
        for (owner, view, start), ix, (cu_q, cu_k) in zip(spec, indices, sequences):
            slots = (old, post)[view]
            w = widths[view:view + 1]
            _gather_view[(triton.cdiv(slots.numel(), 16), kh)](
                keys, values, slots, w, k, v, owner, kh, keys.size(2), dim, 16)
            span = slice(start, start + len(ix))
            query = q[span] if start >= 0 else q.index_select(0, ix)
            # ATen varlen flash exposes both the output and natural-log LSE.
            result = torch.ops.aten._flash_attention_forward(
                query, k, v, cu_q, cu_k, len(ix), slots.numel(), 0., False, False, scale=scale)
            o, log = result[:2]
            log = log.reshape(heads, -1)[:, :len(ix)].T
            log = log.masked_fill(w == 0, -torch.inf)
            if single_span:
                return o, log
            if start >= 0:
                out[span].copy_(o)
                lse[span].copy_(log)
            else:
                out.index_copy_(0, ix, o)
                lse.index_copy_(0, ix, log)
    return out, lse


if torch.cuda.is_available():
    @triton.jit(do_not_specialize=['SIZE', 'LENGTH'],
                do_not_specialize_on_alignment=['SIZE', 'LENGTH', 'PREFIX', 'LW', 'OUT'])
    def _merge_triangle(PREFIX, LW, LOCAL, LL, OUT, SIZE, HEADS: tl.constexpr,
                        LENGTH, D: tl.constexpr, M: tl.constexpr):
        # LOCAL is block/head/token-major. Write its merge directly in projection order.
        row = tl.program_id(0) * M + tl.arange(0, M)
        token = row // HEADS
        local_row = ((token // LENGTH * HEADS + row % HEADS) * LENGTH + token % LENGTH)
        valid = row < SIZE * HEADS
        lp = tl.load(LW + row, valid, 0)
        ll = tl.load(LL + local_row, valid, 0)
        total = tl.maximum(lp, ll) + tl.log(1. + tl.exp(-tl.abs(lp - ll)))
        d = tl.arange(0, D)
        p = tl.load(PREFIX + row[:, None] * D + d[None, :], valid[:, None], 0).to(tl.float32)
        loc = tl.load(LOCAL + local_row[:, None] * D + d[None, :], valid[:, None], 0)
        tl.store(OUT + row[:, None] * D + d[None, :],
                 p * tl.exp(lp - total)[:, None] + loc * tl.exp(ll - total)[:, None], valid[:, None])

    @triton.jit(do_not_specialize=['SIZE', 'LENGTH'],
                do_not_specialize_on_alignment=['SIZE', 'LENGTH', 'PREFIX', 'LW', 'OUT', 'GATE'])
    def _merge_triangle_gated(PREFIX, LW, LOCAL, LL, GATE, OUT, SIZE, HEADS: tl.constexpr,
                              LENGTH, D: tl.constexpr, M: tl.constexpr):
        row = tl.program_id(0) * M + tl.arange(0, M)
        token = row // HEADS
        local_row = ((token // LENGTH * HEADS + row % HEADS) * LENGTH + token % LENGTH)
        valid = row < SIZE * HEADS
        lp = tl.load(LW + row, valid, 0)
        ll = tl.load(LL + local_row, valid, 0)
        total = tl.maximum(lp, ll) + tl.log(1. + tl.exp(-tl.abs(lp - ll)))
        d = tl.arange(0, D)
        p = tl.load(PREFIX + row[:, None] * D + d[None, :], valid[:, None], 0).to(tl.float32)
        loc = tl.load(LOCAL + local_row[:, None] * D + d[None, :], valid[:, None], 0)
        g = tl.load(GATE + row[:, None] * D + d[None, :], valid[:, None], 0).to(tl.float32)
        merged = (p * tl.exp(lp - total)[:, None] + loc * tl.exp(ll - total)[:, None]) * tl.sigmoid(g)
        tl.store(OUT + row[:, None] * D + d[None, :], merged, valid[:, None])


def triangle_masks(regions, repeat, device):
    masks = {}
    for length in {length for _, length in regions}:
        ar = torch.arange(length, device=device)
        masks[length] = ar[None] > ar.repeat(repeat)[:, None]
    return masks


def step_attention(q, k, v, slabs, old, post, widths, regions, spec, indices, scratch, tuning, scale, masks=None,
                   prefix_result=None, packed=None, split=None, gate=None, backend=None, tiered_layer=None):
    """One prefix invocation for all blocks. Each local triangle has its own origin."""
    if prefix_result is not None:
        prefix, lw = prefix_result
    elif tiered_layer is not None:
        from glance_stream.engine.wave2_kernels import launch_tiered_shared_prefix
        prefix, lw = launch_tiered_shared_prefix(q, tiered_layer, old, widths, indices, tuning, scale)
    else:
        prefix, lw = packed_prefix(q, *slabs, old, post, widths, spec, indices, scratch, tuning, scale, backend=backend)
    start, outputs = 0, []
    repeat = q.size(1) // k.size(1)
    shared = isinstance(tuning, (SharedConfig, OwnerConfig)) and _callable_on_tensor(globals().get("_merge_triangle"), q.is_cuda)
    has_gated_kernel = gate is not None and gate.is_contiguous() and _callable_on_tensor(globals().get("_merge_triangle_gated"), q.is_cuda)
    if shared and packed is None:
        packed = torch.empty_like(prefix)
    if masks is None:
        masks = triangle_masks(regions, repeat, q.device)
    for count, length in (regions if split is None else split.time_detail_regions(regions)):
        size = count * length
        sl = slice(start, start + size)
        start += size
        def block(t):
            return t[sl].unflatten(0, (count, length)).transpose(1, 2)
        qb, kb, vb = block(q), block(k), block(v)
        folded = qb.reshape(count, k.size(1), repeat * length, q.size(-1))
        score = folded.float() @ kb.float().transpose(-1, -2) * scale
        score.masked_fill_(masks[length], -torch.inf)
        ll = score.logsumexp(-1)
        local = (score - ll.unsqueeze(-1)).exp() @ vb.float()
        if shared:
            if has_gated_kernel:
                _merge_triangle_gated[(triton.cdiv(size * q.size(1), 16),)](
                    prefix[sl], lw[sl], local, ll, gate.reshape_as(prefix)[sl], packed[sl],
                    size, q.size(1), length, q.size(-1), 16, enable_fp_fusion=False)
            else:
                _merge_triangle[(triton.cdiv(size * q.size(1), 16),)](
                    prefix[sl], lw[sl], local, ll, packed[sl], size, q.size(1), length, q.size(-1),
                    16, enable_fp_fusion=False)
            continue
        lp = block(lw).reshape_as(ll)
        total = torch.logaddexp(lp, ll)
        o = block(prefix).reshape_as(local) * (lp - total).exp().unsqueeze(-1)
        o = o + local * (ll - total).exp().unsqueeze(-1)
        merged = o.to(q.dtype).reshape_as(qb).transpose(1, 2).reshape(size, -1)
        if gate is not None:
            merged = fused_sigmoid_mul(merged, gate.reshape(len(q), -1)[sl])
        outputs.append(merged)
    if shared:
        out_flat = packed.flatten(1)
        if gate is not None and not has_gated_kernel:
            out_flat = fused_sigmoid_mul(out_flat, gate)
        return out_flat
    return torch.cat(outputs) if len(outputs) > 1 else outputs[0]
