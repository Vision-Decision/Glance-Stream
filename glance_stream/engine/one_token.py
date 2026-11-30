"""One-token depthwise convolution and addressed gated delta recurrence."""

import torch
import torch.nn.functional as F

if torch.cuda.is_available():

    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice

    @triton.jit(do_not_specialize=["ROW"], do_not_specialize_on_alignment=["ROW", "X"])
    def _one_conv(
        X,
        W,
        BIAS,
        HIST,
        NEXT,
        SLOT,
        SRC,
        DST,
        Y,
        C: tl.constexpr,
        WIDTH: tl.constexpr,
        TAIL: tl.constexpr,
        ROW,
        BIAS_ON: tl.constexpr,
        ROUND_CONV: tl.constexpr,
        TILE: tl.constexpr,
    ):
        b = tl.program_id(0)
        c = tl.program_id(1) * TILE + tl.arange(0, TILE)
        live = tl.load(SLOT + b) != 0
        src, dst = tl.load(SRC + b), tl.load(DST + b)
        valid = live & (c < C)
        raw = tl.load(X + b * ROW + c, valid, 0)
        acc = tl.full((TILE,), 0, tl.float32)
        for i in tl.static_range(TAIL):
            if i + 1 < TAIL:
                successor = tl.load(HIST + (src * C + c) * TAIL + i + 1, valid, 0)
            else:
                successor = raw
            tl.store(NEXT + (dst * C + c) * TAIL + i, successor, valid)
        for j in tl.static_range(WIDTH):
            if j + 1 < WIDTH:
                x = tl.load(HIST + (src * C + c) * TAIL + TAIL - WIDTH + 1 + j, valid, 0)
            else:
                x = raw
            acc += x.to(tl.float32) * tl.load(W + c * WIDTH + j, c < C, 0).to(tl.float32)
        if BIAS_ON:
            acc += tl.load(BIAS + c, c < C, 0).to(tl.float32)
        if ROUND_CONV:
            acc = acc.to(X.dtype.element_ty).to(tl.float32)
        tl.store(Y + b * C + c, acc * tl.sigmoid(acc), c < C)

    @triton.jit
    def _normalize_qk(Y, KD: tl.constexpr, C: tl.constexpr, TILE: tl.constexpr):
        # State-slot-only control: identical BF16 normalization, separate launch.
        row = tl.program_id(0)
        head = tl.program_id(1)
        d = tl.arange(0, TILE)
        ptr = Y + row * C + head * KD + d
        x = tl.load(ptr, d < KD, 0).to(tl.float32)
        tl.store(ptr, x * tl.rsqrt(tl.sum(x * x, 0) + 1.0e-6), d < KD)

    @triton.jit(do_not_specialize=["BS", "GS"], do_not_specialize_on_alignment=["BS", "GS", "BETA", "DECAY"])
    def _one_delta(
        Y,
        BETA,
        DECAY,
        A_LOG,
        DT,
        STATE,
        NEXT,
        SLOT,
        SRC,
        DST,
        O,
        RAW: tl.constexpr,
        KH: tl.constexpr,
        VH: tl.constexpr,
        KD: tl.constexpr,
        VD: tl.constexpr,
        BS,
        GS,
        BK: tl.constexpr,
        BV: tl.constexpr,
    ):
        b, h = tl.program_id(0), tl.program_id(1)
        col = tl.program_id(2) * BV + tl.arange(0, BV)
        key = tl.arange(0, BK)
        live = tl.load(SLOT + b) != 0
        src, dst = tl.load(SRC + b), tl.load(DST + b)
        row = Y + b * (2 * KH * KD + VH * VD)
        ptr = row + (h // (VH // KH)) * KD + key
        q = tl.load(ptr, key < KD, 0).to(tl.float32)
        k = tl.load(ptr + KH * KD, key < KD, 0).to(tl.float32)
        v = tl.load(row + 2 * KH * KD + h * VD + col, col < VD, 0).to(tl.float32)
        if RAW:
            q = (q * tl.rsqrt(tl.sum(q * q, 0) + 1.0e-6)).to(Y.dtype.element_ty).to(tl.float32)
            k = (k * tl.rsqrt(tl.sum(k * k, 0) + 1.0e-6)).to(Y.dtype.element_ty).to(tl.float32)
        q *= KD**-0.5
        offset = (h * KD + key[:, None]) * VD + col[None, :]
        valid = live & (key[:, None] < KD) & (col[None, :] < VD)
        s = tl.load(STATE + src * VH * KD * VD + offset, valid, 0)
        beta = tl.load(BETA + b * BS + h).to(tl.float32)
        g = tl.load(DECAY + b * GS + h).to(tl.float32)
        if RAW:
            beta = tl.sigmoid(beta).to(BETA.dtype.element_ty).to(tl.float32)
            x = g + tl.load(DT + h).to(tl.float32)
            sp = tl.maximum(x, 0.0) + libdevice.log1p(tl.exp(-tl.abs(x)))
            g = -tl.exp(tl.load(A_LOG + h).to(tl.float32)) * sp
        s *= tl.exp(g)
        delta = (v - tl.sum(s * k[:, None], 0)) * beta
        s += k[:, None] * delta[None, :]
        tl.store(NEXT + dst * VH * KD * VD + offset, s, valid)
        tl.store(O + (b * VH + h) * VD + col, tl.sum(s * q[:, None], 0), col < VD)

    @triton.jit(do_not_specialize=["ZR"], do_not_specialize_on_alignment=["ZR", "GATE"])
    def _one_gated_norm(
        O,
        GATE,
        W,
        OUT,
        V: tl.constexpr,
        HEADS: tl.constexpr,
        ZR,
        EPS: tl.constexpr,
        TILE: tl.constexpr,
    ):
        b, h = tl.program_id(0), tl.program_id(1)
        d = tl.arange(0, TILE)
        row = (b * HEADS + h) * V + d
        x = tl.load(O + row, d < V, 0).to(tl.float32)
        z = tl.load(GATE + b * ZR + h * V + d, d < V, 0).to(tl.float32)
        # HF rounds the normalized value and then the weighted value to the
        # activation dtype before multiplying by the FP32 SiLU gate.
        normalized = (x * tl.rsqrt(tl.sum(x * x, 0) / V + EPS)).to(O.dtype.element_ty)
        w = tl.load(W + d, d < V, 0)
        scaled = (normalized.to(tl.float32) * w.to(tl.float32)).to(O.dtype.element_ty)
        tl.store(OUT + row, scaled.to(tl.float32) * (z * tl.sigmoid(z)), d < V)


def one_token(m, parts, current, successor, slots, src, dst, *, raw_gates):
    """Address both state planes directly. A value tile owns every key for its columns."""
    mixed, z, beta, decay = parts
    state, hist = current
    next_state, next_hist = successor
    n, _, channels = mixed.shape
    _, vh, kd, vd = state.shape
    kh, width = m.key_dim // kd, m.conv_kernel_size
    if mixed.is_cuda:
        conv = mixed.new_empty((n, channels))
        _one_conv[(n, triton.cdiv(channels, 128))](
            mixed,
            m.conv1d.weight,
            m.conv1d.bias,
            hist,
            next_hist,
            slots,
            src,
            dst,
            conv,
            channels,
            width,
            hist.size(-1),
            mixed.stride(0),
            m.conv1d.bias is not None,
            getattr(m, "causal_conv1d_fn", None) is None,
            128,
        )
        if not raw_gates:
            _normalize_qk[(n, 2 * kh)](conv, kd, channels, triton.next_power_of_2(kd))
        value = mixed.new_empty((n, vh, vd))
        _one_delta[(n, vh, triton.cdiv(vd, 16))](
            conv,
            beta,
            decay,
            m.A_log if raw_gates else None,
            m.dt_bias if raw_gates else None,
            state,
            next_state,
            slots,
            src,
            dst,
            value,
            raw_gates,
            kh,
            vh,
            kd,
            vd,
            beta.stride(0),
            decay.stride(0),
            triton.next_power_of_2(kd),
            16,
        )
    else:
        # Tiny CPU evaluator uses exactly the same raw-tail and state addresses.
        if raw_gates:
            beta = beta.sigmoid()
            decay = -m.A_log.float().exp() * F.softplus(decay.float() + m.dt_bias)
        live = slots != 0
        history = torch.cat((hist[src[live]], mixed[live].transpose(1, 2)), -1)
        next_hist[dst[live]] = history[..., -hist.size(-1) :]
        conv = F.silu(
            F.conv1d(history[..., -width:], m.conv1d.weight, m.conv1d.bias, groups=channels)
        ).squeeze(-1)
        q, k, v = conv.split((kh * kd, kh * kd, vh * vd), -1)

        def normalized(x):
            x = x.reshape(-1, kh, kd).float()
            return (
                (x * (x.square().sum(-1, keepdim=True) + 1e-6).rsqrt())
                .to(mixed.dtype)
                .float()
                .repeat_interleave(vh // kh, 1)
            )

        q, k = normalized(q) * kd**-0.5, normalized(k)
        s = state[src[live]] * decay[live].reshape(-1, vh, 1, 1).exp()
        delta = (v.reshape(-1, vh, vd).float() - (s * k[..., None]).sum(-2)) * beta[live].reshape(-1, vh, 1)
        s += k[..., None] * delta.unsqueeze(-2)
        next_state[dst[live]] = s
        value = mixed.new_zeros((n, vh, vd))
        value[live] = (s * q[..., None]).sum(-2).to(value.dtype)
    norm = m.norm
    if (
        raw_gates
        and mixed.is_cuda
        and type(norm).__name__ == "Qwen3_5RMSNormGated"
        and getattr(norm, "activation", "silu") == "silu"
        and hasattr(norm, "variance_epsilon")
        and norm.weight.dtype == mixed.dtype
        and not norm._forward_hooks
        and not norm._forward_pre_hooks
    ):
        out = value.new_empty((n, vh * vd))
        _one_gated_norm[(n, vh)](
            value,
            z,
            norm.weight,
            out,
            vd,
            vh,
            z.stride(0),
            norm.variance_epsilon,
            triton.next_power_of_2(vd),
            enable_fp_fusion=False,
        )
        return out
    # Custom norms and FLA's fused norm keep their own cast boundaries.
    return m.norm(value.reshape(-1, vd), z.reshape(-1, vd)).reshape(n, -1)
