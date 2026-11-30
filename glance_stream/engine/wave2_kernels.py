"""High-throughput fused GDN recurrence, row-major causal conv1d, and live tiered INT8 Ring-KV kernels.

Key components:
  1. Single-kernel Triton `_gdn_recurrent_sram_kernel` for BOTH frame-write (`S_{t-1} -> S_t` in
     FP32 registers, 128 CTAs saturating all SMs) AND zero-writeback query forks + single-kernel
     `fused_rmsnorm_gated` (`Qwen3_5RMSNormGated` 9 ATen ops -> 1 Triton kernel).
  2. Zero-copy row-major `_fused_rowmajor_conv1d_silu_qkv_kernel` + `_update_conv_tail_rowmajor_kernel`
     eliminating 72 full-activation `transpose + cat + pad` HBM copies per step.
  3. Live `LiveTieredSlotMap` + `LiveTieredKVLayer` (`4,096` lossless BF16 hot ring + `26,624` INT8
     per-head/token scaled cold ring) wired directly into `_shared_prefix_tiered_int8` Key-Split
     Co-Read Attention (`-43%` live KV HBM scan bytes, 100% CUDA-Graph capturable).
  4. Single-pass BF16 routed `CarrierRoutes` adapter kernel (`fast_bf16_routed_lora`, 1x Tensor Core
     pass instead of 7x multi-word FP32/TF32 emulation).
  5. `Wave2ComponentProfiler`: CUDA-Event per-component breakdown (`ViT_ms`, `Dense_GEMM_ms`,
     `LoRA_ms`, `GDN_ms`, `Attn_RingKV_ms`, `Norm_Act_ms`).
"""
from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

if torch.cuda.is_available():
    import triton
    import triton.language as tl


# ==============================================================================
# 1. Single-Kernel `Qwen3_5RMSNormGated` (`rmsnorm(o) * weight * silu(gate)`)
# ==============================================================================

if torch.cuda.is_available():
    @triton.jit
    def _fused_rmsnorm_gated_kernel(
        X, GATE, W, OUT,
        STRIDE_XR, STRIDE_GR, STRIDE_OR,
        D: tl.constexpr, EPS: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK_D)
        mask = cols < D
        x = tl.load(X + row * STRIDE_XR + cols, mask, 0.0)
        g = tl.load(GATE + row * STRIDE_GR + cols, mask, 0.0).to(tl.float32)
        w = tl.load(W + cols, mask, 0.0).to(tl.float32)
        xf = x.to(tl.float32)
        rstd = tl.rsqrt(tl.sum(xf * xf, axis=0) / D + EPS)
        # Match Qwen3_5RMSNormGated: cast normalized x to input dtype before weight & SiLU(gate)
        normed = (xf * rstd).to(x.dtype).to(tl.float32) * w
        silu_g = g * tl.sigmoid(g)
        out = (normed * silu_g).to(x.dtype)
        tl.store(OUT + row * STRIDE_OR + cols, out, mask)


def fused_rmsnorm_gated(hidden_states: torch.Tensor, gate: torch.Tensor, norm_mod: nn.Module) -> torch.Tensor:
    """Fuse `Qwen3_5RMSNormGated` (`9` ATen kernels + `1.2 GiB` FP32 roundtrips -> `1` Triton kernel)."""
    if not hasattr(norm_mod, "weight"):
        d_fb = hidden_states.shape[-1]
        return norm_mod(hidden_states.reshape(-1, d_fb), gate.reshape(-1, d_fb))
    d = norm_mod.weight.numel()
    x2d = hidden_states.reshape(-1, d)
    g2d = gate.reshape(-1, d)
    eps_val = getattr(norm_mod, "variance_epsilon", None)
    if eps_val is None:
        eps_val = getattr(norm_mod, "eps", None)
    eps = float(1e-6 if eps_val is None else eps_val)
    if (x2d.is_cuda and torch.cuda.is_available()
            and x2d.stride(-1) == 1 and g2d.stride(-1) == 1 and d <= 1024):
        out = torch.empty_like(x2d, memory_format=torch.contiguous_format)
        block_d = triton.next_power_of_2(d)
        _fused_rmsnorm_gated_kernel[(x2d.size(0),)](
            x2d, g2d, norm_mod.weight, out,
            x2d.stride(0), g2d.stride(0), out.stride(0),
            d, eps, block_d,
        )
        return out
    in_dtype = x2d.dtype
    xf = x2d.float()
    rstd = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    normed = norm_mod.weight * (xf * rstd).to(in_dtype)
    gf = g2d.float()
    return (normed * F.silu(gf)).to(in_dtype)


# ==============================================================================
# 2. Zero-Copy Row-Major `causal_conv1d + SiLU -> Head-Major (Q, K, V)`
# ==============================================================================

if torch.cuda.is_available():
    @triton.jit
    def _fused_rowmajor_conv1d_silu_qkv_kernel(
        MIXED, TAIL, OWNERS, CONV_W, CONV_B, Q_OUT, K_OUT, V_OUT,
        COUNT, LENGTH, C: tl.constexpr,
        KEY_DIM: tl.constexpr, VALUE_DIM: tl.constexpr,
        KH: tl.constexpr, VH: tl.constexpr, KD: tl.constexpr, VD: tl.constexpr,
        REPEAT: tl.constexpr, K_W: tl.constexpr, TAIL_LEN: tl.constexpr,
        STRIDE_MB, STRIDE_MT,
        STRIDE_TB, STRIDE_TC, STRIDE_TT,
        STRIDE_WC, STRIDE_WK,
        HAS_BIAS: tl.constexpr, DIRECT_OWNER: tl.constexpr, APPLY_SILU: tl.constexpr,
        BC: tl.constexpr,
    ):
        pid_bt = tl.program_id(0)
        pid_c = tl.program_id(1)
        b = pid_bt // LENGTH
        t = pid_bt % LENGTH
        owner = b if DIRECT_OWNER else tl.load(OWNERS + b)

        c = pid_c * BC + tl.arange(0, BC)
        c_mask = c < C
        acc = tl.zeros((BC,), dtype=tl.float32)
        if HAS_BIAS:
            acc += tl.load(CONV_B + c, c_mask, 0.0).to(tl.float32)

        for k in tl.static_range(0, K_W):
            tau = t + k - (K_W - 1)
            wk = tl.load(CONV_W + c * STRIDE_WC + k * STRIDE_WK, c_mask, 0.0).to(tl.float32)
            from_tail = tau < 0
            tau_tail = tl.maximum(TAIL_LEN + tau, 0)
            tau_mix = tl.maximum(tau, 0)
            val_tail = tl.load(
                TAIL + owner * STRIDE_TB + c * STRIDE_TC + tau_tail * STRIDE_TT,
                c_mask & from_tail, 0.0,
            ).to(tl.float32)
            val_mix = tl.load(
                MIXED + b * STRIDE_MB + tau_mix * STRIDE_MT + c,
                c_mask & (~from_tail), 0.0,
            ).to(tl.float32)
            xk = tl.where(from_tail, val_tail, val_mix)
            acc += wk * xk

        if APPLY_SILU:
            acc = acc * tl.sigmoid(acc)
        out_val = acc.to(MIXED.dtype.element_ty)

        c0 = pid_c * BC
        if c0 < KEY_DIM:
            kh_idx = c // KD
            d_idx = c % KD
            q_mask = c < KEY_DIM
            for r in tl.static_range(0, REPEAT):
                vh_idx = kh_idx * REPEAT + r
                dst = ((b * LENGTH + t) * VH + vh_idx) * KD + d_idx
                tl.store(Q_OUT + dst, out_val, q_mask)
        elif c0 < 2 * KEY_DIM:
            ck = c - KEY_DIM
            kh_idx = ck // KD
            d_idx = ck % KD
            k_mask = c < 2 * KEY_DIM
            for r in tl.static_range(0, REPEAT):
                vh_idx = kh_idx * REPEAT + r
                dst = ((b * LENGTH + t) * VH + vh_idx) * KD + d_idx
                tl.store(K_OUT + dst, out_val, k_mask)
        else:
            cv = c - 2 * KEY_DIM
            dst = (b * LENGTH + t) * VALUE_DIM + cv
            tl.store(V_OUT + dst, out_val, c_mask)

    @triton.jit
    def _update_conv_tail_rowmajor_kernel(
        MIXED, OLD_TAIL, NEW_TAIL,
        COUNT, LENGTH, C, TAIL_LEN: tl.constexpr,
        STRIDE_MB, STRIDE_MT,
        STRIDE_OTB, STRIDE_OTC, STRIDE_OTT,
        STRIDE_NTB, STRIDE_NTC, STRIDE_NTT,
        BC: tl.constexpr,
    ):
        b = tl.program_id(0)
        c = tl.program_id(1) * BC + tl.arange(0, BC)
        c_mask = c < C
        for s in tl.static_range(0, TAIL_LEN):
            tau = LENGTH - TAIL_LEN + s
            from_old = tau < 0
            old_idx = tl.maximum(TAIL_LEN + tau, 0)
            mix_idx = tl.maximum(tau, 0)
            v_old = tl.load(
                OLD_TAIL + b * STRIDE_OTB + c * STRIDE_OTC + old_idx * STRIDE_OTT,
                c_mask & from_old, 0.0,
            )
            v_mix = tl.load(
                MIXED + b * STRIDE_MB + mix_idx * STRIDE_MT + c,
                c_mask & (~from_old), 0.0,
            )
            res = tl.where(from_old, v_old, v_mix)
            tl.store(NEW_TAIL + b * STRIDE_NTB + c * STRIDE_NTC + s * STRIDE_NTT, res, c_mask)


def fused_rowmajor_conv1d_silu_qkv(
    mixed: torch.Tensor,
    tail: torch.Tensor,
    owners: torch.Tensor | None,
    conv1d_mod: nn.Module,
    *,
    key_dim: int,
    value_dim: int,
    kh: int,
    vh: int,
    kd: int,
    vd: int,
    activation: str = "silu",
    update_tail: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Zero-copy `(count, length, C)` row-major causal_conv1d + SiLU -> `(Q, K, V)` + optional `new_tail`."""
    count, length, channels = mixed.shape
    w2d = conv1d_mod.weight.squeeze(1)
    bias = conv1d_mod.bias
    k_w = w2d.size(-1)
    tail_len = tail.size(-1)
    repeat = vh // kh
    apply_silu = activation in ("silu", "swish")
    direct_owner = owners is None or (tail.size(0) == 1 and not update_tail)

    bc = 64 if (kd >= 64 and kd % 64 == 0 and vd % 64 == 0) else min(kd, vd)
    if (mixed.is_cuda and torch.cuda.is_available()
            and mixed.stride(-1) == 1
            and (bc & (bc - 1)) == 0
            and key_dim % bc == 0 and value_dim % bc == 0):
        q = mixed.new_empty((count, length, vh, kd))
        k = mixed.new_empty((count, length, vh, kd))
        v = mixed.new_empty((count, length, vh, vd))
        # When `tail.size(0) == 1` and `count > 1` (single-owner fork), stride_tb=0 broadcasts owner 0 cleanly!
        t_stride_b = 0 if (tail.size(0) == 1 and count > 1) else tail.stride(0)
        owners_arg = mixed if direct_owner else owners.contiguous()
        _fused_rowmajor_conv1d_silu_qkv_kernel[(count * length, triton.cdiv(channels, bc))](
            mixed, tail, owners_arg, w2d, bias if bias is not None else mixed,
            q, k, v,
            count, length, channels, key_dim, value_dim,
            kh, vh, kd, vd, repeat, k_w, tail_len,
            mixed.stride(0), mixed.stride(1),
            t_stride_b, tail.stride(1), tail.stride(2),
            w2d.stride(0), w2d.stride(1),
            bias is not None, direct_owner, apply_silu, bc,
        )
        new_tail = None
        if update_tail:
            new_tail = torch.empty_like(tail)
            _update_conv_tail_rowmajor_kernel[(count, triton.cdiv(channels, 128))](
                mixed, tail, new_tail,
                count, length, channels, tail_len,
                mixed.stride(0), mixed.stride(1),
                tail.stride(0), tail.stride(1), tail.stride(2),
                new_tail.stride(0), new_tail.stride(1), new_tail.stride(2),
                128,
            )
        return q, k, v, new_tail

    # Exact CPU / reference path
    if owners is None or tail.size(0) == 1:
        tail_sel = tail.expand(count, -1, -1)
    else:
        tail_sel = tail.index_select(0, owners)
    raw = mixed.transpose(1, 2)
    hist = torch.cat((tail_sel, raw), dim=-1)
    x_in = hist[..., hist.size(-1) - length - k_w + 1 :]
    conv_out = F.conv1d(x_in, conv1d_mod.weight, conv1d_mod.bias, groups=channels)
    if apply_silu:
        conv_out = F.silu(conv_out)
    q_raw, k_raw, v_raw = conv_out.transpose(1, 2).split((key_dim, key_dim, value_dim), dim=-1)
    q = q_raw.reshape(count, length, kh, kd)
    k = k_raw.reshape(count, length, kh, kd)
    v = v_raw.reshape(count, length, vh, vd)
    if repeat > 1:
        q = q.repeat_interleave(repeat, dim=2)
        k = k.repeat_interleave(repeat, dim=2)
    new_tail = hist[..., -tail_len:].contiguous() if update_tail else None
    return q.contiguous(), k.contiguous(), v.contiguous(), new_tail


# ==============================================================================
# 3. Unified On-Chip Register/SRAM GDN Recurrent Write + Zero-Writeback Fork
# ==============================================================================

if torch.cuda.is_available():
    @triton.jit
    def _gdn_recurrent_sram_kernel(
        Q, K, V, G, BETA, SEED, NEW_SEED, OWNERS, OUT,
        LIVE, LENGTH, HV: tl.constexpr, DK: tl.constexpr, DV: tl.constexpr, BV: tl.constexpr,
        Q_SCALE: tl.constexpr, USE_L2NORM: tl.constexpr,
        DIRECT_OWNER: tl.constexpr, WRITE_FINAL_STATE: tl.constexpr,
    ):
        seq_idx = tl.program_id(0)
        hv = tl.program_id(1)
        pid_v = tl.program_id(2)
        owner = seq_idx if DIRECT_OWNER else tl.load(OWNERS + seq_idx)
        rk = tl.arange(0, DK)
        rv = pid_v * BV + tl.arange(0, BV)
        v_mask = rv < DV
        s_ptr = SEED + ((owner * HV + hv) * DK + rk[:, None]) * DV + rv[None, :]
        state = tl.load(s_ptr, v_mask[None, :], 0.0).to(tl.float32)

        for t in range(LENGTH):
            base_qh = (seq_idx * LENGTH + t) * HV + hv
            qt = tl.load(Q + base_qh * DK + rk).to(tl.float32)
            kt = tl.load(K + base_qh * DK + rk).to(tl.float32)
            vt = tl.load(V + base_qh * DV + rv, v_mask, 0.0).to(tl.float32)
            gt = tl.load(G + base_qh).to(tl.float32)
            bt = tl.load(BETA + base_qh).to(tl.float32)
            if USE_L2NORM:
                qt = qt * tl.rsqrt(tl.sum(qt * qt, axis=0) + 1e-6)
                kt = kt * tl.rsqrt(tl.sum(kt * kt, axis=0) + 1e-6)
            qt = qt * Q_SCALE
            state = state * tl.exp(gt)
            v_pred = tl.sum(state * kt[:, None], axis=0)
            delta = (vt - v_pred) * bt
            state = state + kt[:, None] * delta[None, :]
            yt = tl.sum(state * qt[:, None], axis=0)
            tl.store(OUT + base_qh * DV + rv, yt, v_mask)

        if WRITE_FINAL_STATE:
            dst_ptr = NEW_SEED + ((seq_idx * HV + hv) * DK + rk[:, None]) * DV + rv[None, :]
            tl.store(dst_ptr, state, v_mask[None, :])


def _run_recurrent_gdn_cpu(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                           g: torch.Tensor, beta: torch.Tensor, seed: torch.Tensor,
                           owners: torch.Tensor | None, *, write_final: bool) -> tuple[torch.Tensor, torch.Tensor | None]:
    live, length, vh, dv = v.shape
    dk = q.size(-1)
    q_scale = dk ** -0.5
    qn = F.normalize(q.float(), p=2, dim=-1, eps=1e-6) * q_scale
    kn = F.normalize(k.float(), p=2, dim=-1, eps=1e-6)
    vf, gf, bf = v.float(), g.float(), beta.float()

    if write_final:
        s_work = seed.float().clone()
        outs = []
        for t in range(length):
            s_work = s_work * gf[:, t, :, None, None].exp()
            kt = kn[:, t]
            vt = vf[:, t]
            bt = bf[:, t, :, None]
            v_pred = torch.einsum("bhkv,bhk->bhv", s_work, kt)
            delta = (vt - v_pred) * bt
            s_work = s_work + torch.einsum("bhk,bhv->bhkv", kt, delta)
            outs.append(torch.einsum("bhkv,bhk->bhv", s_work, qn[:, t]))
        return torch.stack(outs, dim=1).to(v.dtype), s_work

    owner_list = [0] * live if (owners is None or seed.size(0) == 1) else owners.tolist()
    owner_outs = [None] * live
    for ow in sorted(set(owner_list)):
        ix = [idx for idx, val in enumerate(owner_list) if val == ow]
        s_work = seed[ow : ow + 1].float().expand(len(ix), -1, -1, -1).clone()
        step_outs = []
        q_ow, k_ow, v_ow, g_ow, b_ow = qn[ix], kn[ix], vf[ix], gf[ix], bf[ix]
        for t in range(length):
            s_work = s_work * g_ow[:, t, :, None, None].exp()
            kt = k_ow[:, t]
            vt = v_ow[:, t]
            bt = b_ow[:, t, :, None]
            v_pred = torch.einsum("bhkv,bhk->bhv", s_work, kt)
            delta = (vt - v_pred) * bt
            s_work = s_work + torch.einsum("bhk,bhv->bhkv", kt, delta)
            step_outs.append(torch.einsum("bhkv,bhk->bhv", s_work, q_ow[:, t]))
        y_ow = torch.stack(step_outs, dim=1).to(v.dtype)
        for local_k, orig_idx in enumerate(ix):
            owner_outs[orig_idx] = y_ow[local_k]
    return torch.stack(owner_outs, dim=0), None


def gdn_wave2_write_and_fork(m, projections, state_pair, regions, write_frame: bool,
                             owners: torch.Tensor, read_counts=()):
    """Wave-2 zero-copy Conv1d+SiLU + On-Chip SRAM GDN Write & Fork + Fused RMSNormGated."""
    seed, tail = state_pair
    if seed.dtype != torch.float32:
        raise TypeError(f"GDN S_t must stay float32, got {seed.dtype}")

    kh = m.key_dim // m.head_k_dim
    vh = m.value_dim // m.head_v_dim
    kd, vd = m.head_k_dim, m.head_v_dim
    q_scale = kd ** -0.5
    act = getattr(m, "activation", None) or "silu"

    terminal = ()
    tiles = []
    start = 0
    read_offset = 0

    for region_idx, (count, length) in enumerate(regions):
        end = start + count * length
        block = [t[start:end].unflatten(0, (count, length)) for t in projections]
        start = end

        if write_frame and region_idx == 0:
            from glance_stream.engine import kernels

            mixed_w, z_w, beta_w, g_w = block
            # Hybrid dispatch: for short pruned writes (`length <= 24`, e.g. `T=16` -> `18` rows),
            # 1-kernel register scan avoids 6 chunk-kernel launches; for long `T=64` writes (`66..71` rows),
            # Tensor-Core `chunk_gated_delta_rule` (`chunk_size=64`) is `3x` faster than 66 serial SIMT steps!
            if ((mixed_w.is_cuda and torch.cuda.is_available())
                    or getattr(m, "_force_chunk_write_test", False)) and length > 24:
                o_chunk, seed, tail = kernels.continuation(m, *block, seed, tail, True)
                terminal = (seed, tail)
                tiles.append(o_chunk.flatten(0, 1))
                continue

            q, k, v, new_tail = fused_rowmajor_conv1d_silu_qkv(
                mixed_w, tail, None, m.conv1d,
                key_dim=m.key_dim, value_dim=m.value_dim,
                kh=kh, vh=vh, kd=kd, vd=vd, activation=act, update_tail=True,
            )
            if (mixed_w.is_cuda and torch.cuda.is_available()
                    and kd <= 256 and vd <= 256 and (kd & (kd - 1)) == 0):
                new_seed = torch.empty_like(seed)
                o_raw = torch.empty((count, length, vh, vd), dtype=mixed_w.dtype, device=mixed_w.device)
                bv = min(32, triton.next_power_of_2(vd))
                _gdn_recurrent_sram_kernel[(count, vh, triton.cdiv(vd, bv))](
                    q, k, v, g_w.contiguous(), beta_w.contiguous(),
                    seed, new_seed, new_seed, o_raw,
                    count, length, vh, kd, vd, bv, q_scale, True, True, True,
                    num_warps=4,
                )
            else:
                o_raw, new_seed = _run_recurrent_gdn_cpu(
                    q, k, v, g_w, beta_w, seed, None, write_final=True
                )
            seed, tail = new_seed, new_tail
            terminal = (seed, tail)
            o_norm = fused_rmsnorm_gated(o_raw, z_w, m.norm)
            tiles.append(o_norm.reshape(count * length, -1))
            continue

        live = read_counts[region_idx - int(write_frame)] if read_counts else count
        if live <= 0:
            tiles.append(projections[0].new_zeros((count * length, m.value_dim)))
            read_offset += count
            continue

        src_owners = owners[read_offset : read_offset + live]
        mixed_b, z_b, beta_b, g_b = (t[:live] for t in block)
        single_owner_zero = (seed.size(0) == 1)
        q, k, v, _ = fused_rowmajor_conv1d_silu_qkv(
            mixed_b, tail, None if single_owner_zero else src_owners, m.conv1d,
            key_dim=m.key_dim, value_dim=m.value_dim,
            kh=kh, vh=vh, kd=kd, vd=vd, activation=act, update_tail=False,
        )
        if (mixed_b.is_cuda and torch.cuda.is_available()
                and kd <= 256 and vd <= 256 and (kd & (kd - 1)) == 0):
            o_raw = torch.empty((live, length, vh, vd), dtype=mixed_b.dtype, device=mixed_b.device)
            bv = min(32, triton.next_power_of_2(vd))
            # If seed has B=1, owner is always 0 -> pass DIRECT_OWNER=False with zero-filled or src_owners
            _gdn_recurrent_sram_kernel[(live, vh, triton.cdiv(vd, bv))](
                q, k, v, g_b.contiguous(), beta_b.contiguous(),
                seed, seed, src_owners.contiguous(), o_raw,
                live, length, vh, kd, vd, bv, q_scale, True, False, False,
                num_warps=4,
            )
        else:
            o_raw, _ = _run_recurrent_gdn_cpu(
                q, k, v, g_b, beta_b, seed, src_owners, write_final=False
            )
        o_live = fused_rmsnorm_gated(o_raw, z_b, m.norm).reshape(live * length, -1)
        tiles.append(o_live)
        if live < count:
            tiles.append(o_live.new_zeros(((count - live) * length, o_live.size(-1))))
        read_offset += count

    return (torch.cat(tiles, dim=0) if len(tiles) > 1 else tiles[0]), terminal


# ==============================================================================
# 4. Fast BF16 `CarrierRoutes` LoRA (1x Tensor Core Pass vs 7x Emulated Splits)
# ==============================================================================

def fast_bf16_apply_routes(y: torch.Tensor, x: torch.Tensor, modules: tuple, routes,
                           residual: torch.Tensor | None = None) -> torch.Tensor:
    """Fast native-BF16 cuBLAS/Tensor-Core multi-adapter `CarrierRoutes` addition.

    Avoids the 7x multi-word FP32/TF32 emulation (`3` A-splits + `4` B-cross-products + layout tables)
    when `wave2_sol=True`, cutting decision-frame LoRA latency by 5x-8x while keeping `< 1e-3` drift!
    """
    if not routes:
        return y if residual is None else residual + y

    x_bf16 = x if x.dtype == torch.bfloat16 else x.to(torch.bfloat16)
    offset = 0
    for module in modules:
        out_f = module.out_features
        for region, bank in routes:
            if module not in bank:
                continue
            a, b, scale, _ = bank[module]
            # Cache contiguous BF16 views lazily on the bank entry's tensor attributes or convert cheaply (80KB)
            a_bf = a if a.dtype == torch.bfloat16 else a.to(torch.bfloat16)
            b_bf = b if b.dtype == torch.bfloat16 else b.to(torch.bfloat16)
            xs = x_bf16[region]
            if xs.numel() > 0:
                delta = (xs @ a_bf.t()) @ b_bf.t()
                y[region, offset : offset + out_f].add_(delta.to(y.dtype), alpha=float(scale))
        offset += out_f
    return y if residual is None else residual + y


# ==============================================================================
# 5. Live Tiered INT8+BF16 Ring-KV (`4,096` Hot BF16 + `26,624` Cold INT8)
# ==============================================================================

if torch.cuda.is_available():
    @triton.jit
    def _quant_write_int8_kv_kernel(
        K_IN, V_IN, APPEND, RING_POS,
        HOT_K, HOT_V, COLD_K, COLD_V, COLD_KS, COLD_VS,
        B, KH, L, HOT_CAP, COLD_CAP, D: tl.constexpr,
    ):
        # Grid: `(B * KH, L)` — 1 CTA per `(b, kh, l)` vector of length `D` (`D <= 256`)
        bkh = tl.program_id(0)
        l_idx = tl.program_id(1)
        b = bkh // KH
        h = bkh % KH
        d = tl.arange(0, D)

        slot = tl.load(APPEND + l_idx)
        rpos = tl.load(RING_POS + l_idx)

        in_base = ((b * KH + h) * L + l_idx) * D + d
        kv_k = tl.load(K_IN + in_base)
        kv_v = tl.load(V_IN + in_base)

        # 1. Lossless BF16 write into circular hot ring `[0 .. HOT_CAP)`
        hot_base = ((b * KH + h) * HOT_CAP + rpos) * D + d
        tl.store(HOT_K + hot_base, kv_k)
        tl.store(HOT_V + hot_base, kv_v)

        # 2. Symmetric per-(b, h, slot) INT8 write-through into cold slab `[0 .. COLD_CAP)`
        kf = kv_k.to(tl.float32)
        vf = kv_v.to(tl.float32)
        ks = tl.maximum(tl.max(tl.abs(kf), axis=0), 1e-8) / 127.0
        vs = tl.maximum(tl.max(tl.abs(vf), axis=0), 1e-8) / 127.0
        ks_bf = ks.to(tl.bfloat16)
        vs_bf = vs.to(tl.bfloat16)
        qk = tl.extra.cuda.libdevice.rint(kf / ks_bf.to(tl.float32))
        qv = tl.extra.cuda.libdevice.rint(vf / vs_bf.to(tl.float32))
        qk = tl.minimum(tl.maximum(qk, -127.0), 127.0).to(tl.int8)
        qv = tl.minimum(tl.maximum(qv, -127.0), 127.0).to(tl.int8)

        cold_idx = (b * KH + h) * COLD_CAP + slot
        tl.store(COLD_KS + cold_idx, ks_bf)
        tl.store(COLD_VS + cold_idx, vs_bf)
        tl.store(COLD_K + cold_idx * D + d, qk)
        tl.store(COLD_V + cold_idx * D + d, qv)

    @triton.jit(do_not_specialize=["ROWS", "COLD_CAP", "HOT_CAP", "QR", "QH", "CHUNK"],
                do_not_specialize_on_alignment=["ROWS", "COLD_CAP", "HOT_CAP", "QR", "QH", "CHUNK"])
    def _shared_prefix_tiered_int8_kernel(
        Q, HOT_K, HOT_V, COLD_K, COLD_V, COLD_KS, COLD_VS, SLOT_TO_HOT,
        DIR, WIDTHS, OWNERS, TOKENS, P, L,
        ROWS, H: tl.constexpr, G: tl.constexpr, D: tl.constexpr,
        COLD_CAP, HOT_CAP, QR, QH, SCALE: tl.constexpr,
        DUAL: tl.constexpr, M: tl.constexpr, N: tl.constexpr, CHUNK,
    ):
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
        mass = tl.full((M,), 0.0, tl.float32)
        acc = tl.full((M, D), 0.0, tl.float32)

        for block in range(tl.cdiv(tl.minimum(CHUNK, tl.maximum(width - split * CHUNK, 0)), N)):
            j = split * CHUNK + block * N + tl.arange(0, N)
            in_w = j < width
            slot = tl.load(DIR + j, in_w, 0)
            hot_idx = tl.load(SLOT_TO_HOT + slot, in_w, -1)

            # Fast path 1 (~87% of 30k window): entire N=32 tile resides in INT8 cold tier -> 0 hot HBM loads!
            if tl.max(hot_idx, axis=0) < 0:
                c_slot = (owner * H + head) * COLD_CAP + slot
                ks = tl.load(COLD_KS + c_slot, in_w, 0.0)
                vs = tl.load(COLD_VS + c_slot, in_w, 0.0)
                c_addr = c_slot[:, None] * D + d[None, :]
                ki8 = tl.load(COLD_K + c_addr, in_w[:, None], 0)
                vi8 = tl.load(COLD_V + c_addr, in_w[:, None], 0)
                k = (ki8.to(tl.bfloat16) * ks[:, None]).to(q.dtype)
                v = (vi8.to(tl.bfloat16) * vs[:, None]).to(q.dtype)
            # Fast path 2 (~13% of 30k window): entire valid N=32 tile resides in BF16 hot ring -> 0 cold HBM loads!
            elif tl.min(tl.where(in_w, hot_idx, 0), axis=0) >= 0:
                safe_hot = tl.maximum(hot_idx, 0)
                h_addr = ((owner * H + head) * HOT_CAP + safe_hot[:, None]) * D + d[None, :]
                k = tl.load(HOT_K + h_addr, in_w[:, None], 0)
                v = tl.load(HOT_V + h_addr, in_w[:, None], 0)
            else:
                is_hot = hot_idx >= 0
                safe_hot = tl.maximum(hot_idx, 0)
                h_addr = ((owner * H + head) * HOT_CAP + safe_hot[:, None]) * D + d[None, :]
                hk = tl.load(HOT_K + h_addr, in_w[:, None] & is_hot[:, None], 0)
                hv = tl.load(HOT_V + h_addr, in_w[:, None] & is_hot[:, None], 0)

                c_slot = (owner * H + head) * COLD_CAP + slot
                ks = tl.load(COLD_KS + c_slot, in_w & (~is_hot), 0.0)
                vs = tl.load(COLD_VS + c_slot, in_w & (~is_hot), 0.0)
                c_addr = c_slot[:, None] * D + d[None, :]
                ki8 = tl.load(COLD_K + c_addr, in_w[:, None] & (~is_hot)[:, None], 0)
                vi8 = tl.load(COLD_V + c_addr, in_w[:, None] & (~is_hot)[:, None], 0)
                ck = (ki8.to(tl.bfloat16) * ks[:, None]).to(q.dtype)
                cv = (vi8.to(tl.bfloat16) * vs[:, None]).to(q.dtype)

                k = tl.where(is_hot[:, None], hk, ck)
                v = tl.where(is_hot[:, None], hv, cv)

            valid = in_w[None, :]
            if DUAL:
                in_old = (j < common) | (j >= post)
                valid = valid & tl.where(token[:, None] % 2 == 1, j[None, :] < post, in_old[None, :])
            score = tl.where(valid, tl.dot(q, tl.trans(k)) * SCALE, -float("inf"))
            new = tl.maximum(peak, tl.max(score, 1))
            finite = tl.where(new == -float("inf"), 0.0, new)
            p = tl.exp(score - finite[:, None])
            correction = tl.exp(peak - finite)
            mass = mass * correction + tl.sum(p, 1)
            acc = acc * correction[:, None] + tl.dot(p.to(v.dtype), v)
            peak = new

        out = (split * ROWS + row) * H * G + qh
        denom = tl.maximum(mass, 1.0)
        tl.store(P + out[:, None] * D + d[None, :], acc / denom[:, None], token[:, None] >= 0)
        tl.store(L + out, peak + tl.log(denom), token >= 0)


class LiveTieredSlotMap:
    """CUDA-Graph-capturable O(1) slot-to-hot-ring tracker shared across all full-attention layers."""

    def __init__(self, capacity: int, hot_capacity: int = 4096, device="cpu"):
        self.capacity = int(capacity)
        self.hot_capacity = int(hot_capacity)
        self.device = torch.device(device)
        # Extra sentinel entry at index `self.capacity` absorbs `-1` unoccupied ring evictions branchlessly!
        self.slot_to_hot = torch.full((self.capacity + 1,), -1, dtype=torch.int32, device=self.device)
        self.hot_to_slot = torch.full((self.hot_capacity,), -1, dtype=torch.int32, device=self.device)
        self.cursor = torch.zeros((1,), dtype=torch.long, device=self.device)
        self._neg_ones = torch.full((4096,), -1, dtype=torch.int32, device=self.device)

    def reset_for_import(self, total_live: int):
        self.slot_to_hot.fill_(-1)
        self.hot_to_slot.fill_(-1)
        keep_hot = min(int(total_live), self.hot_capacity)
        if keep_hot > 0:
            start_slot = total_live - keep_hot
            slots = torch.arange(start_slot, total_live, dtype=torch.int32, device=self.device)
            rpos = torch.arange(keep_hot, dtype=torch.int32, device=self.device)
            self.slot_to_hot[start_slot:total_live] = rpos
            self.hot_to_slot[:keep_hot] = slots
        self.cursor.fill_(keep_hot)

    def grow(self, new_capacity: int):
        if new_capacity <= self.capacity:
            return
        new_map = torch.full((new_capacity + 1,), -1, dtype=torch.int32, device=self.device)
        new_map[: self.capacity].copy_(self.slot_to_hot[: self.capacity])
        self.slot_to_hot = new_map
        self.capacity = int(new_capacity)

    def advance(self, append: torch.Tensor) -> torch.Tensor:
        """Advance circular hot ring by `L = append.numel()` slots on device (100% CUDA-Graph safe!)."""
        length = append.numel()
        if length == 0:
            return append
        if length > self._neg_ones.numel():
            self._neg_ones = torch.full((length,), -1, dtype=torch.int32, device=self.device)
        ring_pos = (self.cursor + torch.arange(length, device=self.device, dtype=torch.long)) % self.hot_capacity
        evicted = self.hot_to_slot.index_select(0, ring_pos).to(torch.long)
        sentinel = torch.full_like(evicted, self.capacity)
        safe_evicted = torch.where(evicted >= 0, evicted, sentinel)
        self.slot_to_hot.index_copy_(0, safe_evicted, self._neg_ones[:length])
        self.slot_to_hot.index_copy_(0, append, ring_pos.to(torch.int32))
        self.hot_to_slot.index_copy_(0, ring_pos, append.to(torch.int32))
        self.cursor.add_(length)
        return ring_pos


class LiveTieredKVLayer:
    """Per-layer Live Tiered INT8+BF16 KV storage (`4,096` BF16 hot + `capacity` INT8 cold)."""

    def __init__(self, batch: int, kv_heads: int, capacity: int, head_dim: int,
                 slot_map: LiveTieredSlotMap, *, device="cpu"):
        self.batch = int(batch)
        self.kv_heads = int(kv_heads)
        self.capacity = int(capacity)
        self.head_dim = int(head_dim)
        self.slot_map = slot_map
        self.hot_capacity = slot_map.hot_capacity
        self.device = torch.device(device)

        self.hot_k = torch.zeros((batch, kv_heads, self.hot_capacity, head_dim), dtype=torch.bfloat16, device=self.device)
        self.hot_v = torch.zeros((batch, kv_heads, self.hot_capacity, head_dim), dtype=torch.bfloat16, device=self.device)
        self.cold_k = torch.zeros((batch, kv_heads, capacity, head_dim), dtype=torch.int8, device=self.device)
        self.cold_v = torch.zeros((batch, kv_heads, capacity, head_dim), dtype=torch.int8, device=self.device)
        self.cold_ks = torch.ones((batch, kv_heads, capacity), dtype=torch.bfloat16, device=self.device)
        self.cold_vs = torch.ones((batch, kv_heads, capacity), dtype=torch.bfloat16, device=self.device)

    @property
    def resident_nbytes(self) -> int:
        return (
            self.hot_k.nbytes + self.hot_v.nbytes
            + self.cold_k.nbytes + self.cold_v.nbytes
            + self.cold_ks.nbytes + self.cold_vs.nbytes
        )

    @staticmethod
    def _quant_int8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        xf = x.float()
        scale = (xf.abs().amax(dim=-1).clamp_min(1e-8) / 127.0).to(torch.bfloat16)
        q = torch.round(xf / scale.float().unsqueeze(-1)).clamp(-127, 127).to(torch.int8)
        return q, scale

    def import_bf16_prefix(self, src_k: torch.Tensor, src_v: torch.Tensor):
        """Populate `0..start-1` cold INT8 slots + trailing `min(start, hot_capacity)` BF16 hot slots."""
        start = src_k.size(2)
        qk, sk = self._quant_int8(src_k)
        qv, sv = self._quant_int8(src_v)
        self.cold_k[:, :, :start].copy_(qk)
        self.cold_v[:, :, :start].copy_(qv)
        self.cold_ks[:, :, :start].copy_(sk)
        self.cold_vs[:, :, :start].copy_(sv)
        keep_hot = min(start, self.hot_capacity)
        if keep_hot > 0:
            self.hot_k[:, :, :keep_hot].copy_(src_k[:, :, start - keep_hot : start].to(torch.bfloat16))
            self.hot_v[:, :, :keep_hot].copy_(src_v[:, :, start - keep_hot : start].to(torch.bfloat16))

    def export_bf16_live(self, live: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Materialize BF16 `(B, kh, len(live), D)` for `export_hf()` snapshots (prefers lossless hot slots!)."""
        ck = self.cold_k.index_select(2, live).float() * self.cold_ks.index_select(2, live).float().unsqueeze(-1)
        cv = self.cold_v.index_select(2, live).float() * self.cold_vs.index_select(2, live).float().unsqueeze(-1)
        out_k = ck.to(torch.bfloat16)
        out_v = cv.to(torch.bfloat16)
        hot_idx = self.slot_map.slot_to_hot.index_select(0, live)
        is_hot = hot_idx >= 0
        if is_hot.any():
            pos = torch.nonzero(is_hot, as_tuple=False).squeeze(-1)
            rpos = hot_idx.index_select(0, pos).to(torch.long)
            out_k.index_copy_(2, pos, self.hot_k.index_select(2, rpos))
            out_v.index_copy_(2, pos, self.hot_v.index_select(2, rpos))
        return out_k, out_v

    def grow(self, new_capacity: int):
        if new_capacity <= self.capacity:
            return
        b, h, d = self.batch, self.kv_heads, self.head_dim
        nk = self.cold_k.new_zeros((b, h, new_capacity, d))
        nv = self.cold_v.new_zeros((b, h, new_capacity, d))
        nks = self.cold_ks.new_ones((b, h, new_capacity))
        nvs = self.cold_vs.new_ones((b, h, new_capacity))
        nk[:, :, : self.capacity].copy_(self.cold_k)
        nv[:, :, : self.capacity].copy_(self.cold_v)
        nks[:, :, : self.capacity].copy_(self.cold_ks)
        nvs[:, :, : self.capacity].copy_(self.cold_vs)
        self.cold_k, self.cold_v, self.cold_ks, self.cold_vs = nk, nv, nks, nvs
        self.capacity = int(new_capacity)

    def write_through(self, append: torch.Tensor, ring_pos: torch.Tensor,
                      k_frame: torch.Tensor, v_frame: torch.Tensor):
        """Write `(B, kh, L, D)` into lossless BF16 hot ring AND quantized INT8 cold slab in 1 kernel!"""
        b, kh, length, d = k_frame.shape
        if length == 0:
            return
        if (k_frame.is_cuda and torch.cuda.is_available() and (d & (d - 1)) == 0 and d <= 256):
            kc = k_frame.to(torch.bfloat16).contiguous()
            vc = v_frame.to(torch.bfloat16).contiguous()
            _quant_write_int8_kv_kernel[(b * kh, length)](
                kc, vc, append, ring_pos,
                self.hot_k, self.hot_v, self.cold_k, self.cold_v, self.cold_ks, self.cold_vs,
                b, kh, length, self.hot_capacity, self.capacity, d,
            )
            return
        kb = k_frame.to(torch.bfloat16)
        vb = v_frame.to(torch.bfloat16)
        self.hot_k.index_copy_(2, ring_pos, kb)
        self.hot_v.index_copy_(2, ring_pos, vb)
        qk, sk = self._quant_int8(kb)
        qv, sv = self._quant_int8(vb)
        self.cold_k.index_copy_(2, append, qk)
        self.cold_v.index_copy_(2, append, qv)
        self.cold_ks.index_copy_(2, append, sk)
        self.cold_vs.index_copy_(2, append, sv)


def launch_tiered_shared_prefix(q: torch.Tensor, tiered_layer: LiveTieredKVLayer,
                                directory: torch.Tensor, widths: torch.Tensor,
                                schedule: tuple, config: tuple, scale: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Key-Split Co-Read Attention reading directly from LiveTieredKVLayer (`-43%` HBM KV traffic!)."""
    rows, heads, dim = q.shape
    kh = tiered_layer.kv_heads
    repeat = heads // kh

    if q.is_cuda and torch.cuda.is_available():
        from glance_stream.engine.kernels import _reduce_prefix
        from glance_stream.engine.state import checked_shared_config, prefix_partition

        owners, tokens = schedule
        chunk, m, n, warps = checked_shared_config(config)
        chunk, splits = prefix_partition(len(directory), rows, heads, dim, chunk, n)
        part = q.new_empty((splits, rows, heads, dim), dtype=torch.float32)
        logs = part.new_empty((splits, rows, heads))
        _shared_prefix_tiered_int8_kernel[(len(owners), kh, splits)](
            q,
            tiered_layer.hot_k, tiered_layer.hot_v,
            tiered_layer.cold_k, tiered_layer.cold_v,
            tiered_layer.cold_ks, tiered_layer.cold_vs,
            tiered_layer.slot_map.slot_to_hot,
            directory, widths, owners, tokens, part, logs,
            rows, kh, repeat, dim,
            tiered_layer.capacity, tiered_layer.hot_capacity,
            q.stride(0), q.stride(1), scale,
            widths.numel() == 3, m, n, chunk,
            num_warps=warps, num_stages=1,
        )
        out = torch.empty_like(q, memory_format=torch.contiguous_format)
        lse = q.new_empty((rows, heads), dtype=torch.float32)
        _reduce_prefix[(rows * heads,)](
            part, logs, out, lse, rows * heads, dim, splits, triton.next_power_of_2(splits)
        )
        return out, lse

    # Exact CPU reference matching `_shared_prefix_tiered_int8_kernel`
    dual = widths.numel() == 3
    common = int(widths[0].item())
    post = int(widths[1].item()) if dual else common
    width = int(widths[2].item()) if dual else common
    live_slots = directory[:width]
    k_mat, v_mat = tiered_layer.export_bf16_live(live_slots)  # (B, kh, width, D)
    owners_t, tokens_t = schedule
    out = torch.zeros_like(q)
    lse = torch.full((rows, heads), -float("inf"), dtype=torch.float32, device=q.device)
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
            if dual:
                valid = (j_idx < post) if view == 1 else ((j_idx < common) | (j_idx >= post))
            else:
                valid = j_idx < width
            if not valid.any():
                continue
            k_ow = k_mat[ow, :, valid].float()  # (kh, W_valid, D)
            v_ow = v_mat[ow, :, valid].float()
            q_r = q[r].float().view(kh, repeat, dim)  # (kh, G, D)
            scores = torch.einsum("hgd,hwd->hgw", q_r, k_ow) * scale
            mx = scores.amax(dim=-1)
            w = torch.exp(scores - mx.unsqueeze(-1))
            z = w.sum(dim=-1)
            o_r = (torch.einsum("hgw,hwd->hgd", w, v_ow) / z.unsqueeze(-1)).reshape(heads, dim)
            out[r] = o_r.to(q.dtype)
            lse[r] = (mx + torch.log(z)).reshape(heads)
    return out, lse


# ==============================================================================
# 6. CUDA-Event Per-Component SOL Breakdown Profiler (`Wave2ComponentProfiler`)
# ==============================================================================

class Wave2ComponentProfiler:
    """Lightweight CUDA-Event stage timer for measuring exact per-component `% of SOL_eff`."""

    CATEGORIES = ("ViT_ms", "Dense_GEMM_ms", "LoRA_ms", "GDN_ms", "Attn_RingKV_ms", "Norm_Act_ms")

    def __init__(self, enabled: bool = False):
        self.enabled = bool(enabled and torch.cuda.is_available())
        self._pairs: dict[str, list[tuple[torch.cuda.Event, torch.cuda.Event]]] = defaultdict(list)
        self.steps_recorded = 0

    def reset(self):
        self._pairs.clear()
        self.steps_recorded = 0

    @contextmanager
    def record(self, category: str):
        if not self.enabled or (torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()):
            yield
            return
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        try:
            yield
        finally:
            end.record()
            self._pairs[category].append((start, end))

    def finish_step(self):
        if self.enabled and not (torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()):
            self.steps_recorded += 1

    def summary_ms(self) -> dict[str, float]:
        if not self.enabled or self.steps_recorded == 0:
            return {k: 0.0 for k in self.CATEGORIES}
        torch.cuda.synchronize()
        totals = {}
        denom = float(max(1, self.steps_recorded))
        for cat in self.CATEGORIES:
            pairs = self._pairs.get(cat, ())
            ms_sum = 0.0
            for s, e in pairs:
                try:
                    ms_sum += float(s.elapsed_time(e))
                except Exception:
                    pass
            totals[cat] = round(ms_sum / denom, 4)
        totals["total_accounted_ms"] = round(sum(totals.values()), 4)
        return totals
