"""Asymmetric dense-weight compression (W4A16 / FP8) with FP32 GDN state protection,
Wave-2 native tinygemm (`torch._weight_int4pack_mm`) + 2D-interleaved Split-K Triton W4A16,
and Roofline regime-aware dispatch across the R = 275 row knee.
"""
from collections import Counter
from dataclasses import dataclass
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

if torch.cuda.is_available():
    import triton
    import triton.language as tl

ROOFLINE_KNEE_ROWS = 275
QUANT_MODES = ("none", "w4a16", "fp8", "regime_auto")
DENSE_QUANT_TARGETS = frozenset({
    "q_proj", "k_proj", "v_proj", "o_proj",
    "in_proj_qkv", "in_proj_z", "out_proj",
    "gate_proj", "up_proj", "down_proj",
})

_W4_BACKEND_CACHE: dict[tuple[str, int], dict] = {}


def select_quant_regime(active_rows: int, *, mode: str = "regime_auto",
                        knee_rows: int = ROOFLINE_KNEE_ROWS,
                        compute_backend: str = "bf16") -> str:
    """Select execution kernel regime around the R = 275 bandwidth-to-compute knee."""
    if mode != "regime_auto":
        if mode not in QUANT_MODES:
            raise ValueError(f"unsupported quant mode {mode!r}; expected one of {QUANT_MODES}")
        return mode
    if compute_backend not in ("bf16", "fp8"):
        raise ValueError(f"compute_backend must be 'bf16' or 'fp8', got {compute_backend!r}")
    return "w4a16" if int(active_rows) <= int(knee_rows) else compute_backend


def enforce_asymmetric_precision(states, kv=None, routes=None, *,
                                 kv_dtype=torch.bfloat16, lora_dtype=torch.bfloat16,
                                 allow_tiered_kv: bool = False):
    """Hard invariant guard: GDN recurrent states MUST stay FP32; Ring-KV stays BF16 (or tiered INT8+BF16)."""
    if states:
        for li, pair in states.items():
            seed = pair[0]
            if seed.dtype != torch.float32:
                raise TypeError(
                    f"GDN recurrent state S_t at layer {li} violated FP32 protection: got {seed.dtype}"
                )
    if kv and kv_dtype is not None and not allow_tiered_kv:
        for li, (k_slab, v_slab) in kv.items():
            if k_slab.dtype != kv_dtype or v_slab.dtype != kv_dtype:
                raise TypeError(
                    f"Ring-KV at layer {li} violated {kv_dtype} precision: got ({k_slab.dtype}, {v_slab.dtype})"
                )
    if routes and lora_dtype is not None and not hasattr(routes, "projections"):
        allowed_lora = (lora_dtype, torch.float32)
        for _, bank in routes:
            for mod_entry in bank.values():
                a, b = mod_entry[0], mod_entry[1]
                if a.dtype not in allowed_lora or b.dtype not in allowed_lora:
                    raise TypeError(
                        f"CarrierRoutes LoRA branch violated {allowed_lora} precision: got ({a.dtype}, {b.dtype})"
                    )


def _quantize_w4_codes_and_scales(weight: torch.Tensor, group_size: int = 128):
    if group_size <= 0 or group_size % 8 != 0:
        raise ValueError("group_size must be a positive multiple of 8")
    out_features, in_features = weight.shape
    pad_in = (-in_features) % max(group_size, 64)
    w_fp32 = weight.detach().float()
    if pad_in:
        w_fp32 = F.pad(w_fp32, (0, pad_in))
    padded_in = w_fp32.size(1)
    grouped = w_fp32.view(out_features, padded_in // group_size, group_size)
    amax = grouped.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
    best_scale = (amax / 7.5).to(torch.bfloat16)
    best_err = torch.full((out_features, padded_in // group_size, 1), float("inf"),
                          device=weight.device, dtype=torch.float32)
    for clip in (0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00):
        cand_scale = ((amax * clip) / 7.5).clamp_min(1e-8).to(torch.bfloat16)
        sf = cand_scale.float()
        q_cand = torch.round(grouped / sf).clamp(-8, 7)
        err = (grouped - q_cand * sf).square().sum(dim=-1, keepdim=True)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_scale = torch.where(better, cand_scale, best_scale)
    scales = best_scale.squeeze(-1).contiguous()  # (out_features, padded_in // group_size)
    q_signed = torch.round(grouped / best_scale.float()).clamp(-8, 7).to(torch.int32)
    q_u4 = (q_signed + 8).view(out_features, padded_in)  # [0, 15]
    return q_u4, scales, in_features, padded_in


def pack_w4a16_weight(weight: torch.Tensor, group_size: int = 128):
    """Symmetric groupwise int4 quantization into packed int32 (8 nibbles per int32) + BF16 scales."""
    if group_size <= 0 or group_size % 8 != 0:
        raise ValueError("group_size must be a positive multiple of 8")
    out_features, in_features = weight.shape
    pad_in = (-in_features) % max(group_size, 8)
    w_fp32 = weight.detach().float()
    if pad_in:
        w_fp32 = F.pad(w_fp32, (0, pad_in))
    padded_in = w_fp32.size(1)
    grouped = w_fp32.view(out_features, padded_in // group_size, group_size)
    amax = grouped.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
    best_scale = (amax / 7.5).to(torch.bfloat16)
    best_err = torch.full((out_features, padded_in // group_size, 1), float("inf"),
                          device=weight.device, dtype=torch.float32)
    for clip in (0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00):
        cand_scale = ((amax * clip) / 7.5).clamp_min(1e-8).to(torch.bfloat16)
        sf = cand_scale.float()
        q_cand = torch.round(grouped / sf).clamp(-8, 7)
        err = (grouped - q_cand * sf).square().sum(dim=-1, keepdim=True)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_scale = torch.where(better, cand_scale, best_scale)
    scales = best_scale
    q_signed = torch.round(grouped / scales.float()).clamp(-8, 7).to(torch.int32)
    q_unsigned = (q_signed + 8).view(out_features, padded_in // 8, 8)
    shifts = torch.arange(0, 32, 4, device=weight.device, dtype=torch.int32)
    packed = torch.zeros((out_features, padded_in // 8), device=weight.device, dtype=torch.int32)
    for k in range(8):
        packed |= (q_unsigned[:, :, k] & 0xF) << shifts[k]
    return packed.contiguous(), scales.squeeze(-1).contiguous(), in_features


def pack_w4a16_interleaved_bk64(q_u4: torch.Tensor) -> torch.Tensor:
    """Pack `(N, K_padded)` unsigned 4-bit codes so each `BK=64` block unpacks in 2D without `tl.reshape`!

    Within every 64-element K-tile, element `k_local = s * 8 + j` (`s in 0..7, j in 0..7`) is placed
    at nibble `s` (`shift = s * 4`) of int32 row `j`. Returns coalesced `(K_padded // 8, N)` int32.
    """
    n, k_pad = q_u4.shape
    blocks = q_u4.view(n, k_pad // 64, 8, 8)  # (n, n_blk64, s=0..7, j=0..7)
    packed = torch.zeros((n, k_pad // 64, 8), device=q_u4.device, dtype=torch.int32)
    for s in range(8):
        packed |= (blocks[:, :, s, :] & 0xF) << (s * 4)
    return packed.reshape(n, k_pad // 8).t().contiguous()  # (K_padded // 8, N)


def unpack_w4a16_interleaved_bk64(w_interleaved_t: torch.Tensor, scales_t: torch.Tensor,
                                  in_features: int, group_size: int = 128,
                                  out_dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """Exact inverse of `pack_w4a16_interleaved_bk64`."""
    k_packed, n = w_interleaved_t.shape
    k_pad = k_packed * 8
    w_nt = w_interleaved_t.t().contiguous().view(n, k_pad // 64, 8)
    shifts = torch.arange(0, 32, 4, device=w_interleaved_t.device, dtype=torch.int32)
    # nibbles: `(n, k_pad // 64, j=8, s=8)` -> transpose `(s, j)` -> `(n, k_pad)`
    nibbles = (((w_nt.unsqueeze(-1) >> shifts) & 0xF) - 8).permute(0, 1, 3, 2).reshape(
        n, k_pad // group_size, group_size
    ).to(torch.float32)
    scales = scales_t.t().float().unsqueeze(-1)
    return (nibbles * scales).reshape(n, k_pad)[:, :in_features].to(out_dtype)


def unpack_w4a16_weight(packed: torch.Tensor, scales: torch.Tensor, in_features: int, group_size: int = 128,
                        out_dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """Exact reference dequantization of sequential packed int32 (8x int4) + BF16 group scales."""
    out_features, packed_cols = packed.shape
    padded_in = packed_cols * 8
    shifts = torch.arange(0, 32, 4, device=packed.device, dtype=torch.int32)
    nibbles = ((packed.unsqueeze(-1) >> shifts) & 0xF) - 8
    q_flat = nibbles.reshape(out_features, padded_in // group_size, group_size).to(torch.float32)
    deq = (q_flat * scales.float().unsqueeze(-1)).reshape(out_features, padded_in)
    return deq[:, :in_features].to(out_dtype)


def marlin_repack_metadata(packed: torch.Tensor, scales: torch.Tensor):
    """Export transposed `(K // 8, N)` Marlin-compatible view and contiguous scale table."""
    return packed.t().contiguous(), scales.t().contiguous()


def quantize_fp8_weight(weight: torch.Tensor):
    """Per-channel symmetric FP8 (`float8_e4m3fn`) weight quantization + FP32 channel scales."""
    finfo = torch.finfo(torch.float8_e4m3fn)
    w_fp32 = weight.detach().float()
    amax = w_fp32.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
    scale_w = (amax / finfo.max).to(torch.float32)
    w_scaled = (w_fp32 / scale_w).clamp(finfo.min, finfo.max)
    w_fp8 = w_scaled.to(torch.float8_e4m3fn)
    return w_fp8, w_fp8.t(), scale_w.t().contiguous()


def dequantize_fp8_weight(w_fp8: torch.Tensor, scale_w_col: torch.Tensor,
                          out_dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    return (w_fp8.to(torch.float32) * scale_w_col.t()).to(out_dtype)


if torch.cuda.is_available():
    @triton.jit
    def _w4a16_splitk_2d_gemm_kernel(
        X, W_INT_T, SCALES_T, BIAS, OUT,
        M, N, K, K_PACKED, N_GROUPS, K_PER_SPLIT,
        STRIDE_XM, STRIDE_XK,
        STRIDE_WPK, STRIDE_WN,
        STRIDE_SG, STRIDE_SN,
        STRIDE_OS, STRIDE_OM, STRIDE_ON,
        GROUP_SIZE: tl.constexpr,
        SINGLE_GROUP_PER_TILE: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        SPLIT_K: tl.constexpr,
        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    ):
        """Wave-2 2D-register-unpack Split-K W4A16 Tensor-Core GEMM (0 `tl.reshape` barriers!)."""
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        pid_s = tl.program_id(2)
        rm = pid_m * BM + tl.arange(0, BM)
        rn = pid_n * BN + tl.arange(0, BN)
        n_mask = rn < N

        k_start = pid_s * K_PER_SPLIT
        k_end = tl.minimum(K, k_start + K_PER_SPLIT)
        offs_bk = tl.arange(0, BK)
        mod8 = offs_bk % 8
        sh8 = (offs_bk // 8) * 4

        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k0 in range(k_start, k_end, BK):
            rk = k0 + offs_bk
            x_mask = (rm[:, None] < M) & (rk[None, :] < K)
            x_tile = tl.load(X + rm[:, None] * STRIDE_XM + rk[None, :] * STRIDE_XK, x_mask, 0.0)

            pk_row = (k0 // 8) + mod8
            w_mask = (pk_row[:, None] < K_PACKED) & n_mask[None, :]
            packed_2d = tl.load(W_INT_T + pk_row[:, None] * STRIDE_WPK + rn[None, :] * STRIDE_WN, w_mask, 0)
            q_int4 = ((packed_2d >> sh8[:, None]) & 0xF) - 8

            if SINGLE_GROUP_PER_TILE:
                g_idx = k0 // GROUP_SIZE
                s_1d = tl.load(SCALES_T + g_idx * STRIDE_SG + rn * STRIDE_SN,
                               (g_idx < N_GROUPS) & n_mask, 0.0).to(tl.float32)
                w_tile = (q_int4.to(tl.float32) * s_1d[None, :]).to(x_tile.dtype)
            else:
                gk = rk // GROUP_SIZE
                s_mask = (gk[:, None] < N_GROUPS) & n_mask[None, :]
                s_2d = tl.load(SCALES_T + gk[:, None] * STRIDE_SG + rn[None, :] * STRIDE_SN,
                               s_mask, 0.0).to(tl.float32)
                w_tile = (q_int4.to(tl.float32) * s_2d).to(x_tile.dtype)
            acc += tl.dot(x_tile, w_tile)

        if HAS_BIAS and pid_s == 0:
            b = tl.load(BIAS + rn, n_mask, 0.0).to(tl.float32)
            acc += b[None, :]

        out_mask = (rm[:, None] < M) & n_mask[None, :]
        out_base = OUT + (pid_s * STRIDE_OS if SPLIT_K > 1 else 0)
        tl.store(out_base + rm[:, None] * STRIDE_OM + rn[None, :] * STRIDE_ON, acc, out_mask)

    @triton.jit
    def _reduce_w4_splitk_kernel(PART, OUT, TOTAL, SPLIT_K: tl.constexpr, BLOCK: tl.constexpr):
        idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = idx < TOTAL
        acc = tl.zeros((BLOCK,), dtype=tl.float32)
        for s in tl.static_range(0, SPLIT_K):
            acc += tl.load(PART + s * TOTAL + idx, mask, 0.0).to(tl.float32)
        tl.store(OUT + idx, acc.to(OUT.dtype.element_ty), mask)


def _supports_native_fp8_mm(device: torch.device) -> bool:
    if device.type != "cuda" or not torch.cuda.is_available() or not hasattr(torch, "_scaled_mm"):
        return False
    major, minor = torch.cuda.get_device_capability(device)
    return (major, minor) >= (8, 9)


def _run_triton_splitk_w4(x_c: torch.Tensor, w_int_t: torch.Tensor, scales_t: torch.Tensor,
                          bias: torch.Tensor | None, m: int, n: int, k: int, group_size: int) -> torch.Tensor:
    # Single-kernel `SPLIT_K=1, num_stages=2` preserves 4 CTAs/SM occupancy and avoids
    # `128` extra `_reduce_w4_splitk` launches + FP32 `part` HBM roundtrips per step!
    if m > 128:
        bm, bn, warps, stages = 128, 128, 8, 2
    elif m > 32:
        bm, bn, warps, stages = 64, 64, 4, 2
    elif m > 16:
        bm, bn, warps, stages = 32, 64, 4, 2
    else:
        bm, bn, warps, stages = 16, 64, 4, 2
    bk = 64
    grid_m = triton.cdiv(m, bm)
    grid_n = triton.cdiv(n, bn)
    k_per_split = triton.cdiv(k, bk) * bk
    single_grp = (group_size >= bk) and (group_size % bk == 0)

    out = torch.empty((m, n), dtype=torch.bfloat16, device=x_c.device)
    _w4a16_splitk_2d_gemm_kernel[(grid_m, grid_n, 1)](
        x_c, w_int_t, scales_t,
        bias if bias is not None else out, out,
        m, n, k, w_int_t.size(0), scales_t.size(0), k_per_split,
        x_c.stride(0), x_c.stride(1),
        w_int_t.stride(0), w_int_t.stride(1),
        scales_t.stride(0), scales_t.stride(1),
        0, out.stride(0), out.stride(1),
        group_size, single_grp, bias is not None, 1,
        bm, bn, bk,
        num_warps=warps, num_stages=stages,
    )
    return out


def _encode_int4pack_input(q_u4: torch.Tensor, fmt: str) -> torch.Tensor:
    """Build candidate input tensor for `torch._convert_weight_to_int4pack` across PyTorch CUDA/CPU ABIs."""
    n, k = q_u4.shape
    if fmt == "int32_unpacked":
        return q_u4.to(torch.int32).contiguous()
    if fmt == "int32_le8":
        q8 = q_u4.reshape(n, k // 8, 8).to(torch.int32)
        shifts = torch.arange(0, 32, 4, device=q_u4.device, dtype=torch.int32)
        return ((q8 << shifts).sum(dim=-1)).to(torch.int32).contiguous()
    if fmt == "int32_be8":
        q8 = q_u4.reshape(n, k // 8, 8).to(torch.int32)
        shifts = torch.arange(28, -4, -4, device=q_u4.device, dtype=torch.int32)
        return ((q8 << shifts).sum(dim=-1)).to(torch.int32).contiguous()
    if fmt == "u8_hi_lo":
        return ((q_u4[:, 0::2] << 4) | q_u4[:, 1::2]).to(torch.uint8).contiguous()
    return ((q_u4[:, 1::2] << 4) | q_u4[:, 0::2]).to(torch.uint8).contiguous()


def _probe_optimal_w4_cuda_backend(device: torch.device, group_size: int = 128) -> dict:
    """1-time `<1ms` silicon calibration comparing PyTorch `tinygemm` (`_weight_int4pack_mm`) vs 2D Split-K Triton."""
    key = (device.type, device.index or 0)
    if key in _W4_BACKEND_CACHE:
        return _W4_BACKEND_CACHE[key]

    info = {"use_int4pack": False, "nibble_order": None, "inner_k_tiles": 8, "int4pack_ms": None, "triton_splitk_ms": None}
    if (device.type != "cuda" or not torch.cuda.is_available()
            or not hasattr(torch, "_convert_weight_to_int4pack")
            or not hasattr(torch, "_weight_int4pack_mm")
            or group_size not in (32, 64, 128, 256)):
        _W4_BACKEND_CACHE[key] = info
        return info

    try:
        n_t, k_t = 2560, 2560
        w_test = torch.randn((n_t, k_t), device=device, dtype=torch.bfloat16) * 0.02
        q_u4, scales, _, _ = _quantize_w4_codes_and_scales(w_test, group_size=group_size)
        w_int_t = pack_w4a16_interleaved_bk64(q_u4)
        scales_t = scales.t().contiguous()
        w_deq = unpack_w4a16_interleaved_bk64(w_int_t, scales_t, k_t, group_size=group_size)

        x_chk = torch.randn((16, k_t), device=device, dtype=torch.bfloat16)
        y_ref = F.linear(x_chk, w_deq)
        sz = torch.zeros((k_t // group_size, n_t, 2), device=device, dtype=torch.bfloat16)
        sz[:, :, 0] = scales_t

        valid_order = None
        valid_ktiles = 8
        valid_pack = None
        for fmt_name in ("int32_unpacked", "int32_le8", "int32_be8", "u8_hi_lo", "u8_lo_hi"):
            for kt in (8, 4, 2):
                try:
                    w_cand_in = _encode_int4pack_input(q_u4, fmt_name)
                    cand_pack = torch._convert_weight_to_int4pack(w_cand_in, kt)
                    y_cand = torch._weight_int4pack_mm(x_chk, cand_pack, group_size, sz)
                    rel_err = float((y_cand.float() - y_ref.float()).norm() / y_ref.float().norm().clamp_min(1e-6))
                    if rel_err < 0.025:
                        valid_order = fmt_name
                        valid_ktiles = kt
                        valid_pack = cand_pack
                        break
                except Exception:
                    continue
            if valid_pack is not None:
                break

        if valid_order is not None and valid_pack is not None:
            x66 = torch.randn((66, k_t), device=device, dtype=torch.bfloat16)
            for _ in range(2):
                _ = torch._weight_int4pack_mm(x66, valid_pack, group_size, sz)
                _ = _run_triton_splitk_w4(x66, w_int_t, scales_t, None, 66, n_t, k_t, group_size)
            torch.cuda.synchronize(device)

            s1, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s1.record()
            for _ in range(6):
                _ = torch._weight_int4pack_mm(x66, valid_pack, group_size, sz)
            e1.record()

            s2, e2 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s2.record()
            for _ in range(6):
                _ = _run_triton_splitk_w4(x66, w_int_t, scales_t, None, 66, n_t, k_t, group_size)
            e2.record()
            torch.cuda.synchronize(device)

            t_i4 = float(s1.elapsed_time(e1)) / 6.0
            t_tr = float(s2.elapsed_time(e2)) / 6.0
            info["nibble_order"] = valid_order
            info["inner_k_tiles"] = valid_ktiles
            info["int4pack_ms"] = round(t_i4, 4)
            info["triton_splitk_ms"] = round(t_tr, 4)
            info["use_int4pack"] = t_i4 <= t_tr
    except Exception:
        pass

    _W4_BACKEND_CACHE[key] = info
    return info


class AsymmetricQuantLinear(nn.Module):
    """Dense projection wrapper supporting W4A16 (tinygemm / 2D Split-K Triton), FP8, and R=275 dispatch."""

    def __init__(self, linear: nn.Linear, mode: str = "w4a16", *, group_size: int = 128,
                 knee_rows: int = ROOFLINE_KNEE_ROWS, compute_backend: str = "bf16",
                 retain_bf16_for_compute: bool | None = None, shared_bf16_weight: bool = False):
        super().__init__()
        if mode not in QUANT_MODES or mode == "none":
            raise ValueError(f"AsymmetricQuantLinear requires mode in {QUANT_MODES[1:]}, got {mode!r}")
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.mode = mode
        self.group_size = group_size
        self.knee_rows = knee_rows
        self.compute_backend = compute_backend
        self.dispatch_counts = Counter()
        self.w4_backend = "cpu_ref"

        if linear.bias is not None:
            self.register_buffer("bias", linear.bias.detach().to(torch.bfloat16))
        else:
            self.bias = None

        need_w4 = mode in ("w4a16", "regime_auto")
        need_fp8 = mode == "fp8" or (mode == "regime_auto" and compute_backend == "fp8")
        if retain_bf16_for_compute is None:
            retain_bf16_for_compute = mode == "regime_auto" and compute_backend == "bf16"

        for buf_name in (
            "w4_packed_t", "w4_interleaved_t", "w4_scales_t",
            "w4_int4pack", "w4_scale_and_zero",
            "w_fp8", "w_fp8_scale", "w_bf16",
        ):
            self.register_buffer(buf_name, None)

        if need_w4:
            dev = linear.weight.device
            probe = _probe_optimal_w4_cuda_backend(dev, group_size=group_size)
            can_int4pack = (
                probe["use_int4pack"]
                and self.out_features % 8 == 0
                and self.in_features % max(group_size, 128) == 0
            )
            if dev.type == "cuda" and can_int4pack:
                q_u4, scales, _, _ = _quantize_w4_codes_and_scales(linear.weight, group_size=group_size)
                w_in = _encode_int4pack_input(q_u4, probe["nibble_order"])
                sz = torch.zeros((self.in_features // group_size, self.out_features, 2),
                                 device=dev, dtype=torch.bfloat16)
                sz[:, :, 0] = scales.t()
                self.register_buffer("w4_int4pack", torch._convert_weight_to_int4pack(w_in, probe["inner_k_tiles"]))
                self.register_buffer("w4_scale_and_zero", sz)
                self.w4_backend = "tinygemm_int4pack"
            elif dev.type == "cuda":
                q_u4, scales, _, _ = _quantize_w4_codes_and_scales(linear.weight, group_size=group_size)
                self.register_buffer("w4_interleaved_t", pack_w4a16_interleaved_bk64(q_u4))
                self.register_buffer("w4_scales_t", scales.t().contiguous())
                self.w4_backend = "triton_splitk_2d"
            else:
                packed, scales, _ = pack_w4a16_weight(linear.weight, group_size=group_size)
                self.register_buffer("w4_packed_t", packed.t().contiguous())
                self.register_buffer("w4_scales_t", scales.t().contiguous())
                self.w4_backend = "cpu_ref"
        else:
            self.w4_backend = "none"

        if need_fp8:
            w_fp8, _, scale_w = quantize_fp8_weight(linear.weight)
            self.register_buffer("w_fp8", w_fp8)
            self.register_buffer("w_fp8_scale", scale_w)

        if retain_bf16_for_compute:
            w_ref = linear.weight.detach()
            if shared_bf16_weight and w_ref.dtype == torch.bfloat16 and w_ref.is_contiguous():
                self.register_buffer("w_bf16", w_ref)
            else:
                self.register_buffer("w_bf16", w_ref.to(torch.bfloat16).contiguous())

    @property
    def w4_packed(self) -> torch.Tensor | None:
        return None if self.w4_packed_t is None else self.w4_packed_t.t()

    @property
    def w4_scales(self) -> torch.Tensor | None:
        if self.w4_scales_t is not None:
            return self.w4_scales_t.t()
        if self.w4_scale_and_zero is not None:
            return self.w4_scale_and_zero[:, :, 0].t()
        return None

    @property
    def compressed_nbytes(self) -> int:
        total = 0 if self.bias is None else self.bias.nbytes
        if self.w4_int4pack is not None:
            # Count packed int4 weights + primary scale table (`w4_scale_and_zero[..., 0]`)
            total += self.w4_int4pack.nbytes + (self.w4_scale_and_zero.nbytes // 2)
        elif self.w4_interleaved_t is not None:
            total += self.w4_interleaved_t.nbytes + self.w4_scales_t.nbytes
        elif self.w4_packed_t is not None:
            total += self.w4_packed_t.nbytes + self.w4_scales_t.nbytes
        elif self.w_fp8 is not None:
            total += self.w_fp8.nbytes + self.w_fp8_scale.nbytes
        return total

    def _dequantize_fallback_weight(self, out_dtype: torch.dtype) -> torch.Tensor:
        if self.w4_int4pack is not None:
            eye = torch.eye(self.in_features, device=self.w4_int4pack.device, dtype=torch.bfloat16)
            return torch._weight_int4pack_mm(
                eye, self.w4_int4pack, self.group_size, self.w4_scale_and_zero
            ).t().contiguous().to(out_dtype)
        if self.w4_interleaved_t is not None:
            return unpack_w4a16_interleaved_bk64(
                self.w4_interleaved_t, self.w4_scales_t, self.in_features,
                group_size=self.group_size, out_dtype=out_dtype,
            )
        return unpack_w4a16_weight(
            self.w4_packed, self.w4_scales, self.in_features,
            group_size=self.group_size, out_dtype=out_dtype,
        )

    def _run_w4a16(self, x2d: torch.Tensor) -> torch.Tensor:
        if x2d.is_cuda and torch.cuda.is_available():
            x_c = x2d.to(torch.bfloat16).contiguous()
            if self.w4_int4pack is not None:
                out = torch._weight_int4pack_mm(
                    x_c, self.w4_int4pack, self.group_size, self.w4_scale_and_zero
                )
                if self.bias is not None:
                    out = out + self.bias
                return out.to(x2d.dtype)
            if self.w4_interleaved_t is not None:
                m, k = x_c.shape
                out = _run_triton_splitk_w4(
                    x_c, self.w4_interleaved_t, self.w4_scales_t, self.bias,
                    m, self.out_features, k, self.group_size,
                )
                return out.to(x2d.dtype)
        w_deq = self._dequantize_fallback_weight(x2d.dtype)
        bias = None if self.bias is None else self.bias.to(x2d.dtype)
        return F.linear(x2d, w_deq, bias)

    def _run_fp8(self, x2d: torch.Tensor) -> torch.Tensor:
        if _supports_native_fp8_mm(x2d.device) and x2d.size(0) % 16 == 0 and self.in_features % 16 == 0 and self.out_features % 16 == 0:
            finfo = torch.finfo(torch.float8_e4m3fn)
            x_fp32 = x2d.float()
            amax_x = x_fp32.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
            scale_x = (amax_x / finfo.max).to(torch.float32).contiguous()
            x_fp8 = (x_fp32 / scale_x).clamp(finfo.min, finfo.max).to(torch.float8_e4m3fn).contiguous()
            w_col = self.w_fp8.t()
            out = torch._scaled_mm(
                x_fp8, w_col, scale_a=scale_x, scale_b=self.w_fp8_scale,
                bias=None if self.bias is None else self.bias.to(torch.bfloat16),
                out_dtype=torch.bfloat16,
            )
            return out.to(x2d.dtype)
        w_deq = dequantize_fp8_weight(self.w_fp8, self.w_fp8_scale, out_dtype=x2d.dtype)
        bias = None if self.bias is None else self.bias.to(x2d.dtype)
        return F.linear(x2d, w_deq, bias)

    def _run_bf16_compute(self, x2d: torch.Tensor) -> torch.Tensor:
        if self.w_bf16 is not None and self.w_bf16.numel() > 0:
            w = self.w_bf16.to(x2d.dtype)
        else:
            w = self._dequantize_fallback_weight(x2d.dtype)
        bias = None if self.bias is None else self.bias.to(x2d.dtype)
        return F.linear(x2d, w, bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape[:-1]
        x2d = x.reshape(-1, x.size(-1))
        active_rows = x2d.size(0)
        selected = select_quant_regime(
            active_rows, mode=self.mode, knee_rows=self.knee_rows, compute_backend=self.compute_backend
        )
        self.dispatch_counts[selected] += 1
        if selected == "w4a16":
            out = self._run_w4a16(x2d)
        elif selected == "fp8":
            out = self._run_fp8(x2d)
        else:
            out = self._run_bf16_compute(x2d)
        return out.reshape(*orig_shape, self.out_features)


class QuantPacked:
    """Fused multi-projection block compressing dense heads while keeping GDN scalar gates exact BF16."""

    def __init__(self, *modules, quant_flags=None, mode="w4a16", group_size=128,
                 knee_rows=ROOFLINE_KNEE_ROWS, compute_backend="bf16",
                 retain_bf16_for_compute: bool | None = None, wave2_fast_lora: bool = False):
        from glance_stream.engine.layers import apply_routes, base

        self._apply_routes = apply_routes
        self.wave2_fast_lora = bool(wave2_fast_lora)
        bases = [base(m) for m in modules]
        self.modules = bases
        self.sizes = [m.out_features for m in bases]
        if quant_flags is None:
            quant_flags = [True] * len(bases)
        self.quant_flags = tuple(bool(f) for f in quant_flags)

        dense_mods = [m for m, q in zip(bases, self.quant_flags) if q]
        exact_mods = [m for m, q in zip(bases, self.quant_flags) if not q]
        self.dense_indices = [i for i, q in enumerate(self.quant_flags) if q]
        self.exact_indices = [i for i, q in enumerate(self.quant_flags) if not q]
        self.dense_sizes = [m.out_features for m in dense_mods]
        self.exact_sizes = [m.out_features for m in exact_mods]

        dense_w = torch.cat([m.weight.detach() for m in dense_mods], dim=0)
        dense_b = None
        if any(m.bias is not None for m in dense_mods):
            dense_b = torch.cat([
                m.bias.detach() if m.bias is not None else m.weight.new_zeros(m.out_features)
                for m in dense_mods
            ], dim=0)
        combined = nn.Linear(dense_w.size(1), dense_w.size(0), bias=dense_b is not None,
                             device=dense_w.device, dtype=dense_w.dtype)
        combined.weight.data.copy_(dense_w)
        if dense_b is not None:
            combined.bias.data.copy_(dense_b)
        self.quant_linear = AsymmetricQuantLinear(
            combined, mode=mode, group_size=group_size, knee_rows=knee_rows,
            compute_backend=compute_backend, retain_bf16_for_compute=retain_bf16_for_compute,
        )
        del combined, dense_w

        if exact_mods:
            self.exact_weight = torch.cat([m.weight.detach() for m in exact_mods], dim=0)
            self.exact_bias = None
            if any(m.bias is not None for m in exact_mods):
                self.exact_bias = torch.cat([
                    m.bias.detach() if m.bias is not None else m.weight.new_zeros(m.out_features)
                    for m in exact_mods
                ], dim=0)
        else:
            self.exact_weight = self.exact_bias = None

    def __call__(self, x, routes, label, lora, lora_tiles=None, profiler=None):
        with torch.autograd.profiler.record_function(label):
            if profiler is not None and profiler.enabled:
                with profiler.record("Dense_GEMM_ms"):
                    y_dense = self.quant_linear(x)
                    y = self._merge_exact(x, y_dense)
            else:
                y_dense = self.quant_linear(x)
                y = self._merge_exact(x, y_dense)
        if self.wave2_fast_lora:
            from glance_stream.engine.wave2_kernels import fast_bf16_apply_routes
            if profiler is not None and profiler.enabled and routes:
                with profiler.record("LoRA_ms"):
                    return fast_bf16_apply_routes(y, x, self.modules, routes).split(self.sizes, dim=-1)
            return fast_bf16_apply_routes(y, x, self.modules, routes).split(self.sizes, dim=-1)
        if profiler is not None and profiler.enabled and routes:
            with profiler.record("LoRA_ms"):
                return self._apply_routes(y, x, self.modules, routes, lora, lora_tiles).split(self.sizes, dim=-1)
        return self._apply_routes(y, x, self.modules, routes, lora, lora_tiles).split(self.sizes, dim=-1)

    def _merge_exact(self, x, y_dense):
        if self.exact_weight is None:
            return y_dense
        y_exact = F.linear(x, self.exact_weight.to(x.dtype),
                           None if self.exact_bias is None else self.exact_bias.to(x.dtype))
        dense_parts = y_dense.split(self.dense_sizes, dim=-1)
        exact_parts = y_exact.split(self.exact_sizes, dim=-1)
        ordered = [None] * len(self.modules)
        for idx, part in zip(self.dense_indices, dense_parts):
            ordered[idx] = part
        for idx, part in zip(self.exact_indices, exact_parts):
            ordered[idx] = part
        return torch.cat(ordered, dim=-1)


def release_quantized_bf16_weights(lm: nn.Module, decoder=None) -> int:
    """Free original ~6.8 GiB BF16 `nn.Linear.weight` storage on quantized dense modules for standalone W4A16 serving."""
    from glance_stream.engine.layers import base
    freed_bytes = 0
    if decoder is not None:
        for qlin in (*getattr(decoder, "out_quant", {}).values(), *getattr(decoder, "down_quant", {}).values()):
            if getattr(qlin, "w_bf16", None) is not None and qlin.w_bf16.numel() > 0:
                freed_bytes += qlin.w_bf16.nbytes
                qlin.w_bf16 = None
        for blk in (*getattr(decoder, "input", ()), *getattr(decoder, "mlp", ())):
            if isinstance(blk, QuantPacked) and getattr(blk.quant_linear, "w_bf16", None) is not None:
                freed_bytes += blk.quant_linear.w_bf16.nbytes
                blk.quant_linear.w_bf16 = None
    for layer in lm.layers:
        for sub_name in ("self_attn", "linear_attn", "mlp"):
            sub = getattr(layer, sub_name, None)
            if sub is None:
                continue
            for t_name in DENSE_QUANT_TARGETS:
                mod = getattr(sub, t_name, None)
                if mod is None:
                    continue
                lin = base(mod)
                if isinstance(lin, nn.Linear) and lin.weight.numel() > 0:
                    freed_bytes += lin.weight.nbytes
                    # Keep shape metadata `(0, in_features)` / 0-byte storage on same device & dtype
                    lin.weight = nn.Parameter(lin.weight.new_empty(0), requires_grad=False)
    return freed_bytes


@dataclass(frozen=True)
class AsymmetricQuantAudit:
    mode: str
    quantized_layers: int
    original_dense_bytes: int
    compressed_dense_bytes: int
    compression_ratio: float
    all_gdn_fp32: bool
    all_kv_bf16: bool
    all_lora_bf16: bool
    live_int8_kv: bool = False
    w4_backend: str = "none"


def audit_asymmetric_decoder(decoder, states=None, kv=None, banks=None,
                             *, tiered_kv=None) -> AsymmetricQuantAudit:
    """Verify byte compression and strict FP32 S_t / BF16 or Tiered-INT8 KV / BF16 LoRA invariants."""
    has_live_int8 = tiered_kv is not None and len(tiered_kv) > 0
    enforce_asymmetric_precision(
        states or {}, kv=kv, routes=[(None, b) for b in (banks or [])], allow_tiered_kv=has_live_int8
    )
    orig_bytes = 0
    comp_bytes = 0
    q_count = 0
    backend_used = "none"
    for block in [*getattr(decoder, "input", ()), *getattr(decoder, "mlp", ())]:
        if isinstance(block, QuantPacked):
            q_count += 1
            if backend_used == "none":
                backend_used = block.quant_linear.w4_backend
            orig_bytes += sum(blk_m.in_features * blk_m.out_features * 2 for blk_m in block.modules)
            comp_bytes += block.quant_linear.compressed_nbytes + (
                0 if block.exact_weight is None else block.exact_weight.nbytes
            )
    for qlin in (*getattr(decoder, "out_quant", {}).values(), *getattr(decoder, "down_quant", {}).values()):
        q_count += 1
        if backend_used == "none":
            backend_used = qlin.w4_backend
        orig_bytes += qlin.in_features * qlin.out_features * 2
        comp_bytes += qlin.compressed_nbytes
    ratio = (orig_bytes / comp_bytes) if comp_bytes > 0 else 1.0
    return AsymmetricQuantAudit(
        mode=getattr(decoder, "quant", "none"),
        quantized_layers=q_count,
        original_dense_bytes=orig_bytes,
        compressed_dense_bytes=comp_bytes,
        compression_ratio=ratio,
        all_gdn_fp32=True,
        all_kv_bf16=not has_live_int8,
        all_lora_bf16=True,
        live_int8_kv=has_live_int8,
        w4_backend=backend_used,
    )
