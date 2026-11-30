"""Static Qwen3.5 vision tower with CUDA-Graph capture and pruned patch encoding."""
from functools import lru_cache

from glance_stream.engine.graphs import Graphs
import torch
import torch.nn.functional as F

if torch.cuda.is_available():
    import triton
    import triton.language as tl

    @triton.jit
    def _rotary(Q, K, Cos, Sin, OutQ, OutK, N, H: tl.constexpr, D: tl.constexpr,
                TOKEN_STRIDE: tl.constexpr, BLOCK: tl.constexpr):
        # Each lane owns a pair across the two head halves, so each source value is read once.
        pair = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        token = pair // (H * (D // 2))
        head = pair // (D // 2) % H
        col = pair % (D // 2)
        mask = token < N
        offs = token * TOKEN_STRIDE + head * D + col
        table = token * D + col
        c0 = tl.load(Cos + table, mask, 0).to(tl.float32)
        c1 = tl.load(Cos + table + D // 2, mask, 0).to(tl.float32)
        s0 = tl.load(Sin + table, mask, 0).to(tl.float32)
        s1 = tl.load(Sin + table + D // 2, mask, 0).to(tl.float32)
        q0 = tl.load(Q + offs, mask, 0).to(tl.float32)
        q1 = tl.load(Q + offs + D // 2, mask, 0).to(tl.float32)
        k0 = tl.load(K + offs, mask, 0).to(tl.float32)
        k1 = tl.load(K + offs + D // 2, mask, 0).to(tl.float32)
        out = (token * H + head) * D + col
        tl.store(OutQ + out, q0 * c0 - q1 * s0, mask)
        tl.store(OutQ + out + D // 2, q1 * c1 + q0 * s1, mask)
        tl.store(OutK + out, k0 * c0 - k1 * s0, mask)
        tl.store(OutK + out + D // 2, k1 * c1 + k0 * s1, mask)


def rotary(q, k, cos, sin):
    if q.is_cuda and torch.cuda.is_available():
        n, h, d = q.shape
        oq, ok = (torch.empty((n, h, d), dtype=q.dtype, device=q.device) for _ in range(2))
        block = 512
        _rotary[(triton.cdiv(n * h * (d // 2), block),)](
            q, k, cos.contiguous(), sin.contiguous(), oq, ok, n, h, d, q.stride(0), block,
            enable_fp_fusion=False)
        return oq, ok
    c = cos.float().unsqueeze(1)
    s = sin.float().unsqueeze(1)
    half = q.size(-1) // 2

    def _apply(x):
        xf = x.float()
        x0, x1 = xf[..., :half], xf[..., half:]
        rot = torch.cat((-x1, x0), dim=-1)
        return (xf * c + rot * s).to(x.dtype)

    return _apply(q), _apply(k)


class FastVision:
    """Uniform grids of independent two-frame tubelets, matching Stream.encode."""
    def __init__(self, visual, graph_limit=8, graph_memory_mb=8192, *, pin_pool=False, unwarmed_policy="warn_eager"):
        self.visual = visual
        self.graphs = Graphs(graph_limit, graph_memory_mb * 1024**2, name="vision",
                             pin_pool=pin_pool, unwarmed_policy=unwarmed_policy)
        self.tables = lru_cache(maxsize=max(4, graph_limit))(self._tables)

    def _tables(self, groups, height, width):
        from transformers.models.qwen3_5 import modeling_qwen3_5 as Q
        v = self.visual
        grid = torch.tensor([[1, height, width]] * groups, device=v.pos_embed.weight.device)
        idx, weights = Q.get_vision_interpolation_indices_and_weights(
            grid, num_grid_per_side=v.num_grid_per_side, mode=v.interpolation_mode,
            align_corners=v.interpolation_align_corners, spatial_merge_size=v.spatial_merge_size, kwargs={})
        pos = (v.pos_embed(idx) * weights[:, :, None]).sum(1)
        pid = Q.get_vision_position_ids(grid, v.spatial_merge_size, kwargs={})
        cos, sin = v.rotary_pos_emb(pos, pid)
        return pos, cos.contiguous(), sin.contiguous()

    @torch.no_grad()
    def __call__(self, pixels, groups, height, width):
        key = groups, height, width
        length = height * width
        if min(key) <= 0 or pixels.ndim != 2 or len(pixels) != groups * length:
            raise ValueError("patch rows must match the supplied tubelet grid")
        pos, cos, sin = self.tables(*key)
        v = self.visual
        def tower(px):
            x = v.patch_embed(px) + pos.to(px.dtype)
            for block in v.blocks:
                attn = block.attn
                # HF stores all three projections in one fused QKV weight.
                qkv = attn.qkv(block.norm1(x)).reshape(len(x), 3, attn.num_heads, -1)
                q, k, value = qkv.unbind(1)
                q, k = rotary(q, k, cos, sin)
                # Match HF's independent SDPA reduction for each image.
                attended = []
                for i in range(groups):
                    sl = slice(i * length, (i+1) * length)
                    qi, ki, vi = (t[sl].transpose(0, 1)[None] for t in (q, k, value))
                    o = F.scaled_dot_product_attention(qi, ki, vi, scale=attn.scaling)
                    attended.append(o[0].transpose(0, 1).reshape(length, -1))
                x = x + attn.proj(attended[0] if groups == 1 else torch.cat(attended))
                x = x + block.mlp(block.norm2(x))
            return v.merger(x)
        if len(pixels) > 16384:
            return tower(pixels)
        return self.graphs.run(key, tower, (pixels,), own=True)

    @torch.no_grad()
    def encode_pruned(self, pixels: torch.Tensor, groups: int, height: int, width: int,
                      selected_merged_indices: torch.Tensor) -> torch.Tensor:
        """Encode only the `T in {16, 64}` selected 2x2 merged cells, preserving exact 2D ViT pos/RoPE!

        `pixels`: `(groups * height * width, px_dim)` in merge-window major order (`4` raw patches per merged cell).
        `selected_merged_indices`: `(groups, T)` int64 indices in `[0, (height//2)*(width//2))` sorted in raster order.
        """
        t_bucket = selected_merged_indices.size(1)
        merged_total = (height // 2) * (width // 2)
        if t_bucket == merged_total:
            return self(pixels, groups, height, width)
        if t_bucket == 0:
            out_dim = self.visual.merger.mlp[-1].out_features
            return pixels.new_empty((0, out_dim))

        pos, cos, sin = self.tables(groups, height, width)
        v = self.visual
        # Expand each merged index `m` to its 4 contiguous raw patches `[4*m, 4*m+1, 4*m+2, 4*m+3]`
        offsets = torch.arange(4, device=pixels.device, dtype=torch.long)
        group_base = (torch.arange(groups, device=pixels.device, dtype=torch.long) * merged_total)[:, None]
        merged_global = (group_base + selected_merged_indices).reshape(-1)
        raw_idx = (merged_global[:, None] * 4 + offsets[None, :]).reshape(-1)  # (groups * T * 4,)

        px_sub = pixels.index_select(0, raw_idx)
        pos_sub = pos.index_select(0, raw_idx)
        cos_sub = cos.index_select(0, raw_idx).contiguous()
        sin_sub = sin.index_select(0, raw_idx).contiguous()
        raw_per_group = t_bucket * 4
        key = ("pruned", groups, height, width, t_bucket)

        def pruned_tower(px, p_emb, c_emb, s_emb):
            x = v.patch_embed(px) + p_emb.to(px.dtype)
            for block in v.blocks:
                attn = block.attn
                qkv = attn.qkv(block.norm1(x)).reshape(len(x), 3, attn.num_heads, -1)
                q, k, value = qkv.unbind(1)
                q, k = rotary(q, k, c_emb, s_emb)
                attended = []
                for i in range(groups):
                    sl = slice(i * raw_per_group, (i + 1) * raw_per_group)
                    qi, ki, vi = (t[sl].transpose(0, 1)[None] for t in (q, k, value))
                    o = F.scaled_dot_product_attention(qi, ki, vi, scale=attn.scaling)
                    attended.append(o[0].transpose(0, 1).reshape(raw_per_group, -1))
                x = x + attn.proj(attended[0] if groups == 1 else torch.cat(attended))
                x = x + block.mlp(block.norm2(x))
            return v.merger(x)

        return self.graphs.run(key, pruned_tower, (px_sub, pos_sub, cos_sub, sin_sub), own=True)


def bf16_errors(actual, oracle):
    if actual.shape != oracle.shape or actual.dtype != oracle.dtype or actual.dtype != torch.bfloat16:
        raise AssertionError("merged tower output shape or dtype differs")
    ref = oracle.float()
    delta = actual.float() - ref
    maximum = delta.abs().max().item()
    relative = (delta.norm() / ref.norm().clamp_min(1e-12)).item()
    # One BF16 relative spacing in L2, two spacings at the largest activation.
    eps = torch.finfo(torch.bfloat16).eps
    if not (maximum <= 2*eps*ref.abs().max().item() and relative <= eps):
        raise AssertionError(f"tower exceeds BF16 envelope: max abs {maximum}, relative L2 {relative}")
    return dict(max_abs=maximum, relative_l2=relative)
