"""CUDA-Graph native fixed three-bucket spatiotemporal Delta-Pruner (T in {0, 16, 64})
with 3D-MRoPE coordinate fidelity and state-consistent GDN + causal_conv1d skipping.
"""
from collections import Counter
from dataclasses import dataclass, replace
import math
import torch
import torch.nn.functional as F

from glance_stream.engine.state import Run, Window, WritePlan, f32

DELTA_BUCKETS = (0, 16, 64)
IDLE_DECAY_MODES = ("freeze", "closed_form")
CONV_IDLE_MODES = ("hold", "quiescent_zero")


@dataclass(frozen=True)
class PruneDecision:
    bucket: int                       # Strictly one of {0, 16, 64}
    selected_indices: torch.Tensor    # (B, bucket) int64 in strictly ascending raster order
    patch_deltas: torch.Tensor        # (B, N_patches) float32 L2 rms delta
    active_counts: torch.Tensor       # (B,) int64 count of patches exceeding patch_threshold


def compute_idle_gdn_decay(a_log: torch.Tensor, dt_bias: torch.Tensor, delta_tokens: int = 1) -> torch.Tensor:
    """Closed-form per-head scalar damping factor gamma_idle^(delta_tokens) in FP32.

    Matches GDN's zero-input recurrent transition S_{t+n} = exp(n * g_idle) * S_t where
    g_idle = -exp(A_log) * softplus(dt_bias) < 0.
    """
    if delta_tokens <= 0:
        return torch.ones_like(a_log, dtype=torch.float32)
    g_idle = -a_log.float().exp() * F.softplus(dt_bias.float())
    return torch.exp(g_idle * float(delta_tokens))


@torch.no_grad()
def apply_idle_state_compensation(states: dict, gdn_modules: dict, *,
                                  idle_decay_mode: str = "closed_form",
                                  conv_idle_mode: str = "hold",
                                  delta_tokens: int = 1,
                                  stream_mask: torch.Tensor | None = None):
    """Maintain GDN recurrent S_t (FP32) and 3-step causal_conv1d consistency during T=0 skips.

    - `idle_decay_mode == "freeze"`: leaves FP32 S_t and conv1d tail bitwise untouched.
    - `idle_decay_mode == "closed_form"`: applies S_t <- gamma_idle^(delta_tokens) * S_t in-place
      in FP32 (preserving real-time exponential forgetting horizon across static intervals) and
      optionally relaxes `conv1d` tail according to `conv_idle_mode`.
    """
    if idle_decay_mode not in IDLE_DECAY_MODES:
        raise ValueError(f"idle_decay_mode must be in {IDLE_DECAY_MODES}, got {idle_decay_mode!r}")
    if conv_idle_mode not in CONV_IDLE_MODES:
        raise ValueError(f"conv_idle_mode must be in {CONV_IDLE_MODES}, got {conv_idle_mode!r}")
    for li, (seed, tail) in states.items():
        if seed.dtype != torch.float32:
            raise TypeError(f"GDN state S_t at layer {li} must stay float32, got {seed.dtype}")
    if idle_decay_mode == "freeze" or delta_tokens <= 0:
        return

    for li, (seed, tail) in states.items():
        mod = gdn_modules[li]
        gamma = compute_idle_gdn_decay(mod.A_log, mod.dt_bias, delta_tokens=delta_tokens)
        scale = gamma.view(1, -1, 1, 1)  # (1, H_v, 1, 1) FP32
        if stream_mask is None:
            seed.mul_(scale)
            if conv_idle_mode == "quiescent_zero":
                tail.zero_()
        else:
            mask_s = stream_mask.view(-1, 1, 1, 1)
            seed.copy_(torch.where(mask_s, seed * scale, seed))
            if conv_idle_mode == "quiescent_zero":
                tail.masked_fill_(stream_mask.view(-1, 1, 1), 0)


def advance_window_clock_only(old: Window, times, grid, tokenize, *, full_s, sub_s, sub_fps,
                              ts_every, max_pos, keep_all, capacity) -> WritePlan:
    """Advance continuous timestamps and 3D-MRoPE clock for T=0 static frames with zero KV writes."""
    gh, gw = grid
    if not times or min(gh, gw) <= 0:
        raise ValueError("clock advance requires at least one timestamp and a positive grid")
    times = tuple(map(float, times))
    shift = old.shift() if not keep_all and old.pos >= max_pos else 0
    runs = [replace(r, offset=r.offset + shift) if shift and r.time >= 0 else r for r in old.runs]
    p, last_ts = old.pos - shift, old.last_ts
    stamps = []
    for t in times:
        ids = ()
        if t - last_ts >= ts_every - 1e-6:
            ids = tuple(tokenize(f"<{t:.1f} seconds>"))
            last_ts = t
        stamps.append(ids)
        # Advance base RoPE clock by the exact tubelet temporal span so subsequent frames keep
        # identical wall-clock relative 3D-MRoPE distances whether T=0, T=16, or T=64 ran!
        v = p + len(ids) + 1
        stop = v + max(gh, gw)
        p = stop + 1
    window = Window(tuple(runs), p, times[-1], last_ts, old.n_written,
                    old.rebases + int(shift > 0))
    if not keep_all:
        window = window.retain(full_s, sub_s, sub_fps)
    return WritePlan(window, (), shift, tuple(stamps), ((), (), ()), (), capacity)


def plan_pruned_write(old: Window, times, grid, selected_indices, tokenize, *,
                      full_s, sub_s, sub_fps, ts_every, max_pos, keep_all, capacity) -> WritePlan:
    """Plan a fixed-bucket write (`T=0`, `T=16`, or `T=64`) preserving exact 3D-MRoPE `(t, h, w)`.

    `selected_indices`: 1D sequence/tensor of length `T in {0, 16, 64}` in strictly ascending
    raster order `0 <= idx_0 < idx_1 < ... < idx_{T-1} < gh * gw`.
    """
    gh, gw = grid
    if isinstance(selected_indices, torch.Tensor):
        if selected_indices.ndim == 2:
            if selected_indices.size(0) != 1:
                raise ValueError("plan_pruned_write expects 1D indices or single-stream (1, T); "
                                 "use build_pruned_mrope_positions for multi-stream per-row coordinates")
            sel = selected_indices[0].tolist()
        else:
            sel = selected_indices.tolist()
    else:
        sel = [int(i) for i in selected_indices]

    t_bucket = len(sel)
    if t_bucket not in DELTA_BUCKETS:
        raise ValueError(f"selected_indices length {t_bucket} is not in fixed DELTA_BUCKETS {DELTA_BUCKETS}")
    if t_bucket == 0:
        return advance_window_clock_only(
            old, times, grid, tokenize, full_s=full_s, sub_s=sub_s, sub_fps=sub_fps,
            ts_every=ts_every, max_pos=max_pos, keep_all=keep_all, capacity=capacity
        )
    if any(i < 0 or i >= gh * gw for i in sel):
        raise ValueError(f"selected patch index outside grid {grid}")
    if any(sel[k] >= sel[k + 1] for k in range(len(sel) - 1)):
        raise ValueError("selected_indices must be in strictly ascending spatial raster order for causal_conv1d")

    shift = old.shift() if not keep_all and old.pos >= max_pos else 0
    runs = [replace(r, offset=r.offset + shift) if shift and r.time >= 0 else r for r in old.runs]
    gaps, end = [], 0
    for run in sorted(runs, key=lambda r: r.start):
        if run.start > end:
            gaps.append((end, run.start))
        end = run.end

    p, last_ts = old.pos - shift, old.last_ts
    axes, stamps, spans, append = [[], [], []], [], [], []
    for t in times:
        ids = ()
        if t - last_ts >= ts_every - 1e-6:
            ids = tuple(tokenize(f"<{t:.1f} seconds>"))
            last_ts = t
        stamps.append(ids)
        v = p + len(ids) + 1
        stop = v + max(gh, gw)
        length = len(ids) + t_bucket + 2
        for j, (a, b) in enumerate(gaps):
            if b - a >= length:
                start = a
                gaps[j] = (a + length, b)
                break
        else:
            start = end
            end += length
        begin = len(axes[0])
        # Prefix timestamp + <|vision_start|>
        for axis_vals in axes:
            axis_vals.extend(range(p, v))
        # Exact 3D-MRoPE (t, h, w) coordinates from original (gh, gw) spatial cell!
        for idx in sel:
            row, col = idx // gw, idx % gw
            axes[0].append(v)
            axes[1].append(v + row)
            axes[2].append(v + col)
        # Trailing <|vision_end|> at stop = v + max(gh, gw)
        for axis_vals in axes:
            axis_vals.append(stop)
        spans.append((begin + len(ids) + 1, len(axes[0]) - 1))
        group = Run(start, f32(t), tuple(axes[0][begin:]))
        append.append(group)
        runs.append(group)
        p = stop + 1

    window = Window(tuple(runs), p, times[-1], last_ts, old.n_written + len(times),
                    old.rebases + int(shift > 0))
    if not keep_all:
        window = window.retain(full_s, sub_s, sub_fps)
    capacity = capacity if capacity >= end else 1 << (end - 1).bit_length()
    return WritePlan(window, tuple(append), shift, tuple(stamps),
                     tuple(tuple(a) for a in axes), tuple(spans), capacity)


def build_pruned_mrope_positions(base_v: int, grid: tuple[int, int], selected_indices: torch.Tensor,
                                 prefix_ids_len: int = 0) -> torch.Tensor:
    """Device-native 3D-MRoPE `(3, B, L)` builder for batched `T in {16, 64}` streams where each
    stream `b` may select a distinct raster-ordered subset `selected_indices[b]` of size `T`!
    """
    gh, gw = grid
    B, T = selected_indices.shape
    dev = selected_indices.device
    p = base_v - (prefix_ids_len + 1)
    stop = base_v + max(gh, gw)
    parts = []
    if prefix_ids_len + 1 > 0:
        pre = torch.arange(p, base_v, device=dev, dtype=torch.long).view(1, 1, -1).expand(3, B, -1)
        parts.append(pre)
    rows = torch.div(selected_indices, gw, rounding_mode="floor")
    cols = selected_indices % gw
    t_coord = torch.full_like(selected_indices, base_v)
    vis_pos = torch.stack((t_coord, base_v + rows, base_v + cols), dim=0)  # (3, B, T)
    parts.append(vis_pos)
    end_pos = torch.full((3, B, 1), stop, device=dev, dtype=torch.long)
    parts.append(end_pos)
    return torch.cat(parts, dim=-1)


class DeltaPruner:
    """GPU-native fixed three-bucket (`T in {0, 16, 64}`) tubelet delta router.

    Maintains an anchor patch state per stream so gradual sub-threshold lighting/motion drift
    accumulates against the last *written* patch representation rather than being lost!
    """

    def __init__(
        self,
        num_patches: int = 64,
        *,
        patch_threshold: float = 0.035,
        static_max_threshold: float | None = None,
        global_mean_threshold: float = 0.12,
        idle_decay_mode: str = "closed_form",
        conv_idle_mode: str = "hold",
        idle_step_tokens: int = 1,
    ):
        if num_patches != 64:
            raise ValueError("DeltaPruner targets 8x8=64 merged dual-frame tubelet grids")
        if idle_decay_mode not in IDLE_DECAY_MODES:
            raise ValueError(f"idle_decay_mode must be in {IDLE_DECAY_MODES}")
        if conv_idle_mode not in CONV_IDLE_MODES:
            raise ValueError(f"conv_idle_mode must be in {CONV_IDLE_MODES}")
        self.num_patches = num_patches
        self.patch_threshold = float(patch_threshold)
        self.static_max_threshold = (
            float(patch_threshold) if static_max_threshold is None else float(static_max_threshold)
        )
        self.global_mean_threshold = float(global_mean_threshold)
        self.idle_decay_mode = idle_decay_mode
        self.conv_idle_mode = conv_idle_mode
        self.idle_step_tokens = int(idle_step_tokens)
        self.anchor_patches: torch.Tensor | None = None
        self.bucket_counts = Counter()

    def reset(self):
        self.anchor_patches = None

    @staticmethod
    def normalize_merged_patches(patches: torch.Tensor, batch_size: int = 1, num_patches: int = 64) -> torch.Tensor:
        """Reshape tubelet patch rows `(B*256, D_raw)` or merged `(B, 64, D)` into `(B, 64, -1)`."""
        if patches.ndim == 3 and patches.shape[:2] == (batch_size, num_patches):
            return patches
        if patches.ndim == 2 and patches.size(0) == batch_size * num_patches * 4:
            # Merge-window major `(B * 64 * 4, D_raw)` -> `(B, 64, 4 * D_raw)`
            return patches.reshape(batch_size, num_patches, -1)
        if patches.ndim == 5:
            # Raw `(B, 2, 3, H, W)` dual-frame pairs -> merge-window major `(B, 64, -1)`
            from glance_stream.model.stream import patch_rows
            px, (ph, pw) = patch_rows(patches.float())
            merged = (ph // 2) * (pw // 2)
            if merged != num_patches:
                raise ValueError(f"expected {num_patches} merged patches, got {merged}")
            return px.reshape(batch_size, num_patches, -1)
        raise ValueError(f"unsupported patch tensor shape {tuple(patches.shape)} for batch={batch_size}")

    @torch.no_grad()
    def route_per_stream(self, patches: torch.Tensor, batch_size: int | None = None) -> list[PruneDecision]:
        """Classify each stream `b in [0, B)` independently into its own `{0, 16, 64}` bucket."""
        if batch_size is None:
            batch_size = patches.size(0) if patches.ndim in (3, 5) else 1
        curr = self.normalize_merged_patches(patches, batch_size=batch_size, num_patches=self.num_patches)
        dev = curr.device
        feat_dim = curr.size(-1)

        if self.anchor_patches is None or self.anchor_patches.shape != curr.shape or self.anchor_patches.device != dev:
            self.anchor_patches = curr.detach().clone()
            full_idx = torch.arange(self.num_patches, device=dev, dtype=torch.long)
            zeros = torch.zeros(self.num_patches, device=dev, dtype=torch.float32)
            active = torch.tensor(self.num_patches, device=dev, dtype=torch.long)
            out = []
            for _ in range(batch_size):
                self.bucket_counts[64] += 1
                out.append(PruneDecision(64, full_idx.unsqueeze(0), zeros.unsqueeze(0), active.unsqueeze(0)))
            return out

        diff = (curr.float() - self.anchor_patches.float())
        rms_delta = diff.norm(p=2, dim=-1) / math.sqrt(feat_dim)  # (B, 64)
        active_mask = rms_delta >= self.patch_threshold
        active_counts = active_mask.sum(dim=-1)                   # (B,)
        max_delta = rms_delta.amax(dim=-1)
        mean_delta = rms_delta.mean(dim=-1)

        decisions = []
        for b in range(batch_size):
            n_act = int(active_counts[b].item())
            mx = float(max_delta[b].item())
            mn = float(mean_delta[b].item())
            if n_act == 0 and mx < self.static_max_threshold:
                bucket = 0
                sel = torch.empty((1, 0), device=dev, dtype=torch.long)
                # Anchor unchanged: slow drift continues accumulating against last written state!
            elif n_act <= 16 and mn < self.global_mean_threshold:
                bucket = 16
                # Strictly sort top-16 indices in ascending 2D raster order for causal_conv1d!
                top16 = torch.topk(rms_delta[b], k=16, largest=True, sorted=False).indices
                sel = top16.sort().values.unsqueeze(0)
                self.anchor_patches[b].index_copy_(0, sel[0], curr[b].index_select(0, sel[0]))
            else:
                bucket = 64
                sel = torch.arange(self.num_patches, device=dev, dtype=torch.long).unsqueeze(0)
                self.anchor_patches[b].copy_(curr[b])
            self.bucket_counts[bucket] += 1
            decisions.append(
                PruneDecision(bucket, sel, rms_delta[b : b + 1], active_counts[b : b + 1])
            )
        return decisions

    @torch.no_grad()
    def route(self, patches: torch.Tensor, batch_size: int = 1) -> PruneDecision:
        """Single-stream (or lockstep batch conservative max-bucket) route into `{0, 16, 64}`."""
        per_stream = self.route_per_stream(patches, batch_size=batch_size)
        if batch_size == 1:
            return per_stream[0]
        # Lockstep batch takes the max required bucket so no active stream loses motion patches.
        bucket = max(d.bucket for d in per_stream)
        deltas = torch.cat([d.patch_deltas for d in per_stream], dim=0)
        counts = torch.cat([d.active_counts for d in per_stream], dim=0)
        dev = deltas.device
        if bucket == 0:
            sel = torch.empty((batch_size, 0), device=dev, dtype=torch.long)
        elif bucket == 16:
            top16 = torch.topk(deltas, k=16, dim=-1, largest=True, sorted=False).indices
            sel = top16.sort(dim=-1).values
        else:
            sel = torch.arange(self.num_patches, device=dev, dtype=torch.long).unsqueeze(0).expand(batch_size, -1)
        return PruneDecision(bucket, sel, deltas, counts)
