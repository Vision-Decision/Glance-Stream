"""High-throughput static and fused streaming engine for Qwen3.5 video models."""
import torch

from glance_stream.engine.static import StaticStream
from glance_stream.engine.hybrid import CarrierRoutes
from glance_stream.engine.quant import (
    AsymmetricQuantLinear,
    QuantPacked,
    ROOFLINE_KNEE_ROWS,
    audit_asymmetric_decoder,
    enforce_asymmetric_precision,
    select_quant_regime,
)
from glance_stream.engine.delta_pruner import (
    DELTA_BUCKETS,
    DeltaPruner,
    PruneDecision,
    advance_window_clock_only,
    apply_idle_state_compensation,
    build_pruned_mrope_positions,
    compute_idle_gdn_decay,
    plan_pruned_write,
)
from glance_stream.engine.scheduler import (
    GEMM_CLIFF_HIGH,
    GEMM_CLIFF_LOW,
    StaggeredStreamScheduler,
    estimate_carrier_rows,
    staggered_phases,
)
from glance_stream.engine.sol_opt import (
    COMPACT_QUESTION_BUCKETS,
    SINGLE_VHEAD_FP32_BYTES,
    DualStreamViTLMPipeline,
    SingleFrameUint8Frontend,
    TieredQuantRingKV,
    estimate_step_kernel_count,
    fused_add_rmsnorm,
    fused_qk_norm_mrope,
    fused_rmsnorm,
    gdn_write_and_fork,
)
from glance_stream.engine.wave2_kernels import (
    LiveTieredKVLayer,
    LiveTieredSlotMap,
    Wave2ComponentProfiler,
    fast_bf16_apply_routes,
    fused_rmsnorm_gated,
    fused_rowmajor_conv1d_silu_qkv,
    gdn_wave2_write_and_fork,
    launch_tiered_shared_prefix,
)


def fast_engine_available(device=None, dtype=None) -> bool:
    """Return True when CUDA and Triton kernels are available for `StaticStream`."""
    if not torch.cuda.is_available():
        return False
    if device is not None and not str(device).startswith("cuda"):
        return False
    if dtype is not None and dtype not in (torch.bfloat16, torch.float16):
        return False
    try:
        import triton  # noqa: F401
        return True
    except Exception:
        return False


__all__ = [
    "StaticStream",
    "CarrierRoutes",
    "fast_engine_available",
    "AsymmetricQuantLinear",
    "QuantPacked",
    "ROOFLINE_KNEE_ROWS",
    "audit_asymmetric_decoder",
    "enforce_asymmetric_precision",
    "select_quant_regime",
    "DELTA_BUCKETS",
    "DeltaPruner",
    "PruneDecision",
    "advance_window_clock_only",
    "apply_idle_state_compensation",
    "build_pruned_mrope_positions",
    "compute_idle_gdn_decay",
    "plan_pruned_write",
    "GEMM_CLIFF_HIGH",
    "GEMM_CLIFF_LOW",
    "StaggeredStreamScheduler",
    "estimate_carrier_rows",
    "staggered_phases",
    "COMPACT_QUESTION_BUCKETS",
    "SINGLE_VHEAD_FP32_BYTES",
    "DualStreamViTLMPipeline",
    "SingleFrameUint8Frontend",
    "TieredQuantRingKV",
    "estimate_step_kernel_count",
    "fused_add_rmsnorm",
    "fused_qk_norm_mrope",
    "fused_rmsnorm",
    "gdn_write_and_fork",
    "LiveTieredKVLayer",
    "LiveTieredSlotMap",
    "Wave2ComponentProfiler",
]
