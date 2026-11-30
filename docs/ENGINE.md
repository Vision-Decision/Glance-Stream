# Engine

`glance_stream` v0.2 ships two interchangeable streaming engines behind `GlanceStream.from_pretrained(..., engine="auto" | "fast" | "reference")`:

- **`engine="auto"` (default):** selects `"fast"` on CUDA GPUs when `triton` is available and weights are `bf16`/`fp16`, and falls back cleanly to `"reference"` on CPU, Apple Silicon (`mps`), or `fp32`.
- **`engine="fast"` (`glance_stream/engine/`):** static, CUDA-Graph-captured single-pass streaming engine (`StaticStream`).
- **`engine="reference"` (`glance_stream/model/stream.py`):** pure PyTorch/Transformers reference engine used for CPU/MPS execution and for every v0.1 evaluation number.

## 1. Fast engine (`glance_stream/engine/`)

- **Addressed ring-KV & FP32 recurrent state (`StaticStream`).** Replaces dynamic KV concatenation and `fork()` window copies with an addressed physical ring-KV slab (4 s full rate + 600 s on a 2 s grid, ~30k tokens) and fixed-address `fp32` Gated-DeltaNet recurrent states (`S_t`). Peak GPU memory for multi-rule monitoring drops from tens of gigabytes under naive cache cloning to ~4.3–4.6 GB on 0.8B and ~12.5–15.7 GB on 4B.
- **Single-pass fused write + multi-bank read (`CarrierRoutes`).** On decision frames, packs `[frame_tokens | bank_s_questions | bank_a_questions | box_questions]` into a single decoder traversal:
  - Frame tokens run the unchanged Qwen3.5 base weights and update the ring-KV and GDN states once.
  - Forked question blocks co-read the window in-place via Triton split-key shared-prefix attention (`shared_prefix.py`) and zero-writeback GDN continuations (`sol_opt.py`, `wave2_kernels.py`), applying slice-routed LoRA banks (`grouped_lora.py`, `table_lora.py`) without writing anything back to the stream state.
- **Fast vision & static CUDA-Graph pool (`FastVision`, `prewarm_static_buckets`).** Captures vision tubelets and decoder shapes into pinned CUDA Graphs with zero runtime graph evictions once warmed.
- **Optional `{0, 16, 64}` frame-delta patch pruner (`DeltaPruner`).** Enabled via `GlanceStream(..., delta_pruner=True)`: compares incoming dual-frame tubelets against an anchor patch state to skip static frames (`T = 0`, applying closed-form `fp32` GDN idle damping), encode only top-16 raster-ordered motion patches (`T = 16`, preserving exact 3D-MRoPE coordinates), or run full 64-token writes (`T = 64`).
- **Optional asymmetric quantization & multi-stream scheduling (`AsymmetricQuantLinear`, `StaggeredStreamScheduler`).** Supports W4A16 / FP8 dense linear compression while strictly keeping Gated-DeltaNet recurrent states in `fp32`, plus phase-staggered multi-stream batching (`B > 1`, up to 8 concurrent 30 fps streams for 0.8B on a single 48 GB / 80 GB GPU).

## 2. Reference engine (`glance_stream/model/stream.py`)

- **Writing.** Frame groups (64 tokens at 256×256 per 2-frame tubelet) are written in chunks of `fps × every` per forward (15 groups at 30 fps with 0.5 s readouts), with a text timestamp every 0.5 s and continuous RoPE re-basing for hour-long streams.
- **Reading.** Under `routing="decoupled"`, `OperatorRouter` evaluates `Bank-S` and `Bank-A` together in one batched `Stream.ask` forward via slice-routed `heads.routed_lora`, followed by `BoxReadout` with `box_lora`. Under `routing="shared"`, all rules use `text_lora` in one batched forward, matching v0.1 bit-for-bit.
- **Devices.** Runs on CUDA (`bf16`, install `flash-linear-attention` for fast GDN kernels) as well as CPU and macOS in `fp32`.
