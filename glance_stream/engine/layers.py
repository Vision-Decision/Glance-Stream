"""Inference-only decoder over addressed KV and fixed GDN state tensors."""
import math
from dataclasses import dataclass
from types import MappingProxyType

import torch
import torch.nn.functional as F
from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb
if torch.cuda.is_available():
    from glance_stream.engine import grouped_lora, table_lora

from glance_stream.engine import bounds, kernels
from glance_stream.engine.lora_layout import pack_layout, stage_layouts
from glance_stream.engine.state import DEFAULT_LORA_TILE, OwnerConfig
from glance_stream.model.heads import LoRALinear, TARGETS


def base(module):
    return module.base if isinstance(module, LoRALinear) else module


def base_view(module):
    """Cold HF sink forward, sharing parameters without touching the active adapter bank."""
    import copy
    if isinstance(module, LoRALinear):
        return module.base
    children = {name: base_view(child) if child is not None else None
                for name, child in module._modules.items()}
    if all(child is module._modules[name] for name, child in children.items()):
        return module
    view = copy.copy(module)
    view._modules = children
    return view


@dataclass(frozen=True, eq=False)
class Bank:
    name: str
    generation: int


class PreparedRoutes(list):
    """Own the banks behind the addresses in each captured descriptor."""
    def __init__(self, routes):
        super().__init__(routes)
        self.projections = {}

    def rebind(self, routes):
        """Refresh device pointers only when the captured launch geometry is compatible."""
        if not isinstance(routes, PreparedRoutes):
            return False
        copies = []
        for modules, (old_fallback, dst, tile, fuse) in self.projections.items():
            fallback, src, new_tile, new_fuse = routes.projections[modules]
            if old_fallback or fallback or (tile, fuse) != (new_tile, new_fuse):
                return False  # fallback GEMMs captured direct weight addresses
            if dst is None or src is None:
                if dst is not src:
                    return False
                continue
            if dst.launch_shape != src.launch_shape:
                return False
            copies.append((dst.table, src.table))
        for dst, src in copies:
            dst.copy_(src)
        self[:] = routes  # retain the banks now referenced by the copied descriptors
        return True


def plan_projection(example, rows, modules, routes, lora, lora_tiles, residual):
    width = sum(m.out_features for m in modules)
    longest = max(len(range(*region.indices(rows))) for region, _ in routes)
    tile = (lora_tiles or {}).get((example.size(1), width, longest))
    pairs, fallback = [], []
    offset = 0
    for module in modules:
        for region, bank in routes:
            if module not in bank:
                continue
            a, b, scale, packed = bank[module]
            if lora == "grouped" and grouped_lora.supported(example, a, b):
                first, end, _ = region.indices(rows)
                pa, pb = (a, b) if packed is None else packed
                pairs.append((first, end, offset, pa, pb if tile is not None else b, scale))
            else:
                fallback.append((region, offset, a, b, scale))
        offset += module.out_features
    fused_residual = residual and len(modules) == 1 and bool(pairs) and tile is not None and all(
        b.ndim == 3 for _, _, _, _, b, _ in pairs)
    tile = tile or DEFAULT_LORA_TILE
    return fallback, pairs, tile, fused_residual


def apply_routes(y, x, modules, routes, lora, lora_tiles=None, residual=None):
    if not routes:
        return y if residual is None else residual + y
    with torch.autograd.profiler.record_function("adapter"):
        if isinstance(routes, PreparedRoutes):
            fallback, layout, tile, fuse = routes.projections[tuple(modules)]
        else:
            can_fuse = (residual is not None and y.dtype == residual.dtype == torch.bfloat16
                        and residual.stride(-1) == 1)
            fallback, pairs, tile, fuse = plan_projection(
                x, len(x), modules, routes, lora, lora_tiles, can_fuse)
        for region, offset, a, b, scale in fallback:
            delta = (x[region].to(a.dtype) @ a.t() @ b.t()).to(y.dtype)
            y[region, offset:offset + len(b)].add_(delta * scale)
        if isinstance(routes, PreparedRoutes):
            if layout is not None:
                table_lora.launch(x, y, layout, residual if fuse else None, tile)
        elif pairs:
            grouped_lora.update(x, y, pairs, residual if fuse else None, tile)
        if fuse:
            return y
    return y if residual is None else residual + y


def project(module, x, routes, label, lora, lora_tiles=None, residual=None, quant_impl=None,
            wave2_fast_lora=False, profiler=None):
    linear = base(module)
    with torch.autograd.profiler.record_function(label):
        if profiler is not None and profiler.enabled:
            with profiler.record("Dense_GEMM_ms"):
                y = quant_impl(x) if quant_impl is not None else linear(x)
        else:
            y = quant_impl(x) if quant_impl is not None else linear(x)
    if wave2_fast_lora:
        from glance_stream.engine.wave2_kernels import fast_bf16_apply_routes
        if profiler is not None and profiler.enabled and routes:
            with profiler.record("LoRA_ms"):
                return fast_bf16_apply_routes(y, x, (linear,), routes, residual)
        return fast_bf16_apply_routes(y, x, (linear,), routes, residual)
    if profiler is not None and profiler.enabled and routes:
        with profiler.record("LoRA_ms"):
            return apply_routes(y, x, (linear,), routes, lora, lora_tiles, residual)
    return apply_routes(y, x, (linear,), routes, lora, lora_tiles, residual)


class Packed:
    """Read-only copies. The oracle and checkpoint wrappers retain their own storage."""
    def __init__(self, *modules, wave2_fast_lora=False):
        bases = [base(m) for m in modules]
        self.modules = bases
        self.sizes = [m.out_features for m in bases]
        self.wave2_fast_lora = bool(wave2_fast_lora)
        self.weight = torch.cat([m.weight.detach() for m in bases])
        self.bias = None
        if any(m.bias is not None for m in bases):
            self.bias = torch.cat([m.bias if m.bias is not None else m.weight.new_zeros(m.out_features)
                                   for m in bases])

    def __call__(self, x, routes, label, lora, lora_tiles=None, profiler=None):
        with torch.autograd.profiler.record_function(label):
            if profiler is not None and profiler.enabled:
                with profiler.record("Dense_GEMM_ms"):
                    y = F.linear(x, self.weight, self.bias)
            else:
                y = F.linear(x, self.weight, self.bias)
        if self.wave2_fast_lora:
            from glance_stream.engine.wave2_kernels import fast_bf16_apply_routes
            if profiler is not None and profiler.enabled and routes:
                with profiler.record("LoRA_ms"):
                    return fast_bf16_apply_routes(y, x, self.modules, routes).split(self.sizes, dim=-1)
            return fast_bf16_apply_routes(y, x, self.modules, routes).split(self.sizes, dim=-1)
        if profiler is not None and profiler.enabled and routes:
            with profiler.record("LoRA_ms"):
                return apply_routes(y, x, self.modules, routes, lora, lora_tiles).split(self.sizes, dim=-1)
        return apply_routes(y, x, self.modules, routes, lora, lora_tiles).split(self.sizes, dim=-1)


class Decoder:
    def __init__(self, lm, read_tile=4, lora="reference", lora_tiles=None, *,
                 quant="none", quant_group_size=128, roofline_knee_rows=275, quant_compute_backend="bf16",
                 sol_fused=False, wave2_sol=False, retain_bf16_for_compute=None):
        if lora not in ("reference", "grouped"):
            raise ValueError("expected reference or grouped LoRA")
        from glance_stream.engine.quant import QUANT_MODES, AsymmetricQuantLinear, QuantPacked
        if quant not in QUANT_MODES:
            raise ValueError(f"expected quant in {QUANT_MODES}, got {quant!r}")
        self.lora = lora
        self.quant = quant
        self.quant_group_size = quant_group_size
        self.roofline_knee_rows = roofline_knee_rows
        self.quant_compute_backend = quant_compute_backend
        self.wave2_sol = bool(wave2_sol)
        self.sol_fused = bool(sol_fused or wave2_sol)
        self.profiler = None
        self.lora_tiles = dict(lora_tiles or {})
        self.lm, self.read_tile = lm, read_tile
        # Keep the projection locations: callers can install wrappers after opening the stream.
        self.targets = [(m, name) for m in lm.modules() for name in TARGETS
                        if isinstance(getattr(m, name, None), (LoRALinear, torch.nn.Linear))]
        self.input, self.mlp = [], []
        self.out_quant, self.down_quant = {}, {}
        self.projections = []
        self.layout_buffer = None
        self.eager_key = self.eager_routes = None
        q_kwargs = dict(
            mode=quant, group_size=quant_group_size,
            knee_rows=roofline_knee_rows, compute_backend=quant_compute_backend,
            retain_bf16_for_compute=retain_bf16_for_compute,
        )
        for li, (kind, layer) in enumerate(zip(lm.config.layer_types, lm.layers)):
            if kind == "full_attention":
                a = layer.self_attn
                if quant == "none":
                    self.input.append(Packed(a.q_proj, a.k_proj, a.v_proj, wave2_fast_lora=self.wave2_sol))
                else:
                    self.input.append(QuantPacked(a.q_proj, a.k_proj, a.v_proj,
                                                  quant_flags=(True, True, True),
                                                  wave2_fast_lora=self.wave2_sol, **q_kwargs))
                out = a.o_proj
            else:
                m = layer.linear_attn
                if quant == "none":
                    self.input.append(Packed(m.in_proj_qkv, m.in_proj_z, m.in_proj_b, m.in_proj_a,
                                             wave2_fast_lora=self.wave2_sol))
                else:
                    # Compress dense QKV & Z; keep GDN scalar gate/decay (b, a) exact BF16.
                    self.input.append(QuantPacked(m.in_proj_qkv, m.in_proj_z, m.in_proj_b, m.in_proj_a,
                                                  quant_flags=(True, True, False, False),
                                                  wave2_fast_lora=self.wave2_sol, **q_kwargs))
                out = m.out_proj
            if quant == "none":
                self.mlp.append(Packed(layer.mlp.gate_proj, layer.mlp.up_proj, wave2_fast_lora=self.wave2_sol))
            else:
                self.mlp.append(QuantPacked(layer.mlp.gate_proj, layer.mlp.up_proj,
                                            quant_flags=(True, True),
                                            wave2_fast_lora=self.wave2_sol, **q_kwargs))
                self.out_quant[li] = AsymmetricQuantLinear(base(out), shared_bf16_weight=True, **q_kwargs)
                self.down_quant[li] = AsymmetricQuantLinear(base(layer.mlp.down_proj), shared_bf16_weight=True, **q_kwargs)

            self.projections.extend(((self.input[-1].modules, False), ([base(out)], True),
                                     (self.mlp[-1].modules, False), ([base(layer.mlp.down_proj)], True)))

    def prepare_routes(self, routes, rows, *, tuned, capture):
        if not routes or self.lora != "grouped" or self.wave2_sol:
            return routes
        key = rows, tuned, tuple((region.start, region.stop, id(bank)) for region, bank in routes)
        if not capture and self.eager_key == key:
            return self.eager_routes
        prepared = PreparedRoutes(routes)
        layouts = []
        for modules, residual in self.projections:
            weight = modules[0].weight
            fallback, pairs, tile, fuse = plan_projection(
                weight, rows, modules, routes, self.lora, self.lora_tiles if tuned else None, residual)
            layout = pack_layout(pairs, rows, sum(m.out_features for m in modules), fuse, tile)
            prepared.projections[tuple(modules)] = fallback, layout, tile, fuse
            if layout is not None:
                layouts.append(layout)
        # Eager traversals are ordered on the service stream. Captures own their
        # tables through the forward closure for the entire replay/eviction lifetime.
        if not capture:
            self.eager_key = None
        buffer = stage_layouts(layouts, self.lm.embed_tokens.weight.device, None if capture else self.layout_buffer)
        prepared.nbytes = sum(layout.table.nbytes for layout in layouts)
        if not capture:
            self.layout_buffer = buffer
            self.eager_key, self.eager_routes = key, prepared
        return prepared

    def adapter(self, enabled):
        if not enabled:
            return {}
        modules = (getattr(m, name) for m, name in self.targets)
        return {m.base: (m.A, m.B, m.s, None) for m in modules if isinstance(m, LoRALinear)}

    def bank_weights(self, params, scale=None):
        params = tuple(params)
        if len(params) != 2 * len(self.targets):
            raise ValueError("expected one A/B pair per LoRA target in checkpoint order")
        weights = {}
        for i, (parent, name) in enumerate(self.targets):
            wrapper = getattr(parent, name)
            linear = base(wrapper)
            a, b = params[2*i:2*i+2]
            s = getattr(wrapper, "s", None) if scale is None else scale
            if (a.ndim != 2 or b.ndim != 2 or a.size(0) == 0
                    or (a.size(1), b.size(0), b.size(1)) != (linear.in_features, linear.out_features, a.size(0))
                    or a.dtype != b.dtype or a.dtype not in (torch.float32, torch.float16, torch.bfloat16)
                    or (scale is None and a.size(0) != getattr(wrapper, "r", None))
                    or s is None or not math.isfinite(s)):
                raise ValueError(f"incompatible LoRA pair or scale at {name}")
            a, b = (v.detach().to(device=linear.weight.device, copy=True, memory_format=torch.contiguous_format)
                    for v in (a, b))
            packed = None
            if self.lora == "grouped" and grouped_lora.supported(linear.weight, a, b):
                pb = grouped_lora.pack_b(b) if getattr(self, "lora_tiles", None) else b
                packed = grouped_lora.pack_a(a), pb
            weights[linear] = (a, b, float(s), packed)
        return MappingProxyType(weights)

    def packed(self, x, pos, old, post, widths, append, owners, regions, frame, spec, indices,
               kv, states, tap, routes, backend, tuning, read_counts=(), mixed=None, tiered_kv=None):
        """regions contains (block count, padded stride). Only the first can write."""
        if self.quant != "none":
            from glance_stream.engine.quant import enforce_asymmetric_precision
            enforce_asymmetric_precision(
                states, kv=kv, routes=routes, allow_tiered_kv=tiered_kv is not None
            )
        if bounds.ENABLED and mixed is None and tiered_kv is None:
            cfg = self.lm.config
            bounds.packed(x, old, post, widths, append, owners, regions, frame, spec, indices, kv, states, routes,
                          cfg.num_attention_heads // cfg.num_key_value_heads)
        prof = self.profiler
        has_prof = prof is not None and prof.enabled
        rope = self.lm.rotary_emb(x[None], pos)
        scratch = (kernels.prefix_scratch(x, next(iter(kv.values()))[0], old.numel(), spec, indices, widths)
                   if backend == "gather" else None)
        if isinstance(tuning, OwnerConfig) and (mixed is None or mixed.schedule is None):
            from glance_stream.engine.owner_prefix import prepare
            cfg = self.lm.config
            scratch = prepare(next(iter(kv.values()))[0], old, widths, spec, indices, tuning,
                              cfg.num_attention_heads // cfg.num_key_value_heads)
        masks = kernels.triangle_masks(regions, self.lm.config.num_attention_heads //
                                       self.lm.config.num_key_value_heads, x.device)
        pending = []
        lora_tiles = self.lora_tiles if read_counts or mixed is not None else None
        if self.sol_fused:
            from glance_stream.engine import sol_opt
        if self.wave2_sol or tiered_kv is not None:
            from glance_stream.engine import wave2_kernels

        tiered_slot_map = tiered_layers = ring_pos = None
        if tiered_kv is not None:
            tiered_slot_map, tiered_layers = tiered_kv
            if frame and append.numel() > 0:
                ring_pos = tiered_slot_map.advance(append)

        for li, layer in enumerate(self.lm.layers):
            tap(li, x)
            if has_prof:
                with prof.record("Norm_Act_ms"):
                    h = sol_opt.fused_rmsnorm(x, layer.input_layernorm) if self.sol_fused else layer.input_layernorm(x)
            else:
                h = sol_opt.fused_rmsnorm(x, layer.input_layernorm) if self.sol_fused else layer.input_layernorm(x)
            parts = self.input[li](h, routes, "base.input", self.lora, lora_tiles, profiler=prof)
            if li in kv:
                a = layer.self_attn
                qg, k, v = parts
                q, gate = qg.view(len(x), -1, 2 * a.head_dim).chunk(2, -1)
                if self.sol_fused:
                    if has_prof:
                        with prof.record("Norm_Act_ms"):
                            q, k = sol_opt.fused_qk_norm_mrope(
                                q, k.reshape(len(x), -1, a.head_dim), a.q_norm, a.k_norm, *rope
                            )
                    else:
                        q, k = sol_opt.fused_qk_norm_mrope(
                            q, k.reshape(len(x), -1, a.head_dim), a.q_norm, a.k_norm, *rope
                        )
                else:
                    q = a.q_norm(q).transpose(0, 1)[None]
                    k = a.k_norm(k.reshape(len(x), -1, a.head_dim)).transpose(0, 1)[None]
                    q, k = apply_rotary_pos_emb(q, k, *rope)
                    q, k = q[0].transpose(0, 1), k[0].transpose(0, 1)
                v = v.reshape_as(k)
                t_layer = None if tiered_layers is None else tiered_layers[li]
                if frame:
                    b, length = regions[0]
                    k_f = k[: b * length].unflatten(0, (b, length)).transpose(1, 2)
                    v_f = v[: b * length].unflatten(0, (b, length)).transpose(1, 2)
                    if t_layer is not None:
                        if has_prof:
                            with prof.record("Attn_RingKV_ms"):
                                t_layer.write_through(append, ring_pos, k_f, v_f)
                        else:
                            t_layer.write_through(append, ring_pos, k_f, v_f)
                    else:
                        for slab, local in zip(kv[li], (k_f, v_f)):
                            slab.index_copy_(2, append, local)
                with torch.autograd.profiler.record_function("step.attention"):
                    packed_qkv = (q, k, v)
                    if mixed is not None:
                        main = sum(n * length for n, length in regions)
                        packed_qkv = (q[:main], k[:main], v[:main])
                    prefix = packed_out = main_prefix = None
                    if mixed is not None and mixed.schedule is not None:
                        from glance_stream.engine.shared_prefix import launch_mixed

                        prefix = launch_mixed(q, kv[li], old, widths, mixed.views, mixed.handles,
                                              *mixed.schedule, a.scaling)
                        main_prefix = prefix[0][:main].to(q.dtype), prefix[1][:main]
                        packed_out = torch.empty_like(q, memory_format=torch.contiguous_format)
                    o = None
                    fuse_gate_in_attn = mixed is None
                    if regions or mixed is None:
                        if has_prof:
                            with prof.record("Attn_RingKV_ms"):
                                o = kernels.step_attention(
                                    *packed_qkv, kv[li], old, post, widths, regions, spec, indices,
                                    scratch, tuning, a.scaling, masks, main_prefix,
                                    None if packed_out is None else packed_out[:main],
                                    split=mixed.split if mixed is not None else None,
                                    gate=gate.contiguous() if fuse_gate_in_attn else None,
                                    backend=backend, tiered_layer=t_layer,
                                )
                        else:
                            o = kernels.step_attention(
                                *packed_qkv, kv[li], old, post, widths, regions, spec, indices,
                                scratch, tuning, a.scaling, masks, main_prefix,
                                None if packed_out is None else packed_out[:main],
                                split=mixed.split if mixed is not None else None,
                                gate=gate.contiguous() if fuse_gate_in_attn else None,
                                backend=backend, tiered_layer=t_layer,
                            )
                    if mixed is not None:
                        o = mixed.attention(li, o, q, k, v, kv[li], a.scaling, prefix, packed_out)
                if not fuse_gate_in_attn:
                    o = kernels.fused_sigmoid_mul(o, gate)
                output = a.o_proj
            else:
                m = layer.linear_attn
                qkv, z, beta, decay = parts
                if mixed is None or mixed.raw_start is None:
                    if has_prof:
                        with prof.record("GDN_ms"):
                            beta, decay = kernels.fused_gdn_gates(beta, decay, m.A_log, m.dt_bias)
                    else:
                        beta, decay = kernels.fused_gdn_gates(beta, decay, m.A_log, m.dt_bias)
                with torch.autograd.profiler.record_function("gdn"):
                    args = (qkv, z, beta, decay)
                    if mixed is None:
                        if self.wave2_sol:
                            if has_prof:
                                with prof.record("GDN_ms"):
                                    o, terminal = wave2_kernels.gdn_wave2_write_and_fork(
                                        m, args, states[li], regions, frame, owners, read_counts
                                    )
                            else:
                                o, terminal = wave2_kernels.gdn_wave2_write_and_fork(
                                    m, args, states[li], regions, frame, owners, read_counts
                                )
                        elif self.sol_fused:
                            o, terminal = sol_opt.gdn_write_and_fork(
                                m, args, states[li], regions, frame, owners, read_counts
                            )
                        else:
                            o, terminal = self.continuations(m, args, states[li], regions, frame, owners, read_counts)
                    else:
                        o, terminal = mixed.recurrence(li, m, args, states[li])
                pending.extend(terminal)
                output = m.out_proj
            if self.sol_fused:
                attn_delta = project(output, o, routes, "base.output", self.lora, lora_tiles, None,
                                     quant_impl=self.out_quant.get(li),
                                     wave2_fast_lora=self.wave2_sol, profiler=prof)
                if has_prof:
                    with prof.record("Norm_Act_ms"):
                        x, h = sol_opt.fused_add_rmsnorm(attn_delta, x, layer.post_attention_layernorm)
                else:
                    x, h = sol_opt.fused_add_rmsnorm(attn_delta, x, layer.post_attention_layernorm)
            else:
                x = project(output, o, routes, "base.output", self.lora, lora_tiles, x,
                            quant_impl=self.out_quant.get(li),
                            wave2_fast_lora=self.wave2_sol, profiler=prof)
                h = layer.post_attention_layernorm(x)
            gate, up = self.mlp[li](h, routes, "base.gate_up", self.lora, lora_tiles, profiler=prof)
            if has_prof:
                with prof.record("Norm_Act_ms"):
                    mlp_act = (kernels.fused_silu_mul(gate, up)
                               if getattr(layer.mlp.act_fn, "__class__", None).__name__ == "SiLU" or layer.mlp.act_fn is F.silu
                               else layer.mlp.act_fn(gate) * up)
            else:
                mlp_act = (kernels.fused_silu_mul(gate, up)
                           if getattr(layer.mlp.act_fn, "__class__", None).__name__ == "SiLU" or layer.mlp.act_fn is F.silu
                           else layer.mlp.act_fn(gate) * up)
            x = project(layer.mlp.down_proj, mlp_act, routes, "base.down",
                        self.lora, lora_tiles, x, quant_impl=self.down_quant.get(li),
                        wave2_fast_lora=self.wave2_sol, profiler=prof)
        return x, tuple(pending)

    def continuations(self, m, projections, state_pair, regions, frame, owners, read_counts=()):
        seed, tail = state_pair
        terminal = ()
        tiles, start, read = [], 0, 0
        repeated_seed = None
        for region, (count, length) in enumerate(regions):
            end = start + count * length
            block = [t[start:end].unflatten(0, (count, length)) for t in projections]
            start = end
            if frame and region == 0:
                o, seed, tail = kernels.continuation(m, *block, seed, tail, True)
                terminal = seed, tail
                tiles.append(o.flatten(0, 1))
            else:
                live = read_counts[region - int(frame)] if read_counts else count
                for i in range(0, live, self.read_tile):
                    # Retain the original batch shape even for a partly live tile.
                    n = min(live - i, count - i, self.read_tile)
                    if read_counts and len(seed) == 1:
                        if n == 1:
                            state = seed
                        else:
                            if repeated_seed is None or len(repeated_seed) < n:
                                repeated_seed = seed.expand(n, -1, -1, -1).contiguous()
                            state = repeated_seed[:n]
                        hist = tail.expand(n, -1, -1)
                    elif len(seed) == n == 1:
                        state, hist = seed, tail
                    else:
                        src = owners[read+i:read+i+n]
                        state, hist = seed.index_select(0, src), tail.index_select(0, src)
                    with torch.autograd.profiler.record_function("gdn.read"):
                        o, _, _ = kernels.continuation(m, *(t[i:i+n] for t in block), state, hist, False,
                                                       pack_read=bool(read_counts))
                    tiles.append(o.flatten(0, 1))
                # Base GEMMs and full attention keep their original shapes. Entirely
                # unrequested GDN branches are independent of every published row.
                consumed = min(count, ((live + self.read_tile - 1) // self.read_tile) * self.read_tile)
                if consumed < count:
                    tiles.append(o.new_zeros(((count-consumed)*length, o.size(-1))))
                read += count
        return torch.cat(tiles) if len(tiles) > 1 else tiles[0], terminal
