"""Unit tests for Glance-Stream v0.2: DeterministicRingBuffer, OperatorRouter, OnlineAlarmController,
DeltaPruner, and GlanceStream engine='auto'|'fast'|'reference' + routing='decoupled'|'shared' fallback (CPU only)."""
import glob
import math
import os
import time
from types import SimpleNamespace
import warnings

import numpy as np
import pytest
import torch
import torch.nn as nn

from glance_stream import (
    BANK_A,
    BANK_BOX,
    BANK_S,
    CausalLogitNormalizer,
    DebouncedImpulseTracker,
    DeltaPruner,
    DeterministicRingBuffer,
    GlanceStream,
    OnlineAlarmController,
    OperatorRouter,
    Rule,
    StreamMonitor,
    Trigger,
    classify_rule_bank,
    fast_engine_available,
    resolve_engine,
)
from glance_stream.engine.delta_pruner import build_pruned_mrope_positions
from glance_stream.model import box as box_mod
from glance_stream.model import heads
from glance_stream.model.stream import Stream, p_yes, yes_no_ids


# ---------------------------------------------------------------------------
# Tiny CPU-only Qwen3.5-shaped mock model for testing Stream & Monitor end-to-end
# ---------------------------------------------------------------------------
class _ToyCacheLayer:
    def __init__(self, is_full: bool):
        self.is_full = is_full
        if is_full:
            self.keys = torch.empty(0)
            self.values = torch.empty(0)
        else:
            self.conv_states = {0: torch.zeros(1, 8, 3)}
            self.recurrent_states = {0: torch.zeros(1, 2, 4, 4)}
            self.is_conv_states_initialized = {0: True}
            self.is_recurrent_states_initialized = {0: True}
            self.has_previous_state = {0: True}
            self.conv_kernel_size = {0: 3}


class _ToyCache:
    def __init__(self, layer_types):
        self.layers = [_ToyCacheLayer(t == "full_attention") for t in layer_types]


class _ToyLM(nn.Module):
    def __init__(self, vocab_size=64, hidden_size=16, layer_types=("linear_attention", "full_attention")):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.config = SimpleNamespace(
            layer_types=list(layer_types),
            hidden_size=hidden_size,
            _attn_implementation="sdpa",
        )
        self.rotary_emb = SimpleNamespace(inv_freq=torch.linspace(0.01, 0.1, 4))
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.out_proj = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, inputs_embeds, position_ids, past_key_values=None, use_cache=True, output_hidden_states=False):
        B, _, _ = inputs_embeds.shape
        h = inputs_embeds
        hs = [h]
        for li, ltype in enumerate(self.config.layer_types):
            q = self.q_proj(h)
            v = self.v_proj(h)
            if past_key_values is not None:
                layer = past_key_values.layers[li]
                if ltype == "full_attention":
                    k_new = q.unsqueeze(1)
                    v_new = v.unsqueeze(1)
                    if layer.keys.numel() == 0:
                        layer.keys, layer.values = k_new, v_new
                    else:
                        layer.keys = torch.cat([layer.keys, k_new], dim=-2)
                        layer.values = torch.cat([layer.values, v_new], dim=-2)
                else:
                    prev = layer.recurrent_states[0]
                    if prev.shape[0] != B:
                        prev = prev.expand(B, -1, -1, -1).clone()
                    delta = h[:, :1, :16].reshape(B, 1, 4, 4).expand(B, 2, 4, 4)
                    new_state = 0.95 * prev + 0.05 * delta
                    if hasattr(layer, "update_recurrent_state"):
                        layer.update_recurrent_state(new_state, 0)
                    else:
                        layer.recurrent_states[0] = new_state
            h = h + 0.1 * self.out_proj(q + v)
            hs.append(h)
        return SimpleNamespace(last_hidden_state=h, hidden_states=tuple(hs) if output_hidden_states else None)


class _ToyVisual(nn.Module):
    def __init__(self, hidden_size=16):
        super().__init__()
        self.proj = nn.Linear(3 * 2 * 16 * 16, hidden_size, bias=False)

    def forward(self, px, grid_thw):
        # Merge 2x2 patches per tubelet group -> G * 64 tokens at 256x256
        h = self.proj(px)
        return h.view(-1, 4, h.size(-1)).mean(dim=1)


class _ToyTokenizer:
    eos_token_id = 1
    SPECIAL = {
        "<|vision_start|>": 2,
        "<|vision_end|>": 3,
        "<|video_pad|>": 4,
        "<|im_start|>": 5,
        "<|im_end|>": 6,
        "Yes": 10,
        "yes": 11,
        " Yes": 12,
        "No": 13,
        "no": 14,
        " No": 15,
    }

    def convert_tokens_to_ids(self, tok):
        return self.SPECIAL.get(tok, 7)

    def encode(self, s, add_special_tokens=False):
        if s in self.SPECIAL:
            return [self.SPECIAL[s]]
        return [16 + (ord(ch) % 40) for ch in s[:24]] or [7]


def _make_toy_model(vocab_size=64, hidden_size=16):
    lm = _ToyLM(vocab_size=vocab_size, hidden_size=hidden_size)
    visual = _ToyVisual(hidden_size=hidden_size)
    lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
    cfg = SimpleNamespace(text_config=lm.config)
    inner = nn.Module()
    inner.language_model = lm
    inner.visual = visual
    m = nn.Module()
    m.model = inner
    m.lm_head = lm_head
    m.config = cfg
    return m, _ToyTokenizer()


def _reset_toy_stream(st: Stream, batch: int = 1):
    st.B = batch
    st.cache = _ToyCache(st.cfg.text_config.layer_types)
    st.pos = 0
    st.meta_t = torch.empty(0, device=st.dev)
    st.meta_pos = torch.empty(0, dtype=torch.long, device=st.dev)
    st.last_ts = -1e9
    st.now = 0.0
    st.n_written = 0
    st.rebases = 0
    st._text("<|im_start|>user\n<|vision_start|>", sink=True)


# ---------------------------------------------------------------------------
# 1. DeterministicRingBuffer & DebouncedImpulseTracker
# ---------------------------------------------------------------------------
def test_ring_buffer_exact_expiration_and_order_statistic():
    rb = DeterministicRingBuffer(horizon_s=30.0, min_count=2, theta_hi=0.55, theta_lo=0.30, refrac_s=1.0)

    w, viol = rb.step(10.0, 0.85)
    assert rb.count(10.0) == 1 and w == 0.0 and viol is False
    rb.step(11.0, 0.10)

    w, viol = rb.step(25.0, 0.72)
    assert rb.count(25.0) == 2
    assert w == pytest.approx(0.72)
    assert viol is True
    rb.step(26.0, 0.10)

    # Exact boundary t = 40.0 remains inside [10.0, 40.0]
    w_40, viol_40 = rb.step(40.0, 0.05)
    assert rb.count(40.0) == 2 and w_40 == pytest.approx(0.72) and viol_40 is True

    # Strictly past t > 40.0 immediately clears the expired onset with zero tail stickiness
    w_past, viol_past = rb.step(math.nextafter(40.0, math.inf), 0.05)
    assert rb.count() == 1 and w_past == 0.0 and viol_past is False

    w_end, viol_end = rb.step(55.0001, 0.05)
    assert rb.count() == 0 and w_end == 0.0 and viol_end is False


def test_debounced_hysteresis_and_refractory_guard():
    rb = DeterministicRingBuffer(horizon_s=60.0, min_count=3, theta_hi=0.60, theta_lo=0.35, refrac_s=2.0)
    rng = np.random.default_rng(123)
    for k in range(100):
        w, viol = rb.step(0.5 * k, float(rng.uniform(0.40, 0.58)))
        assert w == 0.0 and viol is False and rb.count() == 0

    for t, p in [(70.0, 0.75), (70.5, 0.42), (71.0, 0.88), (71.5, 0.40), (72.0, 0.70), (72.5, 0.10)]:
        rb.step(t, p)
    assert rb.count(72.5) == 1
    assert rb.entries[0].t_onset == pytest.approx(70.0)
    assert rb.entries[0].weight == pytest.approx(0.88)

    rb.step(73.0, 0.80)
    rb.step(73.4, 0.10)
    rb.step(74.2, 0.85)  # within 2.0 s refractory window of 73.0 -> ignored
    assert rb.count(74.2) == 2


# ---------------------------------------------------------------------------
# 2. OperatorRouter & Multi-Bank Bitwise Zero Interference
# ---------------------------------------------------------------------------
def test_operator_router_grammar_and_rule_machines():
    rules = [
        Rule.after("open fridge", "leave kitchen", name="r_at"),
        Rule.forbidden_between("stove on", "stove off", "leave kitchen", name="r_ws"),
        Rule.now("cut veg", name="r_now"),
        Rule.at_most("cough", times=1, within=10.0, name="r_ciw"),
        Rule.requires_before("touch food", "wash hands", within=15.0, name="r_bwa"),
        Rule.must_follow("open fridge", "close fridge", within=8.0, name="r_anf"),
        Rule.custom("Is a pan smoking?", name="r_custom"),
    ]
    router = OperatorRouter(rules, theta_hi=0.6, theta_lo=0.3, refrac_s=1.0)
    assert [classify_rule_bank(r) for r in rules] == [BANK_S, BANK_S, BANK_A, BANK_A, BANK_A, BANK_A, BANK_S]
    assert router.bank_s_indices == [0, 1, 6]
    assert router.bank_a_indices == [2, 3, 4, 5]
    assert router.atoms == ["cut veg", "cough", "wash hands", "touch food", "open fridge", "close fridge"]

    plan = router.build_carrier_plan(frame_rows=64, box_qids=[[1, 2, 3]])
    assert plan.decode_requests == ()
    assert plan.row_slices["frame"] == slice(0, 64)
    assert plan.row_slices[BANK_S].start == 64
    assert plan.row_slices[BANK_A].start == plan.row_slices[BANK_S].stop
    assert plan.row_slices[BANK_BOX].start == plan.row_slices[BANK_A].stop

    def step_atoms(t, **active_atoms):
        pa = [active_atoms.get(a, 0.05) for a in router.atoms]
        return router.combine_scores(t, [0.1, 0.2, 0.1], pa)

    # b_without_a without prior wash_hands -> violated during B
    sc, act = step_atoms(5.0, **{"touch food": 0.9})
    assert bool(act[4]) is True and sc[4] >= 0.9
    sc, act = step_atoms(6.0)
    assert bool(act[4]) is False

    # wash_hands at t=10 authorizes touch_food at t=20, then expires at t=26 (> 10 + 15)
    step_atoms(10.0, **{"wash hands": 0.9})
    step_atoms(11.0)
    sc, act = step_atoms(20.0, **{"touch food": 0.9})
    assert bool(act[4]) is False and sc[4] == 0.0
    step_atoms(21.0)
    sc, act = step_atoms(26.0, **{"touch food": 0.85})
    assert bool(act[4]) is True and sc[4] >= 0.85
    step_atoms(27.0)

    # a_not_followed: open fridge at t=30, deadline T=8 -> violated at t=38, cleared at t=41
    step_atoms(30.0, **{"open fridge": 0.92})
    sc, act = step_atoms(35.0)
    assert bool(act[5]) is False and sc[5] == 0.0
    sc, act = step_atoms(38.0)
    assert bool(act[5]) is True and sc[5] == pytest.approx(0.92)
    sc, act = step_atoms(41.0, **{"close fridge": 0.95})
    assert bool(act[5]) is False and sc[5] == 0.0


def test_routed_lora_zero_cross_interference():
    torch.manual_seed(2026)
    model, tok = _make_toy_model(vocab_size=64, hidden_size=16)
    lm = model.model.language_model
    heads.add_lora(lm, r=4, alpha=8, targets=("q_proj", "v_proj", "out_proj"))
    mods = heads.lora_modules(lm, targets=("q_proj", "v_proj", "out_proj"))

    def rand_bank(seed):
        g = torch.Generator().manual_seed(seed)
        out = []
        for m in mods:
            out.append(nn.Parameter(torch.randn(m.A.shape, generator=g) * 0.5, requires_grad=False))
            out.append(nn.Parameter(torch.randn(m.B.shape, generator=g) * 0.5, requires_grad=False))
        return out

    bank_s, bank_a, bank_box = rand_bank(101), rand_bank(202), rand_bank(303)
    box_head = box_mod.BoxReadout(lm.embed_tokens.weight, D=16, layer=2)

    def seeded_stream():
        st = Stream.__new__(Stream)
        st.m, st.tok = model, tok
        st.lm, st.visual, st.emb, st.cfg = lm, model.model.visual, lm.embed_tokens, model.config
        st.dev, st.dtype = torch.device("cpu"), torch.float32
        st.full_s, st.sub_s, st.sub_fps, st.ts_every, st.max_pos = 4.0, 600.0, 0.5, 0.5, 120_000
        st.keep_all = False
        st.readout_layers = ()
        st.ids = {k: tok.convert_tokens_to_ids(k) for k in ("<|vision_start|>", "<|vision_end|>", "<|video_pad|>")}
        st.inv_freq = st.lm.rotary_emb.inv_freq
        st.full_layers = [1]
        st.system = None
        st.vis_layer, st.last_vis, st.last_grid = 2, None, None
        st.split_ok = False
        _reset_toy_stream(st)
        torch.manual_seed(999)
        heads.LORA["on"] = False
        heads.LORA["routes"] = None
        for step_i in range(3):
            st.write(torch.randn(2, 4, 16), [0.5 * step_i + 0.25, 0.5 * step_i + 0.5], (2, 2))
        return st

    rules = [
        Rule.after("act_a", "act_b", name="s1"),
        Rule.at_most("act_x", times=1, within=20.0, name="a1"),
    ]
    box_qids = [tok.encode("Where is the person?")]

    st_swap = seeded_stream()
    out_swap = OperatorRouter(rules).evaluate_swap(
        st_swap, 1.5, mods=mods, bank_s_params=bank_s, bank_a_params=bank_a,
        box_params=bank_box, box_head=box_head, box_qids=box_qids,
    )
    st_routed = seeded_stream()
    out_routed = OperatorRouter(rules).evaluate_routed(
        st_routed, 1.5, mods=mods, bank_s_params=bank_s, bank_a_params=bank_a,
        box_params=bank_box, box_head=box_head, box_qids=box_qids,
    )
    assert np.allclose(out_swap["bank_s_probs"], out_routed["bank_s_probs"], atol=1e-6)
    assert np.allclose(out_swap["bank_a_atom_probs"], out_routed["bank_a_atom_probs"], atol=1e-6)
    for k in ("presence_logit", "box_pred", "iou_logit"):
        assert torch.equal(out_swap["boxes"][k], out_routed["boxes"][k])


# ---------------------------------------------------------------------------
# 3. OnlineAlarmController & CausalLogitNormalizer
# ---------------------------------------------------------------------------
def test_causal_normalizer_and_online_alarm_budget():
    norm = CausalLogitNormalizer(window_size=64, min_sigma=0.05, warmup_steps=1)
    rng = np.random.default_rng(77)
    history = []
    for i in range(120):
        x = float(rng.normal(loc=1.2 if i >= 60 else -1.2, scale=0.7))
        z, med, sig = norm.step(x, is_logit=True)
        if len(history) >= 2:
            win = np.asarray(history[-64:], dtype=np.float64)
            ref_med = float(np.median(win))
            ref_sig = max(1.482602218505602 * float(np.median(np.abs(win - ref_med))), 0.05)
            assert med == pytest.approx(ref_med, abs=1e-12)
            assert sig == pytest.approx(ref_sig, abs=1e-12)
            assert z == pytest.approx((x - ref_med) / ref_sig, abs=1e-12)
        history.append(x)

    # 4-hour camera drift stream: static threshold explodes while OnlineAlarmController respects budget
    rng = np.random.default_rng(20261130)
    dt = 0.5
    n_steps = int(4 * 3600 / dt)
    ts = np.arange(n_steps, dtype=np.float64) * dt
    bg_loc = np.where(ts < 3600.0, -2.2, np.where(ts < 7200.0, 0.8, 1.4))
    bg_scale = np.where(ts < 7200.0, 0.6, 0.9)
    logits = rng.normal(loc=bg_loc, scale=bg_scale)
    event_starts = [900.0 + 850.0 * i for i in range(16)]
    for s0 in event_starts:
        m = (ts >= s0) & (ts <= s0 + 2.5)
        logits[m] = bg_loc[m] + 4.8 * bg_scale[m]
    probs = 1.0 / (1.0 + np.exp(-logits))

    static_ctrl = OnlineAlarmController(max_fa_per_hour=None, threshold=0.5, k=2, cooldown_s=5.0, every_s=dt)
    online_ctrl = OnlineAlarmController(max_fa_per_hour=8.0, k=2, cooldown_s=5.0, every_s=dt, window_size=600)
    static_fa = online_fa = 0
    hit_events = [False] * len(event_starts)
    for idx in range(n_steps):
        t = float(ts[idx])
        p = float(probs[idx])
        rs = static_ctrl.step(t, p)
        ro = online_ctrl.step(t, p)
        in_ev = next((ei for ei, s0 in enumerate(event_starts) if s0 - 2.0 <= t <= s0 + 4.5), None)
        if rs.alert and in_ev is None:
            static_fa += 1
        if ro.alert:
            if in_ev is None:
                online_fa += 1
            else:
                hit_events[in_ev] = True

    assert static_fa / 4.0 > 350.0
    assert online_fa / 4.0 <= 9.5
    assert sum(hit_events) / len(event_starts) >= 0.80

    # Sparse feedback refund vs IPW false-alarm penalty
    c_tp = OnlineAlarmController(max_fa_per_hour=4.0, mode="auto")
    c_fa = OnlineAlarmController(max_fa_per_hour=4.0, mode="feedback")
    for i in range(100):
        c_tp.step(i * 0.5, 0.1)
        c_fa.step(i * 0.5, 0.1)
    for step_k in range(3):
        t = 60.0 + 0.5 * step_k
        if c_tp.step(t, 0.99).alert:
            c_tp.feedback(is_false_alarm=False)
        if c_fa.step(t, 0.99).alert:
            c_fa.feedback(is_false_alarm=True, audit_prob=0.25)
    assert c_tp.n_confirmed_tp == 1
    assert c_fa.lmbda > c_tp.lmbda

    # Legacy static mode matches Trigger bit-for-bit and runs in < 0.05 ms/step
    trig = Trigger(threshold=0.5, k=2, cooldown_s=5.0)
    leg = OnlineAlarmController(max_fa_per_hour=None, threshold=0.5, k=2, cooldown_s=5.0)
    for k_i, p_val in enumerate(rng.uniform(0.0, 1.0, size=300)):
        t_val = 0.5 * k_i
        assert leg.step(t_val, float(p_val)).alert == trig.update(t_val, float(p_val))

    t0 = time.perf_counter()
    for i in range(1000):
        online_ctrl.step(20000.0 + 0.5 * i, 0.2)
    assert (time.perf_counter() - t0) * 1e3 / 1000 < 0.05


# ---------------------------------------------------------------------------
# 4. Engine Fallback, DeltaPruner, and End-to-End GlanceStream / Monitor API
# ---------------------------------------------------------------------------
def test_engine_fallback_and_module_imports():
    # Every module in glance_stream.engine must import cleanly even on CPU-only machines
    eng_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "glance_stream", "engine")
    for p in sorted(glob.glob(os.path.join(eng_dir, "*.py"))):
        name = os.path.basename(p)[:-3]
        mod_name = "glance_stream.engine" if name == "__init__" else f"glance_stream.engine.{name}"
        __import__(mod_name)

    assert fast_engine_available(device="cpu", dtype=torch.float32) is False
    assert resolve_engine("auto", device="cpu", dtype=torch.float32) == "reference"
    assert resolve_engine("reference", device="cpu", dtype=torch.float32) == "reference"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert resolve_engine("fast", device="cpu", dtype=torch.float32) == "reference"
        assert len(caught) == 1 and "falling back" in str(caught[0].message)
    with pytest.raises(RuntimeError):
        resolve_engine("fast", device="cpu", dtype=torch.float32, strict=True)
    with pytest.raises(ValueError):
        resolve_engine("invalid_engine", device="cpu")


def test_delta_pruner_buckets_and_mrope_positions():
    dp = DeltaPruner(patch_threshold=0.035, global_mean_threshold=0.25)
    px_base = torch.zeros(64 * 4, 16)
    # Frame 0 initializes anchor -> full 64-token write
    d0 = dp.route(px_base, batch_size=1)
    assert d0.bucket == 64
    # Identical frame -> T=0 skip
    d1 = dp.route(px_base.clone(), batch_size=1)
    assert d1.bucket == 0
    # Localized patch motion -> T=16 raster-sorted patches
    px_local = px_base.clone()
    px_local[8:20] = 0.5
    d2 = dp.route(px_local, batch_size=1)
    assert d2.bucket == 16
    assert d2.selected_indices.shape == (1, 16)
    idx_list = d2.selected_indices[0].tolist()
    assert idx_list == sorted(idx_list)

    pos = build_pruned_mrope_positions(100, (8, 8), d2.selected_indices, prefix_ids_len=3)
    assert pos.shape == (3, 1, 3 + 1 + 16 + 1)


def test_glancestream_and_monitor_end_to_end_cpu_fallback(monkeypatch, tmp_path):
    torch.manual_seed(42)
    model, tok = _make_toy_model(vocab_size=64, hidden_size=16)
    lm = model.model.language_model
    text_params = heads.add_lora(lm, r=4, alpha=8, targets=("q_proj", "v_proj", "out_proj"))
    mods = heads.lora_modules(lm, targets=("q_proj", "v_proj", "out_proj"))

    def make_params(scale):
        return [nn.Parameter(torch.full_like(p, scale), requires_grad=False) for p in text_params]

    bank_s = make_params(0.1)
    bank_a = make_params(-0.1)
    box_params = make_params(0.05)
    box_head = box_mod.BoxReadout(lm.embed_tokens.weight, D=16, layer=2)

    cfg = dict(
        model_type="glance-stream",
        release="0.2.0",
        base_model="toy",
        lora=dict(rank=4, alpha=8, targets=["q_proj", "v_proj", "out_proj"]),
        adapters=dict(rules="text_lora.safetensors", box="box_lora.safetensors"),
        box_head=dict(file="box_head.safetensors", layer=2),
        stream=dict(size=256, full_s=4.0, sub_s=600.0, sub_fps=0.5, readout_every_s=0.5),
        trigger=dict(threshold=0.5, k=2, cooldown_s=5.0),
    )

    monkeypatch.setattr(Stream, "reset", _reset_toy_stream)

    gs = GlanceStream(
        model,
        tok,
        cfg,
        text_params,
        box_params,
        box_head,
        bank_s_params=bank_s,
        bank_a_params=bank_a,
        engine="auto",
        routing="decoupled",
        alarm_budget_fa_per_h=12.0,
    )
    assert gs.engine == "reference"
    assert gs.routing == "decoupled"

    rules = [
        Rule.now("someone is cutting vegetables", box="the person"),
        Rule.after("open fridge", "leave kitchen"),
        Rule.at_most("open fridge", times=2, within=30),
    ]
    frames = torch.randint(0, 255, (4, 3, 256, 256), dtype=torch.uint8)
    times = np.array([0.25, 0.50, 0.75, 1.00], dtype=np.float64)

    # Decoupled routing + online alarm controller
    mon_dec = gs.monitor(rules, every=0.5)
    ro_dec = mon_dec.feed(frames, times, fps=4)
    assert len(ro_dec) == 2
    assert set(ro_dec[0].p.keys()) == {r.name for r in rules}
    assert rules[0].name in ro_dec[0].boxes
    assert set(ro_dec[0].thresholds.keys()) == {r.name for r in rules}
    mon_dec.feedback(rules[0].name, is_false_alarm=True)

    # Shared routing + static thresholds (v0.1 mode)
    mon_shared = gs.monitor(rules, every=0.5, routing="shared", alarm_budget_fa_per_h=None)
    ro_shared = mon_shared.feed(frames, times, fps=4)
    assert len(ro_shared) == 2
    assert ro_shared[0].thresholds == {}

    # Also verify direct `GlanceStream("local_dir", ...)` constructor delegation to `from_pretrained`
    called = {}

    def fake_from_pretrained(cls_arg, path, **kw):
        called["path"] = path
        called["kw"] = kw
        return gs

    monkeypatch.setattr(GlanceStream, "from_pretrained", classmethod(fake_from_pretrained))
    gs2 = GlanceStream(str(tmp_path), engine="auto", routing="decoupled", alarm_budget_fa_per_h=6.0)
    assert gs2 is gs
    assert called["path"] == str(tmp_path)
    assert called["kw"]["alarm_budget_fa_per_h"] == 6.0
