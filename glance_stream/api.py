"""High-level API: load the model, attach standing rules to a video stream, get per-readout probabilities, alerts and
boxes.

    from glance_stream import GlanceStream, Rule
    gs = GlanceStream.from_pretrained("Vision-Decision/Glance-Stream-0.8B")
    mon = gs.monitor([Rule.now("someone is cutting vegetables"),
                      Rule.must_follow("someone opens the fridge", "someone closes the fridge", within=30),
                      Rule.now("someone is holding a knife", box="the woman holding a knife")])
    for r in mon.run("kitchen.mp4"):
        print(r.t, r.p, r.alerts, r.boxes)
"""
from dataclasses import dataclass, field
import json
import math
import os
import time
import warnings

import numpy as np
import torch

from glance_stream import video
from glance_stream.alarm_control import OnlineAlarmController
from glance_stream.engine import DeltaPruner, fast_engine_available
from glance_stream.model import heads
from glance_stream.model.box import BoxReadout
from glance_stream.model.stream import Stream, load as load_base, p_yes, yes_no_ids
from glance_stream.router import OperatorRouter
from glance_stream.rules import Rule, Trigger

REPO = "Vision-Decision/Glance-Stream-0.8B"
ASSIST = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
ENGINES = ("auto", "fast", "reference", "fused")
ROUTINGS = ("decoupled", "shared", "auto")


def resolve_engine(engine="auto", *, device=None, dtype=None, strict=False) -> str:
    """Resolve `engine` ('auto' | 'fast' | 'reference') against available CUDA/Triton kernels."""
    if engine == "fused":
        engine = "fast"
    if engine not in ENGINES:
        raise ValueError(f"engine must be one of ('auto', 'fast', 'reference'), got {engine!r}")
    if engine == "reference":
        return "reference"
    if fast_engine_available(device=device, dtype=dtype):
        return "fast"
    if strict:
        raise RuntimeError(
            f"engine='fast' requires a CUDA GPU, Triton kernels, and fp16/bf16 weights (got device={device}, dtype={dtype})"
        )
    if engine == "fast":
        warnings.warn(
            f"Fast CUDA/Triton engine is unavailable for device={device!r}, dtype={dtype!r}; "
            "falling back cleanly to engine='reference'.",
            UserWarning,
            stacklevel=2,
        )
    return "reference"


def box_question_ids(tok, description):
    """The box question the box head was trained with (HC-STVG person descriptions)."""
    return tok.encode(f"<|vision_end|>Where is the person described as \"{description}\" right now? Answer with a box."
                      f"{ASSIST}", add_special_tokens=False)


def _torch_gdn_kernels():
    """Off CUDA, use transformers' PyTorch Gated-DeltaNet path even when flash-linear-attention is installed (its Triton
    kernels need a GPU). Process-wide: call it only when the model runs off CUDA."""
    import inspect
    from transformers.models.qwen3_5 import modeling_qwen3_5 as mq
    for name in ("torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule", "causal_conv1d_fn",
                 "causal_conv1d_update"):
        if hasattr(mq, name):
            setattr(mq, name, inspect.unwrap(getattr(mq, name)))


def _lora_names(lm):
    names = []
    for name, mod in lm.named_modules():
        for t in heads.TARGETS:
            if isinstance(getattr(mod, t, None), heads.LoRALinear):
                names.append(f"{name}.{t}" if name else t)
    return names


def _resolve_adapter_relpath(cfg_adapters: dict, key: str, override: str | None) -> str | None:
    cand = override if override is not None else cfg_adapters.get(key)
    if not cand:
        return None
    # Allow passing a bank directory shorthand such as "banks/bank_s_seed43" or "bank_a_full_lora"
    if not cand.endswith(".safetensors"):
        if cand in cfg_adapters and str(cfg_adapters[cand]).endswith(".safetensors"):
            return cfg_adapters[cand]
        banks_map = cfg_adapters.get("banks")
        if isinstance(banks_map, dict) and cand in banks_map:
            return banks_map[cand]
        cand = os.path.join(cand, "lora.safetensors")
    return cand


@dataclass
class Box:
    xyxy: tuple          # normalised [0, 1] corners (x1, y1, x2, y2) of the current frame
    presence: float      # P(the described person is in the current frame)
    confidence: float    # predicted P(IoU >= 0.5)

    def pixels(self, width, height):
        x1, y1, x2, y2 = self.xyxy
        return (round(x1 * width), round(y1 * height), round(x2 * width), round(y2 * height))


@dataclass
class Readout:
    t: float                                    # stream time (s) of the newest frame written before this readout
    p: dict                                     # rule name -> p(yes, the rule holds / is violated right now)
    on: dict                                    # rule name -> active violation state
    alerts: list                                # rule names whose trigger/controller fired at this readout
    boxes: dict = field(default_factory=dict)   # rule name -> Box (rules with `box`, every readout)
    ms: float = 0.0                             # wall time of the readout (or fused write + readout on fast engine)
    thresholds: dict = field(default_factory=dict)  # rule name -> effective calibrated threshold (when alarm budget active)

    def as_dict(self):
        d = dict(t=round(self.t, 4), p={k: round(v, 5) for k, v in self.p.items()}, on=self.on, alerts=self.alerts,
                 ms=round(self.ms, 2))
        d["boxes"] = {k: dict(xyxy=[round(x, 5) for x in b.xyxy], presence=round(b.presence, 5),
                              confidence=round(b.confidence, 5)) for k, b in self.boxes.items()}
        if self.thresholds:
            d["thresholds"] = {k: round(v, 5) for k, v in self.thresholds.items()}
        return d


class GlanceStream:
    """Qwen3.5 base (0.8B or 4B) + shared or syntax-routed (`Bank-S` + `Bank-A`) rule LoRAs + box LoRA and box head.
    The video path always runs the unchanged base weights.

    Calling `GlanceStream("Vision-Decision/Glance-Stream-0.8B", ...)` directly is equivalent to
    `GlanceStream.from_pretrained("Vision-Decision/Glance-Stream-0.8B", ...)`.
    """

    def __new__(cls, model_or_path=REPO, *args, **kwargs):
        if model_or_path is None or isinstance(model_or_path, (str, os.PathLike)):
            target = REPO if model_or_path is None else os.fspath(model_or_path)
            return cls.from_pretrained(target, *args, **kwargs)
        return super().__new__(cls)

    def __init__(
        self,
        model,
        tok=None,
        config=None,
        text_params=None,
        box_params=None,
        box_head=None,
        *,
        bank_s_params=None,
        bank_a_params=None,
        engine="auto",
        routing="decoupled",
        alarm_budget_fa_per_h=None,
        vision="fast",
        quant="none",
        delta_pruner=False,
        wave2_sol=False,
        strict_engine=False,
    ):
        if getattr(self, "_initialized", False):
            return
        if routing not in ROUTINGS:
            raise ValueError(f"routing must be one of {ROUTINGS}, got {routing!r}")
        if alarm_budget_fa_per_h is not None and float(alarm_budget_fa_per_h) < 0.0:
            raise ValueError(f"alarm_budget_fa_per_h must be >= 0, got {alarm_budget_fa_per_h}")

        self.model, self.tok, self.config = model, tok, config
        self.lm = model.model.language_model
        self.text_params, self.box_params, self.box_head = text_params, box_params, box_head
        self.bank_s_params = bank_s_params if bank_s_params is not None else text_params
        self.bank_a_params = bank_a_params if bank_a_params is not None else text_params
        self.has_distinct_banks = (
            bank_s_params is not None or bank_a_params is not None
        )
        self.mods = heads.lora_modules(self.lm)
        self.device = next(model.parameters()).device
        self.dtype = next(model.parameters()).dtype
        self.requested_engine = engine
        self.engine = resolve_engine(engine, device=self.device, dtype=self.dtype, strict=strict_engine)
        if routing == "auto":
            self.routing = "decoupled" if self.has_distinct_banks else "shared"
        else:
            self.routing = routing
        self.alarm_budget_fa_per_h = None if alarm_budget_fa_per_h is None else float(alarm_budget_fa_per_h)
        self.vision = vision if self.engine == "fast" else "hf"
        self.quant = quant
        self.delta_pruner = delta_pruner
        self.wave2_sol = bool(wave2_sol)
        self.yn = yes_no_ids(tok)
        self._initialized = True

    @classmethod
    def from_pretrained(
        cls,
        path=REPO,
        *,
        revision=None,
        device=None,
        dtype=None,
        base_model=None,
        token=None,
        engine="auto",
        routing="decoupled",
        alarm_budget_fa_per_h=None,
        bank_s=None,
        bank_a=None,
        vision="fast",
        quant="none",
        delta_pruner=False,
        wave2_sol=False,
        strict_engine=False,
    ):
        """Load a Glance-Stream checkpoint from a Hugging Face repo id or a local directory.

        Parameters
        ----------
        path : str
            Hugging Face repo id (e.g. 'Vision-Decision/Glance-Stream-0.8B' or 'Vision-Decision/Glance-Stream-4B')
            or a local directory containing `config.json` and `.safetensors` files.
        engine : 'auto' | 'fast' | 'reference'
            'auto' (default) selects 'fast' (`StaticStream` single-pass fused CUDA/Triton engine) on CUDA when
            Triton kernels are available and falls back cleanly to 'reference' (`Stream`) on CPU/MPS or without Triton.
        routing : 'decoupled' | 'shared'
            'decoupled' (default) routes persistent state rules (`after_then`, `while_state`) to `Bank-S` and
            atomic/window/deadline rules (`now`, `count_in_window`, `b_without_a`, `a_not_followed`) to `Bank-A` +
            `DeterministicRingBuffer`. 'shared' evaluates all rules end-to-end with the single `text_lora` adapter.
        alarm_budget_fa_per_h : float | None
            Optional target alarm/false-alarm budget per rule-hour for `OnlineAlarmController`. When `None` (default),
            uses each rule's static threshold (`0.5`), `k` (`2`), and `cooldown_s` (`5.0`).
        """
        from safetensors.torch import load_file

        if routing not in ROUTINGS:
            raise ValueError(f"routing must be one of {ROUTINGS}, got {routing!r}")

        if os.path.isdir(path):
            local = path
            with open(os.path.join(local, "config.json"), encoding="utf-8") as f:
                cfg = json.load(f)
        else:
            from huggingface_hub import hf_hub_download, snapshot_download

            cfg_file = hf_hub_download(path, "config.json", revision=revision, token=token)
            with open(cfg_file, encoding="utf-8") as f:
                cfg = json.load(f)
            adapters_cfg = cfg.get("adapters", {})
            needed = {"config.json"}
            for rel in (
                adapters_cfg.get("rules"),
                adapters_cfg.get("box"),
                cfg.get("box_head", {}).get("file"),
                _resolve_adapter_relpath(adapters_cfg, "bank_s", bank_s) if routing != "shared" else None,
                _resolve_adapter_relpath(adapters_cfg, "bank_a", bank_a) if routing != "shared" else None,
            ):
                if rel:
                    needed.add(rel)
            local = snapshot_download(path, revision=revision, token=token, allow_patterns=sorted(needed))

        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = dtype or (torch.bfloat16 if str(device).startswith("cuda") else torch.float32)
        if not str(device).startswith("cuda"):
            _torch_gdn_kernels()

        model, tok = load_base(base_model or cfg["base_model"], device=device, dtype=dtype)
        lm = model.model.language_model
        lc = cfg["lora"]
        text_params = heads.add_lora(lm, r=lc["rank"], alpha=lc["alpha"], targets=tuple(lc["targets"]))
        names = _lora_names(lm)
        if 2 * len(names) != len(text_params):
            raise RuntimeError("LoRA module list does not match the base model")

        loaded_cache = {}

        def ordered(rel_file):
            if rel_file in loaded_cache:
                return loaded_cache[rel_file]
            full_path = os.path.join(local, rel_file)
            w = load_file(full_path)
            out = []
            for i, n in enumerate(names):
                for j, k in enumerate(("lora_A", "lora_B")):
                    t = w.pop(f"{n}.{k}")
                    if t.shape != text_params[2 * i + j].shape:
                        raise ValueError(f"{rel_file}: {n}.{k} has shape {tuple(t.shape)}")
                    out.append(t)
            if w:
                raise ValueError(f"{rel_file}: unexpected tensors {sorted(w)[:3]}")
            loaded_cache[rel_file] = out
            return out

        def as_param_list(rel_file):
            return [torch.nn.Parameter(t.to(device, text_params[0].dtype), requires_grad=False)
                    for t in ordered(rel_file)]

        adapters_cfg = cfg["adapters"]
        rules_rel = adapters_cfg["rules"]
        for p, t in zip(text_params, ordered(rules_rel)):
            p.data.copy_(t)

        box_params = as_param_list(adapters_cfg["box"]) if adapters_cfg.get("box") else None

        bank_s_params = None
        bank_a_params = None
        if routing != "shared":
            bs_rel = _resolve_adapter_relpath(adapters_cfg, "bank_s", bank_s)
            ba_rel = _resolve_adapter_relpath(adapters_cfg, "bank_a", bank_a)
            if bs_rel and os.path.isfile(os.path.join(local, bs_rel)):
                bank_s_params = text_params if bs_rel == rules_rel else as_param_list(bs_rel)
            elif bank_s is not None:
                raise FileNotFoundError(f"Requested bank_s adapter not found: {bs_rel}")
            if ba_rel and os.path.isfile(os.path.join(local, ba_rel)):
                bank_a_params = text_params if ba_rel == rules_rel else as_param_list(ba_rel)
            elif bank_a is not None:
                raise FileNotFoundError(f"Requested bank_a adapter not found: {ba_rel}")

        bh = cfg["box_head"]
        box_head = BoxReadout(lm.embed_tokens.weight, D=lm.embed_tokens.embedding_dim, layer=bh["layer"]).to(device).eval()
        box_head.load_state_dict(load_file(os.path.join(local, bh["file"])))

        return cls(
            model,
            tok,
            cfg,
            text_params,
            box_params,
            box_head,
            bank_s_params=bank_s_params,
            bank_a_params=bank_a_params,
            engine=engine,
            routing=routing,
            alarm_budget_fa_per_h=alarm_budget_fa_per_h,
            vision=vision,
            quant=quant,
            delta_pruner=delta_pruner,
            wave2_sol=wave2_sol,
            strict_engine=strict_engine,
        )

    def monitor(
        self,
        rules,
        every=None,
        window=None,
        *,
        routing=None,
        alarm_budget_fa_per_h=...,
        delta_pruner=None,
        theta_hi=0.55,
        theta_lo=0.30,
        refrac_s=1.0,
    ):
        """Attach standing `Rule` objects (or plain strings = custom yes/no questions) to a new `Monitor`.

        every: readout period in seconds (default 0.5).
        window: dict(full_s, sub_s, sub_fps) to override the bounded-memory window (default: 4 s full rate + 600 s at 0.5 fps).
        routing: override 'decoupled' | 'shared' for this monitor.
        alarm_budget_fa_per_h: override target false-alarm/alarm rate per rule-hour (`None` for static thresholds).
        """
        budget = self.alarm_budget_fa_per_h if alarm_budget_fa_per_h is ... else alarm_budget_fa_per_h
        return Monitor(
            self,
            [r if isinstance(r, Rule) else Rule.custom(r) for r in rules],
            every=every,
            window=window,
            routing=routing,
            alarm_budget_fa_per_h=budget,
            delta_pruner=delta_pruner,
            theta_hi=theta_hi,
            theta_lo=theta_lo,
            refrac_s=refrac_s,
        )


class Monitor:
    def __init__(
        self,
        gs: GlanceStream,
        rules,
        every=None,
        window=None,
        *,
        routing=None,
        alarm_budget_fa_per_h=None,
        delta_pruner=None,
        theta_hi=0.55,
        theta_lo=0.30,
        refrac_s=1.0,
    ):
        if not rules:
            raise ValueError("no rules")
        names = [r.name for r in rules]
        if len(set(names)) != len(names):
            raise ValueError("rule names must be unique")
        eff_routing = gs.routing if routing is None else routing
        if eff_routing == "auto":
            eff_routing = "decoupled" if gs.has_distinct_banks else "shared"
        if eff_routing not in ("decoupled", "shared"):
            raise ValueError(f"routing must be 'decoupled' or 'shared', got {eff_routing!r}")

        self.gs, self.rules = gs, rules
        self.routing = eff_routing
        self.alarm_budget_fa_per_h = None if alarm_budget_fa_per_h is None else float(alarm_budget_fa_per_h)
        sc = gs.config["stream"]
        self.every = float(every or sc["readout_every_s"])
        self.size = sc["size"]
        w = dict(full_s=sc["full_s"], sub_s=sc["sub_s"], sub_fps=sc["sub_fps"])
        w.update(window or {})
        self.box_rules = [i for i, r in enumerate(rules) if r.box]

        use_dp = gs.delta_pruner if delta_pruner is None else delta_pruner
        pruner_obj = (
            use_dp if isinstance(use_dp, DeltaPruner)
            else (DeltaPruner() if use_dp else None)
        )
        self.use_delta_pruner = pruner_obj is not None and gs.engine == "fast"

        self.router = (
            OperatorRouter(rules, theta_hi=theta_hi, theta_lo=theta_lo, refrac_s=refrac_s)
            if self.routing == "decoupled"
            else None
        )

        if gs.engine == "fast":
            from glance_stream.engine.static import StaticStream

            self.st = StaticStream(
                gs.model,
                gs.tok,
                attention="shared",
                lora="grouped",
                vision=gs.vision,
                quant=gs.quant,
                delta_pruner=pruner_obj,
                sol_fused=bool(gs.wave2_sol or self.use_delta_pruner),
                wave2_sol=gs.wave2_sol,
                **w,
            )
            self.text_bank = self.st.register_bank("rules", gs.text_params)
            self.bank_s_bank = (
                self.text_bank if gs.bank_s_params is gs.text_params
                else self.st.register_bank("bank_s", gs.bank_s_params)
            )
            self.bank_a_bank = (
                self.bank_s_bank if gs.bank_a_params is gs.bank_s_params
                else (
                    self.text_bank if gs.bank_a_params is gs.text_params
                    else self.st.register_bank("bank_a", gs.bank_a_params)
                )
            )
            self.box_bank = self.st.register_bank("box", gs.box_params or gs.text_params) if self.box_rules else None
        else:
            self.st = Stream(gs.model, gs.tok, **w)
            self.text_bank = self.bank_s_bank = self.bank_a_bank = self.box_bank = None

        self.st.vis_layer = gs.box_head.layer if (self.box_rules and gs.box_head is not None) else None
        self.questions = [r.question() for r in rules]
        self.qids = [self.st.question_ids(q) for q in self.questions]
        self.bank_s_qids = (
            [self.st.question_ids(q) for q in self.router.bank_s_questions]
            if self.router is not None else []
        )
        self.bank_a_qids = (
            [self.st.question_ids(q) for q in self.router.bank_a_questions]
            if self.router is not None else []
        )
        self.box_qids = [box_question_ids(gs.tok, rules[i].box) for i in self.box_rules]
        self.reset()

    def reset(self):
        """Start a new stream (empty memory, router ring buffers and alert/controller state cleared)."""
        self.st.reset()
        if self.router is not None:
            self.router.reset()
        self.triggers = [Trigger(r.threshold, r.k, r.cooldown_s) for r in self.rules]
        self.controllers = {
            r.name: OnlineAlarmController(
                max_fa_per_hour=self.alarm_budget_fa_per_h,
                threshold=r.threshold,
                k=r.k,
                cooldown_s=r.cooldown_s,
                every_s=self.every,
            )
            for r in self.rules
        }
        self.prev = None
        self.next_read = None

    def feedback(self, rule_name: str, is_false_alarm: bool, *, audit_prob: float = 1.0) -> float:
        """Provide operator feedback (`is_false_alarm=True/False`) to the rule's `OnlineAlarmController`."""
        if rule_name not in self.controllers:
            raise KeyError(f"Unknown rule {rule_name!r}")
        return self.controllers[rule_name].feedback(is_false_alarm, audit_prob=audit_prob)

    # -- reading -------------------------------------------------------------------------------------------------
    def _sync(self):
        if self.gs.device.type == "cuda":
            torch.cuda.synchronize()

    @torch.no_grad()
    def _read_reference(self, t: float):
        gs = self.gs
        if self.router is not None:
            res = self.router.evaluate_routed(
                self.st,
                float(t),
                mods=gs.mods,
                bank_s_params=gs.bank_s_params,
                bank_a_params=gs.bank_a_params,
                box_params=gs.box_params if gs.box_params is not None else gs.text_params,
                box_head=gs.box_head if self.box_qids else None,
                box_qids=self.box_qids,
                yn_ids=gs.yn,
            )
            return res["scores"], res["active"], res["boxes"]

        heads.set_lora(gs.mods, gs.text_params)
        heads.LORA["on"] = True
        try:
            p = p_yes(self.st.ask(self.questions)["logits"], *gs.yn)
            boxes = None
            if self.box_qids and gs.box_head is not None:
                if gs.box_params is not None:
                    heads.set_lora(gs.mods, gs.box_params)
                try:
                    boxes = gs.box_head(self.st, self.box_qids)
                finally:
                    if gs.box_params is not None:
                        heads.set_lora(gs.mods, gs.text_params)
            return p.float().cpu().numpy(), None, boxes
        finally:
            heads.LORA["on"] = False

    def _step_fast_due(self, vis_or_pair, ts, grid, *, pruned: bool):
        gs = self.gs
        step_fn = self.st.step_pruned if pruned else self.st.step
        step_args = (vis_or_pair, ts) if pruned else (vis_or_pair, ts, grid)
        box_kw = dict(
            boxes=self.box_qids,
            box_head=gs.box_head if self.box_qids else None,
            box_bank=self.box_bank,
        )
        if self.router is None:
            r = step_fn(*step_args, judgements=self.qids, judgement_bank=self.text_bank, **box_kw)
            return r["p_yes"].float().cpu().numpy(), None, (r["boxes"] if self.box_qids else None)

        ns, na = len(self.bank_s_qids), len(self.bank_a_qids)
        if ns > 0 and na > 0:
            r = step_fn(
                *step_args,
                judgements=self.bank_s_qids,
                judgement_bank=self.bank_s_bank,
                aux_judgements=self.bank_a_qids,
                aux_judgement_bank=self.bank_a_bank,
                **box_kw,
            )
            ps = r["p_yes"].float().cpu().numpy()
            pa = r["aux_p_yes"].float().cpu().numpy()
        elif ns > 0:
            r = step_fn(*step_args, judgements=self.bank_s_qids, judgement_bank=self.bank_s_bank, **box_kw)
            ps = r["p_yes"].float().cpu().numpy()
            pa = np.zeros(0, dtype=np.float32)
        elif na > 0:
            r = step_fn(*step_args, judgements=self.bank_a_qids, judgement_bank=self.bank_a_bank, **box_kw)
            ps = np.zeros(0, dtype=np.float32)
            pa = r["p_yes"].float().cpu().numpy()
        else:
            r = step_fn(*step_args, **box_kw)
            ps = np.zeros(0, dtype=np.float32)
            pa = np.zeros(0, dtype=np.float32)

        scores, active = self.router.combine_scores(float(ts[-1]), ps, pa)
        return scores, active, (r["boxes"] if self.box_qids else None)

    def _readout(self, t, scores, router_active, boxes, ms):
        scores_np = scores.float().cpu().numpy() if isinstance(scores, torch.Tensor) else np.asarray(scores, dtype=np.float32)
        names = [r.name for r in self.rules]
        t_val = float(t)

        if self.alarm_budget_fa_per_h is not None:
            p_map, on_map, thr_map, alerts = {}, {}, {}, []
            for idx, (name, x) in enumerate(zip(names, scores_np)):
                res = self.controllers[name].step(t_val, float(x))
                p_map[name] = float(x)
                on_map[name] = bool(res.on if router_active is None else (res.on and bool(router_active[idx])) if self.router.rule_banks[idx] == "bank_a" and not router_active[idx] and x == 0.0 else res.on)
                thr_map[name] = float(res.p_threshold)
                if res.alert:
                    alerts.append(name)
            out = Readout(t=t_val, p=p_map, on=on_map, alerts=alerts, ms=ms, thresholds=thr_map)
        else:
            p_map = {n: float(x) for n, x in zip(names, scores_np)}
            if router_active is None:
                on_map = {n: bool(x >= r.threshold) for n, x, r in zip(names, scores_np, self.rules)}
                alerts = [n for n, x, trig in zip(names, scores_np, self.triggers) if trig.update(t_val, float(x))]
            else:
                on_map = {}
                alerts = []
                for idx, (n, x, r, trig) in enumerate(zip(names, scores_np, self.rules, self.triggers)):
                    is_bank_a = self.router.rule_banks[idx] == "bank_a"
                    is_on = bool(router_active[idx]) if is_bank_a else bool(x >= r.threshold)
                    on_map[n] = is_on
                    trig_input = (float(max(x, r.threshold)) if is_on else 0.0) if is_bank_a else float(x)
                    if trig.update(t_val, trig_input):
                        alerts.append(n)
            out = Readout(t=t_val, p=p_map, on=on_map, alerts=alerts, ms=ms)

        if boxes is not None and self.box_rules:
            pres = boxes["presence_logit"].float().sigmoid().cpu().numpy()
            conf = boxes["iou_logit"].float().sigmoid().cpu().numpy()
            xyxy = boxes["box_pred"].float().clamp(0, 1).cpu().numpy()
            for j, i in enumerate(self.box_rules):
                out.boxes[names[i]] = Box(tuple(float(v) for v in xyxy[j]), float(pres[j]), float(conf[j]))
        return out

    # -- feeding -------------------------------------------------------------------------------------------------
    @torch.no_grad()
    def feed(self, frames, times, fps):
        """frames uint8 (T, 3, S, S) at S = config size (256), times (T,) stream seconds on a k/fps grid, continuing the
        previous call. Returns the readouts that fell inside this chunk."""
        out = []
        if len(times) == 0:
            return out
        if self.next_read is None:
            self.next_read = (math.floor(float(times[0]) / self.every) + 1) * self.every
        is_fast = self.gs.engine == "fast"
        chunk = 1 if is_fast else max(1, round(fps * self.every))

        for a in range(0, len(times), 256):
            fr = frames[a:a + 256]
            pairs = video.pairs(fr, self.prev if a == 0 else frames[a - 1], device=self.gs.device)
            if is_fast and self.use_delta_pruner:
                for b in range(len(fr)):
                    ts = [float(times[a + b])]
                    due = ts[-1] + 1e-6 >= self.next_read
                    if due:
                        self.next_read = (math.floor(ts[-1] / self.every + 1e-6) + 1) * self.every
                        self._sync()
                        t0 = time.perf_counter()
                        scores, r_on, boxes = self._step_fast_due(pairs[b:b + 1], ts, (8, 8), pruned=True)
                        self._sync()
                        out.append(self._readout(ts[-1], scores, r_on, boxes, (time.perf_counter() - t0) * 1e3))
                    else:
                        self.st.step_pruned(pairs[b:b + 1], ts)
                continue

            vis, grid = self.st.encode(pairs)
            for b in range(0, len(fr), chunk):
                ts = [float(x) for x in times[a + b:a + min(b + chunk, len(fr))]]
                due = ts[-1] + 1e-6 >= self.next_read
                if due:
                    self.next_read = (math.floor(ts[-1] / self.every + 1e-6) + 1) * self.every
                if due and is_fast:
                    self._sync()
                    t0 = time.perf_counter()
                    scores, r_on, boxes = self._step_fast_due(vis[b:b + 1], ts, grid, pruned=False)
                    self._sync()
                    out.append(self._readout(ts[-1], scores, r_on, boxes, (time.perf_counter() - t0) * 1e3))
                    continue
                self.st.write(vis[b:b + len(ts)], ts, grid)
                if due:
                    self._sync()
                    t0 = time.perf_counter()
                    scores, r_on, boxes = self._read_reference(ts[-1])
                    self._sync()
                    out.append(self._readout(ts[-1], scores, r_on, boxes, (time.perf_counter() - t0) * 1e3))
        self.prev = frames[-1]
        return out

    def run(self, path, fps=30, start=0.0, end=None, chunk_s=60.0, callback=None):
        """Stream a video file from `start` to `end` seconds (default: whole file) at `fps`, from an empty memory.
        Returns all readouts; `callback(readout)` is called as each one is produced."""
        self.reset()
        dur = video.probe(path)[1]
        end = dur if end is None else min(end, dur)
        out, t0 = [], float(start)
        while t0 < end - 1e-6:
            frames, times = video.decode(path, fps, self.size, t0, min(end, t0 + chunk_s))
            if len(frames) == 0:
                break
            for r in self.feed(frames, times - float(start), fps):
                out.append(r)
                if callback is not None:
                    callback(r)
            t0 += chunk_s
        return out
