"""Question-block LoRA: active ONLY in the question-block forward (LORA["on"] or LORA["routes"]), so the video path
always runs the original weights and the stream state is the frozen base model's. Rule questions, decoupled rule banks,
and box questions use separate adapters of the same shape; `set_lora` swaps them without copying and `routed_lora`
evaluates multiple adapter banks in a single batched forward pass."""
import contextlib
import math
import torch
import torch.nn as nn

LORA = {"on": False, "routes": None}


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r=16, alpha=32):
        super().__init__()
        self.base = base; self.r = r; self.s = alpha / r
        self.A = nn.Parameter(torch.randn(r, base.in_features, device=base.weight.device) / math.sqrt(base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device))

    def forward(self, x):
        y = self.base(x)
        routes = LORA.get("routes")
        if routes is not None:
            y_out = None
            for sl, bank in routes:
                pair = bank.get(self)
                if pair is None:
                    pair = bank.get(self.base)
                if pair is None:
                    continue
                A, B, s = pair
                xs = x[sl]
                if xs.numel() == 0:
                    continue
                if y_out is None:
                    y_out = y.clone()
                delta = (xs.to(A.dtype) @ A.t() @ B.t()).to(y.dtype) * s
                y_out[sl] = y_out[sl] + delta
            return y if y_out is None else y_out
        if LORA["on"]:
            y = y + (x.to(self.A.dtype) @ self.A.t() @ self.B.t()).to(y.dtype) * self.s
        return y


def pack_lora_bank(mods, params, scale=None):
    """Build a module-keyed bank dictionary {LoRALinear: (A, B, s), base_linear: (A, B, s)} from [A0, B0, ...] params."""
    if params is None:
        return {}
    assert len(params) == 2 * len(mods), (len(params), 2 * len(mods))
    bank = {}
    for i, m in enumerate(mods):
        a, b = params[2 * i], params[2 * i + 1]
        assert a.shape == m.A.shape and b.shape == m.B.shape, (i, a.shape, m.A.shape)
        s = m.s if scale is None else float(scale)
        pair = (a, b, s)
        bank[m] = pair
        bank[m.base] = pair
    return bank


@contextlib.contextmanager
def routed_lora(routes):
    """Activate slice-level multi-bank LoRA routing [(slice(start, stop), bank_dict), ...] for one forward pass."""
    prev_on, prev_routes = LORA["on"], LORA.get("routes")
    LORA["on"] = False
    LORA["routes"] = tuple(routes)
    try:
        yield
    finally:
        LORA["on"] = prev_on
        LORA["routes"] = prev_routes


TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "out_proj", "gate_proj", "up_proj", "down_proj")


def lora_modules(lm, targets=TARGETS):
    """LoRALinear modules in exactly the order add_lora created them (parent by parent, then the `targets` order) -
    the order of the checkpoint's `lora` list; lm.modules() order differs."""
    out = []
    for name, mod in lm.named_modules():
        for t in targets:
            child = getattr(mod, t, None)
            if isinstance(child, LoRALinear):
                out.append(child)
    return out


def set_lora(mods, params):
    """Point every LoRALinear at another adapter (params = [A0, B0, A1, B1, ...] in add_lora order): a free swap."""
    assert len(params) == 2 * len(mods)
    for i, m in enumerate(mods):
        a, b = params[2 * i], params[2 * i + 1]
        assert a.shape == m.A.shape and b.shape == m.B.shape, (i, a.shape, m.A.shape)
        m.A = a if isinstance(a, nn.Parameter) else nn.Parameter(a, requires_grad=a.requires_grad)
        m.B = b if isinstance(b, nn.Parameter) else nn.Parameter(b, requires_grad=b.requires_grad)


def add_lora(lm, r=16, alpha=32, targets=("q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "out_proj",
                                          "gate_proj", "up_proj", "down_proj")):
    params = []
    for name, mod in list(lm.named_modules()):
        for t in targets:
            child = getattr(mod, t, None)
            if isinstance(child, nn.Linear):
                w = LoRALinear(child, r, alpha); setattr(mod, t, w); params += [w.A, w.B]
    return params
