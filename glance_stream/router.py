"""Syntax-routed multi-bank rule router and O(1) deterministic expiration ring buffer.

Decouples standing video rules by their temporal structure on a single shared 30 fps stream:
  - Bank-S (persistent monotone/latching state LoRA):
      `after_then`, `while_state`
  - Bank-A (atomic impulse LoRA) + DeterministicRingBuffer:
      `now`, `count_in_window`, `b_without_a`, `a_not_followed`

Key properties:
  1. DebouncedImpulseTracker: O(1) dual-threshold Schmitt hysteresis (theta_hi, theta_lo) +
     refractory period (refrac_s) + optional k-step onset confirmation.
  2. DeterministicRingBuffer: O(1) amortized append/evict using exact physical timestamps;
     pops immediately when `t > t_onset + T` (100% zeroed out, zero tail stickiness), and
     exposes continuous order-statistic readout w_{(N)}(t) for smooth ranking + binary alarm
     without any 10-12 step autoregressive text decoding.
  3. Zero bitwise interference across video path (base weights), Bank-S, Bank-A, and box_lora
     under both `heads.set_lora` / `heads.routed_lora` and engine `CarrierRoutes`.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import heapq
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

from glance_stream.model import heads
from glance_stream.model.stream import p_yes, yes_no_ids
from glance_stream.rules import Rule, _num

BANK_S = "bank_s"
BANK_A = "bank_a"
BANK_BOX = "box"

BANK_S_TYPES = frozenset({"after_then", "while_state"})
BANK_A_TYPES = frozenset({"now", "count_in_window", "b_without_a", "a_not_followed"})
RULE_ATOM_KEYS = {
    "now": ("X",),
    "count_in_window": ("X",),
    "b_without_a": ("A", "B"),
    "a_not_followed": ("A", "B"),
}


def classify_rule_bank(rule: Mapping[str, Any] | Any, default_bank: str = BANK_S) -> str:
    """Route a rule dict or Rule object to 'bank_s' or 'bank_a' by its temporal operator."""
    rtype = rule["type"] if isinstance(rule, Mapping) else getattr(rule, "type")
    if rtype in BANK_S_TYPES:
        return BANK_S
    if rtype in BANK_A_TYPES:
        return BANK_A
    explicit = rule.get("bank") if isinstance(rule, Mapping) else getattr(rule, "bank", None)
    return explicit or default_bank


def _rule_dict(rule: Mapping[str, Any] | Any) -> Dict[str, Any]:
    if isinstance(rule, Mapping):
        return dict(rule)
    if hasattr(rule, "as_dict"):
        return dict(rule.as_dict())
    return {k: getattr(rule, k) for k in ("type", "X", "A", "B", "C", "T", "N", "text", "name", "box", "threshold") if hasattr(rule, k)}


def _atom_question(atom: str) -> str:
    return f"Is this happening right now: {atom}? Answer yes or no."


def _rule_template(rule: Mapping[str, Any]) -> str:
    t = rule["type"]
    T = _num(rule.get("T"))
    if t == "now":
        return f"Is this happening right now: {rule['X']}?"
    if t == "after_then":
        return f"Rule: after '{rule['A']}' has happened, '{rule['B']}' is not allowed. Is the rule being violated right now?"
    if t == "b_without_a":
        return f"Rule: '{rule['B']}' is only allowed if '{rule['A']}' happened in the {T} seconds before it. Is the rule being violated right now?"
    if t == "a_not_followed":
        return f"Rule: whenever '{rule['A']}' happens, '{rule['B']}' must follow within {T} seconds. Is the rule being violated right now?"
    if t == "count_in_window":
        k = "once" if rule["N"] == 2 else f"{rule['N'] - 1} times"
        return f"Rule: '{rule['X']}' may happen at most {k} in any {T} seconds. Is the rule being violated right now?"
    if t == "while_state":
        return f"Rule: between '{rule['A']}' and the next '{rule['C']}', '{rule['B']}' is not allowed. Is the rule being violated right now?"
    return str(rule.get("text") or "")


def _state_question(rule: Mapping[str, Any]) -> str:
    txt = rule.get("text") or _rule_template(rule)
    s = txt.rstrip()
    if not s.lower().endswith("answer yes or no."):
        s = f"{s} Answer yes or no."
    return s


@dataclass
class Impulse:
    """One debounced atomic action onset with its physical onset timestamp and peak confidence."""
    t_onset: float
    weight: float
    t_peak: float
    seq_id: int = 0


class DebouncedImpulseTracker:
    """O(1) dual-threshold Schmitt-trigger impulse extractor with refractory guard.

    Parameters
    ----------
    theta_hi : float
        Upper onset threshold in [0, 1]. An unlatched state requires `p >= theta_hi`
        (for `confirm_k` consecutive readouts) to emit a new impulse onset.
    theta_lo : float
        Lower release threshold in [0, theta_hi]. Once latched, the episode remains active
        until `p < theta_lo`, preventing mid-action probability dips from double-counting.
    refrac_s : float
        Minimum physical time (seconds) between two distinct impulse onsets.
    confirm_k : int
        Number of consecutive readouts >= theta_hi required to confirm an onset (default 1).
    """

    def __init__(
        self,
        theta_hi: float = 0.55,
        theta_lo: float = 0.30,
        refrac_s: float = 1.0,
        confirm_k: int = 1,
    ):
        if not (0.0 <= theta_lo <= theta_hi <= 1.0):
            raise ValueError(f"Expected 0 <= theta_lo <= theta_hi <= 1, got ({theta_lo}, {theta_hi})")
        if refrac_s < 0.0:
            raise ValueError(f"Expected non-negative refrac_s, got {refrac_s}")
        if confirm_k < 1:
            raise ValueError(f"Expected confirm_k >= 1, got {confirm_k}")
        self.theta_hi = float(theta_hi)
        self.theta_lo = float(theta_lo)
        self.refrac_s = float(refrac_s)
        self.confirm_k = int(confirm_k)
        self.reset()

    def reset(self) -> None:
        self.active: bool = False
        self.last_onset_t: float = -1e12
        self.current: Optional[Impulse] = None
        self._run_count: int = 0
        self._run_start_t: float = 0.0
        self._run_peak_p: float = 0.0
        self._run_peak_t: float = 0.0
        self._seq: int = 0

    def update(self, t: float, p: float) -> Tuple[Optional[Impulse], Optional[Impulse], bool]:
        """Advance one step at physical timestamp `t` with probability `p`.

        Returns `(new_impulse, updated_current_impulse, is_active)`:
          - `new_impulse` is non-None only on the exact step a new impulse onset is confirmed.
          - `updated_current_impulse` is non-None when an already-active impulse raised its peak weight.
          - `is_active` reflects the Schmitt-trigger latched state at time `t`.
        """
        t = float(t)
        p = float(p)
        if self.active:
            if p >= self.theta_lo:
                assert self.current is not None
                if p > self.current.weight:
                    self.current.weight = p
                    self.current.t_peak = t
                    return None, self.current, True
                return None, None, True
            self.active = False
            self.current = None
            self._run_count = 0
            return None, None, False

        if p >= self.theta_hi and (t - self.last_onset_t >= self.refrac_s - 1e-9):
            if self._run_count == 0:
                self._run_start_t = t
                self._run_peak_p = p
                self._run_peak_t = t
            else:
                if p > self._run_peak_p:
                    self._run_peak_p = p
                    self._run_peak_t = t
            self._run_count += 1
            if self._run_count >= self.confirm_k:
                self._seq += 1
                imp = Impulse(
                    t_onset=self._run_start_t,
                    weight=self._run_peak_p,
                    t_peak=self._run_peak_t,
                    seq_id=self._seq,
                )
                self.active = True
                self.last_onset_t = imp.t_onset
                self.current = imp
                self._run_count = 0
                return imp, None, True
        else:
            self._run_count = 0
        return None, None, False


class DeterministicRingBuffer:
    """O(1) amortized physical-timestamp sliding-window impulse queue with exact expiration.

    Entries expire immediately and deterministically as soon as `t > entry.t_onset + horizon_s`,
    eliminating GDN exponential-decay tail stickiness and autoregressive time/count decoding.
    """

    def __init__(
        self,
        horizon_s: float,
        min_count: int = 1,
        *,
        theta_hi: float = 0.55,
        theta_lo: float = 0.30,
        refrac_s: float = 1.0,
        confirm_k: int = 1,
        max_capacity: Optional[int] = None,
    ):
        if horizon_s < 0.0:
            raise ValueError(f"horizon_s must be >= 0, got {horizon_s}")
        if min_count < 1:
            raise ValueError(f"min_count must be >= 1, got {min_count}")
        self.horizon_s = float(horizon_s)
        self.min_count = int(min_count)
        self.max_capacity = max_capacity
        self.tracker = DebouncedImpulseTracker(
            theta_hi=theta_hi, theta_lo=theta_lo, refrac_s=refrac_s, confirm_k=confirm_k
        )
        self._buf: deque[Impulse] = deque(maxlen=max_capacity)
        self._max_dq: deque[Impulse] = deque()
        self._seq: int = 0

    def reset(self) -> None:
        self.tracker.reset()
        self._buf.clear()
        self._max_dq.clear()
        self._seq = 0

    def __len__(self) -> int:
        return len(self._buf)

    @property
    def entries(self) -> Tuple[Impulse, ...]:
        return tuple(self._buf)

    def evict(self, t: float) -> int:
        """Pop every impulse whose physical age exceeds `horizon_s` (`t > t_onset + T`)."""
        t = float(t)
        popped = 0
        T = self.horizon_s
        while self._buf and t > self._buf[0].t_onset + T:
            old = self._buf.popleft()
            if self._max_dq and self._max_dq[0] is old:
                self._max_dq.popleft()
            popped += 1
        return popped

    def push(self, t_onset: float, weight: float = 1.0, t_now: Optional[float] = None) -> Impulse:
        """Directly insert a timestamped impulse `(t_onset, weight)` and evict expired entries."""
        t_onset = float(t_onset)
        weight = float(weight)
        now = t_onset if t_now is None else float(t_now)
        self.evict(now)
        if t_now is not None and now > t_onset + self.horizon_s:
            self._seq += 1
            return Impulse(t_onset=t_onset, weight=weight, t_peak=t_onset, seq_id=self._seq)
        if self.max_capacity is not None and len(self._buf) == self.max_capacity:
            dropped = self._buf.popleft()
            if self._max_dq and self._max_dq[0] is dropped:
                self._max_dq.popleft()
        self._seq += 1
        imp = Impulse(t_onset=t_onset, weight=weight, t_peak=t_onset, seq_id=self._seq)
        self._append_impulse(imp)
        return imp

    def _append_impulse(self, imp: Impulse) -> None:
        self._buf.append(imp)
        while self._max_dq and self._max_dq[-1].weight <= imp.weight:
            self._max_dq.pop()
        self._max_dq.append(imp)

    def _refresh_peak(self, imp: Impulse) -> None:
        while self._max_dq and self._max_dq[-1].seq_id != imp.seq_id and self._max_dq[-1].weight <= imp.weight:
            self._max_dq.pop()
        if not self._max_dq or (self._max_dq[-1].seq_id != imp.seq_id and all(x.seq_id != imp.seq_id for x in self._max_dq)):
            self._max_dq.append(imp)

    def count(self, t: Optional[float] = None) -> int:
        if t is not None:
            self.evict(t)
        return len(self._buf)

    def order_statistic(self, t: Optional[float] = None, n: Optional[int] = None) -> float:
        """Return w_{(N)}(t): the N-th largest impulse weight in `[t - T, t]`, or `0.0` if `< N` remain."""
        if t is not None:
            self.evict(t)
        k = self.min_count if n is None else int(n)
        if k < 1:
            raise ValueError(f"Order statistic rank k must be >= 1, got {k}")
        m = len(self._buf)
        if m < k:
            return 0.0
        if k == 1:
            return float(self._max_dq[0].weight)
        if m == k:
            return float(min(e.weight for e in self._buf))
        return float(heapq.nlargest(k, (e.weight for e in self._buf))[-1])

    def is_violated(self, t: Optional[float] = None, n: Optional[int] = None) -> bool:
        k = self.min_count if n is None else int(n)
        w_n = self.order_statistic(t=t, n=k)
        return len(self._buf) >= k and w_n >= self.tracker.theta_hi

    def step(self, t: float, p: float) -> Tuple[float, bool]:
        """Feed raw atom probability `p` at timestamp `t`, update debounced impulses + evictions,
        and return `(w_{(N)}(t), is_violated)`."""
        t = float(t)
        self.evict(t)
        new_imp, updated_imp, _ = self.tracker.update(t, p)
        if new_imp is not None and t <= new_imp.t_onset + self.horizon_s:
            if self.max_capacity is not None and len(self._buf) == self.max_capacity:
                dropped = self._buf.popleft()
                if self._max_dq and self._max_dq[0] is dropped:
                    self._max_dq.popleft()
            self._append_impulse(new_imp)
        elif updated_imp is not None:
            # Refresh monotonic max-queue if an in-window active impulse grew its peak weight
            if any(x.seq_id == updated_imp.seq_id for x in self._buf):
                self._max_dq.clear()
                for e in self._buf:
                    while self._max_dq and self._max_dq[-1].weight <= e.weight:
                        self._max_dq.pop()
                    self._max_dq.append(e)
        w_n = self.order_statistic(t=None, n=self.min_count)
        return w_n, (len(self._buf) >= self.min_count and w_n >= self.tracker.theta_hi)


class _BankARuleMachine:
    """Per-rule deterministic operator machine driven by shared Bank-A atom probabilities."""

    def __init__(
        self,
        rule: Mapping[str, Any],
        *,
        theta_hi: float = 0.55,
        theta_lo: float = 0.30,
        refrac_s: float = 1.0,
        confirm_k: int = 1,
    ):
        self.rule = dict(rule)
        self.rtype = self.rule["type"]
        self.theta_hi = float(theta_hi)
        self.theta_lo = float(theta_lo)
        self.refrac_s = float(refrac_s)
        self.confirm_k = int(confirm_k)
        if self.rtype == "now":
            self.tracker_x = DebouncedImpulseTracker(theta_hi, theta_lo, refrac_s=0.0, confirm_k=confirm_k)
            self.ring = None
        elif self.rtype == "count_in_window":
            self.ring = DeterministicRingBuffer(
                horizon_s=float(self.rule["T"]),
                min_count=int(self.rule["N"]),
                theta_hi=theta_hi,
                theta_lo=theta_lo,
                refrac_s=refrac_s,
                confirm_k=confirm_k,
            )
        elif self.rtype == "b_without_a":
            self.ring_a = DeterministicRingBuffer(
                horizon_s=float(self.rule["T"]),
                min_count=1,
                theta_hi=theta_hi,
                theta_lo=theta_lo,
                refrac_s=refrac_s,
                confirm_k=confirm_k,
            )
            self.tracker_b = DebouncedImpulseTracker(theta_hi, theta_lo, refrac_s=refrac_s, confirm_k=confirm_k)
            self._unauth_b_weight: float = 0.0
            self._b_unauthorized: bool = False
        elif self.rtype == "a_not_followed":
            self.T = float(self.rule["T"])
            self.tracker_a = DebouncedImpulseTracker(theta_hi, theta_lo, refrac_s=refrac_s, confirm_k=confirm_k)
            self.tracker_b = DebouncedImpulseTracker(theta_hi, theta_lo, refrac_s=refrac_s, confirm_k=confirm_k)
            self._pending_a: Optional[Impulse] = None
        else:
            raise ValueError(f"Unsupported Bank-A rule type: {self.rtype!r}")

    def reset(self) -> None:
        if self.rtype == "now":
            self.tracker_x.reset()
        elif self.rtype == "count_in_window":
            self.ring.reset()
        elif self.rtype == "b_without_a":
            self.ring_a.reset()
            self.tracker_b.reset()
            self._unauth_b_weight = 0.0
            self._b_unauthorized = False
        elif self.rtype == "a_not_followed":
            self.tracker_a.reset()
            self.tracker_b.reset()
            self._pending_a = None

    def step(self, t: float, atom_probs: Mapping[str, float]) -> Tuple[float, bool]:
        t = float(t)
        if self.rtype == "now":
            px = float(atom_probs[self.rule["X"]])
            _, _, active = self.tracker_x.update(t, px)
            return px, active

        if self.rtype == "count_in_window":
            px = float(atom_probs[self.rule["X"]])
            return self.ring.step(t, px)

        if self.rtype == "b_without_a":
            pa = float(atom_probs[self.rule["A"]])
            pb = float(atom_probs[self.rule["B"]])
            w_a, has_a = self.ring_a.step(t, pa)
            new_b, upd_b, b_active = self.tracker_b.update(t, pb)
            if new_b is not None:
                # B starts now: check whether A occurred in [t_B_onset - T, t_B_onset]
                a_at_onset = self.ring_a.order_statistic(t=new_b.t_onset, n=1)
                self._b_unauthorized = a_at_onset < self.theta_hi
                self._unauth_b_weight = new_b.weight * (0.0 if has_a else (1.0 - a_at_onset)) if self._b_unauthorized else 0.0
            elif b_active and self._b_unauthorized:
                if has_a and new_b is None:
                    pass
                if upd_b is not None:
                    self._unauth_b_weight = max(self._unauth_b_weight, upd_b.weight)
            elif not b_active:
                self._b_unauthorized = False
                self._unauth_b_weight = 0.0
            if self._b_unauthorized and b_active:
                return float(max(pb, self._unauth_b_weight)), True
            # Smooth sub-threshold order-statistic readout when below onset threshold
            return float(pb * (1.0 - w_a)) if pb < self.theta_hi and not has_a else 0.0, False

        if self.rtype == "a_not_followed":
            pa = float(atom_probs[self.rule["A"]])
            pb = float(atom_probs[self.rule["B"]])
            new_a, upd_a, _ = self.tracker_a.update(t, pa)
            new_b, _, b_active = self.tracker_b.update(t, pb)
            if new_a is not None:
                # Matches rules.py: a new A start resets the timer to the latest A onset
                self._pending_a = Impulse(
                    t_onset=new_a.t_onset, weight=new_a.weight, t_peak=new_a.t_peak, seq_id=new_a.seq_id
                )
            elif upd_a is not None and self._pending_a is not None and self._pending_a.seq_id == upd_a.seq_id:
                self._pending_a.weight = max(self._pending_a.weight, upd_a.weight)
            # Any B onset strictly after pending A's onset cancels / resolves the obligation immediately
            if self._pending_a is not None and (
                (new_b is not None and new_b.t_onset > self._pending_a.t_onset)
                or (b_active and self.tracker_b.last_onset_t > self._pending_a.t_onset)
            ):
                self._pending_a = None
            if self._pending_a is None:
                return 0.0, False
            if t >= self._pending_a.t_onset + self.T - 1e-9:
                return float(self._pending_a.weight), True
            return 0.0, False

        raise AssertionError("unreachable")


@dataclass(frozen=True)
class CarrierRoutePlan:
    """Engine carrier layout descriptor compatible with `glance_stream.engine.hybrid.CarrierRoutes`.

    Packs `[frame_rows | bank_s_prompts | bank_a_atom_prompts | box_prompts]` into one forward
    with zero multi-step autoregressive `decode_requests`.
    """
    frame_rows: int
    blocks: Tuple[Tuple[int, int], ...]
    shapes: Tuple[Tuple[str, bool, bool], ...]
    row_slices: Mapping[str, slice]
    decode_requests: Tuple[Any, ...] = ()


class OperatorRouter:
    """Grammar router decoupling Bank-S (persistent state) and Bank-A (atomic impulse + ring buffer).

    Supports:
      - Reference `Stream` execution via `heads.set_lora` (`evaluate_swap`) or single-pass
        per-slice `heads.routed_lora` (`evaluate_routed`), coexisting with `box_lora` with
        zero bitwise cross-interference;
      - Static/Hybrid engine execution via `register_engine_banks` + `build_carrier_plan`
        (`CarrierRoutes`), completely eliminating 10-12 step autoregressive text decoding.
    """

    def __init__(
        self,
        rules: Sequence[Mapping[str, Any] | Any],
        *,
        theta_hi: float = 0.55,
        theta_lo: float = 0.30,
        refrac_s: float = 1.0,
        confirm_k: int = 1,
        default_bank: str = BANK_S,
    ):
        if not rules:
            raise ValueError("OperatorRouter requires at least one rule")
        self.raw_rules = list(rules)
        self.rules = [_rule_dict(r) for r in rules]
        self.theta_hi = float(theta_hi)
        self.theta_lo = float(theta_lo)
        self.refrac_s = float(refrac_s)
        self.confirm_k = int(confirm_k)
        self.default_bank = default_bank

        self.rule_banks: List[str] = [classify_rule_bank(r, default_bank=default_bank) for r in self.rules]
        self.bank_s_indices: List[int] = [i for i, b in enumerate(self.rule_banks) if b == BANK_S]
        self.bank_a_indices: List[int] = [i for i, b in enumerate(self.rule_banks) if b == BANK_A]

        self.bank_s_questions: List[str] = [_state_question(self.rules[i]) for i in self.bank_s_questions_idx()]
        # Deduplicate atomic 'now' queries across all Bank-A rules
        atoms: List[str] = []
        seen_atoms = set()
        for idx in self.bank_a_indices:
            r = self.rules[idx]
            for k in RULE_ATOM_KEYS[r["type"]]:
                atom = r[k]
                if atom not in seen_atoms:
                    seen_atoms.add(atom)
                    atoms.append(atom)
        self.atoms: List[str] = atoms
        self.bank_a_questions: List[str] = [_atom_question(a) for a in self.atoms]

        self.machines: Dict[int, _BankARuleMachine] = {
            idx: _BankARuleMachine(
                self.rules[idx],
                theta_hi=theta_hi,
                theta_lo=theta_lo,
                refrac_s=refrac_s,
                confirm_k=confirm_k,
            )
            for idx in self.bank_a_indices
        }

    def bank_s_questions_idx(self) -> List[int]:
        return self.bank_s_indices

    def reset(self) -> None:
        for m in self.machines.values():
            m.reset()

    def combine_scores(
        self,
        t: float,
        bank_s_probs: Sequence[float] | np.ndarray,
        bank_a_atom_probs: Sequence[float] | np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Combine raw `Bank-S` probabilities and `Bank-A` atom probabilities at timestamp `t`
        into full rule-ordered `(scores, active_flags)` arrays of length `len(self.rules)`."""
        if len(bank_s_probs) != len(self.bank_s_indices):
            raise ValueError(f"Expected {len(self.bank_s_indices)} Bank-S scores, got {len(bank_s_probs)}")
        if len(bank_a_atom_probs) != len(self.atoms):
            raise ValueError(f"Expected {len(self.atoms)} Bank-A atom scores, got {len(bank_a_atom_probs)}")

        scores = np.zeros(len(self.rules), dtype=np.float32)
        active = np.zeros(len(self.rules), dtype=bool)

        for j, rule_idx in enumerate(self.bank_s_indices):
            ps = float(bank_s_probs[j])
            scores[rule_idx] = ps
            thr = float(self.rules[rule_idx].get("threshold", 0.5))
            active[rule_idx] = ps >= thr

        atom_map = {atom: float(bank_a_atom_probs[j]) for j, atom in enumerate(self.atoms)}
        for rule_idx in self.bank_a_indices:
            sc, on = self.machines[rule_idx].step(float(t), atom_map)
            scores[rule_idx] = sc
            active[rule_idx] = on

        return scores, active

    @torch.no_grad()
    def evaluate_swap(
        self,
        st: Any,
        t: float,
        *,
        mods: Optional[Sequence[heads.LoRALinear]] = None,
        bank_s_params: Optional[Sequence[torch.Tensor]] = None,
        bank_a_params: Optional[Sequence[torch.Tensor]] = None,
        box_params: Optional[Sequence[torch.Tensor]] = None,
        box_head: Optional[Any] = None,
        box_qids: Optional[Sequence[Sequence[int]]] = None,
        yn_ids: Optional[Tuple[Sequence[int], Sequence[int]]] = None,
    ) -> Dict[str, Any]:
        """Evaluate Bank-S, Bank-A (+ ring buffers), and optional BoxReadout on a shared `Stream`
        via zero-copy `heads.set_lora` pointer swaps without touching the stream state."""
        mods = list(mods) if mods is not None else heads.lora_modules(st.lm)
        yn = yn_ids or yes_no_ids(st.tok)
        saved_ab = [(m.A, m.B) for m in mods]
        saved_on = heads.LORA["on"]
        saved_routes = heads.LORA.get("routes")
        heads.LORA["routes"] = None
        try:
            if self.bank_s_questions:
                if bank_s_params is not None:
                    heads.set_lora(mods, bank_s_params)
                    heads.LORA["on"] = True
                else:
                    heads.LORA["on"] = False
                ps = p_yes(st.ask(self.bank_s_questions)["logits"], *yn).float().cpu().numpy()
            else:
                ps = np.zeros(0, dtype=np.float32)

            if self.bank_a_questions:
                if bank_a_params is not None:
                    heads.set_lora(mods, bank_a_params)
                    heads.LORA["on"] = True
                else:
                    heads.LORA["on"] = False
                pa = p_yes(st.ask(self.bank_a_questions)["logits"], *yn).float().cpu().numpy()
            else:
                pa = np.zeros(0, dtype=np.float32)

            boxes = None
            if box_head is not None and box_qids:
                if box_params is not None:
                    heads.set_lora(mods, box_params)
                    heads.LORA["on"] = True
                else:
                    heads.LORA["on"] = False
                boxes = box_head(st, list(box_qids))
        finally:
            for m, (a_param, b_param) in zip(mods, saved_ab):
                m.A, m.B = a_param, b_param
            heads.LORA["on"] = saved_on
            heads.LORA["routes"] = saved_routes

        scores, active = self.combine_scores(t, ps, pa)
        return dict(
            scores=scores,
            active=active,
            bank_s_probs=ps,
            bank_a_atom_probs=pa,
            boxes=boxes,
            decode_requests=(),
        )

    @torch.no_grad()
    def evaluate_routed(
        self,
        st: Any,
        t: float,
        *,
        mods: Optional[Sequence[heads.LoRALinear]] = None,
        bank_s_params: Optional[Sequence[torch.Tensor]] = None,
        bank_a_params: Optional[Sequence[torch.Tensor]] = None,
        box_params: Optional[Sequence[torch.Tensor]] = None,
        box_head: Optional[Any] = None,
        box_qids: Optional[Sequence[Sequence[int]]] = None,
        yn_ids: Optional[Tuple[Sequence[int], Sequence[int]]] = None,
    ) -> Dict[str, Any]:
        """Evaluate Bank-S and Bank-A in a SINGLE batched LM forward using slice-routed LoRA
        (`heads.routed_lora`), plus optional `box_lora` readout, with zero cross-bank interference."""
        mods = list(mods) if mods is not None else heads.lora_modules(st.lm)
        yn = yn_ids or yes_no_ids(st.tok)
        ns = len(self.bank_s_questions)
        na = len(self.bank_a_questions)

        if ns + na > 0:
            all_qs = self.bank_s_questions + self.bank_a_questions
            routes = []
            if ns > 0 and bank_s_params is not None:
                routes.append((slice(0, ns), heads.pack_lora_bank(mods, bank_s_params)))
            if na > 0 and bank_a_params is not None:
                routes.append((slice(ns, ns + na), heads.pack_lora_bank(mods, bank_a_params)))
            with heads.routed_lora(routes):
                logits = st.ask(all_qs)["logits"]
            probs = p_yes(logits, *yn).float().cpu().numpy()
            ps, pa = probs[:ns], probs[ns : ns + na]
        else:
            ps = np.zeros(0, dtype=np.float32)
            pa = np.zeros(0, dtype=np.float32)

        boxes = None
        if box_head is not None and box_qids:
            nb = len(box_qids)
            box_routes = [(slice(0, nb), heads.pack_lora_bank(mods, box_params))] if box_params is not None else []
            with heads.routed_lora(box_routes):
                boxes = box_head(st, list(box_qids))

        scores, active = self.combine_scores(t, ps, pa)
        return dict(
            scores=scores,
            active=active,
            bank_s_probs=ps,
            bank_a_atom_probs=pa,
            boxes=boxes,
            decode_requests=(),
        )

    def register_engine_banks(
        self,
        st: Any,
        *,
        bank_s_params: Optional[Sequence[torch.Tensor]] = None,
        bank_a_params: Optional[Sequence[torch.Tensor]] = None,
        box_params: Optional[Sequence[torch.Tensor]] = None,
        scale: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Register Bank-S, Bank-A, and Box adapters on a `StaticStream` engine instance."""
        handles: Dict[str, Any] = {}
        if bank_s_params is not None:
            handles[BANK_S] = st.register_bank(BANK_S, bank_s_params, scale=scale)
        if bank_a_params is not None:
            handles[BANK_A] = st.register_bank(BANK_A, bank_a_params, scale=scale)
        if box_params is not None:
            handles[BANK_BOX] = st.register_bank(BANK_BOX, box_params, scale=scale)
        return handles

    def build_carrier_plan(
        self,
        frame_rows: int,
        *,
        bank_s_stride: int = 32,
        bank_a_stride: int = 24,
        box_qids: Sequence[Sequence[int]] = (),
        box_stride: int = 32,
        bank_handles: Optional[Mapping[str, Any]] = None,
    ) -> CarrierRoutePlan:
        """Construct non-overlapping carrier region slices `(blocks, shapes, row_slices)` directly
        compatible with `CarrierRoutes(decoder, frame_rows, blocks, shapes, weights, 0, device)`.

        Notice `decode_requests` is always `()` because `DeterministicRingBuffer` replaces
        multi-step autoregressive time/count decoding with single-token impulses + physical timestamps.
        """
        handles = bank_handles or {}
        blocks: List[Tuple[int, int]] = []
        shapes: List[Tuple[Any, bool, bool]] = []
        slices: Dict[str, slice] = {"frame": slice(0, int(frame_rows))}
        offset = int(frame_rows)

        if self.bank_s_questions:
            n_s = len(self.bank_s_questions)
            blocks.append((n_s, int(bank_s_stride)))
            shapes.append((handles.get(BANK_S, BANK_S), False, False))
            end = offset + n_s * int(bank_s_stride)
            slices[BANK_S] = slice(offset, end)
            offset = end

        if self.bank_a_questions:
            n_a = len(self.bank_a_questions)
            blocks.append((n_a, int(bank_a_stride)))
            shapes.append((handles.get(BANK_A, BANK_A), False, False))
            end = offset + n_a * int(bank_a_stride)
            slices[BANK_A] = slice(offset, end)
            offset = end

        if box_qids:
            n_b = len(box_qids)
            blocks.append((n_b, int(box_stride)))
            shapes.append((handles.get(BANK_BOX, BANK_BOX), False, False))
            end = offset + n_b * int(box_stride)
            slices[BANK_BOX] = slice(offset, end)
            offset = end

        return CarrierRoutePlan(
            frame_rows=int(frame_rows),
            blocks=tuple(blocks),
            shapes=tuple(shapes),
            row_slices=slices,
            decode_requests=(),
        )
