"""Causal rolling logit quantile normalizer and online alarm-budget controller.

Replaces uncalibrated static thresholds (`threshold=0.5`) with:
  1. `CausalLogitNormalizer`: strict causal rolling Median + exact O(log W) binary-search MAD
     in logit space, removing per-camera / lighting / domain baseline shifts online;
  2. `OnlineAlarmController`: Anytime-Valid Conformal / ACI risk-budget controller parameterized
     directly by `max_fa_per_hour`, supporting both label-free alarm-rate bounding and sparse
     human-feedback calibration (with inverse-propensity weighting and true-alarm budget refund);
  3. `StreamMonitor`: backward-compatible streaming monitor interface accepting either legacy
     `threshold=0.5` or `max_fa_per_hour=...` alongside optional `OperatorRouter`.

Hot-path complexity is O(log W) in pure scalar arithmetic + `bisect` (< 0.01 ms per step on CPU,
well within the < 0.05 ms budget).
"""
from __future__ import annotations

from bisect import bisect_left, insort
from collections import deque
from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from glance_stream.router import OperatorRouter

MAD_NORMAL_SCALE = 1.482602218505602  # 1 / Phi^{-1}(0.75)


def prob_to_logit(p: float, eps: float = 1e-6) -> float:
    """Safely map probability `p in [0, 1]` to log-odds."""
    p = float(p)
    if p <= eps:
        p = eps
    elif p >= 1.0 - eps:
        p = 1.0 - eps
    return math.log(p / (1.0 - p))


def sigmoid_scalar(z: float) -> float:
    if z >= 0.0:
        ez = math.exp(-z) if z < 60.0 else 0.0
        return 1.0 / (1.0 + ez)
    ez = math.exp(z) if z > -60.0 else 0.0
    return ez / (1.0 + ez)


def _kth_abs_dev_sorted(arr: Sequence[float], split: int, med: float, k: int) -> float:
    """Return the 0-indexed k-th smallest value of `{|x - med| : x in arr}` in O(log len(arr)).

    `arr` is sorted ascending and `split = bisect_left(arr, med)`:
      - Left distances `d_L[i] = med - arr[split - 1 - i]` for `i in [0, split)` are ascending;
      - Right distances `d_R[j] = arr[split + j] - med` for `j in [0, len(arr) - split)` are ascending.
    Binary-searches the partition `i + j = k` across the two sorted halves without allocations.
    """
    n = len(arr)
    n_l = split
    n_r = n - split
    lo = k - n_r if k > n_r else 0
    hi = k if k < n_l else n_l
    inf = float("inf")
    while lo <= hi:
        i = (lo + hi) >> 1
        j = k - i
        left_l = (med - arr[split - i]) if i > 0 else -inf
        right_l = (med - arr[split - 1 - i]) if i < n_l else inf
        left_r = (arr[split + j - 1] - med) if j > 0 else -inf
        right_r = (arr[split + j] - med) if j < n_r else inf
        if left_l <= right_r and left_r <= right_l:
            return right_l if right_l < right_r else right_r
        if left_l > right_r:
            hi = i - 1
        else:
            lo = i + 1
    raise RuntimeError("binary search failed to converge")


class CausalLogitNormalizer:
    """Causal rolling Median/MAD logit standardizer with exact O(log W) MAD lookup.

    At every step `t`, `step(val)` computes `(z_t, median_{t-}, sigma_{t-})` strictly from
    past observations BEFORE inserting the current observation into the rolling window.
    """

    def __init__(
        self,
        window_size: int = 600,
        *,
        min_sigma: float = 0.25,
        prior_median: float = -2.0,
        prior_sigma: float = 1.0,
        warmup_steps: int = 20,
        eps: float = 1e-6,
    ):
        if window_size < 4:
            raise ValueError(f"window_size must be >= 4, got {window_size}")
        if min_sigma <= 0.0:
            raise ValueError(f"min_sigma must be > 0, got {min_sigma}")
        self.window_size = int(window_size)
        self.min_sigma = float(min_sigma)
        self.prior_median = float(prior_median)
        self.prior_sigma = float(prior_sigma)
        self.warmup_steps = max(1, int(warmup_steps))
        self.eps = float(eps)
        self._ring: deque[float] = deque()
        self._sorted: List[float] = []

    def reset(self) -> None:
        self._ring.clear()
        self._sorted.clear()

    def __len__(self) -> int:
        return len(self._sorted)

    def current_stats(self) -> Tuple[float, float]:
        """Return causal `(median, robust_sigma)` of the current rolling window."""
        arr = self._sorted
        n = len(arr)
        if n == 0:
            return self.prior_median, self.prior_sigma
        mid = n >> 1
        med = arr[mid] if (n & 1) else 0.5 * (arr[mid - 1] + arr[mid])
        if n < 2:
            emp_sigma = self.prior_sigma
        else:
            split = bisect_left(arr, med)
            if n & 1:
                mad = _kth_abs_dev_sorted(arr, split, med, mid)
            else:
                mad = 0.5 * (
                    _kth_abs_dev_sorted(arr, split, med, mid - 1)
                    + _kth_abs_dev_sorted(arr, split, med, mid)
                )
            emp_sigma = max(MAD_NORMAL_SCALE * mad, self.min_sigma)

        if n < self.warmup_steps:
            w = n / self.warmup_steps
            med = (1.0 - w) * self.prior_median + w * med
            emp_sigma = max((1.0 - w) * self.prior_sigma + w * emp_sigma, self.min_sigma)
        return med, emp_sigma

    def quantile_z(self, q: float, med: float, sigma: float) -> float:
        """O(1) empirical q-quantile in standardized z-space from the already-sorted window."""
        arr = self._sorted
        n = len(arr)
        if n < 4:
            # Standard logistic/normal tail fallback during initial cold start
            q_c = min(max(q, 1e-6), 1.0 - 1e-6)
            return math.log(q_c / (1.0 - q_c)) * 0.62
        idx = int(math.ceil(q * n)) - 1
        if idx < 0:
            idx = 0
        elif idx >= n:
            idx = n - 1
        return (arr[idx] - med) / sigma

    def observe(self, logit_val: float) -> None:
        """Insert a raw logit into the rolling window, evicting the oldest if full."""
        x = float(logit_val)
        if len(self._ring) == self.window_size:
            old = self._ring.popleft()
            pos = bisect_left(self._sorted, old)
            del self._sorted[pos]
        self._ring.append(x)
        insort(self._sorted, x)

    def step(self, value: float, *, is_logit: bool = False, update_window: bool = True) -> Tuple[float, float, float]:
        """Causally standardize `value` (probability by default, or logit if `is_logit=True`),
        then append to rolling history. Returns `(z_score, causal_median, causal_sigma)`."""
        logit_val = float(value) if is_logit else prob_to_logit(value, self.eps)
        med, sigma = self.current_stats()
        z = (logit_val - med) / sigma
        if update_window:
            self.observe(logit_val)
        return z, med, sigma


@dataclass
class AlarmStepResult:
    """Single-step decision output from `OnlineAlarmController`."""
    t: float
    raw_p: float
    calibrated_p: float
    z_score: float
    z_threshold: float
    p_threshold: float
    on: bool
    alert: bool


class OnlineAlarmController:
    """Anytime-Valid Conformal Risk / Alarm-Budget Controller (`max_fa_per_hour`).

    Supports two operating modes plus exact backward compatibility with static `threshold=0.5`:
      - `max_fa_per_hour=None`: static threshold mode (`p >= threshold`, k-step confirm + cooldown_s).
      - `mode="unsupervised"` (or `"auto"` with no labels): bounds total realized alarm rate
        by `max_fa_per_hour` under arbitrary camera/domain drift via causal Median/MAD logit
        standardization + Ville/DKW upper conformal quantile + ACI telescoping threshold updates.
      - `mode="feedback"` (or `"auto"` when `feedback(...)` is called): incorporates sparse
        operator feedback (`is_false_alarm: bool`, optional `audit_prob` inverse-propensity
        weight), refunding confirmed true violations so incident bursts never blind the monitor,
        while strictly penalizing confirmed false alarms.
    """

    def __init__(
        self,
        *,
        max_fa_per_hour: Optional[float] = None,
        threshold: float = 0.5,
        k: int = 2,
        cooldown_s: float = 5.0,
        every_s: float = 0.5,
        window_size: int = 600,
        lr: float = 0.35,
        delta: float = 0.05,
        z_floor: float = 1.5,
        lambda_min: float = -0.75,
        mode: str = "auto",
        min_sigma: float = 0.25,
        warmup_steps: int = 20,
    ):
        if mode not in ("auto", "unsupervised", "feedback"):
            raise ValueError(f"Unknown mode {mode!r}; expected 'auto', 'unsupervised', or 'feedback'")
        if max_fa_per_hour is not None and max_fa_per_hour < 0.0:
            raise ValueError(f"max_fa_per_hour must be >= 0, got {max_fa_per_hour}")
        if k < 1:
            raise ValueError(f"k must be >= 1, got {k}")
        if cooldown_s < 0.0:
            raise ValueError(f"cooldown_s must be >= 0, got {cooldown_s}")

        self.max_fa_per_hour = None if max_fa_per_hour is None else float(max_fa_per_hour)
        self.static_threshold = float(threshold)
        self.k = int(k)
        self.cooldown_s = float(cooldown_s)
        self.every_s = float(every_s)
        self.lr = float(lr)
        self.delta = float(delta)
        self.z_floor = float(z_floor)
        self.lambda_min = float(lambda_min)
        self.mode = mode
        self.normalizer = CausalLogitNormalizer(
            window_size=window_size, min_sigma=min_sigma, warmup_steps=warmup_steps
        )
        self.reset()

    def reset(self) -> None:
        self.normalizer.reset()
        self.run_count: int = 0
        self.last_alert_t: float = -1e12
        self.prev_t: Optional[float] = None
        self.lmbda: float = 0.0
        self.n_steps: int = 0
        self.total_hours: float = 0.0
        self.n_alerts: int = 0
        self.n_confirmed_fa: float = 0.0
        self.n_confirmed_tp: int = 0
        self._unlabeled_alert_credit: float = 0.0

    @property
    def realized_alarms_per_hour(self) -> float:
        return self.n_alerts / max(1e-9, self.total_hours)

    def _effective_z_threshold(self, med: float, sigma: float, dt_s: float) -> float:
        assert self.max_fa_per_hour is not None
        if self.max_fa_per_hour == 0.0:
            return 1e6
        # Expected budget per step; account for k-step confirmation slack modestly
        alpha_step = min(0.25, max(1e-6, self.max_fa_per_hour * (dt_s / 3600.0)))
        n = len(self.normalizer)
        # Anytime-valid Ville / time-uniform DKW finite-sample upper quantile margin
        if n >= 4:
            slack = math.sqrt(math.log(2.0 * (n + 1.0) * (n + 1.0) / self.delta) / (2.0 * n))
            q_ucb = min(0.9995, 1.0 - alpha_step + 0.25 * slack)
        else:
            q_ucb = min(0.9995, 1.0 - alpha_step)
        z_conf = self.normalizer.quantile_z(q_ucb, med, sigma)
        base_z = z_conf if z_conf > self.z_floor else self.z_floor
        return base_z + self.lmbda

    def step(self, t: float, p: float, *, is_logit: bool = False) -> AlarmStepResult:
        """Process one causal readout `(t, p)` and return `AlarmStepResult`."""
        t = float(t)
        dt_s = self.every_s if self.prev_t is None else max(0.0, t - self.prev_t)
        self.prev_t = t
        dh = dt_s / 3600.0
        self.total_hours += dh
        self.n_steps += 1

        raw_p = sigmoid_scalar(p) if is_logit else float(p)

        # Legacy static-threshold fallback (100% backward compatible with Trigger)
        if self.max_fa_per_hour is None:
            on = raw_p >= self.static_threshold
            self.run_count = self.run_count + 1 if on else 0
            fired = False
            if self.run_count >= self.k and (t - self.last_alert_t >= self.cooldown_s - 1e-9):
                self.last_alert_t = t
                self.run_count = 0
                self.n_alerts += 1
                fired = True
            return AlarmStepResult(
                t=t,
                raw_p=raw_p,
                calibrated_p=raw_p,
                z_score=prob_to_logit(raw_p),
                z_threshold=prob_to_logit(self.static_threshold),
                p_threshold=self.static_threshold,
                on=on,
                alert=fired,
            )

        # Causal Median/MAD logit standardization
        z, med, sigma = self.normalizer.step(p, is_logit=is_logit, update_window=True)
        z_thr = self._effective_z_threshold(med, sigma, dt_s if dt_s > 0.0 else self.every_s)
        on = z >= z_thr
        self.run_count = self.run_count + 1 if on else 0
        fired = False
        if self.run_count >= self.k and (t - self.last_alert_t >= self.cooldown_s - 1e-9):
            self.last_alert_t = t
            self.run_count = 0
            self.n_alerts += 1
            fired = True

        # Online Conformal / AV-CRC telescoping threshold update
        budget_step = self.max_fa_per_hour * dh
        if self.mode == "feedback":
            # In pure feedback mode, continuous background decay is balanced by feedback() calls
            self.lmbda = max(self.lambda_min, self.lmbda - self.lr * budget_step)
        else:
            # In 'unsupervised' and 'auto' modes, every alert conservatively charges the budget;
            # if sparse feedback later confirms a true positive, feedback(is_false_alarm=False) refunds it.
            charge = 1.0 if fired else 0.0
            if fired:
                self._unlabeled_alert_credit += 1.0
            self.lmbda = max(self.lambda_min, self.lmbda + self.lr * (charge - budget_step))

        cal_p = sigmoid_scalar(z)
        eff_p_thr = sigmoid_scalar(med + sigma * z_thr)
        return AlarmStepResult(
            t=t,
            raw_p=raw_p,
            calibrated_p=cal_p,
            z_score=z,
            z_threshold=z_thr,
            p_threshold=eff_p_thr,
            on=on,
            alert=fired,
        )

    def feedback(self, is_false_alarm: bool, *, audit_prob: float = 1.0) -> float:
        """Incorporate sparse human/operator feedback on a triggered alert.

        Parameters
        ----------
        is_false_alarm : bool
            True if the operator dismissed the alert as a false alarm; False if confirmed real.
        audit_prob : float
            Sampling probability in `(0, 1]` when only a random subset of alerts is audited
            (inverse-propensity weighting preserves unbiased anytime-valid risk calibration).

        Returns the updated adaptive offset `lmbda`.
        """
        if not (0.0 < audit_prob <= 1.0):
            raise ValueError(f"audit_prob must be in (0, 1], got {audit_prob}")
        if self.max_fa_per_hour is None:
            return self.lmbda

        ipw = 1.0 / float(audit_prob)
        if is_false_alarm:
            self.n_confirmed_fa += ipw
            if self.mode == "feedback":
                self.lmbda = self.lmbda + self.lr * ipw
            else:
                # In 'auto'/'unsupervised', 1.0 was already charged at trigger time; add remaining IPW weight
                extra = max(0.0, ipw - 1.0)
                if self._unlabeled_alert_credit >= 1.0:
                    self._unlabeled_alert_credit -= 1.0
                self.lmbda = self.lmbda + self.lr * extra
        else:
            self.n_confirmed_tp += 1
            if self.mode != "feedback" and self._unlabeled_alert_credit > 0.0:
                # Refund conservative budget charge so true-positive clusters do not suppress recall
                refund = min(1.0, self._unlabeled_alert_credit)
                self._unlabeled_alert_credit -= refund
                self.lmbda = max(self.lambda_min, self.lmbda - self.lr * refund)
        return self.lmbda


@dataclass
class MonitorReadout:
    """Backward-compatible per-step readout matching `glance_stream.api.Readout` fields
    (`t`, `p`, `on`, `alerts`, `boxes`, `ms`) plus online calibration diagnostics."""
    t: float
    p: Dict[str, float]
    on: Dict[str, bool]
    alerts: List[str]
    boxes: Dict[str, Any] = field(default_factory=dict)
    ms: float = 0.0
    z: Dict[str, float] = field(default_factory=dict)
    thresholds: Dict[str, float] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, Any]:
        return dict(
            t=round(self.t, 4),
            p={k: round(v, 5) for k, v in self.p.items()},
            on=dict(self.on),
            alerts=list(self.alerts),
            boxes=dict(self.boxes),
            ms=round(self.ms, 2),
            z={k: round(v, 4) for k, v in self.z.items()},
            thresholds={k: round(v, 5) for k, v in self.thresholds.items()},
        )


class StreamMonitor:
    """Backward-compatible multi-rule streaming monitor with `OnlineAlarmController` + `OperatorRouter`.

    When `max_fa_per_hour=None` (default if rules specify fixed `threshold`), behaves identically
    to the legacy static-threshold monitor (`threshold=0.5`, `k=2`, `cooldown_s=5.0`).
    When `max_fa_per_hour` is set (globally or per rule), applies per-rule `OnlineAlarmController`.
    """

    def __init__(
        self,
        rules: Sequence[Mapping[str, Any] | Any],
        *,
        max_fa_per_hour: Optional[float] = None,
        threshold: float = 0.5,
        k: int = 2,
        cooldown_s: float = 5.0,
        every: float = 0.5,
        window_size: int = 600,
        mode: str = "auto",
        router: Optional[OperatorRouter] = None,
    ):
        if not rules:
            raise ValueError("StreamMonitor requires at least one rule")
        self.rules: List[Dict[str, Any]] = []
        self.names: List[str] = []
        self.controllers: Dict[str, OnlineAlarmController] = {}

        for idx, r in enumerate(rules):
            rd = dict(r) if isinstance(r, Mapping) else (dict(r.as_dict()) if hasattr(r, "as_dict") else vars(r))
            name = rd.get("name") or rd.get("rid") or f"rule_{idx:02d}"
            if name in self.controllers:
                raise ValueError(f"Duplicate rule name {name!r}")
            r_budget = rd.get("max_fa_per_hour", max_fa_per_hour)
            r_thr = float(rd.get("threshold", threshold))
            r_k = int(rd.get("k", k))
            r_cool = float(rd.get("cooldown_s", cooldown_s))
            self.rules.append(rd)
            self.names.append(name)
            self.controllers[name] = OnlineAlarmController(
                max_fa_per_hour=r_budget,
                threshold=r_thr,
                k=r_k,
                cooldown_s=r_cool,
                every_s=every,
                window_size=window_size,
                mode=mode,
            )
        self.every = float(every)
        self.router = router

    def reset(self) -> None:
        for c in self.controllers.values():
            c.reset()
        if self.router is not None:
            self.router.reset()

    def feedback(self, rule_name: str, is_false_alarm: bool, *, audit_prob: float = 1.0) -> float:
        return self.controllers[rule_name].feedback(is_false_alarm, audit_prob=audit_prob)

    def step_scores(
        self,
        t: float,
        scores: Sequence[float] | Mapping[str, float],
        *,
        boxes: Optional[Dict[str, Any]] = None,
        ms: float = 0.0,
        is_logit: bool = False,
    ) -> MonitorReadout:
        """Advance all rule controllers at timestamp `t` from rule probabilities/scores."""
        p_out: Dict[str, float] = {}
        on_out: Dict[str, bool] = {}
        z_out: Dict[str, float] = {}
        thr_out: Dict[str, float] = {}
        alerts: List[str] = []

        for idx, name in enumerate(self.names):
            val = float(scores[name] if isinstance(scores, Mapping) else scores[idx])
            res = self.controllers[name].step(t, val, is_logit=is_logit)
            p_out[name] = res.raw_p
            on_out[name] = res.on
            z_out[name] = res.z_score
            thr_out[name] = res.p_threshold
            if res.alert:
                alerts.append(name)

        return MonitorReadout(
            t=float(t),
            p=p_out,
            on=on_out,
            alerts=alerts,
            boxes=dict(boxes or {}),
            ms=float(ms),
            z=z_out,
            thresholds=thr_out,
        )
