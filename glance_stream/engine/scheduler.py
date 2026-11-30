"""Multi-stream staggered batch scheduler (`B >= 1`) with cross-stream bucket coalescing.

Avoids synchronized standing-query volleys and the 904-row GEMM tile cliff (`4 x 226` rows)
by assigning each stream `b in [0, B)` a staggered decision phase:
    phi_b = floor(period * b / B),   where period = 15 frames (0.5 s @ 30 fps).
"""
from collections import Counter, defaultdict
from dataclasses import dataclass, field
import math
import time
import torch

from glance_stream.engine.delta_pruner import DELTA_BUCKETS, DeltaPruner, PruneDecision


GEMM_CLIFF_LOW = 880
GEMM_CLIFF_HIGH = 928


def staggered_phases(num_streams: int, period_frames: int = 15, *, stagger: bool = True) -> tuple[int, ...]:
    """Compute decision phase offset `phi_b = floor(period * b / B)` for `b in [0, B)`."""
    if num_streams < 1 or period_frames < 1:
        raise ValueError("num_streams and period_frames must be >= 1")
    if not stagger:
        return (0,) * num_streams
    return tuple((period_frames * b) // num_streams for b in range(num_streams))


def estimate_carrier_rows(bucket: int, has_decision: bool, *,
                          decision_rows: int = 160, include_timestamp: bool = False) -> int:
    """Exact LM carrier row count for one stream under bucket `T in {0, 16, 64}`."""
    if bucket == 0:
        frame_rows = 0
    elif bucket in (16, 64):
        frame_rows = bucket + 2 + (5 if include_timestamp else 0)
    else:
        raise ValueError(f"unexpected bucket {bucket}")
    return frame_rows + (decision_rows if has_decision else 0)


@dataclass(frozen=True)
class CoalescedLaunch:
    bucket: int
    stream_ids: tuple[int, ...]
    decision_flags: tuple[bool, ...]
    selected_indices: torch.Tensor | None  # (len(stream_ids), bucket) for bucket in {16, 64}
    total_gemm_rows: int


@dataclass
class TickPlan:
    frame_idx: int
    timestamp_s: float
    decisions_due: tuple[bool, ...]
    stream_buckets: tuple[int, ...]
    clock_only_streams: tuple[int, ...]
    launches: tuple[CoalescedLaunch, ...]
    total_gemm_rows: int
    max_launch_rows: int


@dataclass
class SchedulerTelemetry:
    num_streams: int
    period_frames: int
    stagger: bool
    phases: tuple[int, ...]
    ticks: int = 0
    max_concurrent_decisions: int = 0
    max_tick_gemm_rows: int = 0
    max_launch_gemm_rows: int = 0
    cliff_904_hits: int = 0
    clock_only_skips: int = 0
    coalesced_launches: int = 0
    bucket_counts: Counter = field(default_factory=Counter)
    tick_rows_history: list[int] = field(default_factory=list)
    tick_latency_ms: list[float] = field(default_factory=list)
    queue_ms_history: list[float] = field(default_factory=list)

    def summary(self, fps: float = 30.0) -> dict:
        budget_ms = 1000.0 / fps
        rows = self.tick_rows_history or [0]
        lats = sorted(self.tick_latency_ms) if self.tick_latency_ms else [0.0]
        q_ms = self.queue_ms_history or [0.0]

        def pct(arr, q):
            idx = min(len(arr) - 1, max(0, int(math.ceil(q * len(arr)) - 1)))
            return float(arr[idx])

        return dict(
            num_streams=self.num_streams,
            period_frames=self.period_frames,
            stagger=self.stagger,
            phases=list(self.phases),
            ticks=self.ticks,
            max_concurrent_decisions=self.max_concurrent_decisions,
            mean_tick_gemm_rows=float(sum(rows) / len(rows)),
            max_tick_gemm_rows=self.max_tick_gemm_rows,
            max_launch_gemm_rows=self.max_launch_gemm_rows,
            cliff_904_hits=self.cliff_904_hits,
            clock_only_skips=self.clock_only_skips,
            coalesced_launches=self.coalesced_launches,
            bucket_histogram={str(k): int(self.bucket_counts.get(k, 0)) for k in DELTA_BUCKETS},
            p50_tick_ms=pct(lats, 0.50),
            p90_tick_ms=pct(lats, 0.90),
            p99_tick_ms=pct(lats, 0.99),
            mean_tick_ms=float(sum(lats) / len(lats)),
            max_queue_ms=float(max(q_ms)),
            max_queue_depth_frames=int(max(0, math.floor(max(q_ms) * fps / 1000.0))),
            realtime_sustainable=bool(
                (sum(lats) / len(lats)) <= budget_ms and (len(q_ms) < 4 or q_ms[-1] <= max(budget_ms * 2, q_ms[0] + budget_ms))
            ),
        )


class StaggeredStreamScheduler:
    """Multi-camera 30fps standing-query scheduler with staggered phases & bucket coalescing."""

    def __init__(
        self,
        num_streams: int,
        *,
        fps: float = 30.0,
        decision_period_frames: int = 15,
        stagger: bool = True,
        decision_rows_per_stream: int = 160,
        avoid_904_cliff: bool = True,
        pruner_kwargs: dict | None = None,
    ):
        if num_streams < 1:
            raise ValueError("num_streams must be >= 1")
        self.num_streams = int(num_streams)
        self.fps = float(fps)
        self.period_frames = int(decision_period_frames)
        self.stagger = bool(stagger)
        self.decision_rows = int(decision_rows_per_stream)
        self.avoid_904_cliff = bool(avoid_904_cliff)
        self.phases = staggered_phases(self.num_streams, self.period_frames, stagger=self.stagger)
        self.pruners = [DeltaPruner(**(pruner_kwargs or {})) for _ in range(self.num_streams)]
        self.telemetry = SchedulerTelemetry(
            num_streams=self.num_streams,
            period_frames=self.period_frames,
            stagger=self.stagger,
            phases=self.phases,
        )
        self._virtual_clock_ms = 0.0

    def reset(self):
        for p in self.pruners:
            p.reset()
        self.telemetry = SchedulerTelemetry(
            num_streams=self.num_streams,
            period_frames=self.period_frames,
            stagger=self.stagger,
            phases=self.phases,
        )
        self._virtual_clock_ms = 0.0

    def is_decision_due(self, stream_id: int, frame_idx: int) -> bool:
        return ((frame_idx - self.phases[stream_id]) % self.period_frames) == 0

    def _split_if_cliff(self, bucket: int, sids: list[int], dflags: list[bool],
                        sel_list: list[torch.Tensor]) -> list[CoalescedLaunch]:
        rows_per = [
            estimate_carrier_rows(bucket, df, decision_rows=self.decision_rows)
            for df in dflags
        ]
        total_rows = sum(rows_per)
        if not self.avoid_904_cliff or not (GEMM_CLIFF_LOW <= total_rows <= GEMM_CLIFF_HIGH) or len(sids) <= 1:
            sel = torch.cat(sel_list, dim=0) if sel_list and bucket > 0 else None
            return [CoalescedLaunch(bucket, tuple(sids), tuple(dflags), sel, total_rows)]

        # Split batch to avoid the [880, 928] pathological GEMM tile region while staying >= 275 rows
        mid = max(1, len(sids) - 1)
        left = self._split_if_cliff(bucket, sids[:mid], dflags[:mid], sel_list[:mid])
        right = self._split_if_cliff(bucket, sids[mid:], dflags[mid:], sel_list[mid:])
        return left + right

    def plan_tick(self, frame_idx: int, stream_patches: torch.Tensor | list[torch.Tensor]) -> TickPlan:
        """Route `B` streams through per-stream `DeltaPruner` and build coalesced bucket launches."""
        if isinstance(stream_patches, torch.Tensor):
            if stream_patches.size(0) != self.num_streams:
                raise ValueError(f"expected {self.num_streams} streams, got {stream_patches.size(0)}")
            per_stream_inputs = [stream_patches[b : b + 1] for b in range(self.num_streams)]
        else:
            if len(stream_patches) != self.num_streams:
                raise ValueError(f"expected {self.num_streams} streams, got {len(stream_patches)}")
            per_stream_inputs = list(stream_patches)

        decisions_due = tuple(self.is_decision_due(b, frame_idx) for b in range(self.num_streams))
        prune_out: list[PruneDecision] = [
            self.pruners[b].route(per_stream_inputs[b], batch_size=1)
            for b in range(self.num_streams)
        ]
        buckets = tuple(d.bucket for d in prune_out)

        clock_only = []
        grouped_ids = defaultdict(list)
        grouped_flags = defaultdict(list)
        grouped_sel = defaultdict(list)

        for b in range(self.num_streams):
            tb = buckets[b]
            due = decisions_due[b]
            if tb == 0 and not due:
                clock_only.append(b)
                continue
            grouped_ids[tb].append(b)
            grouped_flags[tb].append(due)
            if tb > 0:
                grouped_sel[tb].append(prune_out[b].selected_indices)

        launches: list[CoalescedLaunch] = []
        for tb in sorted(grouped_ids.keys()):
            launches.extend(
                self._split_if_cliff(tb, grouped_ids[tb], grouped_flags[tb], grouped_sel[tb])
            )

        total_rows = sum(l.total_gemm_rows for l in launches)
        max_launch = max((l.total_gemm_rows for l in launches), default=0)
        return TickPlan(
            frame_idx=frame_idx,
            timestamp_s=frame_idx / self.fps,
            decisions_due=decisions_due,
            stream_buckets=buckets,
            clock_only_streams=tuple(clock_only),
            launches=tuple(launches),
            total_gemm_rows=total_rows,
            max_launch_rows=max_launch,
        )

    def step_tick(self, frame_idx: int, stream_patches: torch.Tensor | list[torch.Tensor],
                  executor=None, *, simulated_service_ms: float | None = None) -> tuple[TickPlan, list]:
        """Plan and execute one 30fps multi-stream tick, recording pacing & queue telemetry."""
        t0 = time.perf_counter()
        plan = self.plan_tick(frame_idx, stream_patches)
        outputs = []
        if executor is not None:
            for launch in plan.launches:
                outputs.append(executor(launch, plan.timestamp_s))
        elapsed_ms = (
            float(simulated_service_ms)
            if simulated_service_ms is not None
            else (time.perf_counter() - t0) * 1000.0
        )

        # Paced 30fps arrival queue model: arrival_t = frame_idx * (1000 / fps)
        arrival_ms = frame_idx * (1000.0 / self.fps)
        start_ms = max(arrival_ms, self._virtual_clock_ms)
        queue_wait_ms = max(0.0, start_ms - arrival_ms)
        self._virtual_clock_ms = start_ms + elapsed_ms

        tel = self.telemetry
        tel.ticks += 1
        tel.max_concurrent_decisions = max(tel.max_concurrent_decisions, sum(plan.decisions_due))
        tel.max_tick_gemm_rows = max(tel.max_tick_gemm_rows, plan.total_gemm_rows)
        tel.max_launch_gemm_rows = max(tel.max_launch_gemm_rows, plan.max_launch_rows)
        tel.clock_only_skips += len(plan.clock_only_streams)
        tel.coalesced_launches += len(plan.launches)
        for launch in plan.launches:
            if GEMM_CLIFF_LOW <= launch.total_gemm_rows <= GEMM_CLIFF_HIGH:
                tel.cliff_904_hits += 1
        for tb in plan.stream_buckets:
            tel.bucket_counts[tb] += 1
        tel.tick_rows_history.append(plan.total_gemm_rows)
        tel.tick_latency_ms.append(elapsed_ms)
        tel.queue_ms_history.append(queue_wait_ms)
        return plan, outputs
