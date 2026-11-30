"""LRU admission, offline static-bucket prewarming, and trial-scoped graph telemetry. No CUDA dependency."""
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
import json
import logging
import time


log = logging.getLogger(__name__)


class GraphBudgetExceeded(RuntimeError):
    """Another graph cannot fit alongside the resident set, or pinned pool rejected mutation."""


_observer = ContextVar("paced_graph_observer", default=None)
UNWARMED_POLICIES = ("warn_eager", "error")


@contextmanager
def graph_events(path):
    """Only registry mutations write JSON. An empty file denotes observed zero events."""
    state = {"phase": "setup", "frame": None}
    with path.open("w", buffering=1) as out:
        token = _observer.set((out, state))
        try:
            yield state
        finally:
            _observer.reset(token)


class Registry:
    def __init__(self, name, counts=None, *, pin_pool=False, unwarmed_policy="warn_eager"):
        if unwarmed_policy not in UNWARMED_POLICIES:
            raise ValueError(f"unwarmed_policy must be one of {UNWARMED_POLICIES}, got {unwarmed_policy!r}")
        self.name = name
        self.entries, self.sizes = {}, {}
        self.counts = Counter() if counts is None else counts
        self.pinned = set()
        self.pin_new = False
        self.pin_pool = bool(pin_pool)
        self.unwarmed_policy = unwarmed_policy
        self._warned_unwarmed = set()

    def oldest_unpinned(self):
        if self.pin_pool:
            raise GraphBudgetExceeded(
                f"{self.name}: LRU eviction forbidden while pin_pool=True ({len(self.entries)} resident buckets)"
            )
        for key in self.entries:
            if key not in self.pinned:
                return key
        raise GraphBudgetExceeded(f"{self.name}: all {len(self.pinned)} resident buckets are pinned")

    @property
    def resident_bytes(self):
        return sum(self.sizes.values())

    def _release(self, entry):
        return 1

    def _evict(self, key=None, reason="lru"):
        if self.pin_pool and reason not in ("clear", "binding changed"):
            raise GraphBudgetExceeded(
                f"{self.name}: eviction (reason={reason!r}) forbidden in pinned graph pool"
            )
        if key is None:
            key = self.oldest_unpinned()
        graphs = self._release(self.entries[key])
        del self.entries[key]
        size = self.sizes.pop(key)
        self.counts["evict"] += 1
        self.event("evict", key, size, graphs, reason)

    def handle_unwarmed(self, key):
        """Record an unwarmed shape miss in a locked pool; raise or take safe eager fast path."""
        self.counts["unwarmed_miss"] += 1
        self.event("unwarmed_miss", key, 0, graphs=0, reason=self.unwarmed_policy)
        if key not in self._warned_unwarmed:
            self._warned_unwarmed.add(key)
            log.warning(
                "Graph pool %r (pin_pool=True) encountered unwarmed bucket %r; policy=%s",
                self.name,
                key,
                self.unwarmed_policy,
            )
        if self.unwarmed_policy == "error":
            raise GraphBudgetExceeded(f"{self.name}: unwarmed shape {key!r} encountered in pinned pool")

    def lock_pool(self, *, unwarmed_policy=None):
        """Pin all resident buckets, seal capacity, and forbid any runtime LRU eviction."""
        if unwarmed_policy is not None:
            if unwarmed_policy not in UNWARMED_POLICIES:
                raise ValueError(f"unwarmed_policy must be one of {UNWARMED_POLICIES}, got {unwarmed_policy!r}")
            self.unwarmed_policy = unwarmed_policy
        self.pinned.update(self.entries)
        self.pin_new = False
        self.pin_pool = True
        if hasattr(self, "limit"):
            self.limit = max(int(getattr(self, "limit", 0)), len(self.entries))
        if hasattr(self, "byte_limit") and self.resident_bytes > 0:
            self.byte_limit = max(int(getattr(self, "byte_limit", 0)), self.resident_bytes)
        self.event("lock_pool", None, self.resident_bytes, graphs=len(self.entries), reason=self.unwarmed_policy)

    def unlock_pool(self):
        """Allow offline pre-warming or explicit pool reconfiguration."""
        self.pin_pool = False

    def prewarm_static_buckets(self, bucket_specs, runner=None, *, pin_pool=True, unwarmed_policy="warn_eager",
                               byte_budget=None):
        """Offline pre-warm and capture all expected static buckets, then lock the pool capacity.

        Each item in `bucket_specs` may be:
          - passed to `runner(spec)` if `runner` is provided (where `runner` invokes `self.run(...)`),
          - a `(key, callable_zero_arg)` pair, or
          - a `(key, fn, args)` / `(key, fn, args, kwargs)` tuple for `self.run(key, fn, args, **kwargs)`.
        """
        if unwarmed_policy not in UNWARMED_POLICIES:
            raise ValueError(f"unwarmed_policy must be one of {UNWARMED_POLICIES}, got {unwarmed_policy!r}")
        specs = list(bucket_specs)
        was_pinned = self.pin_pool
        old_pin_new = self.pin_new
        old_limit = getattr(self, "limit", None)
        old_byte_limit = getattr(self, "byte_limit", None)
        self.pin_pool = False
        self.pin_new = True
        self._warned_unwarmed.clear()
        if old_limit is not None:
            self.limit = max(old_limit, len(self.entries) + max(1, len(specs)))
        if byte_budget is not None and old_byte_limit is not None:
            self.byte_limit = max(old_byte_limit, byte_budget)

        seen = set()
        evictions_before = self.counts["evict"]
        try:
            with self.capture_on_visit(seen):
                for spec in specs:
                    if runner is not None:
                        runner(spec)
                    elif isinstance(spec, tuple) and len(spec) == 2 and callable(spec[1]):
                        spec[1]()
                    elif isinstance(spec, tuple) and len(spec) in (3, 4):
                        key, fn, args = spec[:3]
                        kwargs = spec[3] if len(spec) == 4 else {}
                        self.run(key, fn, args, **kwargs)
                    else:
                        raise ValueError("each bucket_spec requires a runner or (key, fn, args[, kwargs]) tuple")
        except Exception:
            self.pin_pool = was_pinned
            self.pin_new = old_pin_new
            if old_limit is not None:
                self.limit = old_limit
            if old_byte_limit is not None:
                self.byte_limit = old_byte_limit
            raise

        self.pin_new = False
        if self.counts["evict"] != evictions_before:
            raise GraphBudgetExceeded(f"{self.name}: unexpected eviction occurred during offline prewarm")
        if not seen.issubset(self.entries):
            raise GraphBudgetExceeded(f"{self.name}: prewarmed buckets missing from resident entries")
        if pin_pool:
            self.lock_pool(unwarmed_policy=unwarmed_policy)
        else:
            self.pin_pool = was_pinned
        return dict(
            registry=self.name,
            prewarmed=len(seen),
            resident=len(self.entries),
            resident_bytes=self.resident_bytes,
            pin_pool=self.pin_pool,
            unwarmed_policy=self.unwarmed_policy,
            evictions=self.counts["evict"] - evictions_before,
        )

    @contextmanager
    def capture_on_visit(self, seen):
        """Drive the normal warm, capture and scratch retry with identical inputs."""
        run = self.run

        def capture(key, *args, **kwargs):
            if key is None:  # production overflow retains its eager path
                return run(key, *args, **kwargs)
            for _ in range(3):
                result = run(key, *args, **kwargs)
                if key in self.entries:
                    seen.add(key)
                    return result
                del result
            raise GraphBudgetExceeded(f"{self.name}: could not pre-capture {key!r} "
                                      f"with {self.resident_bytes} resident bytes")

        self.run = capture
        try:
            yield
        finally:
            del self.run

    @contextmanager
    def pin_for_trial(self, device_bytes):
        old = self.limit, self.byte_limit, self.pin_new, self.pin_pool
        previously_pinned = self.pinned.copy()
        self.pin_pool = False
        self.pin_new = True
        self.pinned.update(self.entries)
        # Every resident graph costs at least one byte. Actual device allocations
        # and the conditional registry's free-memory margin still govern admission.
        self.limit = self.byte_limit = device_bytes
        try:
            yield
        finally:
            self.limit, self.byte_limit, self.pin_new, self.pin_pool = old
            self.pinned = previously_pinned.intersection(self.entries)

    def seal_prepared(self, visited):
        if not visited.issubset(self.pinned):
            raise GraphBudgetExceeded(f"{self.name}: lost a pre-captured bucket before pacing")
        self.limit, self.byte_limit = len(self.entries), self.resident_bytes
        self.pin_pool = True

    def event(self, action, key, size, graphs=1, reason=None, **details):
        if action == "capture" and (self.pin_new or self.pin_pool):
            self.pinned.add(key)
        elif action == "evict":
            self.pinned.discard(key)
        observer = _observer.get()
        if observer is not None:
            out, state = observer
            row = dict(monotonic_ns=time.monotonic_ns(), **state, event=action, registry=self.name,
                       key=repr(key), bytes=size, graphs=graphs, reason=reason,
                       shared_pool_bytes=getattr(self, "pool_bytes", 0), **details)
            out.write(json.dumps(row) + "\n")
