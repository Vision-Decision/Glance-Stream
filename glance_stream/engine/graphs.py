"""Bounded, per-stream CUDA graph registry for the decoder. All arguments are tensors.

The decoder may fill reserved KV, but publication and recurrent-state commit happen
in the caller. An eager warm-up or a capture therefore never advances a stream.
"""
from contextlib import contextmanager
import ctypes
from dataclasses import dataclass
from functools import cache
import logging
import math
import os
from threading import Lock, get_ident, local
import torch
from torch.utils._pytree import tree_map_only

from glance_stream.engine.graph_registry import GraphBudgetExceeded, Registry


log = logging.getLogger(__name__)
_capture_lock = Lock()
_capture_state = local()


class CaptureCleanupError(RuntimeError):
    """The capture or allocator could not be unwound. Stop before eager CUDA work."""


class _ScratchShortfall(RuntimeError):
    def __init__(self, size):
        self.size = size
        super().__init__(f"capture needed an additional {size}-byte scratch segment")


@cache
def _scratch_allocator():
    # Use the CUDA runtime already linked by PyTorch. Only raw segment growth
    # goes through this hook; ATen still uses its normal caching allocator to
    # split, reuse and coalesce the pool's blocks.
    if os.name == "nt":
        major = int(torch.version.cuda.split(".")[0])
        runtime = ctypes.CDLL(f"cudart64_{major if major >= 12 else 110}.dll")
    else:
        runtime = ctypes.CDLL(torch._C.__file__)
    malloc, free = runtime.cudaMalloc, runtime.cudaFree
    malloc.argtypes = (ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t)
    free.argtypes = (ctypes.c_void_p,)
    allocate_fn = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p)
    release_fn = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p)

    @allocate_fn
    def allocate(size, device, stream):
        if not getattr(_capture_state, "warming", False):
            _capture_state.shortfall = max(size, getattr(_capture_state, "shortfall", 0))
            return None
        ptr = ctypes.c_void_p()
        if malloc(ctypes.byref(ptr), size) == 0:
            return ptr.value
        return None

    @release_fn
    def release(ptr, size, device, stream):
        status = free(ptr)
        if status:
            log.error("cudaFree of graph scratch returned %d", status)

    allocator = torch._C._cuda_customAllocator(ctypes.cast(allocate, ctypes.c_void_p).value,
                                               ctypes.cast(release, ctypes.c_void_p).value)
    # The native allocator can retain segments past the Python MemPool's
    # lifetime (e.g. a library workspace). Keep its C callbacks alive too.
    return allocator, allocate, release


def _scratch_pool():
    with _capture_lock:
        return torch.cuda.MemPool(_scratch_allocator()[0])


def _end_abandoned_stream(stream):
    from cuda.bindings import runtime as rt

    handle = stream.cuda_stream

    def status():
        err, state = rt.cudaStreamIsCapturing(handle)
        if err != rt.cudaError_t.cudaSuccess:
            raise RuntimeError(f"cudaStreamIsCapturing: {err}")
        return state

    idle = rt.cudaStreamCaptureStatus.cudaStreamCaptureStatusNone
    if status() != idle:
        err, abandoned = rt.cudaStreamEndCapture(handle)
        if err == rt.cudaError_t.cudaSuccess:
            (err,) = rt.cudaGraphDestroy(abandoned)
        if err not in (rt.cudaError_t.cudaSuccess, rt.cudaError_t.cudaErrorStreamCaptureInvalidated):
            raise RuntimeError(f"ending abandoned stream capture: {err}")
        if status() != idle:
            raise RuntimeError("capture stream is still active")


def _record(stream, record, pool=None, *, keep_graph=False):
    """Record on a private stream. Restore the caller's stream even if end_capture raises."""
    graph = torch.cuda.CUDAGraph(keep_graph=keep_graph)
    with _capture_lock, torch.cuda.stream(stream):
        _capture_state.shortfall = 0
        try:
            graph.capture_begin(pool=pool, capture_error_mode="thread_local")
            try:
                result = record(graph)
            finally:
                # Conditional bodies have their own CUDA stream. Always end the
                # outer capture on the exact stream on which we began it.
                with torch.cuda.stream(stream):
                    graph.capture_end()
            if _capture_state.shortfall:
                # A library might recover from a refused workspace internally.
                # Re-provision it before accepting the recorded algorithm.
                raise _ScratchShortfall(_capture_state.shortfall)
        except BaseException as exc:
            # cudaStreamEndCapture normally leaves capture mode even when it
            # reports invalidation. Handle a failure partway through begin/end,
            # before PyTorch reached that call, as well.
            try:
                _end_abandoned_stream(stream)
                graph.reset()
            except Exception as cleanup:
                raise CaptureCleanupError("could not confirm CUDA capture teardown") from cleanup
            if (_capture_state.shortfall and isinstance(exc, RuntimeError)
                    and not isinstance(exc, (_ScratchShortfall, CaptureCleanupError))):
                # A refused segment is a capture failure, including for hybrid
                # buckets where an ordinary device OOM is a budget decline.
                raise _ScratchShortfall(_capture_state.shortfall) from exc
            raise
    return graph, result


def _segments(pool_id):
    return [s for s in torch.cuda.memory_snapshot()
            if tuple(s.get("segment_pool_id") or ()) == pool_id]


def _pool_segments(pool_id):
    return {s["address"]: s["total_size"] for s in _segments(pool_id)}


@contextmanager
def _warm_pool(stream, pool):
    try:
        with torch.cuda.stream(stream), torch.cuda.use_mem_pool(pool):
            _capture_state.warming = True
            try:
                yield
            finally:
                _capture_state.warming = False
    finally:
        # A partially executed eager warmup can also have outstanding writes.
        try:
            stream.synchronize()
        except RuntimeError as exc:
            raise CaptureCleanupError("could not finish eager CUDA graph warmup") from exc


def _size_pool(stream, pool, device, warm, admit, shortfall=0):
    """Provision scratch on the recording stream using this bucket's staged forward."""
    with _warm_pool(stream, pool):
        warm()
    measured = _segments(pool.id)
    pool_bytes = sum(s["total_size"] for s in measured)
    admit(pool_bytes)

    # The caching allocator has separate small and large free lists. A single
    # traversal from an empty pool need not fit a second traversal: best-fit
    # splitting starts from a different layout, and library workspaces can
    # overlap the activations during recording. Leave a spare segment of each
    # observed class. A whole small segment requested as one tensor would be
    # served from the large list, so request it in small blocks.
    reserve = []
    for kind in ("small", "large"):
        size = max((s["total_size"] for s in measured if s["segment_type"] == kind), default=0)
        if kind == "large":
            reserve.extend(n for n in (size, shortfall) if n)
        else:
            # A raw 2 MiB shortfall may also have come from the small list.
            size += shortfall if shortfall == (2 << 20) else 0
            while size:
                reserve.append(min(size, 1 << 20))
                size -= reserve[-1]
    try:
        admit(pool_bytes, sum(reserve))
    except GraphBudgetExceeded:
        # The warmed free lists can already fit the forward under a tight cap.
        # Only an observed shortfall makes the additional reserve mandatory.
        if shortfall:
            raise
        reserve = []
    if reserve:
        with _warm_pool(stream, pool):
            held = [torch.empty(n, dtype=torch.uint8, device=device) for n in reserve]
            warm()
            del held
    segments = _pool_segments(pool.id)
    admit(sum(segments.values()))
    # Start the final dry runs with exactly the free lists recording will see.
    while True:
        with _warm_pool(stream, pool):
            warm()
        current = _pool_segments(pool.id)
        admit(sum(current.values()))
        if current == segments:
            return current
        if sum(current.values()) <= sum(segments.values()):
            raise RuntimeError("scratch pool replaced segments during eager preflight")
        segments = current


def _capture_failure(counts, key, exc):
    counts["capture_failed"] += 1
    log.warning("CUDA graph capture failed (attempt %d, bucket %s): %s",
                counts["capture_failed"], key, exc, exc_info=True)
    if not isinstance(exc, RuntimeError):
        raise exc
    if isinstance(exc, CaptureCleanupError) or counts["capture_failed"] >= 2:
        raise RuntimeError(f"CUDA graph capture failed for {key}") from exc


class Graphs(Registry):
    def __init__(self, limit=8, byte_limit=8 << 30, name="lm", *, pin_pool=False, unwarmed_policy="warn_eager"):
        super().__init__(name, pin_pool=pin_pool, unwarmed_policy=unwarmed_policy)
        self.limit, self.byte_limit = limit, byte_limit
        self.warmed = {}  # key -> additional scratch bytes learned from a refused allocation
        self.failed = {}
        self.stream = None

    def clear(self):
        for key, size in self.sizes.items():
            self.event("evict", key, size, reason="clear")
        self.entries.clear()
        self.sizes.clear()
        self.warmed.clear()
        self.failed.clear()
        self.pinned.clear()

    def run(self, key, fn, args, *, own=False, prepare=None):
        def owned(result):
            if callable(own):
                return own(result)
            return tree_map_only(torch.Tensor, torch.clone, result) if own else result
        entry = self.entries.get(key)
        if entry is not None:
            if not self.pin_pool:
                self.entries[key] = self.entries.pop(key)  # LRU across moving window buckets
            graph, stage, result, _ = entry
            with torch.autograd.profiler.record_function("graph.stage"):
                for buf, arg in zip(stage, args):
                    buf.copy_(arg)
            with torch.autograd.profiler.record_function("graph.replay"):
                graph.replay()
            self.counts["replay"] += 1
            return owned(result)
        if self.pin_pool:
            self.handle_unwarmed(key)
            self.counts["eager"] += 1
            if prepare is not None:
                prepare(False)
            return fn(*args)
        if self.limit <= 0 or self.byte_limit <= 0:
            self.counts["eager"] += 1
            if prepare is not None:
                prepare(False)
            return fn(*args)
        if key not in self.warmed:
            # Bound admission bookkeeping as well as graph-private memory.
            if len(self.warmed) >= self.limit * 8:
                self.warmed.clear()
            self.warmed[key] = 0
            self.counts["warm"] += 1
            if prepare is not None:
                prepare(False)
            return fn(*args)
        if len(self.entries) >= self.limit:
            self._evict()
        try:
            table_bytes = prepare(True) if prepare is not None else 0
            stage = tuple(a.clone(memory_format=torch.contiguous_format) for a in args)
            if self.stream is None:
                self.stream = torch.cuda.Stream(device=args[0].device)
            stream = self.stream
            stream.wait_stream(torch.cuda.current_stream(args[0].device))
            pool = _scratch_pool()
            fixed = table_bytes + sum(a.nbytes for a in stage)

            def admit(pool_bytes, upcoming=0):
                size = fixed + pool_bytes + upcoming
                if size > self.byte_limit:
                    raise GraphBudgetExceeded(f"graph requires {size} bytes, budget {self.byte_limit}")
                while self.entries and size + sum(self.sizes.values()) > self.byte_limit:
                    self._evict()

            segments = _size_pool(stream, pool, args[0].device, lambda: fn(*stage), admit, self.warmed[key])
            graph, result = _record(stream, lambda _: fn(*stage), pool.id)
            if _pool_segments(pool.id) != segments:
                raise RuntimeError("native capture exceeded its preallocated scratch pool")
            size = fixed + sum(segments.values())
        except Exception as exc:
            if self.pin_new and isinstance(exc, (GraphBudgetExceeded, torch.OutOfMemoryError)):
                raise
            if isinstance(exc, _ScratchShortfall):
                self.warmed[key] = exc.size
            if len(self.failed) < self.limit * 8:
                self.failed[key] = str(exc)
            _capture_failure(self.counts, key, exc)
        else:
            self.sizes[key] = size
            self.entries[key] = graph, stage, result, (fn, pool)
            self.counts["capture"] += 1
            self.event("capture", key, size)
            graph.replay()
            return owned(result)
        # Leave the exception handler (and release its traceback) before fallback.
        graph = stage = result = pool = None
        if prepare is not None:
            prepare(False)
        return fn(*args)


def _select_graph(stream, flags, children, pool=None):
    from cuda.bindings import runtime as rt

    bodies = []
    capture_info = rt.cudaStreamGetCaptureInfo
    if int(torch.version.cuda.split(".")[0]) < 13:
        capture_info = getattr(rt, "cudaStreamGetCaptureInfo_v2", capture_info)

    def record(graph):
        for flag in flags:
            try:
                graph.begin_capture_to_if_node(flag)
                try:
                    # PyTorch has switched to the IF body stream. Save its empty
                    # graph, then attach the decoder after all capture has ended.
                    err, status, _, body, *_ = capture_info(torch.cuda.current_stream().cuda_stream)
                    active = rt.cudaStreamCaptureStatus.cudaStreamCaptureStatusActive
                    if err != rt.cudaError_t.cudaSuccess or status != active:
                        raise RuntimeError(f"could not get conditional body graph: {err}, {status}")
                    bodies.append(body)
                finally:
                    graph.end_capture_to_conditional_node()
            except BaseException:
                current = torch.cuda.current_stream()
                if current != stream:
                    try:
                        _end_abandoned_stream(current)
                    except Exception as exc:
                        raise CaptureCleanupError("could not close conditional body stream") from exc
                raise

    parent, _ = _record(stream, record, pool, keep_graph=True)
    for body, child in zip(bodies, children, strict=True):
        err, _ = rt.cudaGraphAddChildGraphNode(body, [], 0, child.raw_cuda_graph())
        if err != rt.cudaError_t.cudaSuccess:
            raise RuntimeError(f"cudaGraphAddChildGraphNode: {err}")
    parent.instantiate()
    return parent


def probe_conditional(device):
    """A real two-replay probe, run once before service/timing."""
    if torch.device(device).type != "cuda" or not torch.cuda.is_available() or not hasattr(torch.cuda.CUDAGraph, "begin_capture_to_if_node"):
        return False, "CUDA conditional capture API unavailable"
    flag = torch.ones((), dtype=torch.bool, device=device)
    out = flag.long()
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    stream.synchronize()
    child, _ = _record(stream, lambda _: out.add_(1), keep_graph=True)
    graph = _select_graph(stream, [flag], [child])
    graph.replay()
    flag.zero_()
    graph.replay()
    if out.item() != 2:
        raise RuntimeError("conditional replay did not respect a changed device predicate")
    return True, ""


def own_outputs(outputs, borrow_from=None):
    # The caller consumes a borrowed suffix under the stream lock, before
    # another replay can overwrite these fixed-address buffers.
    return tuple(t if borrow_from is not None and i >= borrow_from else t.clone()
                 for i, t in enumerate(outputs))


@dataclass
class WarmBucket:
    outputs: tuple
    scratch_bytes: int
    width: int
    shortfall: int = 0


def _measure_scratch(device, forward):
    before = torch.cuda.memory_stats(device)
    result = forward()
    after = torch.cuda.memory_stats(device)
    # Both deltas bound this traversal without resetting process-wide peaks.
    scratch = min(after["allocated_bytes.all.peak"] - before["allocated_bytes.all.current"],
                  after["allocated_bytes.all.allocated"] - before["allocated_bytes.all.allocated"])
    return result, max(0, scratch)


@dataclass
class ConditionalEntry:
    replay: object
    forward: object  # owns static addresses used by the captured decoder
    graphs: list
    bindings: object
    strides: tuple
    staging: tuple | None = None


class ConditionalBuckets(Registry):
    """Select the smallest fitting live-row bucket for a hybrid carrier or head."""
    retain_split_staging = False

    def __init__(self, device, limit=8, byte_limit=None, counts=None, *, pin_pool=False, unwarmed_policy="warn_eager"):
        super().__init__("conditional", counts, pin_pool=pin_pool, unwarmed_policy=unwarmed_policy)
        self.device = torch.device(device)
        self.warm = {}
        env_limit = int(float(os.environ.get("GLANCE_GRAPH_MEM_GB", 24)) * 1024**3)
        self.byte_limit = env_limit if byte_limit is None else min(env_limit, byte_limit)
        if self.byte_limit < 0:
            raise ValueError("graph memory budget must be nonnegative")
        self.limit = limit
        self.pool = None
        self.parent_pool = None
        self.pool_bytes = 0
        self.driver_per_graph = 16 << 20
        self.log_every = max(1, int(os.environ.get("GLANCE_GRAPH_LOG_EVERY", "256")))
        self.enabled, self.reason = False, "graphs disabled"
        if limit and self.byte_limit:
            try:
                if self.device.type == "cuda" and torch.cuda.is_available():
                    self._admit(self.driver_per_graph, self.driver_per_graph)
                self.enabled, self.reason = probe_conditional(device)
            except GraphBudgetExceeded:
                self.reason = "insufficient graph budget or free memory for conditional probe"
            except Exception as exc:
                _capture_failure(self.counts, "conditional capability probe", exc)
                raise
        self.stream = torch.cuda.Stream(device=device) if self.enabled else None
        self.mode = "graph_masked" if self.enabled else "eager_masked"

    @property
    def resident_bytes(self):
        return self.pool_bytes + sum(self.sizes.values())

    def clear(self):
        self.warm.clear()
        self._release_all("clear")

    def _release_all(self, reason):
        allocated = self.pool is not None
        while self.entries:
            self._evict(next(iter(self.entries)), reason)
        self.pool = None
        self.parent_pool = None
        self.pool_bytes = 0
        if allocated:
            torch.cuda.empty_cache()

    def _release(self, entry):
        # No static address may die while a replay is in flight.
        torch.cuda.current_stream(self.device).synchronize()
        for graph in entry.graphs:
            graph.reset()
        return len(entry.graphs)

    def _admit(self, charge, upcoming):
        """charge includes retained allocations, upcoming is still needed from the driver."""
        trimmed = False
        while True:
            free, total = torch.cuda.mem_get_info(self.device)
            headroom = max(512 << 20, min(total // 16, 4 << 30))
            if free < headroom + upcoming and not trimmed:
                # The previous eager pass may have left reclaimable default-pool segments.
                torch.cuda.empty_cache()
                trimmed = True
                continue
            if self.resident_bytes + charge <= self.byte_limit and free >= headroom + upcoming:
                return
            if not self.entries:
                raise GraphBudgetExceeded(
                    f"resident={self.resident_bytes} charge={charge} limit={self.byte_limit} "
                    f"free={free} required={headroom + upcoming}"
                )
            self._evict()
            torch.cuda.empty_cache()

    def _capture(self, key, widths, fn, args, prepare, bindings):
        from glance_stream.engine.compile_guard import observe_compiles

        device = args[0].device
        warm = self.warm[key]
        output_bytes = sum(math.prod(shape) * dtype.itemsize for shape, dtype in warm.outputs)
        growth = max(0, warm.scratch_bytes - self.pool_bytes)
        # empty_strided needs the storage span, including gaps in a sliced
        # input. Expanded dimensions with zero stride occupy one copy.
        stage_bytes = sum(a.element_size() * (1 + sum((n - 1) * s for n, s in zip(a.shape, a.stride())))
                          for a in args if a.numel())
        conditional = len(widths) > 1
        graph_count = len(widths) + int(conditional)
        buffer_bytes = stage_bytes + output_bytes
        driver = self.driver_per_graph * graph_count
        if len(self.entries) >= self.limit:
            self._evict()
        self._admit(buffer_bytes + driver + growth, buffer_bytes + driver + growth + output_bytes)
        allocated_before = torch.cuda.memory_allocated(device)
        # Preserve the decoder's input views, including the broadcast prompt
        # positions. Copy one representative of each broadcast row on replay.
        stage = tuple(torch.empty_strided(a.shape, a.stride(), dtype=a.dtype, device=device) for a in args)
        copies = []
        for buf in stage:
            index = None
            if any(n > 1 and s == 0 for n, s in zip(buf.shape, buf.stride())):
                index = tuple(0 if n > 1 and s == 0 else slice(None) for n, s in zip(buf.shape, buf.stride()))
            copies.append((buf if index is None else buf[index], index))

        def stage_inputs(args):
            for (dst, index), src in zip(copies, args, strict=True):
                dst.copy_(src if index is None else src[index])

        stage_inputs(args)
        outputs = tuple(torch.empty(shape, dtype=dtype, device=device) for shape, dtype in warm.outputs)
        two_stage = widths[0] < 0
        if two_stage:
            flags = torch.empty(len(widths), device=device, dtype=torch.bool)
        elif conditional:
            # Left search selects the first fitting upper bound, as in bucket(). The
            # last branch covers all counts above the penultimate upper bound.
            ends = torch.tensor(widths[:-1], device=device)
            branches = torch.arange(len(widths), device=device)
            selected = ends.new_empty(())
            flags = torch.empty_like(branches, dtype=torch.bool)
        table_bytes = sum(prepare(k, True) for k in widths) if prepare else 0
        retained = max(buffer_bytes + table_bytes, torch.cuda.memory_allocated(device) - allocated_before)

        def forward(k):
            # The forward pads its publication outputs to fixed shapes. The
            # projections, recurrence and head see only the selected width.
            result = fn(k, *stage)
            if k < 0:  # detail child stages private payloads for the subsequent head
                return
            for dst, src in zip(outputs, result, strict=True):
                dst.copy_(src)

        # A sparse first visit measured only its own width. Size the largest
        # capture child in the ordinary allocator before growing the shared pool.
        if two_stage:
            _, scratch = _measure_scratch(device, lambda: forward(min(widths)))
            growth = max(growth, scratch - self.pool_bytes)
        if warm.width < widths[-1]:
            _, scratch = _measure_scratch(device, lambda: forward(widths[-1]))
            growth = max(growth, scratch - self.pool_bytes)
        if self.pool is None:
            self.pool = _scratch_pool()
        pool = self.pool
        stream = self.stream
        stream.wait_stream(torch.cuda.current_stream(device))
        # Warm ATen/FLA and BLAS in the capture pool and stream. The forward
        # overwrites reserved KV and pending state. The caller publishes once.
        self._admit(retained + driver + growth, driver + growth + output_bytes)

        def warm_children():
            for k in widths:
                forward(k)

        def admit(pool_bytes, upcoming=0):
            self.pool_bytes = pool_bytes
            self._admit(retained + driver + upcoming, driver + upcoming + output_bytes)

        segments = _size_pool(stream, pool, device, warm_children, admit, warm.shortfall)
        free_before = torch.cuda.mem_get_info(device)[0]
        reserved_before = torch.cuda.memory_reserved(device)

        capture_thread = get_ident()

        def cold_kernel(kernel):
            if get_ident() == capture_thread:
                raise RuntimeError(f"unwarmed Triton kernel during CUDA capture: {kernel}")

        def record(k):
            with observe_compiles(cold_kernel):
                forward(k)

        children = []
        for k in widths:
            child, _ = _record(stream, lambda _, k=k: record(k), pool.id, keep_graph=True)
            children.append(child)
        if _pool_segments(pool.id) != segments:
            raise RuntimeError("decoder capture exceeded its preallocated scratch pool")

        used = free_before - torch.cuda.mem_get_info(device)[0]
        raw_bytes = max(0, used - (torch.cuda.memory_reserved(device) - reserved_before))
        driver = max(driver, 3 * raw_bytes)
        self._admit(retained + driver, driver - raw_bytes + output_bytes)
        if conditional:
            if self.parent_pool is None:
                self.parent_pool = torch.cuda.graph_pool_handle()
            graph = _select_graph(stream, flags.unbind(), children, self.parent_pool)
            graphs = [graph, *children]
        else:
            graphs = children
            graph, = children
            graph.instantiate()
        # Include allocator-external driver growth in future admission estimates.
        free_after = torch.cuda.mem_get_info(device)[0]
        driver_used = max(0, free_before - free_after - (torch.cuda.memory_reserved(device) - reserved_before))
        self.driver_per_graph = max(self.driver_per_graph, math.ceil(driver_used * 1.25 / graph_count))
        size = retained + max(driver, driver_used)
        self._admit(size, output_bytes)

        def replay(count, args):
            stage_inputs(args)
            if two_stage:
                flags.copy_(count)
            elif conditional:
                torch.searchsorted(ends, count, out=selected)
                torch.eq(branches, selected, out=flags)
            graph.replay()
            return outputs

        self.sizes[key] = size
        # fn pins the weight banks, immutable schedule and projection tables.
        entry = ConditionalEntry(replay, fn, graphs, bindings, tuple(a.stride() for a in stage))
        if self.retain_split_staging:
            entry.staging = stage_inputs, stage, outputs
        self.entries[key] = entry

    def run(self, key, count, maximum, fn, args, *, forward_end=None, prepare=None, bindings=None,
            split=None, detail_first=False, precapture=False, borrow_from=None):
        """Use the device count on replay and read it once when executing eagerly."""
        from glance_stream.engine.gated import BUCKETS
        from glance_stream.engine.state import bucket

        widths = [k for k in BUCKETS if k < maximum]
        k = 2 * BUCKETS[-1]
        while k < maximum:  # multi-owner overflow
            widths.append(k)
            k *= 2
        widths.append(maximum)
        if detail_first:
            # Independent IFs in stream order. With no fresh prompts only the
            # existing head child runs. Both stages share staging and one replay.
            widths = [-k for k in widths if k] + widths

        def ready(result):
            if forward_end is not None:
                forward_end.record()
            return result

        detail_width = None

        def live_width():
            nonlocal detail_width
            if detail_first:
                selected = [k for k, on in zip(widths, count.tolist(), strict=True) if on]
                detail_width = -selected[0] if len(selected) == 2 else 0
                return selected[-1]
            return bucket(int(count), widths) if maximum else 0

        def eager_detail(args):
            if detail_width:
                if prepare is not None:
                    prepare(-detail_width, False)
                fn(-detail_width, *args)

        def eager(k):
            eager_detail(args)
            if prepare is not None:
                prepare(k, False)
            return ready(fn(k, *args))

        self.counts["steps"] += 1
        if self.enabled and self.counts["steps"] % self.log_every == 0:
            log.warning("Hybrid CUDA graphs steps=%d buckets=%d graphs=%d pool_bytes=%d "
                        "resident_bytes=%d budget_bytes=%d evictions=%d declined=%d",
                        self.counts["steps"], len(self.entries), sum(len(v.graphs) for v in self.entries.values()),
                        self.pool_bytes, self.resident_bytes, self.byte_limit,
                        self.counts["evict"], self.counts["budget_skip"])
        if split is not None:
            self.counts["split_eager"] += 1
            k = live_width()
            if prepare is not None:
                prepare(k, False)
            def measured(k, *inputs):
                eager_detail(inputs)
                return fn(k, *inputs)
            return split.eager(self.entries.get(key), measured, k, args, ready, borrow_from=borrow_from)
        if not self.enabled or key is None:
            self.counts["eager"] += 1
            return eager(live_width())
        if key in self.entries:
            entry = self.entries[key]
            if (entry.strides == tuple(a.stride() for a in args)
                    and (bindings is None or entry.bindings.rebind(bindings))):
                if not self.pin_pool:
                    self.entries[key] = self.entries.pop(key)
                self.counts["replay"] += 1
                return own_outputs(ready(entry.replay(count, args)), borrow_from)
            del entry
            if self.pin_pool:
                self.handle_unwarmed(key)
                self.counts["eager"] += 1
                return eager(live_width())
            self._evict(key, "binding changed")
        if self.pin_pool:
            self.handle_unwarmed(key)
            self.counts["eager"] += 1
            return eager(live_width())
        if detail_first and not precapture:
            # A lazy capture warms *all* children. Never introduce a decoder
            # launch on a zero-open (or reused-only) decision to populate the LRU.
            k = live_width()
            if not detail_width:
                self.counts["eager"] += 1
                return eager(k)
        if key not in self.warm:
            k = live_width()
            result, scratch = _measure_scratch(self.device, lambda: eager(k))
            if len(self.warm) >= self.limit * 4:
                self.warm.clear()
            self.warm[key] = WarmBucket(tuple((t.shape, t.dtype) for t in result), scratch, k)
            self.counts["warm"] += 1
            return result
        if self.warm[key] is None:
            self.counts["eager"] += 1
            return eager(live_width())
        budget_skip = False
        try:
            self._capture(key, widths, fn, args, prepare, bindings)
        except (GraphBudgetExceeded, torch.OutOfMemoryError):
            if self.pin_new or self.pinned:
                raise
            budget_skip = True
        except Exception as exc:
            # Some driver bindings surface OOM as an untyped RuntimeError.
            if (type(exc) is RuntimeError and
                    ("out of memory" in str(exc).lower() or "cuda_error_out_of_memory" in str(exc).lower())):
                if self.pin_new or self.pinned:
                    raise
                budget_skip = True
            else:
                if isinstance(exc, _ScratchShortfall):
                    self.warm[key].shortfall = exc.size
                self.reason = str(exc)
                _capture_failure(self.counts, key, exc)
        else:
            self.counts["capture"] += 1
            self.event("capture", key, self.sizes[key], len(self.entries[key].graphs), live_widths=widths)
            replay = self.entries[key].replay
            return own_outputs(ready(replay(count, args)), borrow_from)
        if budget_skip:
            # Drop the traceback and all temporary stages before releasing the shared pool.
            self._release_all("budget")
            self.warm[key] = None
            self.counts["budget_skip"] += 1
        self.counts["eager"] += 1
        return eager(live_width())
