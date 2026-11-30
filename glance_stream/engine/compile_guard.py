"""Count process-wide Triton JIT cache misses before entering the compiler."""

from contextlib import contextmanager
import os
from threading import Lock


@contextmanager
def observe_compiles(callback):
    import triton

    if hasattr(triton, "knobs") and hasattr(triton.knobs.runtime, "jit_cache_hook"):
        owner, name = triton.knobs.runtime, "jit_cache_hook"
    else:
        from triton.runtime.jit import JITFunction
        owner, name = JITFunction, "cache_hook"
    previous = getattr(owner, name)

    def hook(*args, **kwargs):
        callback(kwargs.get("fn"))
        if previous is not None:
            return previous(*args, **kwargs)
        return False

    setattr(owner, name, hook)
    try:
        yield
    finally:
        setattr(owner, name, previous)


class CompileLimitExceeded(ValueError):
    """Distinct from a recoverable CUDA graph capture failure."""


def budget(limit):
    count = 0
    lock = Lock()

    def count_miss(fn):
        nonlocal count
        with lock:
            count += 1
            if count > limit:
                raise CompileLimitExceeded(
                    f"GLANCE_MAX_TRITON_COMPILES={limit} exceeded at JIT miss {count} ({fn})"
                )

    return count_miss


def install():
    limit = int(os.environ.get("GLANCE_MAX_TRITON_COMPILES") or 0)
    if limit > 0:
        import torch
        if torch.cuda.is_available():
            monitor = observe_compiles(budget(limit))
            monitor.__enter__()
            return monitor
    return None
