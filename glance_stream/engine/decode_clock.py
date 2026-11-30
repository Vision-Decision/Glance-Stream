"""Optional real-time clock and producer-independent expiry for paced service."""

from contextlib import contextmanager
import heapq
import threading
import time

import torch


class DeviceClock:
    def __init__(self, device, fps):
        # The JIT function lives at module scope in the GPU kernel module.
        from glance_stream.engine.frozen_attention import read_timer

        self.read = read_timer
        self.tick = torch.empty((), device=device, dtype=torch.long)
        # Bracket the GPU origin on the monotonic host clock. Minimum round-trip
        # rejects first-launch compilation without biasing individual frame endpoints.
        choices = []
        for _ in range(5):
            stamp = torch.empty_like(self.tick)
            event = torch.cuda.Event(enable_timing=True)
            before = time.monotonic()
            self.read[(1,)](stamp)
            event.record()
            event.synchronize()
            after = time.monotonic()
            choices.append((after - before, (before + after) / 2, event, stamp))
        bracket, self.start, self.anchor, self.stamp = min(choices, key=lambda c: c[0])
        self.uncertainty_ms = bracket * 500
        self.fps = fps

    def elapsed_ns(self):
        self.read[(1,)](self.tick)
        return self.tick - self.stamp

    def __call__(self, frame):
        elapsed = (self.elapsed_ns() * self.fps) // 1_000_000_000
        return elapsed.long().clamp_min(frame)

    def ready_ms(self, event):
        return self.anchor.elapsed_time(event)


@contextmanager
def deadline_wakeup(st, clock):
    """Submit expiry on the same stream, even if no future frame arrives."""
    queue, cv = [], threading.Condition()
    ended = False
    session = st.hybrid

    def add(frame, caps):
        with cv:
            for cap in set(caps):
                heapq.heappush(queue, frame + 2 * cap)
            cv.notify()

    def worker():
        nonlocal ended
        while True:
            with cv:
                while not ended:
                    delay = clock.start + queue[0] / clock.fps - time.monotonic() if queue else None
                    if delay is not None and delay <= 0:
                        due = heapq.heappop(queue)
                        while queue and queue[0] <= due:
                            heapq.heappop(queue)
                        break
                    cv.wait(delay)
                if ended:
                    return
            with st.lock, torch.no_grad(), torch.cuda.device(st.dev), torch.cuda.stream(st.service):
                if st.hybrid is session and session.frame < due:
                    st.hybrid.expire(due)

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    try:
        yield add
    finally:
        with cv:
            ended = True
            cv.notify()
        thread.join()
