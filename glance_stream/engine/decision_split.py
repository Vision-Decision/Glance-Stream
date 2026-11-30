"""Exclusive CUDA spans for one paced hybrid decision. Resolve after the ready fence."""
from collections import defaultdict
from contextlib import contextmanager


class DecisionSplit:
    def __init__(self, stream, state_layers):
        self.stream = stream
        self.terminal_start = 5 + 2 * state_layers  # after the carrier's common outputs
        self.detail_regions = set()  # region zero is the frame
        self.spans = defaultdict(list)
        self.active = None
        self.stack = []
        self.staged = []
        self.head_width = 0

    def _switch(self, part):
        import torch

        event = torch.cuda.Event(enable_timing=True)
        event.record(self.stream)
        if self.active is not None:
            previous, start = self.active
            self.spans[previous].append((start, event))
        self.active = (part, event) if part else None

    def begin(self, part):
        self.stack.append(self.active[0] if self.active else None)
        self._switch(part)

    def end(self):
        self._switch(self.stack.pop())

    @contextmanager
    def span(self, part):
        self.begin(part)
        try:
            yield
        finally:
            self.end()

    def time_detail_regions(self, regions, start=0):
        """Both local attention and recurrence iterate frame, then main prompt groups."""
        for i, region in enumerate(regions, start):
            if i in self.detail_regions:
                with self.span("prefill"):
                    yield region
            else:
                yield region

    def eager(self, entry, fn, width, args, ready, borrow_from=None):
        """Use the resident graph's actual input/output buffers and ownership copies.

        A conditional replay encloses the whole packed decoder. Execute its selected
        body once on the service stream, where per-frame events can be recorded.
        Ordinary eager overflow has no graph staging or ownership copies to time.
        """
        staged = (entry is not None and entry.staging is not None
                  and entry.strides == tuple(a.stride() for a in args))
        self.staged.append(staged)
        if not staged:
            return ready(fn(width, *args))
        stage_inputs, stage, buffers = entry.staging
        if len(buffers) == 1:  # compact slot indices entering the decode tail
            with self.span("handoff"):
                stage_inputs(args)
        else:
            stage_inputs(args)
        outputs = fn(width, *stage)
        # Match ConditionalBuckets.forward's copy order. Output 3 is the saved
        # normalized hidden. The suffix contains each exported KV/state pair.
        pairs = list(zip(buffers, outputs, strict=True))
        if len(pairs) == 1:  # first head
            buffers[0].copy_(outputs[0])
        else:
            for start, stop, export in ((0, 3, False), (3, 4, True),
                                        (4, self.terminal_start, False), (self.terminal_start, len(pairs), True)):
                if export and stop > start:
                    with self.span("export"):
                        for dst, src in pairs[start:stop]:
                            dst.copy_(src)
                else:
                    for dst, src in pairs[start:stop]:
                        dst.copy_(src)
        del outputs, pairs
        ready(buffers)  # production forward-end precedes ownership clones
        with self.span("handoff"):
            from glance_stream.engine.graphs import own_outputs
            return own_outputs(buffers, borrow_from)

    def fields(self, total):
        def elapsed(part):
            return sum(start.elapsed_time(end) for start, end in self.spans[part])

        parts = {part: elapsed(part) for part in ("prefill", "export", "handoff", "first_head")}
        parts["other"] = total - sum(parts.values())
        return dict(decision_split_ms=parts, decision_split_mode="split-eager",
                    decision_split_packed_remainder_ms=elapsed("packed_remainder"),
                    decision_split_carrier_staged=self.staged[0],
                    decision_split_head_staged=self.staged[1] if len(self.staged) > 1 else None,
                    first_head_bucket=self.head_width)
