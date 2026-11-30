"""Host-only shape planning for the single-owner 30 Hz paced manifests."""
from collections import defaultdict, deque
from dataclasses import dataclass, field

from glance_stream.engine.state import Region, Window, plan_write, window_bucket, writer_capacity


def power_bucket(n):
    return 1 << (n - 1).bit_length() if n else 0


@dataclass
class Case:
    frame: int
    window: Window
    indices: list
    offered: int
    continuations: int
    # (padded fresh rows, detail width, reused rows) for stress first carriers.
    previous: tuple
    directory_width: int
    cache_width: int


@dataclass
class BucketPlan:
    capacity: int
    directory_width: int = 1
    cache_width: int = 16
    descriptors: int = 0
    cases: dict = field(default_factory=dict)
    detail_heads: set = field(default_factory=set)
    heads: set = field(default_factory=set)


def group_prompts(blocks, details, deployment, keep=None):
    """Intern reusable details and group the actual carrier's prompt rows."""
    reusable = {block: i for i, block in enumerate(blocks) if not block[3]}
    sources = []
    if deployment and keep is not None:
        details = list(details)
        for (owner, seq, bank), retain in zip(details, keep, strict=True):
            key = owner, seq, bank, False
            if retain and key not in reusable:
                reusable[key] = len(blocks)
                blocks.append(key)
    for owner, seq, bank in details:
        key = (owner, seq, bank, False)
        if deployment and keep is None and key not in reusable:
            reusable[key] = len(blocks)
            blocks.append(key)
        sources.append(reusable.get(key))
    export = set(sources)
    groups = defaultdict(list)
    for i, (_, _, bank, latent) in enumerate(blocks):
        groups[bank, latent, i in export].append(i)
    return sources, export, groups


def prompt_layout(specs, box, hybrid, deployment, open_only_detail=False):
    """Match the single-owner grouping, including exact gate/detail ID reuse."""
    gates = [tuple(s[0]) for s in specs]
    if not hybrid:
        regions = (Region.questions(1, list(map(len, gates)), None),
                   Region.questions(1, [len(box)] if specs else [], None, box=True))
        return tuple((r.per_owner, r.stride, len(r.ends)) for r in regions), (0, 0, 0)
    blocks = [(0, seq, "sft", False) for seq in gates]
    if specs:
        blocks.append((0, tuple(box), "box", True))
    details = [(0, tuple(s[1]), "sft") for s in specs]
    sources, export, groups = group_prompts(blocks, details, deployment,
                                            [s[2] == "count" for s in specs] if open_only_detail else None)
    layout = tuple(((latent, keep), power_bucket(len(rows)),
                    power_bucket(max(len(blocks[i][1]) + int(latent) for i in rows)))
                   for (_, latent, keep), rows in groups.items())
    fresh = [len(detail[1]) for detail, src in zip(details, sources) if src is None]
    return (layout, power_bucket(len(export - {None})), power_bucket(len(gates))), (
        len(fresh), power_bucket(max(fresh, default=0)), len(specs) - len(fresh))


def _combine(a, b):
    return min(16, a[0] + b[0]), max(a[1], b[1]), min(16, a[2] + b[2])


def enumerate_buckets(trace, line, hybrid, window, capacity, grid, tokenize, policy, caps,
                      timeout_from="origin", open_only_detail=False):
    """Walk the actual window policy, retaining one representative per dispatch shape.

    A conditional entry records all child live widths in one call. Its outer key
    depends on the offered horizon, independent of the device gate outcomes.
    """
    plan = BucketPlan(capacity)
    logical = capacity
    deployment = line == "deployment"
    horizon, offers, spills = [], [], []
    expired_horizon = {}
    persistent_offers = 0
    retired = deque()
    retired_slots = 0
    lifetime = 2 * max(caps.values())
    first_spill = None
    spill_count = 0
    persistent_groups = set()
    previous = (0, 0, 0)
    members = sum(len(r.positions) for r in window.runs)
    sink = sum(len(r.positions) for r in window.runs if r.time < 0)
    cached = {}
    for frame, tick in enumerate(trace["ticks"]):
        indices = tick[3 if deployment else 2]
        ids = tuple(indices)
        if ids not in cached:
            specs = [trace["templates"][i] for i in ids]
            layout, firsts = prompt_layout(specs, trace["box"], hybrid, deployment, open_only_detail)
            cap = max((caps[s[2]] for s in specs), default=0)
            width = power_bucket(max((len(s[1]) + caps[s[2]] for s in specs), default=0))
            cached[ids] = layout, firsts, cap, width
        layout, firsts, cap, width = cached[ids]
        write = plan_write(window, [frame / 30], grid, tokenize, capacity=logical, **policy)
        logical = write.capacity
        length = len(write.axes[0])
        after = sum(len(r.positions) for r in write.window.runs)
        union = members + length
        directory = power_bucket(window_bucket(after))
        plan.directory_width = max(plan.directory_width, directory)
        plan.cache_width = max(plan.cache_width, width)
        stride = power_bucket(grid[0] * grid[1]) + 2 + max(8, power_bucket(len(write.stamps[0])))
        # With admission-based timeouts the oldest unadmitted origin can
        # retain its descriptor and retired slots beyond its original deadline.
        watermark = frame if first_spill is None else first_spill
        while retired and retired[0][0] <= watermark - lifetime + 1:
            retired_slots -= retired.popleft()[1]
        rotating = members - sink if write.shift else 0
        physical = writer_capacity(logical, members, retired_slots, rotating, stride)
        plan.capacity = max(plan.capacity, physical if hybrid else logical)
        retiring = rotating if write.shift else union - after
        if retiring:
            retired.append((frame, retiring))
            retired_slots += retiring

        if first_spill is not None:
            for end, n, _ in horizon:
                if first_spill <= end < frame:
                    expired_horizon[end] = expired_horizon.get(end, 0) + n
            # Only the newest 16 possible old cohorts can change a 16-row shape.
            expired_horizon = dict(sorted(expired_horizon.items(), reverse=True)[:16])
        horizon = [h for h in horizon if h[0] >= frame]
        offered = min(16, sum(n for _, n, _ in horizon))
        cont = min(16, sum(n for _, n, origin in horizon if deployment or origin != frame - 1))
        counts = {(offered, cont)}
        for n in expired_horizon.values():
            offered, cont = min(16, offered + n), min(16, cont + n)
            counts.add((offered, cont))
            if cont == 16:
                break
        variants = {previous}
        spills = [(deadline, group) for deadline, group in spills if deadline >= frame]
        for cohort in persistent_groups | {group for _, group in spills}:
            # Direct firsts are always present. An older FIFO cohort can
            # also appear at either promotion point, or expire between them.
            # Enumerate only through saturation of the real compaction limit.
            while True:
                expanded = variants | {_combine(v, cohort) for v in variants}
                if expanded == variants:
                    break
                variants = expanded
        if hybrid and deployment:
            for promoted_fresh, promoted_width, promoted in variants:
                slots = min(16, len(indices) + promoted + promoted_fresh)
                if slots:
                    fresh_width = max(firsts[1], promoted_width)
                    if open_only_detail and fresh_width:
                        plan.detail_heads.add((power_bucket(slots), fresh_width, bool(firsts[0]),
                                               bool(promoted_fresh), plan.directory_width, plan.cache_width))
                    else:
                        plan.heads.add(power_bucket(slots))
        for n, q, reused in variants:
            prior = power_bucket(n), q, power_bucket(reused)
            for offered, cont in counts:
                if hybrid:
                    key = (stride, power_bucket(window_bucket(union)), layout, offered, cont, prior,
                           plan.directory_width, plan.cache_width)
                else:
                    key = (length, window_bucket(union if indices else members), layout)
                if key not in plan.cases:
                    plan.cases[key] = Case(frame, window, indices, offered, cont, prior,
                                           plan.directory_width, plan.cache_width)
        if hybrid and indices:
            deadline = frame + 2 * cap
            horizon.append((deadline - 1, len(indices), frame))
            # Match AdmissionRows' host offer bound. An uncontended deployment
            # decision pays its first token on origin, before the next offer.
            offers = [(end, service, n) for end, service, n in offers if end > watermark and service > frame]
            possible = persistent_offers + sum(n for _, _, n in offers) + len(indices) > 16
            service = float("inf") if possible else frame + cap - int(deployment)
            if possible and timeout_from == "admission":
                persistent_offers = min(16, persistent_offers + len(indices))
            else:
                offers.append((deadline, service, len(indices)))
            if possible:
                if timeout_from == "admission":
                    first_spill = frame if first_spill is None else first_spill
                    spill_count += 1
                    plan.descriptors = max(plan.descriptors, power_bucket(spill_count + 17))
                    persistent_groups.add(firsts)
                else:
                    spills.append((deadline, firsts))
        previous = firsts if hybrid and not deployment else (0, 0, 0)
        window, members = write.window, after
    return plan
