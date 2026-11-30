"""Host-side work descriptors for one grouped projection. All offsets are in elements.

Each column below is a plane of int32 slots, shared by the producer and add kernels.
0..2 are exclusive tile, producer and packed-work ends, 3..5 their starts.
6..10 are first row, end row, column offset, projection width and FP32 scale bits.
11 is the producer tile height (zero denotes a residual gap), 12..13 the A/B formats.
14..17 are the low/high words of the two weight addresses. PreparedRoutes owns the weights.
"""

from dataclasses import dataclass
import struct

import numpy as np
import torch


def ceildiv(n, d):
    return (n + d - 1) // d


@dataclass
class Layout:
    # Columns are contiguous across slots so a CTA can find its group in one reduction.
    table: torch.Tensor
    tiles: int
    producers: int
    work: int
    stripes: int
    packed: bool
    a_format: int  # 0: FP32, 1: pre-split BF16, -1: mixed

    @property
    def launch_shape(self):
        return self.tiles, self.producers, self.work, self.stripes, self.packed, self.a_format, self.slots

    @property
    def slots(self):
        return self.table.shape[1]


def pack_layout(pairs, rows, width, residual, tile):
    groups, gaps = [], []
    tiles = producers = work = stripes = 0
    formats = set()
    packed = True
    for first, end, offset, a, b, scale in pairs:
        if first == end:
            continue
        n = b.size(-2)
        pb = b.ndim == 3
        pa = a.dtype == torch.bfloat16
        formats.add(int(pa))
        packed &= pb
        m = tile.rank_rows if pb and end - first >= 320 else 16
        stop = tiles + ceildiv(end - first, 16)
        limit = producers + ceildiv(end - first, m)
        work_end = work + (stop - tiles) * ceildiv(n, 128 * tile.stripes)
        ap, bp = a.data_ptr(), b.data_ptr()
        scale_bits, = struct.unpack("=I", struct.pack("=f", scale))
        groups.append((stop, limit, work_end, tiles, producers, work, first, end,
                       offset, n, scale_bits, m, pa, pb, ap & 0xffffffff, ap >> 32,
                       bp & 0xffffffff, bp >> 32))
        tiles, producers, work = stop, limit, work_end
        stripes = max(stripes, ceildiv(n, 128))
    if not groups:
        return None
    if residual and packed:
        # Residual fusion is used only for one full-width projection.
        first = 0
        for start, stop in sorted((p[0], p[1]) for p in pairs if p[0] < p[1]) + [(rows, rows)]:
            if first < start:
                limit = work + ceildiv((start - first) * width, 1024)
                gaps.append((0x7fffffff, 0x7fffffff, limit, 0, 0, work, first, start,
                             0, width, 0, 0, 0, 0, 0, 0, 0, 0))
                work = limit
            first = stop
    # Reserve the worst case (one gap per group plus the trailing gap) within
    # the group-count bucket. A change in gap count never changes the signature.
    # A minimum of four also keeps every subtable 16-byte aligned when batched.
    group_slots = max(4, 1 << (len(groups) - 1).bit_length())
    slots = group_slots * 4 if residual and packed else group_slots
    data = np.zeros((slots, 18), dtype=np.uint32)
    data[:, :3] = 0x7fffffff
    records = groups + gaps
    data[:len(records)] = records
    table = torch.from_numpy(data.T.copy().view(np.int32))
    return Layout(table, tiles, producers, work, stripes, packed,
                  formats.pop() if len(formats) == 1 else -1)


def stage_layouts(layouts, device, buffer=None):
    """One ordered copy for the whole traversal. CUDA's pinned allocator tracks the copy event."""
    if not layouts:
        return buffer
    size = sum(layout.table.numel() for layout in layouts)
    if buffer is None or buffer.numel() < size:
        buffer = torch.empty(size, dtype=torch.int32, device=device)
    host = torch.cat([layout.table.flatten() for layout in layouts])
    buffer[:size].copy_(host.pin_memory() if buffer.is_cuda else host, non_blocking=True)
    offset = 0
    for layout in layouts:
        shape = layout.table.shape
        length = layout.table.numel()
        layout.table = buffer[offset:offset + length].view(shape)
        offset += length
    return buffer
