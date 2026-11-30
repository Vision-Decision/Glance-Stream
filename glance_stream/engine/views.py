"""Device-owned translations for the opt-in writer. All methods run on its service stream."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class WriteDirectory:
    translation: torch.Tensor
    old: torch.Tensor
    append: torch.Tensor
    post: torch.Tensor
    copy_from: torch.Tensor
    copy_to: torch.Tensor
    decoder_append: torch.Tensor


class VersionedSlots:
    """Logical run addresses can be recycled immediately. Physical addresses cannot.

    All owners use the same write layout and independent snapshot descriptors.
    Refcounts include one pin per descriptor, regardless of its sibling count.
    """

    def __init__(self, capacity, logical, physical, batch, limit=16, descriptors=None):
        self.logical_width = None  # set for pre-sized paced storage
        self.batch, self.limit = batch, limit
        self.pins = physical.new_zeros(capacity)
        self.generations = physical.new_zeros(capacity)
        self.translation = physical.new_zeros(capacity)
        self.translation[logical] = physical
        self.members = torch.zeros_like(self.pins, dtype=torch.bool)
        self.members[physical] = True
        # Descriptor 0 is a permanent finite dummy.
        shape = (batch, (limit if descriptors is None else descriptors) + 1)
        self.directory = physical.new_zeros((*shape, 1))
        self.versions = torch.zeros_like(self.directory)
        self.width = physical.new_zeros(shape)
        self.position = physical.new_zeros(shape)
        self.epoch = physical.new_zeros(shape)
        self.readers = physical.new_zeros(shape)
        self.slab_generation = 0

    def grow(self, capacity, width):
        pad = capacity - self.pins.numel()
        if pad > 0:
            for name in ("pins", "generations", "members", "translation"):
                setattr(self, name, F.pad(getattr(self, name), (0, pad)))
            self.slab_generation += 1
        pad = width - self.directory.size(-1)
        if pad > 0:
            self.directory = F.pad(self.directory, (0, pad))
            self.versions = F.pad(self.versions, (0, pad))

    def grow_descriptors(self, count):
        pad = count + 1 - self.readers.size(1)
        if pad > 0:
            for name in ("directory", "versions"):
                setattr(self, name, F.pad(getattr(self, name), (0, 0, 0, pad)))
            for name in ("width", "position", "epoch", "readers"):
                setattr(self, name, F.pad(getattr(self, name), (0, pad)))

    def stage(self, old, append, post, rotate, padding=0):
        # Reserve both the append and fresh versions before any caller writes.
        # Copy all rotating keys on a rebase so a failed forward is reversible.
        count = len(rotate) + len(append) + padding
        available = ~self.members & (self.pins == 0)
        torch._assert_async(available.sum() >= count, "versioned writer reservation exhausted")
        free = torch.argsort((~available).int(), stable=True)[:count]
        target, decoder_append = free.split((len(rotate), len(append) + padding))
        dest = decoder_append[:len(append)]
        mapping = self.translation.clone()
        mapping[rotate] = target
        mapping[append] = dest
        return WriteDirectory(mapping, mapping[old], dest, mapping[post], self.translation[rotate], target, decoder_append)

    def commit(self, write):
        self.translation = write.translation
        self.members.zero_()
        self.members[write.post] = True
        self.generations[write.append] += 1
        self.generations[write.copy_to] += 1

    def room(self, post, writer_budget):
        # Keep space for an entire new writer, its pending rebase and append.
        union = (self.pins > 0).sum() + (self.pins[post] == 0).sum()
        return union + writer_budget <= len(self.pins)

    def acquire(self, owner, post, readers, position, epoch):
        # A descriptor is shared by all live and waiting siblings of this origin.
        free = self.readers[owner, 1:] == 0
        torch._assert_async(free.any() | (readers == 0), "snapshot descriptor capacity exhausted")
        handle = free.int().argmax().reshape(1) + 1
        handle = torch.where(readers > 0, handle, 0)
        self.directory[owner, handle, : len(post)] = post
        self.versions[owner, handle, : len(post)] = self.generations[post]
        self.width[owner, handle] = torch.where(readers > 0, len(post), 0)
        self.position[owner, handle] = position
        self.epoch[owner, handle] = epoch
        self.readers[owner, handle] = readers
        self.pins.index_add_(0, post, (readers > 0).long().expand_as(post))
        return handle

    def check(self):
        from glance_stream.engine.bounds import indices

        indices(self.directory, len(self.pins), "snapshot directory")
        valid = torch.arange(self.directory.size(-1), device=self.pins.device) < self.width[..., None]
        generation = self.generations[self.directory]
        torch._assert_async(((~valid) | (self.versions == generation)).all(), "stale slot generation")
        torch._assert_async((self.pins >= 0).all() & (self.readers >= 0).all(), "negative snapshot refcount")

    def release(self, owner, handles, mask):
        lost = torch.zeros_like(self.readers[owner])
        lost.scatter_add_(0, handles, mask.long())
        last = (lost > 0) & (self.readers[owner] == lost)
        self.readers[owner].sub_(lost)
        width = self.directory.size(-1)
        if self.pins.is_cuda:
            from glance_stream.engine.frozen_attention import unpin

            unpin[(self.readers.size(1), (width + 255) // 256)](
                self.directory[owner], self.width[owner], last, self.pins, width, 256
            )
            self.width[owner].masked_fill_(last, 0)
            return
        valid = torch.arange(width, device=handles.device) < self.width[owner, :, None]
        delta = -(last[:, None] & valid).long()
        self.pins.scatter_add_(0, self.directory[owner].flatten(), delta.flatten())
        self.width[owner].masked_fill_(last, 0)
