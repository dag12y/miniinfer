"""Reference paged KV storage with replica-local prompt sharing."""

from collections import OrderedDict
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch
from torch import Tensor

if TYPE_CHECKING:
    from .model import QwenModel


@dataclass(frozen=True)
class PagedBatch:
    write_pages: Tensor
    write_offsets: Tensor
    read_pages: Tensor
    read_offsets: Tensor

    def gather(self, layer: Tensor) -> Tensor:
        """Gather the batch's logical prefix in the layout SDPA expects."""
        return layer[self.read_pages, :, self.read_offsets].transpose(1, 2)


@dataclass
class _Slot:
    prompt: tuple[int, ...]
    pages: list[int] = field(default_factory=list)
    length: int = 0


class PagedKV:
    """Slot pages and the prefix trie hold independent references to one arena.

    Only complete prompt pages enter the trie. Appending tokens can only write
    to a private page. One replica thread owns the allocator and the tensors.
    """

    def __init__(
        self, model: "QwenModel", slots: int, capacity: int, block_size: int, prefix_capacity: int
    ):
        if slots < 1 or not 1 <= capacity <= model.config.max_position_embeddings:
            raise ValueError("Paged KV requires slots and a capacity within the model context")
        if block_size < 1 or prefix_capacity < 0:
            raise ValueError("Paged KV requires a positive block size and nonnegative prefix capacity")
        self.slot_count = slots
        self.capacity = capacity
        self.block_size = min(block_size, capacity)
        self.prefix_limit = prefix_capacity // block_size if block_size <= capacity else 0
        pages_per_slot = (capacity + self.block_size - 1) // self.block_size
        page_count = slots * pages_per_slot + self.prefix_limit
        storage = model.allocate_cache(page_count, self.block_size)
        self.keys, self.values = storage.keys, storage.values
        self.pages = storage if self.prefix_limit else None
        self._slots: list[_Slot | None] = [None] * slots
        self._free = list(reversed(range(page_count)))
        self._refs = [0] * page_count
        self.edges: dict[tuple[int, tuple[int, ...]], int] = {}
        self._parents: dict[int, tuple[int, tuple[int, ...]]] = {}
        self._children: dict[int, int] = {}
        self._age: OrderedDict[int, None] = OrderedDict()
        self.evictions = 0

    def _slot(self, slot: int) -> _Slot | None:
        if not 0 <= slot < self.slot_count:
            raise ValueError("Slot is outside the paged cache")
        return self._slots[slot]

    def _drop_ref(self, page: int) -> None:
        self._refs[page] -= 1
        if self._refs[page] == 0:
            self._free.append(page)

    def _take_page(self) -> int:
        page = self._free.pop()
        self._refs[page] = 1
        return page

    def restore(self, tokens: tuple[int, ...], slot: int, cache: "PagedKV") -> int:
        if cache is not self:
            raise ValueError("Paged prefix restore must use its own cache")
        if self._slot(slot) is not None:
            raise ValueError("Paged slot is already active")
        if not 1 <= len(tokens) <= self.capacity:
            raise ValueError("Prompt must fit the paged cache")
        entry = _Slot(tokens)
        self._slots[slot] = entry
        parent = -1
        # Leave the last prompt token to produce logits for the first decode.
        for start in range(0, len(tokens) - self.block_size, self.block_size):
            parent = self.edges.get((parent, tokens[start : start + self.block_size]), -1)
            if parent < 0:
                break
            self._age.move_to_end(parent)
            self._refs[parent] += 1
            entry.pages.append(parent)
        entry.length = len(entry.pages) * self.block_size
        return entry.length

    def _evict_leaf(self, parent: int) -> bool:
        for page in self._age:
            if self._children[page] == 0 and page != parent:
                break
        else:
            return False
        edge = self._parents.pop(page)
        del self.edges[edge], self._children[page], self._age[page]
        if edge[0] >= 0:
            self._children[edge[0]] -= 1
        self._drop_ref(page)
        self.evictions += 1
        return True

    def publish(self, tokens: tuple[int, ...], slot: int, cache: "PagedKV", end: int) -> None:
        if cache is not self:
            raise ValueError("Paged prefix publication must use its own cache")
        entry = self._slot(slot)
        if entry is None or entry.prompt != tokens or not 0 <= end <= min(len(tokens), entry.length):
            raise ValueError("Only fully computed prompt blocks can be published")
        if self.pages is None:
            return
        parent = -1
        for block in range(end // self.block_size):
            offset = block * self.block_size
            edge = (parent, tokens[offset : offset + self.block_size])
            local_page = entry.pages[block]
            shared_page = self.edges.get(edge)
            if shared_page is None:
                if len(self.edges) == self.prefix_limit and not self._evict_leaf(parent):
                    break
                shared_page = local_page
                self._refs[shared_page] += 1
                self.edges[edge] = shared_page
                self._parents[shared_page] = edge
                self._children[shared_page] = 0
                self._age[shared_page] = None
                if parent >= 0:
                    self._children[parent] += 1
            else:
                self._age.move_to_end(shared_page)
                if shared_page != local_page:
                    self._refs[shared_page] += 1
                    entry.pages[block] = shared_page
                    self._drop_ref(local_page)
            parent = shared_page

    def release(self, slot: int) -> None:
        entry = self._slot(slot)
        if entry is not None:
            for page in entry.pages:
                self._drop_ref(page)
            self._slots[slot] = None

    def prepare(
        self,
        slots: Tensor,
        starts: Tensor,
        ends: Tensor,
        batch_rows: Tensor,
        write_positions: Tensor,
        prefix_width: int,
    ) -> PagedBatch:
        """Reserve private pages and resolve logical indices once per forward."""
        entries = [self._slot(slot) for slot in slots.tolist()]
        for entry, start in zip(entries, starts.tolist(), strict=True):
            if entry is None or entry.length != start:
                raise ValueError("Paged writes must append at the active slot's current length")
        page_width = (prefix_width + self.block_size - 1) // self.block_size
        table = []
        for entry, end in zip(entries, ends.tolist(), strict=True):
            assert entry is not None
            needed = (end + self.block_size - 1) // self.block_size
            while len(entry.pages) < needed:
                entry.pages.append(self._take_page())
            # Other rows' longer prefixes may reach past these live pages. The
            # attention mask hides those positions, so use an in-bounds page.
            active = entry.pages[:needed]
            table.append(active + [active[0]] * (page_width - needed))
        table_cpu = torch.tensor(table, dtype=torch.long, device="cpu")
        device = self.keys.device
        physical_writes = table_cpu[batch_rows, write_positions // self.block_size]
        write_offsets = write_positions % self.block_size
        table_device = table_cpu.to(device, non_blocking=True)
        positions = torch.arange(prefix_width, device=device)
        return PagedBatch(
            write_pages=physical_writes.to(device, non_blocking=True),
            write_offsets=write_offsets.to(device, non_blocking=True),
            read_pages=table_device.index_select(1, positions // self.block_size),
            read_offsets=positions % self.block_size,
        )

    def commit(self, slots: Tensor, ends: Tensor) -> None:
        for slot, end in zip(slots.tolist(), ends.tolist(), strict=True):
            entry = self._slots[slot]
            assert entry is not None
            entry.length = end
