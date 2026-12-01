"""Replica-local immutable prompt blocks in a bounded device arena."""
from collections import OrderedDict

import torch


class PrefixCache:
    """The owning model instance, device and dtype define the cache namespace.

    Edges compare token tuples after the same parent. Eviction removes leaves
    only. Live slots own independent copies and can survive any eviction.
    """

    def __init__(self, model, capacity: int, block_size: int):
        self.block_size = block_size
        count = capacity // block_size
        self.pages = model.allocate_cache(count, block_size) if count else None
        self.free = list(reversed(range(count)))
        self.edges = {}
        self.parents = {}
        self.children = {}
        self.age = OrderedDict()
        self.evictions = 0

    def _path(self, tokens, limit):
        parent = -1
        path = []
        for end in range(self.block_size, limit + 1, self.block_size):
            key = (parent, tokens[end - self.block_size:end])
            page = self.edges.get(key)
            if page is None:
                break
            path.append(page)
            self.age.move_to_end(page)
            parent = page
        return path

    def restore(self, tokens, slot, cache):
        if self.pages is None:
            return 0
        # Recompute the final prompt token to obtain its vocabulary logits.
        path = self._path(tokens, len(tokens) - 1)
        if not path:
            return 0
        end = len(path) * self.block_size
        pages = torch.tensor(path, device=cache.keys.device)
        for source, dest in ((self.pages.keys, cache.keys), (self.pages.values, cache.values)):
            # [layers, pages, heads, block, dim] -> slot's contiguous positions
            blocks = source.index_select(1, pages).transpose(1, 2).flatten(2, 3)
            dest[:, slot, :, :end].copy_(blocks)
        return end

    def _allocate(self, parent):
        if self.free:
            return self.free.pop()
        for page in self.age:
            if self.children[page] == 0 and page != parent:
                break
        else:
            return None
        key = self.parents.pop(page)
        del self.edges[key], self.age[page]
        if key[0] >= 0:
            self.children[key[0]] -= 1
        self.evictions += 1
        return page

    def publish(self, tokens, slot, cache, end):
        if self.pages is None:
            return
        path = self._path(tokens, end)
        parent = path[-1] if path else -1
        start = len(path) * self.block_size
        new_pages = []
        for offset in range(start, end - self.block_size + 1, self.block_size):
            page = self._allocate(parent)
            if page is None:
                break
            key = (parent, tokens[offset:offset + self.block_size])
            self.edges[key] = page
            self.parents[page] = key
            self.children[page] = 0
            self.age[page] = None
            if parent >= 0:
                self.children[parent] += 1
            new_pages.append(page)
            parent = page
        if new_pages:
            indices = torch.tensor(new_pages, device=cache.keys.device)
            stop = start + len(new_pages) * self.block_size
            for source, dest in ((cache.keys, self.pages.keys), (cache.values, self.pages.values)):
                blocks = source[:, slot, :, start:stop].unflatten(2, (-1, self.block_size))
                dest.index_copy_(1, indices, blocks.transpose(1, 2))
