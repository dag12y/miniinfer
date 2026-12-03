# SPDX-License-Identifier: Apache-2.0
"""Partition long contiguous KV views for the SM75 CUTLASS attention kernel."""

import torch


class PartitionMask:
    def __init__(self, columns, positions, heads, groups, block, dtype):
        self.width = columns.numel()
        self.block = block
        self.splits = self.width // block
        columns = columns.view(self.splits, block)
        valid = columns <= positions[:, None, None]
        # A wholly masked partition has undefined local softmax. Give it
        # one finite entry here, then assign it exactly zero mass at merge.
        live = valid[:, :, 0]
        valid = valid | ((~live[:, :, None]) & (columns % block == 0))
        bias = torch.zeros_like(valid, dtype=dtype).masked_fill_(~valid, -torch.inf)
        self.bias = bias.repeat_interleave(heads, 0).unsqueeze(2).expand(-1, -1, groups, -1)
        self.live = live.repeat_interleave(heads, 0).unsqueeze(2)

    def attend(self, queries, keys, values):
        rows, heads, groups, dim = queries.shape
        query = queries.reshape(rows * heads, 1, groups, dim).expand(-1, self.splits, -1, -1)
        # Keep the physical slot stride across the unused cache capacity.
        def partition(kv):
            return kv.view(rows * heads, -1, dim)[:, :self.width].unflatten(1, (self.splits, self.block))

        partial, lse, _, _ = torch.ops.aten._scaled_dot_product_efficient_attention(
            query, partition(keys), partition(values), self.bias, True
        )
        mass = lse[:, :, :groups].masked_fill(~self.live, -torch.inf).softmax(1)
        return (partial * mass.unsqueeze(-1)).sum(1).to(queries.dtype).reshape_as(queries)
