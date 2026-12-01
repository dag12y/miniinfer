"""Qwen2.5 inference and its contiguous KV cache."""

import json
from dataclasses import dataclass, fields
from pathlib import Path

import torch
from safetensors import safe_open
from torch import Tensor, nn
from torch.nn import functional as F

from .paged import PagedBatch, PagedKV

_MAX_MASKED_ATTENTION_SCORES = 16 * 1024 * 1024
_MAX_CAUSAL_ATTENTION_SCORES = 64 * 1024 * 1024


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    max_position_embeddings: int
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10_000.0
    tie_word_embeddings: bool = False

    def __post_init__(self) -> None:
        dimensions = (
            self.vocab_size,
            self.hidden_size,
            self.intermediate_size,
            self.num_hidden_layers,
            self.num_attention_heads,
            self.num_key_value_heads,
            self.max_position_embeddings,
        )
        if any(value <= 0 for value in dimensions):
            raise ValueError("Model dimensions and context length must be positive")
        if self.hidden_size % self.num_attention_heads or self.head_dim % 2:
            raise ValueError("Hidden size must divide into even-sized attention heads")
        if self.num_attention_heads % self.num_key_value_heads:
            raise ValueError("Query heads must divide evenly into KV head groups")
        if self.rms_norm_eps <= 0 or self.rope_theta <= 0:
            raise ValueError("RMSNorm epsilon and RoPE theta must be positive")

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @classmethod
    def from_pretrained(cls, path: str | Path) -> "ModelConfig":
        data = json.loads((Path(path) / "config.json").read_text(encoding="utf-8"))
        if data.get("model_type") != "qwen2":
            raise ValueError("The checkpoint must use the Qwen2 architecture")
        if data.get("hidden_act", "silu") != "silu":
            raise ValueError("Qwen2 checkpoints must use SiLU")
        rope = data.get("rope_parameters") or data.get("rope_scaling") or {}
        if rope.get("rope_type", rope.get("type", "default")) != "default":
            raise ValueError("Scaled RoPE is unsupported")
        if rope.get("partial_rotary_factor", data.get("partial_rotary_factor", 1.0)) != 1.0:
            raise ValueError("Partial rotary embeddings are unsupported")
        if "rope_theta" in rope:
            data["rope_theta"] = rope["rope_theta"]
        if data.get("use_sliding_window") or set(data.get("layer_types") or []) - {"full_attention"}:
            raise ValueError("The checkpoint must use full attention")
        if data.get("quantization_config"):
            raise ValueError("Quantized checkpoints are unsupported")
        data.setdefault("num_key_value_heads", data["num_attention_heads"])
        config = cls(**{field.name: data[field.name] for field in fields(cls) if field.name in data})
        if data.get("head_dim", config.head_dim) != config.head_dim:
            raise ValueError("Explicit head size must match hidden size divided by query heads")
        return config


@dataclass
class KVCache:
    """Keys and values laid out as [layers, slots, KV heads, positions, head size]."""

    keys: Tensor
    values: Tensor

    decode_kv: str = "gather"
    view_steps: int = 0
    gather_steps: int = 0


def _decode_runs(ordered: list[int]) -> tuple[tuple[slice, slice], ...]:
    """Basic slices in sorted slot order. Limit fragmented batches to two SDPA calls."""
    stride = ordered[1] - ordered[0] if len(ordered) > 1 else 1
    if ordered == list(range(ordered[0], ordered[-1] + 1, stride)):
        return ((slice(0, len(ordered)), slice(ordered[0], ordered[-1] + 1, stride)),)
    breaks = [i for i in range(1, len(ordered)) if ordered[i] != ordered[i - 1] + 1]
    if len(breaks) == 1:
        cut = breaks[0]
        return (
            (slice(0, cut), slice(ordered[0], ordered[cut - 1] + 1)),
            (slice(cut, len(ordered)), slice(ordered[cut], ordered[-1] + 1)),
        )
    return ()


@dataclass(frozen=True)
class _AttentionLayout:
    slots: Tensor
    write_slots: Tensor
    write_positions: Tensor
    batch_rows: Tensor
    token_columns: Tensor
    prefix_width: int
    mask: Tensor | None
    causal: bool
    positions: Tensor
    query_block_size: int
    paged: PagedBatch | None
    runs: tuple[tuple[slice, slice], ...]
    direct_write: bool


class _RMSNorm(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(config.hidden_size))
        self.eps = config.rms_norm_eps

    def forward(self, hidden: Tensor) -> Tensor:
        hidden_float = hidden.float()
        inverse_rms = torch.rsqrt(hidden_float.square().mean(dim=-1, keepdim=True) + self.eps)
        return self.weight * (hidden_float * inverse_rms).to(hidden.dtype)


def _apply_rope(states: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    first, second = states.chunk(2, dim=-1)
    rotated = torch.cat((-second, first), dim=-1)
    return states * cos + rotated * sin


class _Attention(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.head_dim = config.head_dim
        self.groups = config.num_attention_heads // config.num_key_value_heads
        query_width = config.num_attention_heads * self.head_dim
        kv_width = config.num_key_value_heads * self.head_dim
        self.q_proj = nn.Linear(config.hidden_size, query_width, bias=True)
        self.k_proj = nn.Linear(config.hidden_size, kv_width, bias=True)
        self.v_proj = nn.Linear(config.hidden_size, kv_width, bias=True)
        self.o_proj = nn.Linear(query_width, config.hidden_size, bias=False)

    def forward(
        self,
        hidden: Tensor,
        cos: Tensor,
        sin: Tensor,
        keys: Tensor,
        values: Tensor,
        layout: _AttentionLayout,
    ) -> Tensor:
        batch, width, _ = hidden.shape
        queries = self.q_proj(hidden).reshape(batch, width, -1, self.head_dim)
        new_keys = self.k_proj(hidden).reshape(batch, width, -1, self.head_dim)
        new_values = self.v_proj(hidden).reshape(batch, width, -1, self.head_dim)
        queries = _apply_rope(queries, cos, sin).transpose(1, 2)
        new_keys = _apply_rope(new_keys, cos, sin)

        if layout.direct_write:
            keys[layout.write_slots, :, layout.write_positions] = new_keys[:, 0]
            values[layout.write_slots, :, layout.write_positions] = new_values[:, 0]
        else:
            keys[layout.write_slots, :, layout.write_positions] = new_keys[
                layout.batch_rows, layout.token_columns
            ]
            values[layout.write_slots, :, layout.write_positions] = new_values[
                layout.batch_rows, layout.token_columns
            ]
        if layout.runs:
            queries = queries.reshape(batch, -1, self.groups, self.head_dim)
            parts = [
                F.scaled_dot_product_attention(
                    queries[rows],
                    keys[physical, :, : layout.prefix_width],
                    values[physical, :, : layout.prefix_width],
                    attn_mask=None if layout.mask is None else layout.mask[rows],
                )
                for rows, physical in layout.runs
            ]
            attended = parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)
            return self.o_proj(attended.reshape(batch, 1, -1))
        if layout.paged is None:
            active_keys = keys[:, :, : layout.prefix_width].index_select(0, layout.slots)
            active_values = values[:, :, : layout.prefix_width].index_select(0, layout.slots)
        else:
            active_keys = layout.paged.gather(keys)
            active_values = layout.paged.gather(values)
        if width == 1:
            # All query heads at this position share the same mask. Use the
            # query-length axis for groups so decode doesn't expand the KV heads.
            grouped_queries = queries.reshape(batch, -1, self.groups, self.head_dim)
            attended = F.scaled_dot_product_attention(
                grouped_queries, active_keys, active_values, attn_mask=layout.mask
            )
            return self.o_proj(attended.reshape(batch, 1, -1))

        if self.groups > 1:
            active_keys = active_keys.repeat_interleave(self.groups, dim=1)
            active_values = active_values.repeat_interleave(self.groups, dim=1)
        if layout.query_block_size < width:
            # Bound temporary score storage if masked SDPA dispatches to its math kernel.
            prefix = torch.arange(layout.prefix_width, device=queries.device)
            blocks = []
            for start in range(0, width, layout.query_block_size):
                stop = start + layout.query_block_size
                mask = prefix <= layout.positions[:, None, start:stop, None]
                block = F.scaled_dot_product_attention(
                    queries[:, :, start:stop], active_keys, active_values, attn_mask=mask
                )
                blocks.append(block)
            attended = torch.cat(blocks, dim=2)
        else:
            attended = F.scaled_dot_product_attention(
                queries, active_keys, active_values, attn_mask=layout.mask, is_causal=layout.causal
            )
        return self.o_proj(attended.transpose(1, 2).reshape(batch, width, -1))


class _MLP(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, hidden: Tensor) -> Tensor:
        return self.down_proj(F.silu(self.gate_proj(hidden)) * self.up_proj(hidden))


class _DecoderLayer(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.self_attn = _Attention(config)
        self.mlp = _MLP(config)
        self.input_layernorm = _RMSNorm(config)
        self.post_attention_layernorm = _RMSNorm(config)

    def forward(
        self,
        hidden: Tensor,
        cos: Tensor,
        sin: Tensor,
        keys: Tensor,
        values: Tensor,
        layout: _AttentionLayout,
    ) -> Tensor:
        hidden = hidden + self.self_attn(self.input_layernorm(hidden), cos, sin, keys, values, layout)
        return hidden + self.mlp(self.post_attention_layernorm(hidden))


class _Decoder(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(_DecoderLayer(config) for _ in range(config.num_hidden_layers))
        self.norm = _RMSNorm(config)


class QwenModel(nn.Module):
    """Inference-only Qwen2.5 model with a caller-managed cache per request slot."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.model = _Decoder(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

    @property
    def device(self) -> torch.device:
        return self.model.embed_tokens.weight.device

    @property
    def dtype(self) -> torch.dtype:
        return self.model.embed_tokens.weight.dtype

    @classmethod
    @torch.inference_mode()
    def from_pretrained(
        cls,
        path: str | Path,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> "QwenModel":
        """Load an unsharded or indexed sharded safetensors checkpoint."""
        if not dtype.is_floating_point:
            raise ValueError("Model dtype must be floating point")
        directory = Path(path)
        config = ModelConfig.from_pretrained(directory)
        index_path = directory / "model.safetensors.index.json"
        weight_map = None
        if index_path.is_file():
            weight_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
            for shard in weight_map.values():
                if (
                    not isinstance(shard, str)
                    or Path(shard).name != shard
                    or Path(shard).suffix != ".safetensors"
                ):
                    raise ValueError(f"Invalid checkpoint shard filename {shard!r}")
            shards = sorted(set(weight_map.values()))
        else:
            shards = ["model.safetensors"]

        with torch.device("meta"):
            model = cls(config).to(dtype=dtype)
        model.to_empty(device=device)
        if config.tie_word_embeddings:
            model.lm_head.weight = model.model.embed_tokens.weight
        parameters = dict(model.named_parameters(remove_duplicate=False))

        seen = set()
        for shard in shards:
            with safe_open(directory / shard, framework="pt", device="cpu") as weights:
                for name in weights.keys():
                    if name in seen:
                        raise ValueError(f"Duplicate checkpoint tensor {name}")
                    if weight_map is not None and weight_map.get(name) != shard:
                        raise ValueError(f"Checkpoint index does not match the shard for {name}")
                    if name not in parameters:
                        raise ValueError(f"Unexpected checkpoint tensor {name}")
                    parameter = parameters[name]
                    tensor = weights.get_tensor(name)
                    if tensor.shape != parameter.shape or not tensor.is_floating_point():
                        raise ValueError(f"Invalid checkpoint tensor {name}")
                    # The embedding is canonical when a tied checkpoint stores both names.
                    if not (
                        config.tie_word_embeddings
                        and name == "lm_head.weight"
                        and "model.embed_tokens.weight" in seen
                    ):
                        parameter.copy_(tensor)
                    seen.add(name)

        if weight_map is not None and seen != weight_map.keys():
            raise ValueError("Some tensors listed in the checkpoint index were not found")
        tied_names = {"lm_head.weight", "model.embed_tokens.weight"}
        if config.tie_word_embeddings and seen.intersection(tied_names):
            seen.update(tied_names)
        missing = parameters.keys() - seen
        if missing:
            raise ValueError(f"Missing checkpoint tensors: {', '.join(sorted(missing))}")
        return model.eval()

    def allocate_cache(self, slots: int, capacity: int, *, decode_kv: str = "gather") -> KVCache:
        config = self.config
        if slots < 1 or not 1 <= capacity <= config.max_position_embeddings:
            raise ValueError("Cache requires at least one slot and a capacity within the model context")
        shape = (config.num_hidden_layers, slots, config.num_key_value_heads, capacity, config.head_dim)
        keys = torch.zeros(shape, device=self.device, dtype=self.dtype)
        if decode_kv not in ("gather", "view"):
            raise ValueError("decode_kv must be gather or view")
        return KVCache(keys, torch.zeros_like(keys), decode_kv)

    @torch.inference_mode()
    def forward(
        self,
        input_ids: Tensor,
        cache: KVCache | PagedKV,
        slots: Tensor,
        starts: Tensor,
        lengths: Tensor,
        *,
        output_rows: list[int] | None = None,
    ) -> Tensor:
        """Append right-padded tokens and return the last valid logits for each row.

        Each slot must be unique within the batch and contain the prefix through
        its start offset. Metadata may reside on the CPU or model device.
        output_rows optionally restricts the projection to rows needing a next token.
        """
        if input_ids.ndim != 2 or input_ids.dtype != torch.long or not input_ids.numel():
            raise ValueError("Input IDs must be a nonempty [batch, tokens] LongTensor")
        batch, width = input_ids.shape
        if any(
            tensor.shape != (batch,) or tensor.dtype != torch.long for tensor in (slots, starts, lengths)
        ):
            raise ValueError("Slots, starts, and lengths must be batch-sized LongTensors")
        if slots.device == starts.device == lengths.device and slots.device.type != "cpu":
            slots, starts, lengths = torch.stack((slots, starts, lengths)).cpu().unbind()
        else:
            slots, starts, lengths = slots.cpu(), starts.cpu(), lengths.cpu()
        paged_cache = cache if isinstance(cache, PagedKV) else None
        slot_count = paged_cache.slot_count if paged_cache is not None else cache.keys.shape[1]
        if torch.any(slots < 0) or torch.any(slots >= slot_count) or slots.unique().numel() != batch:
            raise ValueError("Batch slots must be distinct and within the cache")
        capacity = paged_cache.capacity if paged_cache is not None else cache.keys.shape[3]
        capacity = min(capacity, self.config.max_position_embeddings)
        if (
            torch.any(starts < 0)
            or torch.any(lengths < 1)
            or torch.any(lengths > width)
            or torch.any(starts > capacity - lengths)
        ):
            raise ValueError("Token ranges must fit the input width and context capacity")

        # Plan on the host once. All layers share this ordering. Restore caller
        # order on the small hidden states before the vocabulary projection.
        runs = ()
        inverse = None
        direct_write = width == 1 and paged_cache is None and cache.decode_kv == "view"
        if direct_write:
            physical_slots = slots.tolist()
            ordered = sorted(physical_slots)
            runs = _decode_runs(ordered)
            if runs and physical_slots != ordered:
                order = slots.argsort()
                inverse = order.argsort()
                slots, starts, lengths = slots[order], starts[order], lengths[order]
                input_ids = input_ids.index_select(0, order.to(input_ids.device))
        if width == 1 and paged_cache is None:
            if runs:
                cache.view_steps += 1
            else:
                cache.gather_steps += 1
        ends = starts + lengths
        prefix_width = int(ends.max())
        columns = torch.arange(width, device="cpu")
        valid = columns < lengths[:, None]
        batch_rows, token_columns = valid.nonzero(as_tuple=True)
        last_columns = lengths - 1
        # Pad positions reuse the last valid position and never produce KV entries.
        positions = starts[:, None] + torch.minimum(columns, last_columns[:, None])
        device = self.device
        # Zero-start batches can use the implicit causal mask even with right padding.
        # A valid query only sees positions before the padding starts.
        causal = bool(torch.all(starts == 0))
        uniform_decode = width == 1 and bool(torch.all(ends == prefix_width))
        device_positions = positions.to(device, non_blocking=True)
        mask = None
        scores_per_query = batch * self.config.num_attention_heads * prefix_width
        # Fused causal SDPA handles the common prefill efficiently. Extremely
        # wide batches are also bounded if the math kernel is selected.
        score_limit = _MAX_CAUSAL_ATTENTION_SCORES if causal else _MAX_MASKED_ATTENTION_SCORES
        query_block_size = max(1, score_limit // scores_per_query)
        if not (causal or uniform_decode) and query_block_size >= width:
            mask = torch.arange(prefix_width, device=device) <= device_positions[:, None, :, None]
        write_positions = positions[batch_rows, token_columns]
        paged = None
        if paged_cache is not None:
            paged = paged_cache.prepare(slots, starts, ends, batch_rows, write_positions, prefix_width)
        layout = _AttentionLayout(
            slots=slots.to(device, non_blocking=True),
            write_slots=(
                paged.write_pages if paged is not None else slots[batch_rows].to(device, non_blocking=True)
            ),
            write_positions=(
                paged.write_offsets if paged is not None else write_positions.to(device, non_blocking=True)
            ),
            batch_rows=batch_rows.to(device, non_blocking=True),
            token_columns=token_columns.to(device, non_blocking=True),
            prefix_width=prefix_width,
            mask=mask,
            causal=causal,
            positions=device_positions,
            query_block_size=query_block_size,
            paged=paged,
            runs=runs,
            direct_write=direct_write,
        )

        input_ids = input_ids.to(device, non_blocking=True)
        if not torch.all(valid):
            input_ids = input_ids.masked_fill(~valid.to(device, non_blocking=True), 0)
        hidden = self.model.embed_tokens(input_ids)
        frequency_indices = torch.arange(0, self.config.head_dim, 2, device=device, dtype=torch.float32)
        inv_freq = 1.0 / (self.config.rope_theta ** (frequency_indices / self.config.head_dim))
        angles = device_positions.float()[:, :, None] * inv_freq
        angles = torch.cat((angles, angles), dim=-1).unsqueeze(2)
        cos = angles.cos().to(self.dtype)
        sin = angles.sin().to(self.dtype)
        for layer_index, layer in enumerate(self.model.layers):
            hidden = layer(hidden, cos, sin, cache.keys[layer_index], cache.values[layer_index], layout)
        if output_rows == []:
            logits = hidden.new_empty((0, self.config.vocab_size))
        else:
            rows = (
                torch.arange(batch) if output_rows is None else torch.tensor(output_rows, dtype=torch.long)
            )
            if inverse is not None:
                rows = inverse[rows]
            last_hidden = hidden[
                rows.to(device, non_blocking=True), last_columns[rows].to(device, non_blocking=True)
            ]
            logits = self.lm_head(self.model.norm(last_hidden))
        if paged_cache is not None:
            paged_cache.commit(slots, ends)
        return logits
