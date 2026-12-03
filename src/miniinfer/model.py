"""Qwen2.5 inference and its contiguous KV cache."""

import json
import os
from dataclasses import dataclass, fields
from pathlib import Path

import torch
from safetensors import safe_open
from torch import Tensor, nn
from torch.nn import functional as F

from .awq import AWQLinear, validate_awq_config
from .paged import PagedBatch, PagedKV
from .partition_attention import PartitionMask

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
    def from_pretrained(cls, path: str | Path, *, awq: bool = False) -> "ModelConfig":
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
        if awq:
            validate_awq_config(data.get("quantization_config"))
        elif data.get("quantization_config"):
            raise ValueError("Quantized checkpoints are unsupported")
        data.setdefault("num_key_value_heads", data["num_attention_heads"])
        config = cls(**{field.name: data[field.name] for field in fields(cls) if field.name in data})
        if data.get("head_dim", config.head_dim) != config.head_dim:
            raise ValueError("Explicit head size must match hidden size divided by query heads")
        return config


@dataclass(frozen=True)
class ModelOptions:
    """Independently selectable execution choices. Defaults preserve the original graph."""

    fused_norm: bool = False
    fused_qkv: bool = False
    fused_mlp: bool = False
    compact_decode: bool = False
    awq: bool = False
    pad_head: bool = False


@dataclass
class KVCache:
    """Keys and values laid out as [layers, slots, KV heads, positions, head size]."""

    keys: Tensor
    values: Tensor

    decode_kv: str = "gather"
    view_steps: int = 0
    gather_steps: int = 0
    graph_steps: int = 0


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
    batch_rows: Tensor | None
    token_columns: Tensor | None
    prefix_width: int
    mask: Tensor | None
    causal: bool
    positions: Tensor
    query_block_size: int
    paged: PagedBatch | None
    runs: tuple[tuple[slice, slice], ...]
    direct_write: bool
    grouped_prefill: bool


class _RMSNorm(nn.Module):
    def __init__(self, config: ModelConfig, fused: bool = False):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(config.hidden_size))
        self.eps = config.rms_norm_eps
        self.fused = fused

    def forward(self, hidden: Tensor) -> Tensor:
        if self.fused:
            weight = self.weight if self.weight.dtype == hidden.dtype else self.weight.to(hidden.dtype)
            return F.rms_norm(hidden, (self.weight.numel(),), weight, self.eps)
        hidden_float = hidden.float()
        inverse_rms = torch.rsqrt(hidden_float.square().mean(dim=-1, keepdim=True) + self.eps)
        return self.weight * (hidden_float * inverse_rms).to(hidden.dtype)


def _apply_rope(states: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    first, second = states.chunk(2, dim=-1)
    rotated = torch.cat((-second, first), dim=-1)
    return states * cos + rotated * sin


class _Attention(nn.Module):
    def __init__(self, config: ModelConfig, fused_qkv: bool = False, awq: bool = False):
        super().__init__()
        linear = AWQLinear if awq else nn.Linear
        self.head_dim = config.head_dim
        self.groups = config.num_attention_heads // config.num_key_value_heads
        self.query_width = config.num_attention_heads * self.head_dim
        self.kv_width = config.num_key_value_heads * self.head_dim
        self.fused_qkv = fused_qkv
        self.split_decode_max_rows = int(os.getenv("MINIINFER_SPLIT_DECODE_MAX_ROWS", "0"))
        self.fused_rope_kv = os.getenv("MINIINFER_FUSED_ROPE_KV") == "1" and self.head_dim == 128
        if fused_qkv:
            # One packed projection keeps the checkpoint layout: query rows first,
            # then key, then value. Loading writes each source tensor into its slice.
            self.qkv_proj = linear(
                config.hidden_size, self.query_width + 2 * self.kv_width, bias=True
            )
            stop = self.query_width + self.kv_width
            self._weight_map = {
                "q_proj.weight": ("qkv_proj.weight", 0, self.query_width),
                "q_proj.bias": ("qkv_proj.bias", 0, self.query_width),
                "k_proj.weight": ("qkv_proj.weight", self.query_width, stop),
                "k_proj.bias": ("qkv_proj.bias", self.query_width, stop),
                "v_proj.weight": ("qkv_proj.weight", stop, stop + self.kv_width),
                "v_proj.bias": ("qkv_proj.bias", stop, stop + self.kv_width),
            }
        else:
            self.q_proj = linear(config.hidden_size, self.query_width, bias=True)
            self.k_proj = linear(config.hidden_size, self.kv_width, bias=True)
            self.v_proj = linear(config.hidden_size, self.kv_width, bias=True)
            self._weight_map = {}
        self.o_proj = linear(self.query_width, config.hidden_size, bias=False)

    def project(self, hidden: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        if self.fused_qkv:
            packed = self.qkv_proj(hidden)
            return packed.split((self.query_width, self.kv_width, self.kv_width), dim=-1)
        return self.q_proj(hidden), self.k_proj(hidden), self.v_proj(hidden)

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
        queries, new_keys, new_values = self.project(hidden)
        queries = queries.reshape(batch, width, -1, self.head_dim)
        new_keys = new_keys.reshape(batch, width, -1, self.head_dim)
        new_values = new_values.reshape(batch, width, -1, self.head_dim)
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

        if layout.grouped_prefill:
            # Each group shares its KV head. Stack group-major query sequences
            # vertically, preserving the same per-token mask for each group.
            folded = queries.reshape(batch, active_keys.size(1), self.groups * width, self.head_dim)
            attended = F.scaled_dot_product_attention(folded, active_keys, active_values, attn_mask=layout.mask)
            attended = attended.reshape_as(queries)
            return self.o_proj(attended.transpose(1, 2).reshape(batch, width, -1))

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

    def decode(
        self,
        hidden: Tensor,
        cos: Tensor,
        sin: Tensor,
        keys: Tensor,
        values: Tensor,
        slots: Tensor,
        positions: Tensor,
        width: int,
        mask: Tensor,
    ) -> Tensor:
        """One-token step over a fixed padded prefix width with static tensors.

        Every input here is a device tensor or a Python integer, so the whole
        expression sequence is safe to capture into a CUDA graph.
        """
        batch = hidden.shape[0]
        queries, new_keys, new_values = self.project(hidden)
        if (self.fused_rope_kv and queries.is_cuda and queries.dtype == torch.float16
                and keys.stride(-1) == 1 and keys.stride(-2) == 128
                and keys.stride() == values.stride() and slots.is_contiguous()
                and positions.is_contiguous()):
            from miniinfer.rope_kv import rotate_append

            queries = rotate_append(queries, new_keys, new_values, cos, sin, keys, values, slots, positions)
        else:
            queries = _apply_rope(queries.reshape(batch, 1, -1, self.head_dim), cos, sin)
            new_keys = _apply_rope(new_keys.reshape(batch, 1, -1, self.head_dim), cos, sin)
            new_values = new_values.reshape(batch, 1, -1, self.head_dim)
            keys[slots, :, positions] = new_keys[:, 0]
            values[slots, :, positions] = new_values[:, 0]
        grouped = queries.transpose(1, 2).reshape(batch, -1, self.groups, self.head_dim)
        if isinstance(mask, PartitionMask):
            attended = mask.attend(grouped, keys, values)
        elif (batch <= self.split_decode_max_rows and grouped.is_cuda and grouped.dtype == torch.float16
                and grouped.shape[1:] == (2, 6, 128) and grouped.is_contiguous()
                and keys.stride() == values.stride() and keys.stride()[-2:] == (128, 1)
                and positions.is_contiguous()):
            from miniinfer.split_decode import split_decode

            attended = split_decode(grouped, keys, values, positions, width)
        else:
            attended = F.scaled_dot_product_attention(
                grouped, keys[:, :, :width], values[:, :, :width], attn_mask=mask
            )
        return self.o_proj(attended.reshape(batch, 1, -1))


class _MLP(nn.Module):
    def __init__(self, config: ModelConfig, fused: bool = False, awq: bool = False):
        super().__init__()
        linear = AWQLinear if awq else nn.Linear
        self.intermediate_size = config.intermediate_size
        self.fused = fused
        if fused:
            self.gate_up_proj = linear(
                config.hidden_size, 2 * config.intermediate_size, bias=False
            )
            self._weight_map = {
                "gate_proj.weight": ("gate_up_proj.weight", 0, config.intermediate_size),
                "up_proj.weight": (
                    "gate_up_proj.weight",
                    config.intermediate_size,
                    2 * config.intermediate_size,
                ),
            }
        else:
            self.gate_proj = linear(config.hidden_size, config.intermediate_size, bias=False)
            self.up_proj = linear(config.hidden_size, config.intermediate_size, bias=False)
            self._weight_map = {}
        self.down_proj = linear(config.intermediate_size, config.hidden_size, bias=False)
        if awq:
            # Only the wide MLP projections gain from Marlin at decode sizes (see AWQLinear).
            for projection in (self.down_proj, *(
                    (self.gate_up_proj,) if fused else (self.gate_proj, self.up_proj))):
                projection.decode_marlin = True

    def forward(self, hidden: Tensor) -> Tensor:
        if self.fused:
            gate, up = self.gate_up_proj(hidden).chunk(2, dim=-1)
            return self.down_proj(F.silu(gate) * up)
        return self.down_proj(F.silu(self.gate_proj(hidden)) * self.up_proj(hidden))


class _DecoderLayer(nn.Module):
    def __init__(self, config: ModelConfig, options: ModelOptions):
        super().__init__()
        self.self_attn = _Attention(config, options.fused_qkv, options.awq)
        self.mlp = _MLP(config, options.fused_mlp, options.awq)
        self.input_layernorm = _RMSNorm(config, options.fused_norm)
        self.post_attention_layernorm = _RMSNorm(config, options.fused_norm)
        self._weight_map = {}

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

    def decode(
        self,
        hidden: Tensor,
        cos: Tensor,
        sin: Tensor,
        keys: Tensor,
        values: Tensor,
        slots: Tensor,
        positions: Tensor,
        width: int,
        mask: Tensor,
    ) -> Tensor:
        hidden = hidden + self.self_attn.decode(
            self.input_layernorm(hidden), cos, sin, keys, values, slots, positions, width, mask
        )
        return hidden + self.mlp(self.post_attention_layernorm(hidden))


class _Decoder(nn.Module):
    def __init__(self, config: ModelConfig, options: ModelOptions):
        super().__init__()
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            _DecoderLayer(config, options) for _ in range(config.num_hidden_layers)
        )
        self.norm = _RMSNorm(config, options.fused_norm)
        self._weight_map = {}


class QwenModel(nn.Module):
    """Inference-only Qwen2.5 model with a caller-managed cache per request slot."""

    def __init__(self, config: ModelConfig, options: ModelOptions | None = None):
        super().__init__()
        self.grouped_prefill = os.getenv("MINIINFER_GROUPED_PREFILL") == "1"
        self.decode_partition = int(os.getenv("MINIINFER_DECODE_PARTITION", "0"))
        if self.decode_partition and (self.decode_partition < 8 or self.decode_partition % 8):
            raise ValueError("MINIINFER_DECODE_PARTITION must be zero or a positive multiple of eight")

        self.config = config
        self.options = options or ModelOptions(pad_head=os.getenv("MINIINFER_PAD_HEAD") == "1")
        self.model = _Decoder(config, self.options)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self._weight_map = {}
        if config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight
        self._rope_cos: Tensor | None = None
        self._rope_sin: Tensor | None = None
        self._columns: dict[int, Tensor] = {}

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
        options: ModelOptions | None = None,
    ) -> "QwenModel":
        """Load an unsharded or indexed sharded safetensors checkpoint."""
        if not dtype.is_floating_point:
            raise ValueError("Model dtype must be floating point")
        directory = Path(path)
        options = options or ModelOptions(pad_head=os.getenv("MINIINFER_PAD_HEAD") == "1")
        config = ModelConfig.from_pretrained(directory, awq=options.awq)
        if options.awq and dtype != torch.float16:
            raise ValueError("AWQ requires FP16 inference")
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
            model = cls(config, options).to(dtype=dtype)
        model.to_empty(device=device)
        if config.tie_word_embeddings:
            model.lm_head.weight = model.model.embed_tokens.weight
        parameters = model.state_dict(keep_vars=True)
        targets = model.weight_targets()
        for source, (target, _) in targets.items():
            if target not in parameters:
                raise ValueError(f"Checkpoint tensor {source} has no destination parameter")

        seen = set()
        for shard in shards:
            with safe_open(directory / shard, framework="pt", device="cpu") as weights:
                for name in weights.keys():
                    if name in seen:
                        raise ValueError(f"Duplicate checkpoint tensor {name}")
                    if weight_map is not None and weight_map.get(name) != shard:
                        raise ValueError(f"Checkpoint index does not match the shard for {name}")
                    if name not in targets:
                        raise ValueError(f"Unexpected checkpoint tensor {name}")
                    target, rows = targets[name]
                    parameter = parameters[target]
                    tensor = weights.get_tensor(name)
                    expected = parameter
                    if rows is not None:
                        # Packed GEMM tensors concatenate output channels on the final axis.
                        axis = -1 if name.endswith((".qweight", ".qzeros", ".scales")) else 0
                        expected = parameter.narrow(axis, rows[0], rows[1] - rows[0])
                    valid_dtype = tensor.dtype == expected.dtype if options.awq else tensor.is_floating_point()
                    if tensor.shape != expected.shape or not valid_dtype:
                        raise ValueError(f"Invalid checkpoint tensor {name}")
                    # The embedding is canonical when a tied checkpoint stores both names.
                    if not (
                        config.tie_word_embeddings
                        and name == "lm_head.weight"
                        and "model.embed_tokens.weight" in seen
                    ):
                        expected.copy_(tensor)
                    seen.add(name)

        if weight_map is not None and seen != weight_map.keys():
            raise ValueError("Some tensors listed in the checkpoint index were not found")
        tied_names = {"lm_head.weight", "model.embed_tokens.weight"}
        if config.tie_word_embeddings and seen.intersection(tied_names):
            seen.update(tied_names)
        covered = {targets[name] for name in seen}
        missing = set(targets.values()) - covered
        if missing:
            raise ValueError(f"Missing checkpoint tensors: {', '.join(sorted(m[0] for m in missing))}")
        if options.awq:
            for module in model.modules():
                if isinstance(module, AWQLinear):
                    module.prepare_marlin()
        return model.eval()

    def weight_targets(self) -> dict[str, tuple[str, tuple[int, int] | None]]:
        """Map every checkpoint tensor name onto a parameter, plus an optional row span.

        Fused projections have no checkpoint of their own, so their destination
        parameters are removed from the candidate set; only the source names
        they replace are accepted.
        """
        targets: dict[str, tuple[str, tuple[int, int] | None]] = {
            name: (name, None) for name in self.state_dict()
        }
        for module_name, module in self.named_modules():
            weight_map = getattr(module, "_weight_map", None)
            if not weight_map:
                continue
            prefix = f"{module_name}." if module_name else ""
            for leaf, (target, start, stop) in weight_map.items():
                source_proj, suffix = leaf.rsplit(".", 1)
                dest_proj = target.rsplit(".", 1)[0]
                suffixes = (suffix,)
                if self.options.awq and suffix == "weight":
                    suffixes = ("qweight", "qzeros", "scales")
                for suffix in suffixes:
                    divisor = 8 if suffix in ("qweight", "qzeros") else 1
                    destination = f"{prefix}{dest_proj}.{suffix}"
                    targets.pop(destination, None)
                    targets[f"{prefix}{source_proj}.{suffix}"] = (
                        destination, (start // divisor, stop // divisor)
                    )
        return targets

    def allocate_cache(self, slots: int, capacity: int, *, decode_kv: str = "gather") -> KVCache:
        config = self.config
        if slots < 1 or not 1 <= capacity <= config.max_position_embeddings:
            raise ValueError("Cache requires at least one slot and a capacity within the model context")
        shape = (config.num_hidden_layers, slots, getattr(self, "local_kv_heads", config.num_key_value_heads), capacity, config.head_dim)
        keys = torch.zeros(shape, device=self.device, dtype=self.dtype)
        if decode_kv not in ("gather", "view"):
            raise ValueError("decode_kv must be gather or view")
        return KVCache(keys, torch.zeros_like(keys), decode_kv)

    # -- rotary tables -----------------------------------------------------
    def rope_tables(self) -> tuple[Tensor, Tensor]:
        """Positions x head-size rotary tables.

        The float32 angles reproduce the earlier per-call computation exactly,
        so the gather, view and graph paths share one numerical definition.
        """
        if self._rope_cos is None or self._rope_cos.device != self.device:
            indices = torch.arange(0, self.config.head_dim, 2, device=self.device, dtype=torch.float32)
            inverse = 1.0 / (self.config.rope_theta ** (indices / self.config.head_dim))
            positions = torch.arange(
                self.config.max_position_embeddings, device=self.device, dtype=torch.float32
            )
            angles = positions[:, None] * inverse
            angles = torch.cat((angles, angles), dim=-1)
            self._rope_cos = angles.cos().to(self.dtype)
            self._rope_sin = angles.sin().to(self.dtype)
        return self._rope_cos, self._rope_sin

    def column_index(self, width: int) -> Tensor:
        """Cached position columns for a fixed padded prefix width."""
        cached = self._columns.get(width)
        if cached is None or cached.device != self.device:
            cached = torch.arange(width, device=self.device, dtype=torch.long)
            self._columns[width] = cached
        return cached

    def project_vocab(self, hidden: Tensor, *, greedy: bool = False) -> Tensor:
        """Project normalized hidden rows, optionally padding one row to GEMM M=2."""
        projection = self.lm_head.greedy if greedy and hasattr(self.lm_head, "greedy") else self.lm_head
        if self.options.pad_head and not greedy and hidden.shape[0] == 1:
            hidden = torch.cat((hidden, torch.zeros_like(hidden)), dim=0)
            return projection(hidden)[:1]
        return projection(hidden)

    def _rope_at(self, positions: Tensor) -> tuple[Tensor, Tensor]:
        cos, sin = self.rope_tables()
        flat = positions.reshape(-1)
        shape = (*positions.shape, 1, cos.shape[-1])
        return (
            cos.index_select(0, flat).view(shape),
            sin.index_select(0, flat).view(shape),
        )

    @torch.inference_mode()
    def decode_static(
        self,
        tokens: Tensor,
        cache: KVCache,
        slots: Tensor,
        positions: Tensor,
        width: int,
        out: Tensor,
        *,
        logits: Tensor | None = None,
        check: bool = True,
        unmasked: bool = False,
    ) -> None:
        """Greedy one-token step over fixed shapes for CUDA graph replay.

        ``tokens``, ``slots`` and ``positions`` are stable device buffers the
        caller rewrites in place before each replay. ``width`` is a padded
        prefix width that must cover every position plus one.

        ``check=False`` skips argument validation for the captured body: any
        host read of a device tensor, such as ``positions.max().item()``,
        synchronizes the stream and makes capture fail.
        """
        if check:
            if tokens.ndim != 1 or slots.shape != tokens.shape or positions.shape != tokens.shape:
                raise ValueError("Decode graph inputs must be flat tensors of equal length")
            if tokens.numel() != cache.keys.shape[1]:
                raise ValueError("A decode graph batch must cover the whole KV slot axis")
            if positions.numel() and int(positions.max()) >= width:
                raise ValueError("Padded prefix width must exceed every position")
            if unmasked and not torch.all(positions == width - 1):
                raise ValueError("Unmasked decode requires an exact, uniform prefix")
        # A boolean mask keeps the same convention as the eager path and lets
        # SDPA reach its fused attention kernel instead of its math fallback.
        mask = None
        part = self.decode_partition
        if (part and width > part and width % part == 0 and tokens.is_cuda
                and self.config.head_dim == 128 and torch.backends.cuda.mem_efficient_sdp_enabled()
                and cache.keys.dtype == torch.float16 and cache.keys[0].is_contiguous()
                and cache.values[0].is_contiguous()
                and torch.cuda.get_device_capability(self.device) == (7, 5)):
            mask = PartitionMask(self.column_index(width), positions, cache.keys.shape[2],
                                 self.config.num_attention_heads // self.config.num_key_value_heads,
                                 part, cache.keys.dtype)
        elif not unmasked:
            columns = self.column_index(width)
            mask = (columns[None, :] <= positions[:, None])[:, None, None, :]
        cos, sin = self._rope_at(positions[:, None])
        hidden = self.model.embed_tokens(tokens).unsqueeze(1)
        for index, layer in enumerate(self.model.layers):
            hidden = layer.decode(
                hidden,
                cos,
                sin,
                cache.keys[index],
                cache.values[index],
                slots,
                positions,
                width,
                mask,
            )
        final = self.model.norm(hidden[:, 0])
        if logits is None and hasattr(self.lm_head, "greedy"):
            out.copy_(self.lm_head.greedy(final))
            return
        scores = self.project_vocab(final)
        if logits is not None:
            logits.copy_(scores)
        out.copy_(scores.argmax(-1))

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
        greedy: bool = False,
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
        compact = direct_write and self.options.compact_decode
        device = self.device
        last_columns = lengths - 1
        if compact:
            # Validation above guarantees one valid token per row. Transfer both
            # index vectors together and reuse them for mask, RoPE and KV writes.
            device_slots, offsets = torch.stack((slots, starts)).to(device, non_blocking=True).unbind()
            device_positions = offsets[:, None]
            write_slots, write_offsets = device_slots, offsets
            batch_rows = token_columns = None
            paged = None
        else:
            columns = torch.arange(width, device="cpu")
            valid = columns < lengths[:, None]
            batch_rows, token_columns = valid.nonzero(as_tuple=True)
            positions = starts[:, None] + torch.minimum(columns, last_columns[:, None])
            device_positions = positions.to(device, non_blocking=True)
            write_positions = positions[batch_rows, token_columns]
            paged = None
            if paged_cache is not None:
                paged = paged_cache.prepare(slots, starts, ends, batch_rows, write_positions, prefix_width)
            device_slots = slots.to(device, non_blocking=True)
            write_slots = paged.write_pages if paged is not None else slots[batch_rows].to(device, non_blocking=True)
            write_offsets = paged.write_offsets if paged is not None else write_positions.to(device, non_blocking=True)
            batch_rows = batch_rows.to(device, non_blocking=True)
            token_columns = token_columns.to(device, non_blocking=True)
        causal = bool(torch.all(starts == 0))
        uniform_decode = width == 1 and bool(torch.all(ends == prefix_width))
        mask = None
        scores_per_query = batch * self.config.num_attention_heads * prefix_width
        # Fused causal SDPA handles the common prefill efficiently. Extremely
        # wide batches are also bounded if the math kernel is selected.
        score_limit = _MAX_CAUSAL_ATTENTION_SCORES if causal else _MAX_MASKED_ATTENTION_SCORES
        query_block_size = max(1, score_limit // scores_per_query)
        if not (causal or uniform_decode) and query_block_size >= width:
            mask = torch.arange(prefix_width, device=device) <= device_positions[:, None, :, None]
        groups = self.config.num_attention_heads // self.config.num_key_value_heads
        grouped_prefill = self.grouped_prefill and groups > 1 and width > 1 and mask is not None
        if grouped_prefill:
            mask = mask.repeat(1, 1, groups, 1)
        layout = _AttentionLayout(
            slots=device_slots,
            write_slots=write_slots,
            write_positions=write_offsets,
            batch_rows=batch_rows,
            token_columns=token_columns,
            prefix_width=prefix_width,
            mask=mask,
            causal=causal,
            positions=device_positions,
            query_block_size=query_block_size,
            paged=paged,
            runs=runs,
            direct_write=direct_write,
            grouped_prefill=grouped_prefill,
        )

        input_ids = input_ids.to(device, non_blocking=True)
        if not compact and not torch.all(valid):
            input_ids = input_ids.masked_fill(~valid.to(device, non_blocking=True), 0)
        hidden = self.model.embed_tokens(input_ids)
        cos, sin = self._rope_at(device_positions)
        for layer_index, layer in enumerate(self.model.layers):
            hidden = layer(hidden, cos, sin, cache.keys[layer_index], cache.values[layer_index], layout)
        if output_rows == []:
            logits = hidden.new_empty((0, self.config.vocab_size))
        elif compact and inverse is None and output_rows is None:
            logits = self.project_vocab(self.model.norm(hidden[:, 0]), greedy=greedy)
        else:
            rows = (
                torch.arange(batch) if output_rows is None else torch.tensor(output_rows, dtype=torch.long)
            )
            if inverse is not None:
                rows = inverse[rows]
            last_hidden = hidden[
                rows.to(device, non_blocking=True), last_columns[rows].to(device, non_blocking=True)
            ]
            logits = self.project_vocab(self.model.norm(last_hidden), greedy=greedy)
        if paged_cache is not None:
            paged_cache.commit(slots, ends)
        return logits
