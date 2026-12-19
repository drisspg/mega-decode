"""The configuration of a DFlash-2 assistant checkpoint, apart from its loader and runners:
kernel modules read it without the host oracle in their compile keys."""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from transformers import MuseGlimmerTextConfig


@dataclass(frozen=True)
class DFlash2Config:
    """Configuration for a ``DFlash2DraftModel`` checkpoint."""

    hidden_size: int = 6656
    intermediate_size: int = 19968
    num_hidden_layers: int = 5
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int = 128
    rms_norm_eps: float = 1e-5
    vocab_size: int = 202048
    max_position_embeddings: int = 1048576
    hidden_act: str = "silu"
    attention_bias: bool = False
    sliding_window: int = 2048
    layer_types: tuple[str, ...] | None = None
    rope_parameters: dict[str, Any] = field(
        default_factory=lambda: {"rope_theta": 500000.0, "rope_type": "default"}
    )
    block_size: int = 16
    mask_token_id: int = 201818
    target_layer_ids: tuple[int, ...] = (1, 13, 25, 37, 49)
    conv_kernel_size: int = 2
    conv_group_size: int = 16
    selector_rank: int = 256
    selector_top_k: int = 16

    def __post_init__(self):
        if self.layer_types is None:
            object.__setattr__(
                self, "layer_types", ("sliding_attention",) * self.num_hidden_layers
            )
        elif not isinstance(self.layer_types, tuple):
            object.__setattr__(self, "layer_types", tuple(self.layer_types))
        if not isinstance(self.target_layer_ids, tuple):
            object.__setattr__(self, "target_layer_ids", tuple(self.target_layer_ids))

    def validate(self) -> None:
        if self.hidden_act != "silu":
            raise ValueError("DFlash requires SiLU")
        if self.attention_bias:
            raise ValueError("DFlash requires bias-free attention")
        if (
            len(self.layer_types) != self.num_hidden_layers
            or set(self.layer_types) != {"sliding_attention"}
            or (self.sliding_window or 0) <= 0
        ):
            raise ValueError("DFlash requires sliding attention in every layer")
        if self.rope_parameters.get("rope_type") != "default":
            raise ValueError("DFlash requires default RoPE")
        if self.head_dim % 2 or self.num_attention_heads % self.num_key_value_heads:
            raise ValueError("DFlash requires integral GQA groups and an even head dimension")
        if self.block_size < 2:
            raise ValueError("DFlash-2 requires block_size >= 2")
        if self.conv_kernel_size != 2:
            raise ValueError("DFlash-2 requires conv_kernel_size == 2")
        if self.conv_group_size <= 0 or self.hidden_size % self.conv_group_size:
            raise ValueError("DFlash-2 requires hidden_size divisible by conv_group_size")
        if self.selector_rank <= 0 or self.selector_top_k <= 0:
            raise ValueError("DFlash-2 requires positive selector_rank and selector_top_k")

    def check_target(self, target: "MuseGlimmerTextConfig", max_len: int, tokens: int) -> None:
        """Raise ValueError unless this assistant drafts for ``target`` in verify blocks of
        ``tokens`` within a ``max_len``-position history."""
        if type(tokens) is not int or not 2 <= tokens <= self.block_size:
            raise ValueError(f"DFlash requires 2 .. {self.block_size} verify tokens")
        if not tokens <= max_len <= self.max_position_embeddings:
            raise ValueError(
                f"DFlash requires max_len in {tokens} .. {self.max_position_embeddings}"
            )
        taps = self.target_layer_ids
        if (
            self.hidden_size != target.hidden_size
            or self.vocab_size != target.vocab_size
            or not 0 <= self.mask_token_id < target.vocab_size
            or not taps
            or any(not 0 <= i < target.num_hidden_layers - 1 for i in taps)
        ):
            raise ValueError(
                "DFlash hidden size, vocab, mask token or layer taps incompatible with target"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "architectures": ["DFlash2DraftModel"],
            "model_type": "qwen3",
            "hidden_size": self.hidden_size,
            "intermediate_size": self.intermediate_size,
            "num_hidden_layers": self.num_hidden_layers,
            "num_attention_heads": self.num_attention_heads,
            "num_key_value_heads": self.num_key_value_heads,
            "head_dim": self.head_dim,
            "rms_norm_eps": self.rms_norm_eps,
            "rope_parameters": dict(self.rope_parameters),
            "vocab_size": self.vocab_size,
            "max_position_embeddings": self.max_position_embeddings,
            "hidden_act": self.hidden_act,
            "attention_bias": self.attention_bias,
            "sliding_window": self.sliding_window,
            "layer_types": list(self.layer_types),
            "dflash_config": {
                "block_size": self.block_size,
                "mask_token_id": self.mask_token_id,
                "target_layer_ids": list(self.target_layer_ids),
                "conv_kernel_size": self.conv_kernel_size,
                "conv_group_size": self.conv_group_size,
                "selector_rank": self.selector_rank,
                "selector_top_k": self.selector_top_k,
            },
        }

    @classmethod
    def from_dict(cls, data: object) -> "DFlash2Config":
        if not isinstance(data, dict):
            raise TypeError("DFlash-2 config.json must hold a JSON object")
        architectures = data.get("architectures") or ()
        if "DFlash2DraftModel" not in architectures:
            raise ValueError(
                f"expected DFlash2DraftModel architecture, got {list(architectures) or 'none'}"
            )
        if "dflash_config" not in data or data["dflash_config"] is None:
            raise ValueError("DFlash-2 config.json is missing dflash_config")
        dflash = data["dflash_config"]
        if not isinstance(dflash, dict):
            raise TypeError("dflash_config must be a JSON object")
        rope = data.get("rope_parameters")
        if rope is None:
            rope = {"rope_theta": float(data.get("rope_theta", 500000.0)), "rope_type": "default"}
        elif not isinstance(rope, dict):
            raise TypeError("rope_parameters must be a JSON object")
        num_layers = int(data["num_hidden_layers"])
        layer_types = data.get("layer_types")
        return cls(
            hidden_size=int(data["hidden_size"]),
            intermediate_size=int(data["intermediate_size"]),
            num_hidden_layers=num_layers,
            num_attention_heads=int(data["num_attention_heads"]),
            num_key_value_heads=int(data["num_key_value_heads"]),
            head_dim=int(data["head_dim"]),
            rms_norm_eps=float(data.get("rms_norm_eps", 1e-5)),
            vocab_size=int(data["vocab_size"]),
            max_position_embeddings=int(data.get("max_position_embeddings", 1048576)),
            hidden_act=str(data.get("hidden_act", "silu")),
            attention_bias=bool(data.get("attention_bias", False)),
            sliding_window=int(data.get("sliding_window", 2048)),
            layer_types=None if layer_types is None else tuple(layer_types),
            rope_parameters=dict(rope),
            block_size=int(dflash["block_size"]),
            mask_token_id=int(dflash["mask_token_id"]),
            target_layer_ids=tuple(int(i) for i in dflash["target_layer_ids"]),
            conv_kernel_size=int(dflash.get("conv_kernel_size", 2)),
            conv_group_size=int(dflash.get("conv_group_size", 16)),
            selector_rank=int(dflash.get("selector_rank", 256)),
            selector_top_k=int(dflash.get("selector_top_k", 16)),
        )

    @classmethod
    def from_pretrained(cls, checkpoint: Path) -> "DFlash2Config":
        return cls.from_dict(json.loads((checkpoint / "config.json").read_text()))
