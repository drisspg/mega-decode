"""Cache rewind limits and the torch target block for speculative verification."""

import torch

from mega_decode.qwen4 import ref


def check_rewind(config: ref.Qwen4Config, rejected: int) -> None:
    """After discarding ``rejected`` positions, the next input still needs the immediately
    preceding GDN state and the convolution history. Absolute-position caches need no undo."""
    if config.linear_layers and rejected + 1 > ref.STATE_RING:
        raise ValueError(f"GDN state ring cannot rewind {rejected} positions")
    lookback = max(
        config.linear_conv if config.linear_layers else 0,
        config.ple_state if config.ple_layers else 0,
    )
    if lookback and rejected + lookback > ref.CONV_RING:
        raise ValueError(f"convolution ring with {lookback} history cannot rewind {rejected} rows")


def verify_block(
    weights: ref.Qwen4Weights,
    tokens: torch.Tensor,
    pos: int | torch.Tensor,
    cache: ref.Qwen4Cache,
    kernels: ref.Kernels | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return each input's logits and MTP features, retaining the GDN state at every row."""
    features = []
    logits = ref.forward_tokens(
        weights, tokens, pos, cache, all_logits=True, kernels=kernels,
        recurrent=tokens.numel() > 1, observe=features.append,
    )  # fmt: skip
    return logits, features[0]
