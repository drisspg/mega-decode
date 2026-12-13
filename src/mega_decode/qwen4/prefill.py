"""Token-batched Qwen4 prompt processing, shared by all decode backends."""

from collections.abc import Callable

import torch
import torch.nn.functional as F

from mega_decode.qwen4 import fast, prefill_attention, prefill_gdn, ref

# Bound the routed activations (eight rows per token) independently of the KV capacity.
CHUNK = 16384

ple_values = fast.compile_rows(ref.ple_values)


def ple(config, w, cache, slot, h, positions, start):
    # Keep ring bounds and the start-0 convolution outside Dynamo's shape guards.
    gated, normed = ple_values(config, w, cache.tokens, h, positions)
    conv = ref.causal_conv(
        cache.ple_conv[slot], normed, w.conv, positions, start,
        state=config.ple_state, dilation=config.ngram_size,
    )  # fmt: skip
    return gated + conv


@fast.compile_rows
def hyper_connection(config, hc, h):
    # Every layer mixer has injection weights. Compute both projections in one aligned GEMM
    # rather than streaming the same wide normalized activation twice.
    normed = ref.rms_norm(h, hc.norm, config.rms_eps, group=config.hidden_size)
    w = torch.cat((hc.down, hc.inject))
    both = F.linear(normed, F.pad(w, (0, 0, 0, -w.shape[0] % 16)))
    down, injection = both[:, : w.shape[0]].split((hc.down.shape[0], config.hc_count), dim=-1)
    return ref.mix_streams(config, hc, normed, down, injection)


KERNELS = ref.Kernels(
    moe=fast.compile_rows(fast.grouped_moe),
    ple=ple,
    hyper_connection=hyper_connection,
    inject=fast.compile_rows(ref.inject),
    linear_attention=prefill_gdn.linear_attention,
    indexed_attention=prefill_attention.indexed_attention,
)


@torch.no_grad()
def prefill_prompt(
    weights: ref.Qwen4Weights,
    cache: ref.Qwen4Cache,
    ids: list[int],
    start: int,
    commit: Callable[[torch.Tensor, torch.Tensor], None] | None = None,
) -> torch.Tensor:
    """Feed the uncached suffix and score its last row, with batched bf16 rounding on all
    backends. The prefix through ``start - 1`` must be live (or ``start == 0``). Each chunk
    stores only its tip GDN state: decode can discard a replay and resume at that tip, not
    rewind to arbitrary rows inside a prefilled chunk. MTP, when present, sees every row.
    """
    end = start + len(ids)
    if not 0 <= start < end <= cache.max_len:
        raise ValueError(
            f"empty or out-of-bounds prefill [{start}, {end}) for capacity {cache.max_len}"
        )
    tokens = torch.tensor(ids, device=weights.embed.device)
    for chunk in tokens.split(CHUNK):
        end = start + chunk.numel()
        rows = torch.arange(start, end, device=tokens.device)
        h = ref.hidden_states(weights, chunk, rows, start, cache, KERNELS)
        if commit is not None:
            commit(h, rows)
        start = end
    return ref.project_logits(weights, h[-1:])[0]
