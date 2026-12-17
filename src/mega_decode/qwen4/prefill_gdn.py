"""Batched prefill of one Qwen4 Gated DeltaNet layer: ``ref.linear_attention`` at host
positions with Attention Gym's fused short-convolution and chunked gated-delta-rule kernels in
place of HF's torch ops, and compiled fusions of the pointwise ops between them.

It reads and writes the caches decode consumes: the convolution ring (inputs of the last
``CONV_RING`` positions) and the fp32 state after the last position in the state ring. Numerics
differ from the oracle by kernel rounding: the convolution and the rule accumulate in fp32, and
the L2-normalized queries and keys enter the rule in bf16.
"""

import torch
import torch.nn.functional as F

from mega_decode.megakernel.device import hardware
from mega_decode.qwen4.fast import compile_rows
from mega_decode.qwen4.ref import (
    STATE_RING,
    LinearAttention,
    Qwen4Cache,
    Qwen4Config,
    gated_rms_norm,
    l2norm,
    ring_history,
    write_ring,
)

KERNEL_HEAD_DIM = 64  # the smallest head dimension the chunked rule's kernels take


@compile_rows
def rule_inputs(config: Qwen4Config, w: LinearAttention, x, qkv):
    """Pack the convolution's channel slices into the rule's contiguous token-major Q/K/V."""
    heads, d = config.linear_k_heads, config.linear_k_dim
    qk, v = qkv.split((2 * heads * d, config.linear_v_heads * config.linear_v_dim), dim=-1)
    qk = l2norm(qk.reshape(-1, 2, heads, d).float()).to(qkv.dtype)
    q, k = qk.transpose(0, 1).contiguous().unbind(0)
    v = v.unflatten(-1, (-1, config.linear_v_dim)).contiguous()
    beta = F.linear(x, w.b).sigmoid().float()
    g = -w.A_log.float().exp() * F.softplus(F.linear(x, w.a).float() + w.dt_bias)
    return q, k, v, beta, g


@compile_rows
def output(config: Qwen4Config, w: LinearAttention, x, out):
    """The layer output from its input and the rule's output (tokens, v_heads, v_dim): the
    output-gated RMS norm, projected."""
    v_dim = config.linear_v_dim
    z = F.linear(x, w.z).view(-1, v_dim)
    normed = gated_rms_norm(out.reshape(-1, v_dim), z, w.norm, config.rms_eps, config.output_gate)
    return F.linear(normed.view(x.shape[0], -1), w.out)


def gated_delta_rule(q, k, v, g, beta, state: torch.Tensor | None):
    """The oracle's chunked rule (HF's convention: ``g`` the log decay, ``beta`` the write
    gate after its sigmoid) over L2-normalized (tokens, heads, dim) bf16 ``q``, ``k``, ``v`` from
    the fp32 ``state`` (1, v_heads, k_dim, v_dim), None for zeros; returns (bf16 output, fp32
    final state). Zero-pads head dimensions below the kernels' smallest: padded key components
    and value columns stay zero through the recurrence, so the padding is exact."""
    from attn_gym.linear import chunk_gdn  # loads CuTeDSL: only when prefill runs

    k_dim, v_dim = q.shape[-1], v.shape[-1]
    dim = max(KERNEL_HEAD_DIM, k_dim, v_dim)
    if dim > min(k_dim, v_dim):
        q, k = (F.pad(t, (0, dim - k_dim)) for t in (q, k))
        v = F.pad(v, (0, dim - v_dim))
        if state is not None:
            state = F.pad(state, (0, dim - v_dim, 0, dim - k_dim))
    if state is not None:
        state = state.transpose(-1, -2).contiguous()  # the kernels' (.., v_dim, k_dim)
    # The dense Triton recurrence needs 160 KiB of shared memory for 128-wide heads.
    # GB10 has 99 KiB; one packed sequence uses the smaller tiled recurrence instead.
    offsets = None
    if dim == 128 and hardware(q.device).gb10:
        offsets = torch.arange(2, device=q.device, dtype=torch.int32) * q.shape[0]
    # Fixed configurations: benchmarking candidates (Triton, off SM100) can change bits.
    out, final = chunk_gdn(
        q[None], k[None], v[None], g[None], beta[None], state,
        cu_seqlens=offsets, scale=k_dim**-0.5, output_final_state=True, kernel_options={"autotune": False},
    )  # fmt: skip
    return out[0, ..., :v_dim], final.transpose(-1, -2)[..., :k_dim, :v_dim]


def linear_attention(
    config: Qwen4Config,
    w: LinearAttention,
    cache: Qwen4Cache,
    slot: int,
    x: torch.Tensor,
    positions: torch.Tensor,
    start: int,
) -> torch.Tensor:
    """``ref.linear_attention`` for the tokens ``x`` (tokens, hidden) at ``positions`` (start,
    start + 1, ..; ``start`` on the host): updates the layer's convolution ring and writes its
    state after the last position. From position 0 it reads neither cache."""
    from attn_gym.linear import causal_conv1d

    if not isinstance(start, int):
        raise TypeError("batched prefill needs a host start position")
    ring, states, mixed = cache.conv[slot], cache.state[slot], F.linear(x, w.qkv)
    history = state = None
    if start:
        history = ring_history(ring, positions, config.linear_conv - 1)[None]
        # One-element index tensors: a 0-d device index would be read on the host.
        state = states[(positions[:1] - 1) % STATE_RING]
    qkv = causal_conv1d(mixed[None], w.conv, activation="silu", initial_state=history)[0]
    write_ring(ring, positions, mixed)
    q, k, v, beta, g = rule_inputs(config, w, x, qkv)
    out, state = gated_delta_rule(q, k, v, g, beta, state)
    states[positions[-1:] % STATE_RING] = state
    return output(config, w, x, out)
