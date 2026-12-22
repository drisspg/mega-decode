"""Host side of the DSpark drafter's megakernel launches: ``DSparkMegakernel`` drafts with Inkling
2 Mini's shipped drafter (``dspark``) through three launches that read every input from device
memory and sync nothing, so a draft step is CUDA-graph capturable and each launch compiles once for
all positions. It is an ``mega_decode.megakernel.spec.DraftModel`` (the device speculative step's
drafter protocol):

- ``commit``: context K/V of up to ``TOKENS`` committed rows and the Markov head's context
  (``draft_ctx_kernel``);
- ``propose``: the block's backbone (``draft_backbone_kernel``), then the base logits and the
  sequential Markov head's ``num_drafts`` steps (``draft_head_kernel``).

Numerics follow ``dspark.DSparkDrafter`` (vLLM's rounding points) up to fp32 summation order:
the GEMVs accumulate on tensor cores (the Markov fold on CUDA cores) and attention merges flash
partials. Drafts only move the verify's acceptance, so they need not match the torch drafter
bit for bit (``tests/test_inkling_draft_kernel.py`` checks each stage within rounding).
"""

from copy import copy

import torch

from mega_decode.inkling.draft_backbone_kernel import (
    QKV_SPLITS,
    DraftBackboneKernel,
    compile_draft_backbone_kernel,
)
from mega_decode.inkling.draft_common import TOKENS, WORDS
from mega_decode.inkling.draft_ctx_kernel import (
    DraftCtxKernel,
    compile_draft_ctx_kernel,
)
from mega_decode.inkling.draft_head_kernel import (
    DraftHeadKernel,
    compile_draft_head_kernel,
)
from mega_decode.inkling.dspark import (
    DSparkCache,
    DSparkConfig,
    DSparkWeights,
    markov_proposal,
    rope_angles,
)
from mega_decode.megakernel.constants import BLOCK, HEAD_DIM, ROWS, TILE_K
from mega_decode.megakernel.device import hardware
from mega_decode.megakernel.launch import Launch, table_of
from mega_decode.megakernel.sampling import Sampling

__all__ = ["DSparkMegakernel", "rope_table"]


def draft_table(op, ctas: int) -> torch.Tensor:
    """A draft launch's ``StaticPersistent`` table of ``op.lists(ctas)``."""
    return table_of(op.lists(ctas), WORDS)


def qkv_splits_for(hidden: int) -> int:
    """The backbone's q/k/v split-K for a ``hidden`` size: the most of ``QKV_SPLITS``, 2 and 1
    that cut it into whole ``TILE_K`` tiles."""
    for splits in (QKV_SPLITS, 2, 1):
        if hidden % (splits * TILE_K) == 0:
            return splits
    raise ValueError(f"the draft backbone needs a multiple of {TILE_K} hidden size, got {hidden}")


def rope_table(config: DSparkConfig, max_len: int, device) -> torch.Tensor:
    """fp32 ``(max_len, head_dim)``: ``[cos | sin]`` of each position's RoPE angles
    (``dspark.rope_angles``, as ``dspark.rope`` takes them)."""
    angles = rope_angles(config, torch.arange(max_len, device=device))
    return torch.cat([angles.cos(), angles.sin()], dim=-1)


# Up to here the fused head's greedy drafts beat sampled ones: fewer match the target's draws,
# but the step skips the torch head and the draft distributions. On a GB300 (152 SMs), 512-token
# replies gained 16% at 0.7, 8% at 1.0 and 4% at 1.2, broke even at 1.3 and lost 22% at 1.5.
GREEDY_DRAFT_MAX_TEMPERATURE = 1.2


class DSparkMegakernel:
    """The DSpark drafter of ``weights`` as megakernel launches over a position-indexed cache
    of ``max_len`` positions, drafting ``num_drafts`` tokens (default the block's 7; ``k - 1``
    for verify blocks of ``k``: the Markov steps past them are skipped). The cache, buffers and
    launches go where the weights are (their LM head's device, as for ``InklingHeadMegakernel``),
    so every launch reads one device's memory. Calls must run one at a time in stream order.
    ``trace``: compile the launches with that trace backend (``"globaltimer"``)."""

    def __init__(
        self,
        weights: DSparkWeights,
        max_len: int,
        num_drafts: int | None = None,
        trace: str | None = None,
    ):
        c, device = weights.config, weights.lm_head.device
        if c.block_size != TOKENS or c.head_dim != HEAD_DIM:
            raise ValueError(f"the draft launches need blocks of {TOKENS} and head dim {HEAD_DIM}")
        self.num_drafts = c.checked_drafts(num_drafts)
        hw = hardware(device)
        self.gpu_arch = hw.gpu_arch
        # On Spark, sampled solo drafts won all eight paired prompts at 1.2
        # (+11% pooled decode throughput), but the result at 1.0 was inconclusive.
        self.greedy_until = 1.0 if hw.gb10 else GREEDY_DRAFT_MAX_TEMPERATURE
        self.weights, self.config = weights, c
        self.taps = len(c.target_visits)
        layers = weights.layers
        self.wkv = torch.cat([torch.cat([w.wk_ctx, w.wv_ctx]) for w in layers])
        self.alpha = weights.fuse_alpha.contiguous()
        self.dflare = torch.stack([w.dflare_norm for w in layers])
        self.k_norm_ctx = torch.stack([w.k_norm_ctx for w in layers])
        ctx = DraftCtxKernel.get_or_build(
            hidden=c.hidden_size,
            layers=c.num_layers,
            kv_heads=c.num_kv_heads,
            taps=self.taps,
            smem_bytes=hw.smem_bytes,
            rms_eps=c.rms_eps,
        )
        # The block's layers: [wq; wk; wv], wo, gate/up interleaved by 16 rows, w_down.
        self.wqkv = torch.cat([torch.cat([w.wq, w.wk, w.wv]) for w in layers])
        self.wo = torch.cat([w.wo for w in layers])
        self.wgu = torch.cat([
            torch.stack([w.w_gate.view(-1, 16, c.hidden_size), w.w_up.view(-1, 16, c.hidden_size)],
                        dim=1).reshape(-1, c.hidden_size)
            for w in layers
        ])  # fmt: skip
        self.wd = torch.cat([w.w_down for w in layers])
        self.input_norm = torch.stack([w.input_norm for w in layers])
        self.post_norm = torch.stack([w.post_norm for w in layers])
        self.q_norm = torch.stack([w.q_norm for w in layers])
        self.k_norm = torch.stack([w.k_norm for w in layers])
        backbone = DraftBackboneKernel.get_or_build(
            hidden=c.hidden_size,
            layers=c.num_layers,
            q_heads=c.num_q_heads,
            kv_heads=c.num_kv_heads,
            intermediate=c.intermediate_size,
            rms_eps=c.rms_eps,
            local=c.local_layers,
            smem_bytes=hw.smem_bytes,
            window=c.sliding_window,
            qkv_splits=qkv_splits_for(c.hidden_size),
        )
        vocab = weights.lm_head.shape[0]
        head = DraftHeadKernel.get_or_build(
            hidden=c.hidden_size,
            vocab=vocab,
            rank=c.markov_rank,
            drafts=self.num_drafts,
            softcap=c.logit_softcap,
            smem_bytes=hw.smem_bytes,
            slots=-(-vocab // ROWS // hw.sms),
        )
        self._allocate(max_len, ctx, backbone, head, trace)
        self.rope = rope_table(c, self.max_len, device)
        # commit's default ``last`` for each row count, made before any capture.
        self.last_rows = torch.arange(TOKENS, device=device).view(TOKENS, 1)

    def _allocate(
        self,
        max_len: int,
        ctx: DraftCtxKernel,
        backbone: DraftBackboneKernel,
        head: DraftHeadKernel,
        trace: str | None = None,
        slot: tuple[DSparkCache, torch.Tensor] | None = None,
    ) -> None:
        """Allocate mutable state; a paired slot views its backbone's cache and output."""
        c, device = self.config, self.weights.lm_head.device
        max_len = -(-max_len // BLOCK) * BLOCK  # backbone reads whole KV blocks
        self.ctx = Launch(ctx, draft_table, device, trace)
        self.head = Launch(head, draft_table, device, trace)
        self.f_rnn = torch.zeros(c.hidden_size, device=device, dtype=torch.bfloat16)
        self.drafts = torch.zeros(self.num_drafts, device=device, dtype=torch.int64)
        self._backbone_op = backbone
        if slot is None:
            self.cache = DSparkCache.empty(c, max_len, device=device)
            self.hidden = torch.zeros(TOKENS, c.hidden_size, device=device, dtype=torch.bfloat16)
            self._backbone = Launch(backbone, draft_table, device, trace)
        else:
            self.cache, self.hidden = slot
            self._backbone = None
        self.max_len = self.cache.max_len

    @property
    def backbone(self) -> Launch:
        # A paired slot needs no private tagged scratch unless run separately.
        if self._backbone is None:
            self._backbone = Launch(self._backbone_op, draft_table, self.hidden.device)
        return self._backbone

    def fork(
        self,
        max_len: int,
        *,
        num_drafts: int | None = None,
        _slot: tuple[DSparkCache, torch.Tensor] | None = None,
    ) -> "DSparkMegakernel":
        """A fresh draft history sharing the checkpoint and the packed launch weights."""
        other = copy(self)
        head = self.head.op
        if num_drafts is not None and num_drafts != self.num_drafts:
            other.num_drafts = self.config.checked_drafts(num_drafts)
            head = head.with_settings(drafts=other.num_drafts)
        other._allocate(max_len, self.ctx.op, self._backbone_op, head, slot=_slot)
        if other.max_len > self.max_len:
            other.rope = rope_table(self.config, other.max_len, self.rope.device)
        else:
            other.rope = self.rope[: other.max_len]
        return other

    def kernels(self) -> list[tuple]:
        """The compile calls ``(compile_fn, kernel, gpu_arch)`` of the three draft launches
        (``attn_gym.warpdrive.cache.precompile_calls``' items)."""
        return [
            (compile_draft_ctx_kernel, self.ctx.op, self.gpu_arch),
            (compile_draft_backbone_kernel, self.backbone.op, self.gpu_arch),
            (compile_draft_head_kernel, self.head.op, self.gpu_arch),
        ]

    def commit(
        self, features: torch.Tensor, positions: torch.Tensor, last: torch.Tensor | None = None
    ) -> None:
        """Context K/V of bf16 ``(rows, taps, hidden)`` target ``features`` (1 to ``TOKENS``
        rows) at the consecutive int64 device ``positions`` (element 0 is read), and the Markov
        head's context from row ``last`` (a one-element int64 device index; None: the last
        row), the most recent committed position. Rows at positions outside ``[0, max_len)``
        are dropped; nothing else is checked (nothing syncs)."""
        rows = features.shape[0]
        if not 1 <= rows <= TOKENS:
            raise ValueError(f"commit takes 1 to {TOKENS} rows, got {rows}")
        if positions.numel() == 0:  # the kernel reads element 0
            raise ValueError("commit needs the rows' positions, got none")
        launch = self.ctx
        compile_draft_ctx_kernel(launch.op, self.gpu_arch)(
            self.wkv,
            features.reshape(rows * self.taps, -1),
            self.alpha,
            self.dflare,
            self.weights.markov_norm,
            self.k_norm_ctx,
            self.rope,
            self.cache.k.view(-1, self.config.head_dim),
            self.cache.v.view(-1, self.config.head_dim),
            self.f_rnn,
            positions,
            self.last_rows[rows - 1] if last is None else last.reshape(1),
            *launch.kernel_args(),
        )

    def commit_rows(self, features: torch.Tensor, start: int):
        """Host-driven commit of bf16 ``(rows, taps, hidden)`` features at positions ``start
        ..``, ``TOKENS`` rows per launch (prompt prefill)."""
        positions = torch.arange(start, start + features.shape[0], device=features.device)
        for first in range(0, features.shape[0], TOKENS):
            self.commit(features[first : first + TOKENS], positions[first : first + TOKENS])

    def block_states(self, anchor: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        """The mask rows' final normalized states of the block of the one-element int64 device
        ``anchor`` at the one-element int64 device ``pos``, in ``hidden`` (rows 0 .. 6)."""
        self._block_states(self.backbone, self.cache, self.hidden, anchor, pos)
        return self.hidden

    def _block_states(
        self,
        launch: Launch,
        cache: DSparkCache,
        hidden: torch.Tensor,
        anchor: torch.Tensor,
        pos: torch.Tensor,
    ) -> None:
        compile_draft_backbone_kernel(launch.op, self.gpu_arch)(
            self.wqkv,
            self.wo,
            self.wgu,
            self.wd,
            cache.k.view(-1, self.config.head_dim),
            cache.v.view(-1, self.config.head_dim),
            self.weights.embed,
            self.weights.embed_norm,
            self.weights.mask_embed,
            self.input_norm,
            self.post_norm,
            self.q_norm,
            self.k_norm,
            self.weights.norm,
            self.rope,
            anchor.reshape(launch.op.blocks),
            pos.reshape(launch.op.blocks),
            hidden,
            *launch.kernel_args(),
        )

    def markov(self, anchor: torch.Tensor) -> torch.Tensor:
        """Greedy drafts (num_drafts,) int64 (a buffer the next call overwrites) from the mask
        rows' states in ``hidden`` and the one-element int64 device ``anchor``."""
        w, launch = self.weights, self.head
        compile_draft_head_kernel(launch.op, self.gpu_arch)(
            w.rnn_proj,
            w.lm_head,
            w.fold_weight,
            self.hidden,
            self.f_rnn,
            w.rnn_bias,
            w.markov_w1,
            w.fold_bias,
            anchor.reshape(1),
            self.drafts,
            *launch.kernel_args(),
        )
        return self.drafts

    def propose(self, anchor: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        """Greedy drafts (num_drafts,) int64 for the positions after the one-element int64
        device ``anchor`` at the one-element int64 device ``pos`` (``pos + TOKENS <=
        max_len``, not checked), over the committed context; a buffer the next call
        overwrites."""
        self.block_states(anchor, pos)
        return self.markov(anchor)

    def sample(
        self,
        anchor: torch.Tensor,
        pos: torch.Tensor,
        sampling: Sampling,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if sampling.temperature <= self.greedy_until:
            return self.propose(anchor, pos), None
        # The fused greedy head returns only argmaxes. Reuse the backbone's mask states
        # (already stripped of the anchor) with the torch head for rejection sampling.
        self.block_states(anchor, pos)
        return self.sample_markov(anchor, sampling)

    def sample_markov(
        self, anchor: torch.Tensor, sampling: Sampling
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.hidden[: self.num_drafts]
        drafts, probabilities = markov_proposal(self.weights, self.f_rnn, hidden, anchor, sampling)
        return drafts, torch.stack(probabilities)

    def draft(
        self,
        anchor: torch.Tensor,
        pos: torch.Tensor,
        features: torch.Tensor,
        positions: torch.Tensor,
        last: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """One speculative step's drafting: ``commit(features, positions, last)`` (the last
        verify block's rows: rows past ``last`` were rejected, and this proposal rewrites their
        positions before reading them), then ``propose(anchor, pos)``. Every argument is a
        device tensor, so the step is CUDA-graph capturable."""
        self.commit(features, positions, last)
        return self.propose(anchor, pos)


class PairedBackbone:
    """One backbone launch over two contiguous but independently committed histories."""

    def __init__(
        self,
        draft: DSparkMegakernel,
        max_len: int,
        num_drafts: int,
        *,
        cache: DSparkCache | None = None,
    ):
        op = draft._backbone_op.with_settings(blocks=2)
        device = draft.hidden.device
        self.launch = Launch(op, draft_table, device)
        self.cache = cache or DSparkCache.empty(
            draft.config, -(-max_len // BLOCK) * BLOCK, device=device, blocks=2
        )
        self.hidden = draft.hidden.new_zeros((2 * TOKENS, draft.config.hidden_size))
        self.slots = []
        for k, v, hidden in zip(
            self.cache.k.chunk(2), self.cache.v.chunk(2), self.hidden.chunk(2), strict=True
        ):
            slot = draft.fork(max_len, num_drafts=num_drafts, _slot=(DSparkCache(k, v), hidden))
            self.slots.append(slot)

    def __call__(self, anchors: torch.Tensor, positions: torch.Tensor) -> None:
        self.slots[0]._block_states(self.launch, self.cache, self.hidden, anchors, positions)
