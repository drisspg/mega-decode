"""One attention half and its MLP half in a single Qwen4 cooperative launch.

Both halves use ``common.HalfKernel``'s weight ring, work cursor and epoch. Their scratch
slices are disjoint; only the four-stream residual crosses the boundary. Every attention
inject publishes its residual features and the MLP mixer waits on those features, not on a
grid barrier. PLE (when present) precedes this launch and the final mixer/head follow it.
"""

import torch
from attn_gym.warpdrive.cache import jit_cache

from mega_decode.megakernel.constants import STRICT_CHECKS
from mega_decode.megakernel.device import hardware
from mega_decode.qwen4 import common, gdn_half, geometry, indexed_half, mlp_half


class VisitKernel(mlp_half.MlpRows, common.HalfKernel):
    def __init__(
        self,
        hidden: int,
        rank: int,
        eps: float,
        width: int,
        experts: int,
        top_k: int,
        fp8: bool = False,
    ):
        super().__init__(hidden, rank, eps)
        self.fp8 = self.stream_fp8 = fp8
        self.init_mlp(width, experts, top_k)

    def get_name(self):
        name = f"qwen4_visit_{self.kind}_h{self.hidden}_r{self.rank}_i{self.width}_e{self.experts}k{self.top_k}"
        return name + mlp_half.fp8_suffix(self)


class GdnVisitKernel(gdn_half.GdnRows, VisitKernel):
    kind = "gdn"
    half_kinds = (gdn_half.GdnKernel, mlp_half.MlpKernel)

    def __init__(self, *args):
        super().__init__(*args)
        self.init_gdn()


class IndexedVisitKernel(indexed_half.IndexedRows, VisitKernel):
    kind = "indexed"
    half_kinds = (indexed_half.IndexedKernel, mlp_half.MlpKernel)

    def __init__(self, *args):
        super().__init__(*args)
        self.init_indexed()


@jit_cache
def compile_visit(op: VisitKernel, gpu_arch: str):
    return common.compile_halves(op, gpu_arch)


class Visit:
    """Private launch state for one layer kind. Calls must run on one stream, with disjoint
    input and output residuals. The table (not the binary) depends on indexed cache capacity.
    FP8 experts run on SM100 and SM103, streamed as in ``mlp_half.MlpHalf``.
    """

    def __init__(
        self,
        config,
        *,
        linear: bool,
        max_len: int,
        device: torch.device,
        checked=False,
        fp8=False,
        mrope: torch.Tensor | None = None,
    ):
        if fp8 and not geometry.streams_fp8(device):
            raise ValueError("FP8 visits require SM100 or SM103")
        cls = GdnVisitKernel if linear else IndexedVisitKernel
        op = cls.get_or_build(
            config.hidden_size,
            config.hc_lowrank,
            config.rms_eps,
            config.moe_intermediate_size,
            config.num_experts,
            config.experts_per_token,
            fp8,
            checked=checked,
            **STRICT_CHECKS,
        )
        if linear:
            attention_rows = gdn_half.GdnRows.body_rows(op)
            self.attention_args = gdn_half.body_args
        else:
            workspace = indexed_half.IndexedWorkspace(
                config, max_len=max_len, device=device, mrope=mrope
            )
            attention_rows = indexed_half.indexed_rows(max_len)
            self.attention_args = workspace.args
        rows = common.half_rows(op, attention_rows) + [
            [common.HALF_STRIDE + code, a, b]
            for code, a, b in common.half_rows(op, mlp_half.MlpRows.body_rows(op), half=1)
        ]
        self.gpu_arch = hardware(device).gpu_arch
        self.launch = common.launch_of(op, lambda ctas: rows, device)
        if not linear:
            self.launch.epoch_flags = workspace.epoch_flags

    def kernels(self) -> list[tuple]:
        return [(compile_visit, self.launch.op, self.gpu_arch)]

    def __call__(self, layer, caches, h, pos, h_out):
        common.run_halves(
            compile_visit,
            self.launch,
            self.gpu_arch,
            (layer.attn_hc, layer.mlp_hc),
            (
                self.attention_args(layer.mixer, *caches, pos),
                mlp_half.body_args(layer.moe, self.launch.op.fp8),
            ),
            h,
            h_out,
        )
