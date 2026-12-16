"""One BF16 copy of each B200 target matrix, in decode's 64-row, 256-column panels."""

import torch
import triton
import triton.language as tl

B200_SMS = 148  # The packed target's grid, one CTA per SM, the widest B200 kernel grid


def b200_class(device: torch.device | str) -> bool:
    """An SM100 GPU that holds the B200 kernels' fixed grids: a B200, or a 152-SM GB200."""
    props = torch.cuda.get_device_properties(device)
    return (props.major, props.minor) == (10, 0) and props.multi_processor_count >= B200_SMS


def packed_shape(rows: int, cols: int) -> tuple[int, int, int, int]:
    """Physical BF16 shape of a Glimmer B200 projection in 64-row, 256-column tiles."""
    if rows % 64 or cols % 256:
        raise ValueError(f"cannot tile Glimmer projection {(rows, cols)} into 64 x 256 blocks")
    return cols // 256, rows // 64, 256, 64


def pack_projection(weight: torch.Tensor) -> torch.Tensor:
    k, m, cols, rows = packed_shape(*weight.shape)
    return weight.view(m, rows, k, cols).permute(2, 0, 3, 1).contiguous()


@triton.jit
def _unpack(Panels, Columns, ROWS: tl.constexpr):
    # Copy 32 consecutive columns of a panel. Each 64-row stripe is
    # contiguous in both layouts, unlike a generic 4-D permute + copy.
    block = tl.program_id(0)
    col = block // (ROWS // 64) * 32
    row = block % (ROWS // 64) * 64
    src = col // 256 * (256 * ROWS) + row * 256 + col % 256 * 64
    dst = col * ROWS + row
    i = tl.arange(0, 32 * 64)
    values = tl.load(Panels + src + i, eviction_policy="evict_first")
    tl.store(Columns + dst + i // 64 * ROWS + i % 64, values)


def unpack_projection(weight: torch.Tensor) -> torch.Tensor:
    """Restore a column-major [out, in] matrix for a single F.linear prefill call."""
    k, m, cols, rows = weight.shape
    if weight.is_cuda and weight.is_contiguous() and weight.numel() < 2**31:
        assert (cols, rows) == (256, 64)
        out = weight.new_empty((k * cols, m * rows))
        with torch.cuda.device(weight.device):
            _unpack[(weight.numel() // (32 * 64),)](weight, out, m * rows)
        return out.T
    return weight.permute(0, 2, 1, 3).contiguous().view(k * cols, m * rows).T
