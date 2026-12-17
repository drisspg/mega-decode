"""The positional argument tails required by the compiled launch signatures."""

from types import SimpleNamespace

import torch

from mega_decode.megakernel.launch import Launch


def test_kernel_args_preserve_operand_order_and_use_current_buffers():
    workspace = torch.empty(8, dtype=torch.int32)
    table = torch.zeros(2, 4, dtype=torch.int32)
    op = SimpleNamespace(
        work=SimpleNamespace(launch_args=lambda device: (workspace, 2)), scratch_shapes={"x": 8}
    )
    launch = Launch(op, lambda op, ctas: table, "cpu")
    tail = (table, workspace, 2)
    private = (launch.scratch, launch.state, *tail)
    assert launch.table_args() == tail
    assert launch.kernel_args() == (launch.trace_buffer, *private)
    # A trace session replaces the placeholder after the launch has been built.
    trace = torch.empty(32, dtype=torch.int64)
    launch.trace_buffer = trace
    assert launch.kernel_args() == (trace, *private)
    slot = torch.zeros(1, dtype=torch.int32)
    assert launch.kernel_args(trace=False, state=slot) == (launch.scratch, slot, *tail)
    assert launch.kernel_args(trace=False) == private
