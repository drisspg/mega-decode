"""A T=1 half's scratch uses one generation protocol throughout its lifetime."""

from unittest.mock import Mock

import pytest
import torch

from mega_decode.megakernel.launch import Launch
from mega_decode.qwen4.common import run_halves


@pytest.mark.parametrize("start_leased", [False, True], ids=["private-first", "leased-first"])
def test_half_rejects_generation_protocol_switch(start_leased):
    h = torch.empty(1)
    launch = Launch.__new__(Launch)
    launch.state = torch.zeros(2, dtype=torch.int32)
    launch.scratch = torch.zeros(8, dtype=torch.int64)
    launch.op = launch.table = launch.workspace = None
    launch.max_ctas = 1
    slot = torch.tensor([2], dtype=torch.int32)
    compiled = Mock()
    for _ in range(3):
        run_halves(compiled, launch, (), (), h, h, generation_slot=slot if start_leased else None)
    with pytest.raises(ValueError, match="generation"):
        run_halves(compiled, launch, (), (), h, h, generation_slot=None if start_leased else slot)
