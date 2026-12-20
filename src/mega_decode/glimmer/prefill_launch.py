"""Single-role launches whose work is bounded by the live prefill row count."""

from types import SimpleNamespace

from attn_gym.warpdrive import WarpSpecialized
from cutlass import cute


class LiveRows(WarpSpecialized):
    def layouts(self) -> dict:
        return {}

    @cute.kernel
    def kernel(self, args):
        self.begin_roles(layouts=self.layouts())
        self.run_roles(SimpleNamespace(tensors=args), entry_sync=False)

    @cute.jit
    def launch_rows(self, args, grid, stream):
        self.kernel.set_name_prefix(self.get_name())
        self.kernel(args).launch(**self.launch_config(grid=grid), stream=stream)
