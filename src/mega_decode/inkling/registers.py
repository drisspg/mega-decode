"""Register budgets shared by Inkling's visit and DSpark kernels."""

# Register budgets (setmaxnreg per warpgroup; the launch pads to 12 warps, 168 registers each):
# 9 warps would cap every warp at 168, 3 warps sharing a sub-partition's 16384 registers.
COMPUTE_REGS, LOAD_REGS = 232, 40
