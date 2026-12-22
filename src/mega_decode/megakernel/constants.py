"""Tile geometry, shared-memory budgets and compile settings shared by the megakernels.
Plain Python so host code (loaders, schedulers) can read it without CuTeDSL."""

# A weight stage is ROWS rows x TILE_K bf16 columns (16 KB), and a GEMV work item's tile is
# ROWS rows; a KV stage is BLOCK positions of one HEAD_DIM head, also 16 KB.
ROWS, TILE_K, BLOCK, HEAD_DIM = 32, 256, 64, 128
STAGE_BYTES = ROWS * TILE_K * 2
MAX_STAGES = 12  # cap on the default ring depth (``ring.ring_stages``)
SMEM_BYTES = 232448  # SM100 per-block shared memory (227 KB)
B200_SMS = 148  # Physical SM count; each family chooses its own grid.
SMEM_HEADROOM = 1024  # for barriers and alignment
# The compute role: COMPUTE_WARPS warps, warp w owning rows ROWS_PER_WARP * w .. of a tile.
COMPUTE_WARPS = 8
ROWS_PER_WARP = ROWS // COMPUTE_WARPS
COMPUTE_THREADS = 32 * COMPUTE_WARPS
RED_VALUES = 16  # values a ``regmath.cta_sum`` slot reduces at once
# Sleep between failed polls of a wait that spans other CTAs' work (``tagged.fetch``'s backoff).
BACKOFF_NS = 100
EVICT_FIRST = 0x12F0000000000000  # TMA L2 cache hint (CUTLASS CacheHintSm90::EVICT_FIRST)
# PTX createpolicy.fractional.L2::evict_normal (CCCL __l2_interleave_normal_demote); not
# CUTLASS CacheHintSm90::EVICT_NORMAL (0x1000000000000000).
EVICT_NORMAL = 0x16F0000000000000
LOG2E = 1.4426950408889634
# Geometry shared by the multi-token GEMVs, TMA boxes and shared-memory plans.
MMA_N = 8  # tokens per MMA
BOX = 64  # bf16 columns per swizzled box (128 bytes)
QBOX = 32  # packed 32-bit words per swizzled box (128 bytes)
X_PAD = 8  # bf16 elements after each GEMV input row: rows 4 mod 32 words apart
DBUF_FLOATS = 4 * 32 * MMA_N  # ``multi_gemv.finish``'s partial tiles: quarter, row, token

# Pass both checks together. Warpdrive pickles explicit settings but reconstructs omitted
# defaults in the worker. Splitting the two equal strings changes pickle's backreferences
# in the disk key, so the launcher would recompile the worker's kernel.
STRICT_CHECKS = {"alias_check": "strict", "liveness_check": "strict"}
