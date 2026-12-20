"""Glimmer 1.5 target and DFlash assistant geometry."""

from mega_decode.megakernel.constants import HEAD_DIM

H = 6656
NQ, NKV, D = 32, 2, HEAD_DIM
Q, K, MLP = NQ * D, NKV * D, 19968
DRAFT_HEADS = 8
