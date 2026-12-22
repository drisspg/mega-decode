"""Command-line choices, importable without PyTorch."""

from typing import Literal

Model = Literal["inkling", "qwen4", "glimmer"]
Backend = Literal["megakernel", "megakernel-spec", "dflash2", "spark"]
Precision = Literal["fp8", "bf16", "nvfp4"]
KVCache = Literal["auto", "bf16", "nvfp4"]
