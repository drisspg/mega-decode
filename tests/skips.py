"""The skips each verify command's --fail-on-skip expects: tests of hardware or sources that
command does not provide."""

GB10_ONLY = "requires GB10"
B200_ONLY = "requires a B200-class GPU (SM100 or SM103 with 148+ SMs)"
# device reserves one GPU, so no gate runs the test that needs a second. Run it with:
# gpu-run --gpus 2 auto -- .venv/bin/python -m pytest tests/test_glimmer_heads.py::test_triton_launches_follow_input_device
TWO_GPUS = "requires a second GPU"
NEEDS_CUDA = "needs CUDA"
NEEDS_QWEN4_SOURCE = (
    "needs the Qwen4 modeling source from Transformers cff9901b on PYTHONPATH "
    "(tools.verify host or device --transformers-src)"
)
# device runs on one reserved SM100 GPU, where only tests for other hardware skip: GB10, a
# B200-class GPU (on a smaller SM100) or a second GPU. host hides GPUs: the GPU tests skip,
# and so do the Hugging Face parity tests unless --transformers-src provides their source
# (host-parity). feature expects no skip.
EXPECTED_SKIPS = {
    "device": {GB10_ONLY, B200_ONLY, TWO_GPUS},
    "host": {NEEDS_CUDA, NEEDS_QWEN4_SOURCE},
    "host-parity": {NEEDS_CUDA},
    "feature": set(),
}
