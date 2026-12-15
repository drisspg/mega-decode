"""What keeps a gate's tests from reserving a GPU. verify's pytest command applies it before
Python starts, and tests/__init__.py applies it again before any other repository code runs. This
module imports only the standard library, so loading it keeps no gpu-run."""

from pathlib import Path

# The failing gpu-run that tests find first on PATH.
NO_RESERVATIONS = Path(__file__).resolve().parents[2] / "tests/no-reservations"
# A lock directory no one can make: the real gpu-run fails making it, before it reserves a GPU.
NO_LOCKS = "/dev/null/no-reservations"
# What the real gpu-run exports to the command it reserved for. A gpu-run auto that inherits them
# runs its own command on that GPU at once, before it makes its lock directory.
RESERVATION = ("GPU_RUN_GPU_UUID", "GPU_RUN_GPU_INDEX")
