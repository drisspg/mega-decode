"""The tests of mega-decode.

pytest imports this package first, before tests/conftest.py and any other repository module that
might keep the gpu-run it finds. A test that reached the real gpu-run would reserve another GPU on
a shared machine, from a gate that hides GPUs or already holds one. So, with the values of
tools/verify/reservations.py, which imports only the standard library and which verify's gates
apply before pytest starts, the failing gpu-run in no-reservations/ goes first on PATH, and
GPU_RUN_LOCK_DIR names a directory no one can make, which fails the real gpu-run before it
reserves anything should a test still find it, through an absolute path or a login shell's PATH.
Inside a reservation, the real gpu-run exports GPU_RUN_GPU_UUID and GPU_RUN_GPU_INDEX, and a
gpu-run auto that inherits them runs its command on that GPU before it makes its lock directory,
so both go too. A child that clears its environment escapes all three. tests/conftest.py records
each pytest process's calls to the stand-in. Tests of reservations put their stand-in ahead of
this one.

A git hook that runs pytest exports git's repository variables, which would point the git of a
test at the hook's repository, to list its files or write its index: they go too. So do the user's
and the system's git configuration, where a core.hooksPath would run another repository's hooks.
With them goes any safe.directory entry trusting this checkout when someone else owns it, so it is
trusted here instead: running its tests already runs its code.
"""

import os
from pathlib import Path

from tools.verify.repository import repository_variables
from tools.verify.reservations import NO_LOCKS, NO_RESERVATIONS, RESERVATION

os.environ["PATH"] = os.pathsep.join((str(NO_RESERVATIONS), os.environ["PATH"]))
os.environ["GPU_RUN_LOCK_DIR"] = NO_LOCKS
for name in (*RESERVATION, *repository_variables()):
    os.environ.pop(name, None)
os.environ |= {
    "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_CONFIG_COUNT": "1",
    "GIT_CONFIG_KEY_0": "safe.directory",
    "GIT_CONFIG_VALUE_0": str(Path(__file__).resolve().parents[1]),
}
