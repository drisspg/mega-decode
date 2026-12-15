"""Run verify from its sources: ``uv run --locked python -m tools.verify --help``.

Python trusts bytecode whose source kept its size and modification second, as a quick same-size
edit can leave it, and it runs this module from that bytecode before any statement here can stop
it. So before anything else, the module starts verify again in a Python whose pycache_prefix is
os.devnull, where no bytecode exists: that Python compiles every module from its source, this one
included. A stale copy of any version that begins the same way only starts the fresh one.
"""

import os
import sys

if sys.pycache_prefix != os.devnull:
    os.execv(
        sys.executable, [sys.executable, "-X", f"pycache_prefix={os.devnull}", *sys.orig_argv[1:]]
    )

import importlib
from pathlib import Path

from .gpu import ROOT

# uv run reads these before Python starts: UV_WORKING_DIR to run another checkout's verify in that
# checkout, where nothing below could tell, and UV_PROJECT to run this checkout's verify in another
# project's environment. UV_PROJECT_ENVIRONMENT, UV_NO_SYNC and UV_NO_PROJECT also act before
# verify starts, but choose only the environment, not the code tested.
for name in ("UV_PROJECT", "UV_WORKING_DIR"):
    if name in os.environ:
        print(f"{name} is set: uv run may have started another checkout's verify", file=sys.stderr)
        raise SystemExit(2)

# verify checks the checkout it belongs to. With the working directory off the path
# (PYTHONSAFEPATH), -m can find another checkout's verify on PYTHONPATH.
if Path.cwd().resolve() != ROOT:
    print(f"python -m tools.verify loaded {ROOT}'s verify, not this directory's", file=sys.stderr)
    raise SystemExit(2)
importlib.import_module(".cli", __package__).app()
