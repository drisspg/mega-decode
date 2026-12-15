"""git's variables that point git at another repository than the one it runs in.

git reads GIT_DIR, GIT_WORK_TREE, GIT_INDEX_FILE and the rest ahead of -C and the working
directory, and a git hook exports some of them to what it runs: a gate's git would then read, and
a test's fixture repository write, the hook's repository instead. verify's gates leave them out of
every child's environment, and tests/__init__.py removes them from the tests' own before any test
runs git. This module imports only the standard library, as tests/__init__.py needs.
"""

import functools
import subprocess


@functools.cache
def repository_variables() -> frozenset[str]:
    """The variables `git rev-parse --local-env-vars` lists: git's own list, for its version."""
    listed = subprocess.check_output(["git", "rev-parse", "--local-env-vars"], text=True)
    return frozenset(listed.split())
