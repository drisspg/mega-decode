"""Depend on Attention Gym operators and Warpdrive, not its example models."""

import ast
from collections.abc import Iterator
from importlib.util import resolve_name
from pathlib import Path

import mega_decode
from mega_decode.megakernel.chat import FAMILIES

PACKAGE = Path(mega_decode.__file__).parent


def imports(source: Path) -> Iterator[str]:
    package = ".".join(source.parent.relative_to(PACKAGE.parent).parts)
    for node in ast.walk(ast.parse(source.read_bytes(), filename=str(source))):
        match node:
            case ast.Import(names=names):
                yield from (alias.name for alias in names)
            case ast.ImportFrom(module=module, level=level, names=names):
                base = resolve_name("." * level + (module or ""), package)
                yield from (f"{base}.{alias.name}" for alias in names)


def test_model_import_boundaries():
    # The developer CLI's model_type dispatch is the one intended dynamic family import.
    for entry_point in FAMILIES.values():
        assert entry_point == "mega_decode.qwen4.chat", entry_point
    for family in ("megakernel", "qwen4"):
        for source in (PACKAGE / family).rglob("*.py"):
            for name in imports(source):
                parts = name.split(".")
                origin = f"{source.relative_to(PACKAGE)} imports {name}"
                if parts[0] == "attn_gym":
                    allowed = (
                        {"warpdrive", "linear", "sparse"} if family == "qwen4" else {"warpdrive"}
                    )
                    assert parts[1] in allowed and "examples" not in parts, origin
                    if parts[-1] == "jit_cache":
                        assert source == PACKAGE / "megakernel/cache.py", origin
                if family == "megakernel":
                    assert parts[:2] != ["mega_decode", "qwen4"], origin
