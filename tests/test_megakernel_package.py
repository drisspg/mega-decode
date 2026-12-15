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
    families = {"qwen4", "inkling", "glimmer"}
    for source in PACKAGE.rglob("*.py"):
        owner = source.relative_to(PACKAGE).parts[0]
        for name in imports(source):
            parts = name.split(".")
            origin = f"{source.relative_to(PACKAGE)} imports {name}"
            if parts[0] == "attn_gym":
                allowed = {"warpdrive", "linear", "sparse"} if owner == "qwen4" else {"warpdrive"}
                assert parts[1] in allowed and "examples" not in parts, origin
            if owner in {"megakernel", *families} and len(parts) > 1 and parts[0] == "mega_decode":
                assert parts[1] not in families or owner == parts[1], origin
