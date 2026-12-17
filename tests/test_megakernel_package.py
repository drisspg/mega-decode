"""Depend on Attention Gym operators and Warpdrive, not its example models."""

import ast
from collections.abc import Iterator
from importlib.util import resolve_name
from pathlib import Path

import pytest
from attn_gym.warpdrive.cache._key import module_closure

import mega_decode
from mega_decode.megakernel.chat import FAMILIES

PACKAGE = Path(mega_decode.__file__).parent


def parse(source: Path) -> ast.Module:
    return ast.parse(source.read_bytes(), filename=str(source))


def bindings(source: Path) -> Iterator[tuple[str, str, str]]:
    """Each import in ``source`` as the name it binds, the full name of what that name refers to,
    and the full name it imports: ``import a.b`` binds ``a`` to ``a`` and imports ``a.b``."""
    package = ".".join(source.parent.relative_to(PACKAGE.parent).parts)
    for node in ast.walk(parse(source)):
        match node:
            case ast.Import(names=names):
                for alias in names:
                    root = alias.name.split(".")[0]
                    yield alias.asname or root, alias.name if alias.asname else root, alias.name
            case ast.ImportFrom(module=module, level=level, names=names):
                base = resolve_name("." * level + (module or ""), package)
                for alias in names:
                    name = f"{base}.{alias.name}"
                    yield alias.asname or alias.name, name, name


def imports(source: Path) -> Iterator[str]:
    return (imported for _, _, imported in bindings(source))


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


def test_qwen4_kernels_compile_through_its_target_check():
    """``qwen4.compile_check.checked_compile_tvm_ffi`` refuses a cold compile for an architecture
    other than the GPUs'; Warpdrive's own ``compile_tvm_ffi``, which other families import, does
    not, nor does ``code_prefetch.compile_with_prefetch``, which calls it. No Qwen4 module but
    compile_check.py imports or reads either."""
    unchecked = ("compile_tvm_ffi", "compile_with_prefetch")
    for source in (PACKAGE / "qwen4").rglob("*.py"):
        if source.name == "compile_check.py":
            continue
        for _, _, imported in bindings(source):
            assert imported.rpartition(".")[2] not in unchecked, (
                f"{source.name} imports {imported}"
            )
        for node in ast.walk(parse(source)):
            if isinstance(node, ast.Attribute) and node.attr in unchecked:
                pytest.fail(f"{source.name}:{node.lineno} reads {ast.unparse(node)}")


def test_qwen4_kernels_compile_from_kernel_modules_only():
    """The compile keys of the Qwen4 launches hash no Qwen4 host module: editing the runners,
    chat, speculative steps, prefill, MTP, benches or server recompiles nothing. The kernels that
    read no oracle shape hash neither the oracle nor its operand checks (``compile_check`` is
    their leaf), so editing the loader recompiles only the rest."""
    package = PACKAGE / "qwen4"
    host = {"bench", "block", "chat", "fast", "fp8_experts", "mtp", "mtp_kernel", "mtp_repair"}
    host |= {"prefill", "prefill_attention", "prefill_gdn", "runner", "serve", "spec", "stages"}
    host = {package / f"{name}.py" for name in host}
    oracle = {package / "ref.py", package / "geometry.py"}
    leaves = ("gdn_half", "gdn_kernel", "gdn_state_kernel", "head_kernel", "indexed_attn_kernel")
    leaves += ("mixer_kernel", "moe_kernel", "ple_kernel")
    rotary = ("indexer_kernel", "indexed_half", "tma_indexed", "visit_kernel")
    others = ("mlp_half", "select_kernel", "tma_block_common")
    roots = (("mega_decode", PACKAGE),)
    for kernel in leaves + rotary + others:
        closure = set(module_closure(package / f"{kernel}.py", roots))
        assert not host & closure, kernel
        assert kernel not in leaves or not oracle & closure, kernel
        assert (PACKAGE / "megakernel/rope.py" in closure) == (kernel in rotary), kernel


def names_compiler(node: ast.AST, names: set[str], compilers: set[str]) -> bool:
    """A compiler imported or bound under one of ``names``, or read from its module
    (``cache.compile_tvm_ffi``)."""
    return getattr(node, "id", None) in names or getattr(node, "attr", None) in compilers


def test_other_families_name_each_compiles_target():
    """Outside Qwen4, each compile names ``gpu_arch=``, the architecture of its operands' GPU:
    given none, it compiles for CuTeDSL's default in process and for Warpdrive's target in its
    workers, neither of which need be that GPU's. The one call exempt is
    ``compile_with_prefetch``'s that forwards its own ``**kwargs``, its caller's target
    included, to Warpdrive. A compiler imported under any name or read from its module counts,
    and so does a name bound to one, as ``compile_fn = ...`` is."""
    compilers = {"compile_tvm_ffi", "compile_with_prefetch"}
    forwarder = PACKAGE / "megakernel" / "code_prefetch.py"
    for source in PACKAGE.rglob("*.py"):
        if source.relative_to(PACKAGE).parts[0] == "qwen4":
            continue
        tree = parse(source)
        names = {
            name for name, full, _ in bindings(source) if full.rpartition(".")[2] in compilers
        }
        names |= {
            target.id
            for node in ast.walk(tree)
            if isinstance(node, ast.Assign)
            and any(names_compiler(n, names, compilers) for n in ast.walk(node.value))
            for target in node.targets
            if isinstance(target, ast.Name)
        }
        forwarding = {
            id(call)
            for node in tree.body
            if source == forwarder and getattr(node, "name", None) == "compile_with_prefetch"
            for call in ast.walk(node)
            if isinstance(call, ast.Call)
            and any(
                k.arg is None and getattr(k.value, "id", None) == node.args.kwarg.arg
                for k in call.keywords
            )
        }
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or id(node) in forwarding:
                continue
            if names_compiler(node.func, names, compilers):
                targets = [ast.unparse(k.value) for k in node.keywords if k.arg == "gpu_arch"]
                assert targets not in ([], ["None"]), (
                    f"{source.relative_to(PACKAGE)}:{node.lineno} compiles for no gpu_arch"
                )
