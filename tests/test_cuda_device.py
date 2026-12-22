"""A lint of src and examples against direct references that place work on a hard-coded,
current or default CUDA device: device placement flows from the caller or from the tensors at
hand, so a model on any GPU allocates beside its weights. Only the entry points (in src a short
list; in an example its ``main`` and Typer commands) ask ``megakernel.device`` for the current
device.

It is a backstop: the placement tests (``test_device_placement``), which build the runners and
check where everything they hold lives, are the guard. It sees names, attribute chains and calls
as written, not values, with two exceptions: a torch path names its object, so
``torch.cuda.graphs.CUDAGraph`` is ``torch.cuda.CUDAGraph``, and ``torch.get_device_module(...)``
is ``torch.cuda``; and ``megakernel.device.current_device`` is followed through each import
among src and the examples of it or of a module that holds it (``from bench import chat``, then
``chat.current_device()``). Any read of an attribute named ``type`` is refused, wherever its
value goes, unless it is in a comparison, a ``device_type=`` keyword, ``torch.device``'s type
beside an index expression other than a literal None, or a method call (``Tensor.type(...)``). It
misses a device-taking torch.cuda function referenced and called later (``sync =
torch.cuda.synchronize``, ``partial(torch.cuda.synchronize)``,
``default_factory=torch.cuda.Stream``), a device module bound to a name, a device's type reached
without reading ``.type`` (``str(device).split(":")[0]``, ``getattr``), an index expression
that evaluates to None, a package re-exported above the module that holds ``current_device``
(``bench.megakernel.device.current_device``), a CUDA event not bound by a plain assignment, a
Triton launch through a parameter, another name or ``.run``, and a guard that names the wrong
device."""

import ast
import functools
import pkgutil
import re
from collections import Counter
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
SRC = ROOT / "src"
DEVICE = SRC / "mega_decode" / "megakernel" / "device.py"  # the one reader of the current device
CUDA = re.compile(r"cuda(:\S*)?")  # with an index, or a placeholder for one
# Functions that read torch's current or default device, wherever they are referenced: a
# reference can be called later, as a default_factory is.
CURRENT = {
    "torch.cuda.current_device",
    "torch.get_default_device",
    "torch.accelerator.current_accelerator",
    "torch.accelerator.current_device_index",
}
# Each torch.cuda call this code makes, by what it acts on. CUDA_DEVICE names where each call
# takes its device (or a stream context its stream): absent, None or a bare ordinal there means
# the current device. DEVICE_FREE need none, and GUARDED act on it unless inside
# torch.cuda.device. Any other torch.cuda call is unclassified: add it to one of them.
CUDA_DEVICE = {
    **{
        f"torch.cuda.{name}": ("device", 0)
        for name in (
            "synchronize", "get_device_capability", "get_device_properties", "get_device_name",
            "mem_get_info", "memory_allocated", "max_memory_allocated", "max_memory_reserved",
            "reset_peak_memory_stats", "memory_stats", "current_stream", "Stream", "device",
        )
    },
    "torch.cuda.stream": ("stream", 0),
    "torch.cuda.use_mem_pool": ("device", 1),
}  # fmt: skip
DEVICE_FREE = {"torch.cuda.is_available", "torch.cuda.Event"}
# Capture: torch.cuda.graph synchronizes the current device on entry, and a bare CUDAGraph
# captures on the current stream. device.capture_graph captures on the device it is given. Any
# reference but an annotation is refused: an alias can be called later.
CAPTURES = {"torch.cuda.graph", "torch.cuda.CUDAGraph"}
# Functions that act on the current device or its stream and take no device: call them only
# inside torch.cuda.device of their operands, where Triton kernels launch too.
GUARDED = {
    "torch.profiler.profile",  # synchronizes the current device on exit
    "torch.cuda.is_current_stream_capturing",
    "torch.cuda.empty_cache",
    "torch.cuda.MemPool.from_py_allocator",
}
# The functions that may call megakernel.device.current_device: each picks the GPU of a process
# that holds no tensor yet.
ENTRY_POINTS = {
    "runtime.py:profile",  # the CLI, server and Pi, once, with the settings that depend on it
    "qwen4/chat.py:main",  # the Qwen4 developer CLI
    # The benchmarks run on the GPU their caller selected.
    "inkling/bench.py:main",
    "inkling/draft_bench.py:main",
    "inkling/dspark.py:main",
    "qwen4/bench.py:main",
}


def names_cuda(node: ast.AST) -> bool:
    """A string, or the start of an f-string, that names a CUDA device."""
    if isinstance(node, ast.JoinedStr) and node.values:
        node = node.values[0]
    return (
        isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and CUDA.fullmatch(node.value) is not None
    )


def is_ordinal(node: ast.AST | None) -> bool:
    return isinstance(node, ast.Constant) and type(node.value) is int


def annotations(tree: ast.Module) -> set[ast.AST]:
    """Names within annotations refer to types, not graph captures."""
    result = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.arg, ast.AnnAssign)) and node.annotation is not None:
            result.update(ast.walk(node.annotation))
        elif (
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.returns is not None
        ):
            result.update(ast.walk(node.returns))
    return result


def is_none_or_absent(node: ast.AST | None) -> bool:
    return node is None or (isinstance(node, ast.Constant) and node.value is None)


def imported_names(tree: ast.Module, *packages: str) -> dict[str, str]:
    """Local names bound to the top-level ``packages`` or to their members, by their dotted
    paths."""
    names = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in packages:
                    names[alias.asname or root] = alias.name if alias.asname else root
        elif (
            isinstance(node, ast.ImportFrom)
            and node.level == 0
            and (node.module or "").split(".")[0] in packages
        ):
            for alias in node.names:
                names[alias.asname or alias.name] = f"{node.module}.{alias.name}"
    return names


def dotted(node: ast.AST, names: dict[str, str]) -> str | None:
    """The dotted path of a name or attribute chain rooted at an imported name, or at
    ``torch.get_device_module(...)``, which on a CUDA device is ``torch.cuda`` whatever its
    index. A torch path is the classified one of the same object, if any."""
    attrs = []
    while isinstance(node, ast.Attribute):
        attrs.append(node.attr)
        node = node.value
    if isinstance(node, ast.Call) and dotted(node.func, names) == "torch.get_device_module":
        root = "torch.cuda"
    elif isinstance(node, ast.Name) and node.id in names:
        root = names[node.id]
    else:
        return None
    return classified(".".join([root, *reversed(attrs)]))


def argument(call: ast.Call, name: str, position: int | None = None) -> ast.AST | None:
    """The value ``call`` passes for parameter ``name``, keyword or positional."""
    for keyword in call.keywords:
        if keyword.arg == name:
            return keyword.value
    if position is not None and position < len(call.args):
        return call.args[position]
    return None


def names_no_device(call: ast.Call, path: str) -> bool:
    """A CUDA_DEVICE call whose device (or stream) is absent, None or a bare ordinal."""
    value = argument(call, *CUDA_DEVICE[path])
    return is_none_or_absent(value) or is_ordinal(value)


# Factories that allocate on the default device unless given one, even with out=: a
# default-device context supplies a device that conflicts with the output's.
FACTORIES = {
    f"torch.{name}"
    for name in (
        "tensor", "as_tensor", "asarray", "scalar_tensor", "zeros", "ones", "empty",
        "empty_strided", "full", "arange", "range", "linspace", "logspace", "eye", "rand",
        "randn", "randint", "randperm", "normal", "tril_indices", "triu_indices",
        "hann_window", "hamming_window", "bartlett_window", "blackman_window", "kaiser_window",
    )
}  # fmt: skip

# The objects classified above by path, so that a path to the same object, as where it is
# defined (torch.cuda.graphs.CUDAGraph), is classified alike.
CLASSIFIED = {
    id(pkgutil.resolve_name(path)): path
    for path in CURRENT | CUDA_DEVICE.keys() | DEVICE_FREE | CAPTURES | GUARDED | FACTORIES
    | {"torch.device", "torch.get_device_module"}
}  # fmt: skip


@functools.cache
def classified(path: str) -> str:
    """The classified path of the torch object ``path`` names, else ``path``."""
    if not path.startswith("torch."):
        return path
    try:
        return CLASSIFIED.get(id(pkgutil.resolve_name(path)), path)
    except (ImportError, AttributeError, ValueError):
        return path


# What each kind of violation breaks, and its fix.
LITERAL = "names a CUDA device literally: take the device from an argument or a tensor"
DEFAULT = "gives a device parameter a default: make the caller name it"
ORDINAL = "names a GPU by bare ordinal: pass a torch.device from an argument or a tensor"
TYPE_ONLY = "keeps only a device's type, which names the current GPU: pass the device itself"
DOT_CUDA = ".cuda() moves to the current device: use .to(device)"
EVENT = "uses a CUDA event on the current stream: pass the operands' stream"
CURRENT_READ = (
    "reads the current or default device: take the device from a tensor; an entry point without "
    "one asks megakernel.device.current_device"
)
FACTORY = (
    'allocates on the default device: pass device= (device="cpu" for a host table), even '
    "beside out="
)
NO_DEVICE = "acts on the current device: name the device (or stream)"
CAPTURE = "captures on the current device or stream: capture with device.capture_graph"
UNCLASSIFIED = (
    "is an unclassified torch.cuda or torch.accelerator call: add it to CUDA_DEVICE, DEVICE_FREE, "
    "CAPTURES or GUARDED"
)
UNGUARDED = (
    "launches a Triton kernel, or uses a GUARDED function, on the current device: call it inside "
    "torch.cuda.device of its operands"
)
ASKS_BESIDE_A_DEVICE = (
    "asks for the current device in a function that is given one: use the device it is given"
)


def triton_kernels(tree: ast.Module) -> set[str]:
    """The names of the module's ``triton.jit`` functions, however triton is imported."""
    names = {"triton": "triton", **imported_names(tree, "triton")}
    return {
        node.name
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef)
        and any(
            dotted(d.func if isinstance(d, ast.Call) else d, names) == "triton.jit"
            for d in node.decorator_list
        )
    }


def same_scope(node: ast.AST) -> Iterator[ast.AST]:
    """``node`` and the nodes within it that run when it does: not the bodies of the functions,
    lambdas and generator expressions it defines, which run whenever they are called or
    consumed."""
    yield node
    if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.GeneratorExp)):
        for child in ast.iter_child_nodes(node):
            yield from same_scope(child)


def name_of(node: ast.AST) -> str | None:
    """The bare name or final attribute, for tracking Triton aliases and CUDA events."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def unguarded(tree: ast.Module, names: dict[str, str], kernels: set[str]) -> list[int]:
    """The launches ``kernel[grid](...)`` of Triton kernels (``kernels``, the module's own
    and the names bound to them) outside a ``torch.cuda.device`` block or in a function defined
    there, which may run after it, and the references to GUARDED functions other than calls
    within such a block: Triton launches on the current device and its stream, and a GUARDED
    function acts on the current device too, wherever a reference to it is called."""
    kernels = kernels | triton_kernels(tree)
    kernels |= {
        alias.asname
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
        if alias.name in kernels and alias.asname
    }
    kernels |= {
        target.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign) and name_of(node.value) in kernels
        for target in node.targets
        if isinstance(target, ast.Name)
    }

    guarded_calls = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.With):
            continue
        for i, item in enumerate(node.items):
            expr = item.context_expr
            if isinstance(expr, ast.Call) and dotted(expr.func, names) == "torch.cuda.device":
                # Only direct calls are safe. A function bound here can be called later.
                later = [other.context_expr for other in node.items[i + 1 :]]
                guarded_calls.update(
                    call.func
                    for root in later + node.body
                    for call in same_scope(root)
                    if isinstance(call, ast.Call)
                )
                break
    return [
        node.lineno
        for node in ast.walk(tree)
        if (
            isinstance(node, (ast.Name, ast.Attribute))
            and dotted(node, names) in GUARDED
            and node not in guarded_calls
        )
        or (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Subscript)
            and name_of(node.func.value) in kernels
            and node.func not in guarded_calls
        )
    ]


def device_violations(source: str, kernels: frozenset[str] = frozenset()) -> set[tuple[int, str]]:
    """Each offending line and its placement rule, including launches of imported ``kernels``.

    A comparison can name a device type without selecting a GPU. A factory must still name
    a device even with ``out=``, while ``Tensor.new_*`` allocates beside its tensor.
    """
    tree = ast.parse(source)
    names = {"torch": "torch", **imported_names(tree, "torch")}
    compared: set[ast.expr] = set()
    typed: set[ast.expr] = set()
    called: set[ast.expr] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Compare):
            operands = [node.left, *node.comparators]
            if all(isinstance(op, (ast.Eq, ast.NotEq)) for op in node.ops):
                compared.update(operands)
            elif all(isinstance(op, (ast.In, ast.NotIn)) for op in node.ops):
                for operand in node.comparators:
                    if isinstance(operand, (ast.Tuple, ast.List, ast.Set)):
                        compared.update(operand.elts)
            # A .type comparison can also compare tuples or lists of types.
            typed.update(operands)
            for operand in operands:
                if isinstance(operand, (ast.Tuple, ast.List)):
                    typed.update(operand.elts)
        elif isinstance(node, ast.Call):
            called.add(node.func)
            typed.update(k.value for k in node.keywords if k.arg == "device_type")
            if (
                dotted(node.func, names) == "torch.device"
                and not is_none_or_absent(argument(node, "index", 1))
                and (kind := argument(node, "type", 0)) is not None
            ):
                typed.add(kind)

    def makes_event(node: ast.AST) -> bool:
        return isinstance(node, ast.Call) and dotted(node.func, names) == "torch.cuda.Event"

    events = {
        name_of(target)
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign) and makes_event(node.value)
        for target in node.targets
        if isinstance(target, (ast.Name, ast.Attribute))
    }

    def rule(node: ast.Call) -> str | None:
        path = dotted(node.func, names) or ""
        method = node.func.attr if isinstance(node.func, ast.Attribute) else None
        if method == "cuda":
            return DOT_CUDA
        if (
            method in ("record", "wait")
            and (makes_event(node.func.value) or name_of(node.func.value) in events)
            and is_none_or_absent(argument(node, "stream", 0))
        ):
            return EVENT
        given = [k.value for k in node.keywords if k.arg == "device"]  # the devices it is given
        if method == "to" and node.args:
            given.append(node.args[0])
        index = argument(node, "index", 1)
        if any(map(is_ordinal, given)) or (
            path == "torch.device" and any(map(is_ordinal, [*node.args, index]))
        ):
            return ORDINAL
        if path in CURRENT:
            return None  # found as a reference
        if path in FACTORIES and is_none_or_absent(argument(node, "device")):
            return FACTORY
        if (
            not path.startswith(("torch.cuda.", "torch.accelerator."))
            or path in DEVICE_FREE | GUARDED
        ):
            return None
        if path in CAPTURES:
            return CAPTURE
        if path not in CUDA_DEVICE:
            return UNCLASSIFIED
        if names_no_device(node, path):
            return NO_DEVICE
        return None

    exempt = called | annotations(tree)  # a call is rule()'s; an annotation calls nothing
    violations = set()
    for node in ast.walk(tree):
        if names_cuda(node) and node not in compared:
            violations.add((node.lineno, LITERAL))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            args = node.args
            positional = args.posonlyargs + args.args
            defaults = [*zip(positional[len(positional) - len(args.defaults) :], args.defaults)]
            defaults += zip(args.kwonlyargs, args.kw_defaults)
            violations.update(
                (d.lineno, DEFAULT) for a, d in defaults if a.arg == "device" and d is not None
            )
        elif isinstance(node, ast.Call) and (broken := rule(node)):
            violations.add((node.lineno, broken))
        elif isinstance(node, (ast.Name, ast.Attribute)) and dotted(node, names) in CURRENT:
            violations.add((node.lineno, CURRENT_READ))
        elif (
            isinstance(node, ast.Attribute)
            and node.attr == "type"
            and isinstance(node.ctx, ast.Load)
            and node not in typed
            and node not in called  # Tensor.type(...)
        ):
            violations.add((node.lineno, TYPE_ONLY))
        elif (
            isinstance(node, (ast.Name, ast.Attribute))
            and dotted(node, names) in CAPTURES
            and node not in exempt
        ):
            violations.add((node.lineno, CAPTURE))
    violations.update((line, UNGUARDED) for line in unguarded(tree, names, set(kernels)))
    return violations


def first_party_names(tree: ast.Module, module: str, roots: set[str]) -> dict[str, str]:
    """Local names of ``module`` (dotted) bound to the modules under the top-level ``roots`` or
    to their members, by absolute or relative import, by their dotted paths."""
    names = imported_names(tree, *roots)
    package = module.split(".")[:-1]
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.level:
            base = package[: len(package) - node.level + 1]
            parent = ".".join([*base, *filter(None, [node.module])])
            names |= {alias.asname or alias.name: f"{parent}.{alias.name}" for alias in node.names}
    return names


def module_name(path: Path) -> str:
    return ".".join(path.relative_to(SRC).with_suffix("").parts)


SOURCES = sorted(SRC.rglob("*.py"))
EXAMPLES = sorted((ROOT / "examples").rglob("*.py"))


def current_device_paths(modules: dict[str, ast.Module]) -> set[str]:
    """The dotted paths that name ``megakernel.device.current_device`` among ``modules`` (by
    dotted name): its own, and each module's import of one of them or of the module that holds
    one, so ``chat.current_device`` names it where ``qwen4.chat`` imports it, and so does
    ``bench.chat.current_device`` where ``bench`` imports ``qwen4.chat``."""
    paths = {"mega_decode.megakernel.device.current_device"}
    roots = {module.split(".")[0] for module in modules}
    bound = {
        (f"{module.removesuffix('.__init__')}.{name}", path)
        for module, tree in modules.items()
        for name, path in first_party_names(tree, module, roots).items()
    }
    while (
        reexports := {
            name + known.removeprefix(path)
            for name, path in bound
            for known in paths
            if path in (known, known.rpartition(".")[0])
        }
        - paths
    ):
        paths |= reexports
    return paths


def source_names() -> tuple[set[str], frozenset[str]]:
    """Current-device query paths and Triton kernels a different module might import."""
    sources = {module_name(path): ast.parse(path.read_text()) for path in SOURCES}
    kernels = frozenset(name for tree in sources.values() for name in triton_kernels(tree))
    # An example may be imported by stem from a sibling, or by its examples package path.
    for path in EXAMPLES:
        tree = ast.parse(path.read_text())
        sources[path.stem] = tree
        sources[".".join(path.relative_to(ROOT).with_suffix("").parts)] = tree
    return current_device_paths(sources), kernels


CURRENT_DEVICE, KERNELS = source_names()


def current_device_references(
    tree: ast.Module, module: str, paths: set[str] = CURRENT_DEVICE
) -> Callable[[ast.AST], list[int]]:
    """A function giving the lines within a node of ``module`` (dotted) that refer to
    ``megakernel.device.current_device`` by one of its ``paths``, directly or through a
    first-party module or example that imports it: a call, or a name bound for a later call."""
    names = first_party_names(tree, module, {path.split(".")[0] for path in paths})

    def references(node: ast.AST) -> list[int]:
        return [
            n.lineno
            for n in ast.walk(node)
            if isinstance(n, (ast.Name, ast.Attribute)) and dotted(n, names) in paths
        ]

    return references


def current_device_callers(
    source: str, module: str, paths: set[str] = CURRENT_DEVICE
) -> Counter[str]:
    """How often each top-level function and method of ``module`` (dotted) refers to
    ``megakernel.device.current_device`` by one of its ``paths``; ``<module>`` counts references
    at module or class scope."""
    tree = ast.parse(source)
    references = current_device_references(tree, module, paths)
    callers = Counter()
    for top in tree.body:
        for scope in top.body if isinstance(top, ast.ClassDef) else [top]:
            if isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef)):
                name = f"{top.name}.{scope.name}" if scope is not top else scope.name
            else:
                name = "<module>"
            callers[name] += len(references(scope))
    return +callers  # without the scopes that never refer to it


def asks_beside_a_device(source: str, module: str) -> set[int]:
    """The lines of ``module`` (dotted) that refer to ``megakernel.device.current_device``
    within a function or lambda with a parameter named ``device``, however deeply nested."""
    tree = ast.parse(source)
    references = current_device_references(tree, module)
    return {
        line
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda))
        and "device" in {a.arg for a in ast.walk(node.args) if isinstance(a, ast.arg)}
        for line in references(node)
    }


@pytest.mark.parametrize(
    "line, rules",
    [
        ('def f(x, device="cuda"): ...', [DEFAULT, LITERAL]),
        ('def f(x, *, device="cuda:1"): ...', [DEFAULT, LITERAL]),
        ('torch.zeros(1, device="cuda")', [LITERAL]),
        ("x = y.cuda()", [DOT_CUDA]),
        ('torch.device("cuda", torch.cuda.current_device())', [LITERAL, CURRENT_READ]),
        ('torch.device(type="cuda", index=0)', [ORDINAL, LITERAL]),
        ('x = y.to("cuda")', [LITERAL]),
        ('x.to("cuda")', [LITERAL]),
        ('torch.zeros(1, device=f"cuda:{index}")', [LITERAL]),
        ('torch.zeros(1, device="cuda:%d" % index)', [LITERAL]),
        ('torch.zeros(1, device="cuda:{}".format(index))', [LITERAL]),
        ("def f(x, device=None): ...", [DEFAULT]),
        ('def f(x, *, device=torch.device("cpu")): ...', [DEFAULT]),
        ('torch.Generator("cuda")', [LITERAL]),
        ('safe_open(path, "pt", "cuda:0")', [LITERAL]),
        ('DEVICE = "cuda"', [LITERAL]),
        ('device = device or "cuda"', [LITERAL]),
        ('device = "cuda" if torch.cuda.is_available() else "cpu"', [LITERAL]),
        ("torch.full((1,), -1, device=0)", [ORDINAL]),
        ("def f(x, *, device=0): ...", [DEFAULT]),
        ("torch.device(0)", [ORDINAL]),
        ("device = torch.accelerator.current_accelerator()", [CURRENT_READ]),
        ("index = torch.accelerator.current_device_index()", [CURRENT_READ]),
        ("index = torch.cuda.current_device()", [CURRENT_READ]),
        ("from torch.cuda import current_device as selected\nselected()", [CURRENT_READ]),
        ("from torch import cuda\ncuda.current_device()", [CURRENT_READ]),
        (
            "from torch.accelerator import current_accelerator\ncurrent_accelerator()",
            [CURRENT_READ],
        ),
        ("import torch as t\nt.cuda.current_device()", [CURRENT_READ]),
        ("torch.cuda.synchronize()", [NO_DEVICE]),
        ("torch.cuda.Stream()", [NO_DEVICE]),
        ("torch.cuda.current_stream()", [NO_DEVICE]),
        ("torch.cuda.memory_allocated()", [NO_DEVICE]),
        ("torch.cuda.get_device_capability()", [NO_DEVICE]),
        ("torch.cuda.get_device_properties()", [NO_DEVICE]),
        ("torch.cuda.get_device_name()", [NO_DEVICE]),
        ("torch.cuda.mem_get_info()", [NO_DEVICE]),
        ("torch.cuda.mem_get_info(device)", []),
        ("torch.cuda.max_memory_allocated()", [NO_DEVICE]),
        ("torch.cuda.reset_peak_memory_stats()", [NO_DEVICE]),
        ("torch.cuda.default_stream()", [UNCLASSIFIED]),
        ("torch.cuda.get_device_properties(0)", [NO_DEVICE]),
        ("torch.cuda.get_device_capability(0)", [NO_DEVICE]),
        ("torch.cuda.Stream(0)", [NO_DEVICE]),
        ("torch.cuda.synchronize(0)", [NO_DEVICE]),
        ("torch.cuda.synchronize(None)", [NO_DEVICE]),
        ("torch.cuda.synchronize(device=None)", [NO_DEVICE]),
        ("with torch.cuda.device(0): ...", [NO_DEVICE]),
        ("with torch.cuda.stream(None): ...", [NO_DEVICE]),
        ("with torch.cuda.graph(graph): ...", [CAPTURE]),
        ("with torch.cuda.graph(graph, stream=None): ...", [CAPTURE]),
        ("torch.cuda.Event(enable_timing=True).record()", [EVENT]),
        ("start = torch.cuda.Event()\nstart.record(None)", [EVENT]),
        ("self.start = torch.cuda.Event()\nself.start.record(stream=None)", [EVENT]),
        ("trace.record()", []),
        ("torch.cuda.max_memory_reserved()", [NO_DEVICE]),
        ("torch.cuda.memory_stats()", [NO_DEVICE]),
        ("torch.cuda.manual_seed(seed)", [UNCLASSIFIED]),
        ("torch.manual_seed(seed)", []),
        ("torch.cuda.manual_seed_all(seed)", [UNCLASSIFIED]),
        ("torch.cuda.ExternalStream(pointer, device)", [UNCLASSIFIED]),
        ("torch.cuda.nvtx.range_push(name)", [UNCLASSIFIED]),
        ('torch.cuda.nvtx.range_push("x")', [UNCLASSIFIED]),
        ("torch.cuda.set_rng_state_all(states)", [UNCLASSIFIED]),
        ("torch.Generator(device=device).manual_seed(seed)", []),
        ("torch.cuda.set_device(0)", [UNCLASSIFIED]),
        ("torch.cuda.set_device(device)", [UNCLASSIFIED]),
        ("x = y.to(0)", [ORDINAL]),
        ("torch.cuda.Stream(device=None)", [NO_DEVICE]),
        ("state = torch.cuda.get_rng_state(device)", [UNCLASSIFIED]),
        ("x = y.to(device)", []),
        ("torch.cuda.synchronize(device)", []),
        ("torch.cuda.get_device_capability(x.device)", []),
        ("torch.cuda.max_memory_allocated(device)", []),
        ("with torch.cuda.device(device): ...", []),
        ("with torch.cuda.stream(stream): ...", []),
        ("torch.cuda.set_stream(stream)", [UNCLASSIFIED]),
        ("with torch.cuda.graph(graph, stream=stream): ...", [CAPTURE]),
        ("start = torch.cuda.Event(enable_timing=True)", []),
        ("start.record(stream)", []),
        ("done = torch.cuda.Event()\ndone.wait()", [EVENT]),
        ("self.done = torch.cuda.Event()\nself.done.wait(None)", [EVENT]),
        ("done = torch.cuda.Event()\ndone.wait(stream)", []),
        ("h = pipeline.wait()", []),
        ("torch.device(device.type, 0)", [ORDINAL]),
        ("torch.device(device.type, index=0)", [ORDINAL]),
        ("torch.device(device.type, device.index)", []),
        ("token = torch.zeros(1, device=pos.device.type)", [TYPE_ONLY]),
        ("device = torch.device(weights.embed.device.type)", [TYPE_ONLY]),
        ("device = torch.device(type=x.device.type)", [TYPE_ONLY]),
        ("x = y.to(pos.device.type)", [TYPE_ONLY]),
        ("x = y.to(device=pos.device.type)", [TYPE_ONLY]),
        ("x = y.to(device.type, dtype)", [TYPE_ONLY]),
        ("x = y.to(x.dtype)", []),
        ("ok = x.device.type == pos.device.type", []),
        ("device = pos.device.type\ntoken = torch.zeros(1, device=device)", [TYPE_ONLY]),
        ("c, device = w.config, w.embed.device.type", [TYPE_ONLY]),
        ("kinds = {x.device.type}", [TYPE_ONLY]),
        ('log(f"on {x.device.type}")', [TYPE_ONLY]),
        ("ok = (a.type, b.type) == (x, y)", []),
        ("ok = x.device.type in kinds", []),
        ("x = y.type(torch.float32)", []),
        ("torch.device(x.device.type, None)", [TYPE_ONLY]),
        ("torch.device(x.device.type, index=None)", [TYPE_ONLY]),
        ("torch.device(type=x.device.type, index=x.device.index)", []),
        ("torch.Generator(x.device.type)", [TYPE_ONLY]),
        ('safe_open(path, "pt", device.type)', [TYPE_ONLY]),
        *(
            (f"torch.cuda.{name}(x.device.type)", [TYPE_ONLY])
            for name in (
                "synchronize",
                "device",
                "current_stream",
                "get_device_capability",
                "get_device_properties",
                "Stream",
                "memory_allocated",
            )
        ),
        ("index = torch.get_device_module(x.device).current_device()", [CURRENT_READ]),
        ("torch.get_device_module(x.device).synchronize()", [NO_DEVICE]),
        ("torch.get_device_module(x.device).synchronize(x.device)", []),
        ("torch.autocast(device_type=x.device.type)", []),
        ("ok = torch.cuda.is_available()", []),
        ("graph = torch.cuda.CUDAGraph()", [CAPTURE]),
        ("graph = torch.cuda.CUDAGraph()\ngraph.capture_begin()\ngraph.capture_end()", [CAPTURE]),
        ("selected = torch.cuda.current_device", [CURRENT_READ]),
        ("field(default_factory=torch.cuda.current_device)", [CURRENT_READ]),
        ("from torch.cuda import current_device\nselected = current_device", [CURRENT_READ]),
        ("with torch.cuda.device(torch.get_default_device()): ...", [CURRENT_READ]),
        ("torch.cuda.synchronize(torch.get_default_device())", [CURRENT_READ]),
        ("token = torch.zeros(1, device=torch.get_default_device())", [CURRENT_READ]),
        ("torch.zeros(1, device=torch.get_default_device())", [CURRENT_READ]),
        ("x = y.to(torch.get_default_device())", [CURRENT_READ]),
        ("_d = torch.get_default_device()\ntorch.cuda.get_device_properties(_d)", [CURRENT_READ]),
        ("torch.accelerator.synchronize()", [UNCLASSIFIED]),
        ("from torch import get_default_device\nx = y.to(get_default_device())", [CURRENT_READ]),
        ("def f(graph: torch.cuda.CUDAGraph): ...", []),
        ("_G = torch.cuda.CUDAGraph", [CAPTURE]),
        ("_G = torch.cuda.CUDAGraph\n_G()", [CAPTURE]),
        ("from torch.cuda import graph as capture\nwith capture(g): ...", [CAPTURE]),
        ("make = partial(torch.cuda.graph, stream=stream)", [CAPTURE]),
        ("def f() -> tuple[torch.cuda.CUDAGraph, int]: ...", []),
        ("graphs: list[torch.cuda.CUDAGraph] = []", []),
        ("def f(*graphs: torch.cuda.CUDAGraph, **more: torch.cuda.CUDAGraph): ...", []),
        ("from torch.cuda.graphs import CUDAGraph\ndef f(make=CUDAGraph): ...", [CAPTURE]),
        ("from torch.cuda.graphs import CUDAGraph\ngraph = CUDAGraph()", [CAPTURE]),
        ("from torch.cuda import graphs\ngraph = graphs.CUDAGraph()", [CAPTURE]),
        ("with torch.cuda.graphs.graph(g, stream=stream): ...", [CAPTURE]),
        ("from torch.cuda.streams import Stream\nstream = Stream()", [NO_DEVICE]),
        ("device = current_device()", []),
        ("def f(x, *, device): ...", []),
        ("torch.zeros(1, device=x.device)", []),
        ('ok = device.type == "cuda"', []),
        ('ok = device.type != "cuda"', []),
        ('ok = device.type in ("cuda", "cpu")', []),
        ('ok = device.type not in {"cuda"}', []),
        ('torch.device("meta")', []),
        ("x.to(device)", []),
        ('raise RuntimeError("needs a CUDA GPU")', []),
        ("rows = torch.tensor(rows)", [FACTORY]),
        ("ids = torch.tensor(sorted(ids))", [FACTORY]),
        ("from torch import zeros\nx = zeros(4)", [FACTORY]),
        ('ids = torch.tensor(ids, device="cpu")', []),
        ("torch.arange(n, out=buffer)", [FACTORY]),
        ("torch.arange(n, out=buffer, device=buffer.device)", []),
        ("x = torch.zeros(4, device=None)", [FACTORY]),
        ("mask = torch.tril_indices(n, n)", [FACTORY]),
        ("x = torch.asarray(rows)", [FACTORY]),
        ("x = weights.new_tensor(ids)", []),
        ('log(f"cuda graphs: {count}")', []),
    ],
)
def test_finds_each_device_violation(line, rules):
    """Check the diagnosis too: a host table needs device="cpu", not a CUDA literal warning."""
    assert sorted(rule for _, rule in device_violations(line)) == sorted(rules)


TRITON_KERNEL = "@triton.jit\ndef _kernel(X):\n    pass\n"
# A GUARDED function bound inside a guard: the reference, not a call, may run anywhere.
BOUND_IN_A_GUARD = (
    "with torch.cuda.device(x.device):\n    check = torch.cuda.is_current_stream_capturing\n"
)


@pytest.mark.parametrize(
    "launch, named",
    [
        ("_kernel[(1,)](x)", True),
        ("with torch.cuda.device(x.device):\n    pass\n_kernel[(1,)](x)", True),
        ("with torch.cuda.device(x.device):\n    _kernel[(1,)](x)", False),
        ("with torch.cuda.device(x.device):\n    if x:\n        _kernel[grid](x)", False),
        ("BACKENDS[name](x)", False),
        ("kernel = _kernel\nkernel[(1,)](x)", True),
        ("from triton import jit\n\n@jit\ndef _other(X):\n    pass\n_other[(1,)](x)", True),
        ("import triton as t\n\n@t.jit\ndef _other(X):\n    pass\n_other[(1,)](x)", True),
        ("from .heads import _softcap\n_softcap[(1,)](x)", True),
        ("heads._softcap[(1,)](x)", True),
        ("from .heads import _softcap as _cap\n_cap[(1,)](x)", True),
        ("kernel = heads._softcap\nkernel[(1,)](x)", True),
        ("with torch.profiler.profile() as prof:\n    pass", True),
        ("with torch.profiler.profile(), torch.cuda.device(x.device):\n    pass", True),
        ("with torch.cuda.device(x.device), torch.profiler.profile():\n    pass", False),
        (
            "with torch.cuda.device(x.device):\n    with torch.profiler.profile():\n        pass",
            False,
        ),
        ("torch.cuda.empty_cache()", True),
        ("with torch.cuda.device(x.device):\n    torch.cuda.empty_cache()", False),
        ("capturing = torch.cuda.is_current_stream_capturing()", True),
        ("with torch.cuda.device(x.device):\n    torch.cuda.is_current_stream_capturing()", False),
        ("check = torch.cuda.is_current_stream_capturing\ncheck()", True),
        (BOUND_IN_A_GUARD + "check()", True),
        (BOUND_IN_A_GUARD + "    check()", True),
        (
            "with torch.cuda.device(x.device):\n    def run():\n        _kernel[(1,)](x)\nrun()",
            True,
        ),
        ("with torch.cuda.device(x.device):\n    run = lambda: _kernel[(1,)](x)\nrun()", True),
        (
            "with torch.cuda.device(x.device):\n    runs = (_kernel[(1,)](x) for _ in y)\nlist(runs)",
            True,
        ),
        ("def run(x):\n    with torch.cuda.device(x.device):\n        _kernel[(1,)](x)", False),
        (
            (
                "with torch.cuda.device(x.device):\n    def step():\n"
                "        return torch.cuda.is_current_stream_capturing()\nstep()"
            ),
            True,
        ),
    ],
)
def test_finds_launches_and_guarded_calls_outside_their_device(launch, named):
    found = device_violations(TRITON_KERNEL + launch, KERNELS)
    assert [rule for _, rule in found] == ([UNGUARDED] if named else [])


@pytest.mark.parametrize(
    "path",
    SOURCES + EXAMPLES,
    ids=lambda path: str(path.relative_to(ROOT)),
)
def test_source_names_no_cuda_device(path):
    """Take the device from an argument or an existing tensor; an entry point that has
    neither, including each example, asks ``megakernel.device.current_device``."""
    source = path.read_text()
    violations = device_violations(source, KERNELS)
    if path == DEVICE:
        # Only the device reader needs a CUDA literal and the torch query. Only the capture
        # wrapper needs to construct and enter graphs. Other checks still apply to both.
        exceptions = {"current_device": {CURRENT_READ, LITERAL}, "capture_graph": {CAPTURE}}
        for node in ast.parse(source).body:
            if isinstance(node, ast.FunctionDef) and node.name in exceptions:
                violations -= {
                    (line, rule)
                    for line in range(node.lineno, node.end_lineno + 1)
                    for rule in exceptions[node.name]
                }
    assert not violations, "\n".join(f"line {line} {rule}" for line, rule in sorted(violations))


def example_entry_points(source: str) -> set[str]:
    """An example's entry points: its top-level ``main`` and Typer commands."""
    return {
        node.name
        for node in ast.parse(source).body
        if isinstance(node, ast.FunctionDef)
        and (
            node.name == "main"
            or any(
                isinstance(d.func if isinstance(d, ast.Call) else d, ast.Attribute)
                and (d.func if isinstance(d, ast.Call) else d).attr == "command"
                for d in node.decorator_list
            )
        )
    }


@pytest.mark.parametrize(
    "source, entry_points",
    [
        ("def main():\n    pass", {"main"}),
        ("@app.command()\ndef hf():\n    pass", {"hf"}),
        ("@app.command\ndef hf():\n    pass", {"hf"}),
        ("@torch.no_grad()\ndef helper():\n    pass", set()),
        ("class A:\n    def main(self):\n        pass", set()),
    ],
)
def test_finds_each_example_entry_point(source, entry_points):
    assert example_entry_points(source) == entry_points


def test_only_entry_points_ask_for_the_current_device():
    """Backends, runners and the chat driver's conversation take the device they are given,
    so a model on any GPU allocates beside its weights. Each entry point, an example's ``main``
    and Typer commands included, asks once and passes the answer down; an example's helpers
    take the device or the tensors that hold it."""
    package = SRC / "mega_decode"
    callers = {
        f"{path.relative_to(package)}:{name}": count
        for path in sorted(package.rglob("*.py"))
        for name, count in current_device_callers(path.read_text(), module_name(path)).items()
    }
    assert callers == dict.fromkeys(ENTRY_POINTS, 1)
    examples = {
        f"{path.name}:{name}": count
        for path in EXAMPLES
        for name, count in current_device_callers(path.read_text(), path.stem).items()
        if count > 1 or name not in example_entry_points(path.read_text())
    }
    assert not examples, f"{examples}: only an example's entry points ask, each once"


def test_a_function_given_a_device_never_asks_for_the_current_one():
    """Its caller chose the GPU; only the entry point that chose it asks."""
    asks = {
        f"{path.relative_to(ROOT)}:{line}"
        for path in SOURCES + EXAMPLES
        for line in asks_beside_a_device(
            path.read_text(), module_name(path) if path.is_relative_to(SRC) else path.stem
        )
    }
    assert not asks, f"{sorted(asks)}: {ASKS_BESIDE_A_DEVICE}"


@pytest.mark.parametrize(
    "source, lines",
    [
        ("from .device import current_device\ndef f(x, device):\n    current_device()", {3}),
        ("from .device import current_device\ndef f(*, device):\n    g(current_device())", {3}),
        (("from .device import current_device\ndef f(device):\n    def g():\n"
          "        current_device()"), {4}),
        ("from .device import current_device\nf = lambda device: current_device()", {2}),
        ("from .device import current_device\ndef f(device):\n    ask = current_device", {3}),
        ("from .device import current_device\ndef main():\n    run(current_device())", set()),
        ("from .device import current_device\ndef f(devices):\n    current_device()", set()),
    ],
)  # fmt: skip
def test_finds_each_current_device_query_beside_a_device(source, lines):
    assert asks_beside_a_device(source, "mega_decode.megakernel.chat") == lines


# A synthetic import graph, independent of what the tree imports: Qwen4's chat and an example
# re-export the query, and another example re-exports Qwen4's chat.
REEXPORTS = current_device_paths(
    {
        "mega_decode.qwen4.chat": ast.parse("from ..megakernel.device import current_device"),
        **{
            name: ast.parse("from mega_decode.megakernel.device import current_device")
            for name in ("bench", "examples.bench")
        },
        "bench_chat": ast.parse("from mega_decode.qwen4 import chat"),
    }
)


@pytest.mark.parametrize(
    "source, callers",
    [
        ("from mega_decode.megakernel.device import current_device\ndef f():\n    current_device()",
         {"f": 1}),
        (("from mega_decode.megakernel import device\nclass A:\n    def g(self):\n"
         "        device.current_device()"), {"A.g": 1}),
        ("from .device import current_device as here\ndef h():\n    here()", {"h": 1}),
        ("def f(current_device):\n    current_device()", {}),
        ("from .device import current_device\nDEVICE = current_device()", {"<module>": 1}),
        ("from .device import current_device\n_cd = current_device", {"<module>": 1}),
        ("from .device import current_device\nclass A:\n    d: object = field(default_factory=current_device)",
         {"<module>": 1}),
        ("from .device import current_device\nclass A:\n    device = current_device()",
         {"<module>": 1}),
        ("from .device import current_device\ndef f():\n    def g():\n        current_device()",
         {"f": 1}),
        ("from .. import megakernel\ndef f():\n    megakernel.device.current_device()", {"f": 1}),
        ("from ..megakernel.device import current_device\ndef f():\n    current_device()",
         {"f": 1}),
        ("from .other.device import current_device\ndef f():\n    current_device()", {}),
        # REEXPORTS' qwen4/chat.py and bench.py import it, so they name it too.
        ("from mega_decode.qwen4 import chat\ndef f():\n    chat.current_device()", {"f": 1}),
        ("from ..qwen4.chat import current_device\ndef f():\n    current_device()", {"f": 1}),
        ("from bench import current_device\ndef f():\n    current_device()", {"f": 1}),
        ("import bench\ndef f():\n    bench.current_device()", {"f": 1}),
        ("from bench_chat import chat\ndef f():\n    chat.current_device()", {"f": 1}),
        ("from examples.bench import current_device as ask\ndef f():\n    ask()", {"f": 1}),
        ("from other import current_device\ndef f():\n    current_device()", {}),
        (("from .device import current_device\ndef f():\n    current_device()\n    "
          "current_device()"), {"f": 2}),
    ],
)  # fmt: skip
def test_finds_each_current_device_caller(source, callers):
    assert current_device_callers(source, "mega_decode.megakernel.chat", REEXPORTS) == callers


def test_finds_each_module_that_imports_the_current_device_query():
    modules = {
        "mega_decode.a": "from .megakernel.device import current_device",
        "mega_decode.b.__init__": "from ..a import current_device as ask",
        "mega_decode.c": "from mega_decode.b import ask\nfrom .megakernel import device",
        "mega_decode.d": "from .other import current_device",
        # Examples, which import each other by stem or from examples.
        "bench_a": "from mega_decode.c import ask",
        "bench_b": "from bench_a import ask as query\nimport bench_a",
        "examples.bench_c": "from bench_b import query",
        "bench_d": "from other import current_device",
    }
    paths = current_device_paths({name: ast.parse(source) for name, source in modules.items()})
    assert paths == {
        "mega_decode.megakernel.device.current_device",
        "mega_decode.a.current_device",
        "mega_decode.b.ask",
        "mega_decode.c.ask",
        "mega_decode.c.device.current_device",  # c imports the module that holds it
        "bench_a.ask",
        "bench_b.query",
        "bench_b.bench_a.ask",
        "examples.bench_c.query",
    }
