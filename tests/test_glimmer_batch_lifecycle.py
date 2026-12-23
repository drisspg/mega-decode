"""Batched Glimmer decode at the B200 target geometry, 16 verify tokens per slot.

Each slot verifies its block against the PyTorch oracle on its own history, whatever the other
slots hold, and the scheduler's lifecycle keeps each conversation's history through handoffs,
slot reuse and resumes without compiling during requests. The batched B200 target serves these
shapes where it applies; elsewhere the portable kernel does, under the same contract.
"""

import sys
from contextlib import closing
from dataclasses import dataclass, replace
from pathlib import Path
from threading import get_ident
from types import SimpleNamespace

import pytest
import torch
from transformers import AutoTokenizer, MuseGlimmerTextModel
from triton.runtime.jit import JITFunction

from mega_decode.glimmer import chat, dflash, heads, modelopt, packing, ref, vision
from mega_decode.glimmer.batch import DecodeBatch
from mega_decode.glimmer.dflash import DFlash, DFlash2Config
from mega_decode.glimmer.target_sm100 import SPLIT_MIN_KEYS, TargetKernel
from mega_decode.megakernel import chat as driver
from mega_decode.megakernel import device
from mega_decode.megakernel.device import capture_graph, current_device
from mega_decode.megakernel.dynamic import Reserve
from mega_decode.megakernel.formats import BF16, NVFP4
from mega_decode.megakernel.kv_cache import dequantize_nvfp4_kv
from mega_decode.megakernel.sampling import GREEDY

from .test_glimmer_batch import build_scheduler
from .test_glimmer_dflash import make_dflash2_state
from .test_glimmer_layer import NAN_SCALE, fill_history
from .test_glimmer_mixed_sm100 import w4a4_weights
from .test_glimmer_ref import assert_bf16_accuracy
from .test_glimmer_target_batch import WINDOW, bf16_weights, config
from .test_glimmer_target_sm100 import oracle

STEPS = 16
MAX_LEN = SPLIT_MIN_KEYS + 128
VOCAB = 256
# Block starts around the sliding window (its last row the first to drop key 0), around the
# 4,096 keys from which full attention splits keys, a few tokens, and long slots beside short.
ROUNDS = {
    1: [(SPLIT_MIN_KEYS + 1,)],
    2: [(WINDOW - STEPS + 1, SPLIT_MIN_KEYS - 1)],
    3: [(5, SPLIT_MIN_KEYS, WINDOW)],
    4: [
        (3, WINDOW - STEPS, WINDOW - STEPS + 1, SPLIT_MIN_KEYS),
        (WINDOW, SPLIT_MIN_KEYS - 1, SPLIT_MIN_KEYS + 1, 7),
    ],
}


@dataclass(frozen=True)
class Format:
    recipe: str  # "nvfp4": the Meta recipe, W4A16 attention and W4A4 MLP; "bf16"
    packed: bool  # BF16 in the solo B200 target's panels, as the chat loads it at 16 tokens
    kv: str


FORMATS = {
    "nvfp4": Format("nvfp4", False, BF16),
    "nvfp4-kv": Format("nvfp4", False, NVFP4),
    "bf16": Format("bf16", True, BF16),
    # A dispatch control: same geometry and values but no packed panels.
    # The loader would pack them at this width; DecodeBatch must not reinterpret them.
    "bf16-row-major": Format("bf16", False, BF16),
}


ASSISTANT = DFlash2Config(
    num_hidden_layers=1, vocab_size=VOCAB, mask_token_id=VOCAB - 1, target_layer_ids=(0,)
)


class Models:
    """Real-size target weights per recipe with their FP64 oracles, the assistants, and the
    batches built on them, each made once per module on first use."""

    def __init__(self, device: torch.device):
        self.device = device
        self.built: dict = {}
        self.rigs: dict = {}

    def recipe(self, name: str) -> tuple[dict[bool, ref.Weights], MuseGlimmerTextModel]:
        if name not in self.built:
            torch.manual_seed({"nvfp4": 11, "bf16": 12}[name])
            with torch.device(self.device):
                hf = MuseGlimmerTextModel._from_config(
                    config("sliding_attention", "full_attention", vocab_size=VOCAB, theta=10000.0),
                    dtype=torch.bfloat16,
                    attn_implementation="eager",
                ).eval()
            if name == "nvfp4":
                weights = {False: w4a4_weights(hf)}
            else:
                weights = dict(zip((False, True), bf16_weights(hf), strict=True))
            self.built[name] = weights, hf
        return self.built[name]

    def weights(self, fmt: Format) -> ref.Weights:
        return self.recipe(fmt.recipe)[0][fmt.packed]

    def conversing(self, fmt: Format) -> ref.Weights:
        """The weights with a random BF16 head, whose next token depends on the whole history,
        unlike the rolled embedding that makes the oracle tests' winners clear."""
        key = ("conversing", fmt)
        if key not in self.built:
            weights = self.weights(fmt)
            torch.manual_seed(14)
            head = torch.randn_like(weights.embed) * 0.03
            self.built[key] = replace(weights, lm_head=head)
        return self.built[key]

    def assistant(self, quantized: bool):
        key = ("assistant", quantized)
        if key not in self.built:
            torch.manual_seed(13)
            state = make_dflash2_state(ASSISTANT, device=self.device, quantized=quantized)
            self.built[key] = dflash.dflash2_weights_from_state_dict(
                ASSISTANT, state, quantized=quantized
            )
        return self.built[key]

    def drafter(self, fmt: Format, weights: ref.Weights, max_len: int) -> DFlash:
        """A solo drafter whose assistant matches the target's recipe, as the chat pairs them."""
        assistant = self.assistant(fmt.recipe == "nvfp4")
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(DFlash2Config, "from_pretrained", lambda _: ASSISTANT)
            patch.setattr(dflash, "load_dflash2_weights", lambda *_, **__: assistant)
            return DFlash(Path(), weights, max_len, STEPS)


@dataclass
class Rig:
    """A batch and a CUDA graph of its verifier: every slot's 16 rows of logits and the drafts
    they verify."""

    batch: DecodeBatch
    graph: torch.cuda.CUDAGraph
    logits: torch.Tensor
    proposals: torch.Tensor


def rig(models: Models, fmt: Format, width: int) -> Rig:
    key = (fmt, width)
    if key not in models.rigs:
        weights = models.weights(fmt)
        draft = models.drafter(fmt, weights, MAX_LEN)
        batch = DecodeBatch(weights, width, MAX_LEN, draft=draft, kv=fmt.kv)
        assert isinstance(batch.layers.op, TargetKernel) == (fmt.packed or fmt.recipe == "nvfp4")
        for tensor in batch.drafter.cache.k, batch.drafter.cache.v:
            tensor.zero_()

        def verify():
            return batch._verify(GREEDY)

        graph, (logits, proposals, _) = capture_graph(models.device, verify, verify)
        models.rigs[key] = Rig(batch, graph, logits, proposals)
    return models.rigs[key]


@pytest.fixture(scope="module")
def models(requires_b200) -> Models:
    return Models(current_device())


def history(config, kv: str, start: int, seed: int) -> tuple[ref.Cache, ref.Cache]:
    """A random history before ``start`` in ``kv`` storage, unreadable rows from there on, and
    its exact BF16 values."""
    torch.manual_seed(seed)
    device = current_device()
    caches = (
        ref.Cache.empty(config, MAX_LEN, device=device, kv=kv),
        ref.Cache.empty(config, MAX_LEN, device=device),
    )
    fill_history(caches, start)
    return caches


def copy_history(destination: ref.Cache, source: ref.Cache) -> None:
    views = zip(destination.session_views(MAX_LEN), source.session_views(MAX_LEN), strict=True)
    for dst, src in views:
        dst.copy_(src)


def poison(cache: ref.Cache, rows: slice) -> None:
    """Make ``rows`` decode as NaN in every layer."""
    for i in range(len(cache.where)):
        _, *stores = cache.layer(i)
        for store in stores:
            if isinstance(store, torch.Tensor):
                store[rows] = torch.nan
            else:
                store.scales[rows].view(torch.uint8).fill_(NAN_SCALE)


def values(store) -> torch.Tensor:
    return store if isinstance(store, torch.Tensor) else dequantize_nvfp4_kv(store)


def as_bytes(store, rows: slice) -> list[torch.Tensor]:
    if isinstance(store, torch.Tensor):
        return [store[rows].view(torch.uint8)]
    return [store.codes[rows], store.scales[rows].view(torch.uint8)]


def load(verifier: Rig, starts: tuple[int, ...], seed: int) -> list[tuple[ref.Cache, ref.Cache]]:
    """Give each slot a fresh random history up to its start and a random anchor there."""
    batch = verifier.batch
    config = batch.weights.config
    kv = batch.slots[0].kv_format
    histories = []
    for i, start in enumerate(starts):
        cache, twin = history(config, kv, start, seed + i)
        copy_history(batch.slots[i], cache)
        histories.append((cache, twin))
    torch.manual_seed(seed)
    batch.tokens.copy_(torch.randint(3, VOCAB - 1, (len(starts),)))
    batch.positions.copy_(torch.tensor(starts))
    return histories


@torch.no_grad()
def check_slot(verifier: Rig, models: Models, fmt: Format, i: int, start: int, caches) -> None:
    """Slot ``i``'s logits and appended K/V against the oracles on its own history and block;
    every other row of its cache is as it was."""
    batch = verifier.batch
    weights = batch.weights
    _, hf = models.recipe(fmt.recipe)
    cache, twin = caches
    ids = torch.cat((batch.tokens[i : i + 1], verifier.proposals[i]))
    pos = torch.tensor([start], device=ids.device)
    eager, _ = ref.ReferenceTarget(weights, cache, STEPS, ())(ids, pos)
    x = ref.rms_norm(weights.embed[ids], weights.config.rms_norm_eps)
    high, keys, vals = oracle(hf, x, twin, start)
    promoted = replace(weights, lm_head=weights.lm_head.double())
    assert_bf16_accuracy(verifier.logits[i], eager, ref.logits(promoted, high[:, 0]))
    rows, before, after = slice(start, start + STEPS), slice(0, start), slice(start + STEPS, None)
    slot = batch.slots[i]
    for j in range(len(weights.layers)):
        _, *stored = slot.layer(j)
        _, *expected = cache.layer(j)
        for actual, want, exact in zip(stored, expected, (keys[j], vals[j]), strict=True):
            assert_bf16_accuracy(values(actual)[rows], values(want)[rows], exact)
            for span in before, after:
                for a, w in zip(as_bytes(actual, span), as_bytes(want, span), strict=True):
                    assert torch.equal(a, w)


@pytest.mark.usefixtures("fp32_bf16_matmul_reductions", "release_cuda_memory")
@pytest.mark.parametrize("width", sorted(ROUNDS))
@pytest.mark.parametrize("fmt", FORMATS)
@torch.no_grad()
def test_each_slot_verifies_its_own_history(models, fmt, width):
    """Slots at unequal lengths in one launch: each verifies 16 tokens as the oracle does on
    its own history, across the sliding window and the full-attention key split."""
    fmt = FORMATS[fmt]
    verifier = rig(models, fmt, width)
    for round_index, starts in enumerate(ROUNDS[width]):
        histories = load(verifier, starts, seed=100 * width + 10 * round_index)
        verifier.graph.replay()
        for i, (start, caches) in enumerate(zip(starts, histories, strict=True)):
            check_slot(verifier, models, fmt, i, start, caches)


@pytest.mark.usefixtures("release_cuda_memory")
@pytest.mark.parametrize("fmt", FORMATS)
@torch.no_grad()
def test_a_slot_ignores_the_others_and_replays_exactly(models, fmt):
    """One slot's drafts, logits and appended K/V are bit for bit the same whether the other
    slots idle, hold other histories, are rewound into the rows they just wrote, or attend to
    NaN, and in every replay."""
    verifier = rig(models, FORMATS[fmt], 4)
    batch = verifier.batch
    config, kv = batch.weights.config, batch.slots[0].kv_format
    for tensor in batch.drafter.cache.k, batch.drafter.cache.v:
        tensor.zero_()
    start = SPLIT_MIN_KEYS + 1
    mine, _ = history(config, kv, start, seed=7)
    starts = (WINDOW, 3, SPLIT_MIN_KEYS)
    others = [history(config, kv, s, seed=8 + i)[0] for i, s in enumerate(starts)]

    def outputs() -> list[torch.Tensor]:
        copy_history(batch.slots[0], mine)
        batch.tokens[0], batch.positions[0] = 42, start
        verifier.graph.replay()
        rows = slice(start, start + STEPS)
        stored = [
            store
            for j in range(len(batch.weights.layers))
            for store in batch.slots[0].layer(j)[1:]
        ]
        tensors = [verifier.proposals[0], verifier.logits[0]]
        tensors += [plane for store in stored for plane in as_bytes(store, rows)]
        return [tensor.clone() for tensor in tensors]

    def place(positions: tuple[int, ...], restore: bool) -> None:
        for i, (cache, pos) in enumerate(zip(others, positions, strict=True), 1):
            if restore:
                copy_history(batch.slots[i], cache)
            batch.tokens[i], batch.positions[i] = 11 * i, pos

    expected = None
    for positions, restore in (
        ((0, 0, 0), False),  # idle, as the scheduler leaves a free slot
        (starts, True),
        ((WINDOW - 9, 1, SPLIT_MIN_KEYS - 20), False),  # back into their own fresh rows
        (starts, None),  # every other history NaN
    ):
        if restore is None:
            for i in range(1, 4):
                poison(batch.slots[i], slice(None))
        place(positions, bool(restore))
        for _ in range(2):
            actual = outputs()
            assert torch.isfinite(actual[1]).all()
            if restore is None:
                assert verifier.logits[1:].isnan().all(dim=-1).any()
            expected = expected or actual
            for a, e in zip(actual, expected, strict=True):
                assert torch.equal(a, e)


LIFECYCLE_LEN = 8192  # whole 2 MiB pages a row of the target's BF16 layers and the drafter's


def chat_options(models: Models, fmt: Format, checkpoint: Path, monkeypatch) -> driver.ChatOptions:
    """Have the chat loader use these weights and their assistant instead of reading disk."""
    weights = models.conversing(fmt)
    assistant = models.assistant(fmt.recipe == "nvfp4")
    # Stop tokens the target cannot emit: each reply runs to its cap.
    tokenizer = SimpleNamespace(
        eos_token_id=VOCAB,
        convert_tokens_to_ids=lambda _: VOCAB + 1,
        get_vocab=lambda: {"top": VOCAB - 1},
    )
    package = SimpleNamespace(config=weights.config, precision=fmt.recipe)
    # Everything the loader would read from disk, which the weights and assistant replace.
    monkeypatch.setattr(chat, "check_checkpoint", lambda *_: (package, fmt.kv))
    monkeypatch.setattr(vision, "unsupported", lambda _: "these weights have no tower")
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *_: tokenizer)
    monkeypatch.setattr(ref, "load_weights", lambda *_, **__: weights)
    monkeypatch.setattr(DFlash2Config, "from_pretrained", lambda _: ASSISTANT)
    monkeypatch.setattr(dflash, "load_dflash2_weights", lambda *_, **__: assistant)
    (checkpoint / "assistant").mkdir(exist_ok=True)
    return driver.ChatOptions(
        "megakernel-spec", max_len=LIFECYCLE_LEN, verify_tokens=STEPS, kv_cache=fmt.kv
    )


def loaded_kernels() -> dict:
    """Each CuTe compile cache and how many kernels it holds, compiled or read from disk."""
    caches = {}
    for name, module in list(sys.modules.items()):
        if module is None or not name.startswith("mega_decode."):
            continue
        for fn in vars(module).values():
            if callable(getattr(fn, "is_cached", None)) and callable(
                getattr(fn, "cache_info", None)
            ):
                caches[fn] = fn.cache_info().currsize
    return caches


@pytest.mark.usefixtures("release_cuda_memory")
@pytest.mark.parametrize("recipe", ["bf16", "nvfp4"])
@torch.no_grad()
def test_solo_prefill_reuses_warm_inventory(
    models, recipe, tmp_path, monkeypatch, triton_compiles
):
    """Real target widths, sliding and full layers and a DFlash commit on every chunk."""
    options = chat_options(models, FORMATS[recipe], tmp_path, monkeypatch)
    # Only the vocabulary head is too small for normal overlap selection.
    monkeypatch.setattr(chat.GlimmerChatModel, "independent_prefill", True)
    model = chat.load_chat_model(tmp_path, options, device=models.device)
    binding = model.target.prefill_binding
    assert binding.rows is not None and binding.projections is not None
    inventory = binding.kernels()
    assert set(inventory) <= set(model.backend.kernels())
    primed = {fn: fn.cache_info() for fn, *_ in inventory}
    assert model.prefill_slot.graph is not None
    driver.prepare(driver.Chat(model), GREEDY)
    # Worker warm-up replays the graph: not even an in-process cache lookup.
    assert all(fn.cache_info() == before for fn, before in primed.items())
    warm = loaded_kernels()
    triton_compiles.clear()
    for n in (1, 15, 16, 17, 169, 512, 1024, 1217, 2047, 2048, 2049):
        model.prefill([1] * n, 0)
    model.prefill([2] * 9, 2049)
    assert not triton_compiles
    assert loaded_kernels() == warm
    assert all(fn.cache_info() == before for fn, before in primed.items())


@pytest.mark.usefixtures("release_cuda_memory")
@torch.no_grad()
def test_speculative_solo_and_batch_share_prefill_scratch(models, tmp_path, monkeypatch):
    options = chat_options(models, FORMATS["nvfp4"], tmp_path, monkeypatch)
    main = get_ident()
    captured = set()

    def on_load(*args):
        assert get_ident() == main
        graph, output = capture_graph(*args)
        captured.add(graph)
        return graph, output

    monkeypatch.setattr(device, "capture_graph", on_load)
    model = chat.load_chat_model(tmp_path, options, device=models.device)
    batch = DecodeBatch(model.weights, 2, model.max_len, draft=model.drafter)
    slots = [model.prefill_slot, *batch.prefill_slots]
    assert all(slot.binding is slots[0].binding for slot in slots)
    graphs = {slot.graph for slot in slots}
    assert len(graphs) == 3 and graphs <= captured
    captured.clear()
    ids = [21, 34, 55]
    solo = model.prefill(ids, 0)
    other = batch.prefill(0, ids[::-1])
    assert not torch.equal(solo, other)
    assert torch.equal(batch.prefill(1, ids), solo)
    assert torch.equal(model.prefill(ids[::-1], 0), other)
    assert torch.equal(batch.prefill(1, [89], 3), model.prefill(ids + [89], 0))
    assert not captured


def assert_greedy(weights: ref.Weights, kv: str, prompt: list[int], tokens: list[int]) -> None:
    """Each token is the oracle's greedy choice after the prompt and the tokens before it, or
    as good within the kernels' rounding: W4A4 activations turn a rounding difference into a
    code step, so with the random head about one token in five is a close second. Within one
    standard deviation of the row's logits and mostly exact; a token decoded from another
    history falls about three deviations short and is rarely exact."""
    ids = torch.tensor(prompt + tokens, device=weights.embed.device)
    cache = ref.Cache.empty(weights.config, len(ids), device=ids.device, kv=kv)
    logits, _ = ref.forward_tokens(weights, cache, ids, 0)
    rows = logits[len(prompt) - 1 : -1]
    short = rows.max(dim=-1).values - rows.gather(1, ids[len(prompt) :, None])[:, 0]
    assert (short <= rows.std(dim=-1)).all(), short.tolist()
    assert (short == 0).float().mean() >= 0.5, short.tolist()


def poison_ahead(batch: DecodeBatch, log: list[tuple[int, int, int]]) -> None:
    """Record each slot prefill and make the rows just past it NaN first: a replay that read a
    row before writing it, or a stale row of the slot's previous conversation, would show."""
    prefill = batch.prefill

    def poisoned(
        index: int, ids: list[int], start: int = 0, *, reserve: Reserve | None = None
    ) -> torch.Tensor:
        end = start + len(ids)
        log.append((index, start, len(ids)))
        # Dynamic pages need at least 32 rows mapped past the prefill. With sliding pages the
        # prefill maps its own rows, so map them before poisoning.
        if reserve is not None:
            reserve(start, end)
        poison(batch.slots[index], slice(end, min(end + 32, LIFECYCLE_LEN)))
        return prefill(index, ids, start, reserve=reserve)

    batch.prefill = poisoned


PROMPTS = {
    "a": list(range(20, 60)),
    "b": list(range(100, 130)),
    "c": list(range(140, 165)),
}


@torch.no_grad()
def lifecycle(models, fmt, paged, checkpoint, monkeypatch, triton_compiles):
    """Conversations a, b and c and two continuations through the real scheduler, with one
    solo chat and a two-slot batch.

    a starts solo and moves to slot 0 when b arrives; b finishes and c takes over its slot;
    then d continues a from its parked history, solo, and moves to slot 0 when e arrives to
    continue b in slot 1."""
    options = chat_options(models, fmt, checkpoint, monkeypatch)
    # Start cold for every layout and for both passes. Even disk hits invoke the hook.
    for module in (dflash, heads, modelopt, packing):
        for kernel in vars(module).values():
            if isinstance(kernel, JITFunction):
                kernel.device_caches.clear()
    triton_compiles.clear()
    scheduler = build_scheduler(checkpoint, options, device=models.device, paged=paged)
    assert triton_compiles
    log = []
    poison_ahead(scheduler.batch, log)
    warm = loaded_kernels()
    triton_compiles.clear()
    futures = {}

    def submit(name: str, ids: list[int], cap: int, then: tuple | None = None) -> None:
        def on_token(tokens: list[int], elapsed: float) -> None:
            if then is not None and len(tokens) >= then[0] and then[1] not in futures:
                for args in then[2:]:
                    submit(*args)

        futures[name] = scheduler.submit(ids, cap, on_token)

    with closing(scheduler):
        submit("a", PROMPTS["a"], 48, (8, "b", ("b", PROMPTS["b"], 16), ("c", PROMPTS["c"], 24)))
        replies = {name: futures[name].result(timeout=600) for name in "abc"}
        resumed = {
            name: PROMPTS[name] + replies[name].tokens + extra
            for name, extra in (("a", [7, 8]), ("b", [9]))
        }
        submit("d", resumed["a"], 24, (4, "e", ("e", resumed["b"], 16)))
        replies |= {name: futures[name].result(timeout=600) for name in "de"}
        submit("solo", PROMPTS["a"], 48)
        assert futures["solo"].result(timeout=600).tokens == replies["a"].tokens
    assert loaded_kernels() == warm
    assert not triton_compiles
    assert isinstance(scheduler.batch.layers.op, TargetKernel)
    prompts = PROMPTS | {"d": resumed["a"], "e": resumed["b"]}
    for name, reply in replies.items():
        assert_greedy(scheduler.batch.weights, fmt.kv, prompts[name], reply.tokens)
    # The handoffs in slot 0 need no prefill. Slot 1 starts b and c afresh, then e resumes
    # b from its parked history, feeding its anchor and one new token.
    assert log == [
        (1, 0, len(PROMPTS["b"])),
        (1, 0, len(PROMPTS["c"])),
        (1, len(resumed["b"]) - 2, 2),
    ]
    assert replies["d"].prompt_tokens == 3 and replies["e"].prompt_tokens == 2
    return [reply.tokens for reply in replies.values()]


@pytest.mark.usefixtures("release_cuda_memory")
@pytest.mark.parametrize("fmt", ["nvfp4", "nvfp4-kv", "bf16"])
def test_conversations_share_slots_through_the_scheduler(
    models, fmt, tmp_path, monkeypatch, triton_compiles
):
    """Solo, handoff, slot reuse over poisoned rows, park and resume between solo and slots,
    with ordinary and dynamically paged K/V: a promoted reply matches uninterrupted solo
    decode, each reply follows the greedy oracle, both allocations reply alike, and no
    request compiles or loads a kernel."""
    fmt = FORMATS[fmt]
    replies = [
        lifecycle(models, fmt, paged, tmp_path, monkeypatch, triton_compiles)
        for paged in (False, True)
    ]
    assert replies[0] == replies[1]
