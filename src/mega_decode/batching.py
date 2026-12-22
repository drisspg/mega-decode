"""Size and capture concurrent decode graphs around an already loaded solo model.

An explicit width needs one graph and the requested context. Automatic batching
may shorten or drop slots to fit, and may fall back to the resident solo graph.
The family drivers own the storage shared between widths.
"""

import sys
from functools import partial
from typing import NamedTuple

import torch

from .glimmer import chat as glimmer_chat
from .inkling import chat as inkling_chat
from .inkling import prefill as inkling_prefill
from .inkling import ref as inkling_ref
from .megakernel.batch import DecodeBatch, UnsupportedBatch
from .megakernel.chat import ChatModel, ChatOptions
from .megakernel.dynamic import DynamicPool, draft_capacity
from .megakernel.paging import current_pool
from .megakernel.scheduler import AUTO_WIDTH
from .options import Model

PACKED_OOM = "Not enough free memory for a packed Glimmer batch with its draft"


class Plan(NamedTuple):
    """Target slots, their capacity, and the widest speculative graph to try."""

    width: int
    length: int
    drafts: int


def batch_driver(model: Model) -> type[DecodeBatch]:
    # Import the kernels only for the selected family.
    if model == "qwen4":
        from .qwen4.batch import DecodeBatch
    elif model == "inkling":
        from .inkling.batch import DecodeBatch
    else:
        from .glimmer.batch import DecodeBatch
    return DecodeBatch


def cache_bytes(cache) -> int:
    """One full history, including recurrent rings and index tensors."""
    nbytes = getattr(cache, "nbytes", None)  # a layered cache counts its own planes
    return sum(t.nbytes for t in vars(cache).values()) if nbytes is None else nbytes


def slot_bytes(cache, chunk: int) -> int:
    """Peak backing, including a native prefill chunk, not virtual address space."""
    pool = current_pool.get()
    if not isinstance(pool, DynamicPool) or not pool.sliding:
        return cache_bytes(cache)
    planes = (
        cache.session_views(cache.max_len)
        if hasattr(cache, "session_views")
        else vars(cache).values()
    )
    return pool.footprint(planes, chunk)


def inkling_slots(
    cache: inkling_ref.InklingCache, budget: int, needed: int, draft=None
) -> Plan | None:
    """Fit (target slots, length, draft slots), favoring more live histories over speculation."""
    kv = cache.k.nbytes + cache.v.nbytes
    rings = cache_bytes(cache) - kv
    block = inkling_chat.BLOCK
    target_bytes = kv // (cache.max_len // block)
    draft_bytes = 0 if draft is None else cache_bytes(draft) // (draft.max_len // block)
    target_peak = slot_bytes(cache, inkling_prefill.CHUNK)
    draft_peak = slot_bytes(draft, inkling_prefill.CHUNK) if draft is not None else 0
    for width in range(AUTO_WIDTH, 1, -1):
        counts = (width, 2, 0) if width > 2 else (2, 0)
        for drafts in counts if draft is not None else (0,):
            if cache.max_len >= needed and width * target_peak + drafts * draft_peak <= budget:
                return Plan(width, cache.max_len, drafts)
            # Price shorter slots conservatively: unaligned rows stay dense. A draft
            # needs an extra block for lookahead, rounded up to a page when pooled.
            free = budget - width * rings
            per_block = width * target_bytes + drafts * draft_bytes
            length = min(cache.max_len, (free - drafts * draft_bytes) // per_block * block)
            if drafts and isinstance(current_pool.get(), DynamicPool):
                row = draft.k.stride(2) * draft.k.element_size()
                while length >= needed:
                    capacity = draft_capacity(length + block, row)
                    cost = width * target_bytes * (length // block)
                    if cost + drafts * draft_bytes * (capacity // block) <= free:
                        break
                    length -= block
            if length >= needed:
                return Plan(width, length, drafts)
    return None


def inkling_plan(cache: inkling_ref.InklingCache, draft_cache, budget: int) -> Plan | None:
    # Preserve a useful context before trading rows for extra drafters.
    block = inkling_chat.BLOCK
    floor = max(block, min(cache.max_len // 2, 8192))
    for needed in (floor, block):
        plan = inkling_slots(cache, budget, needed, draft_cache)
        if plan is None:
            continue
        pool = current_pool.get()
        if isinstance(pool, DynamicPool) and plan.length < cache.max_len:
            # Keep rows page-aligned when the budget shortens a slot.
            rows = pool.size // (cache.k.size(-1) * cache.k.element_size())
            if plan.length >= rows:
                return plan._replace(length=plan.length - plan.length % rows)
        return plan
    return None


def qwen_plan(cache, draft_cache, budget: int) -> Plan:
    slot = cache_bytes(cache)
    width = min(AUTO_WIDTH, budget // slot)
    if draft_cache is None:
        return Plan(width, cache.max_len, 0)
    cost = cache_bytes(draft_cache)
    if isinstance(current_pool.get(), DynamicPool):
        # Target-only workers would need a full prefill on return to solo.
        paired = min(AUTO_WIDTH, budget // (slot + cost))
        if paired >= 2:
            return Plan(paired, cache.max_len, paired)
    available = budget - width * slot
    if available >= width * cost:
        return Plan(width, cache.max_len, width)
    return Plan(width, cache.max_len, 2 if available >= 2 * cost else 0)


def glimmer_plan(cache, draft_cache, budget: int) -> Plan:
    slot = slot_bytes(cache, glimmer_chat.CHUNK)
    if draft_cache is not None:
        width = min(AUTO_WIDTH, budget // (slot + slot_bytes(draft_cache, glimmer_chat.CHUNK)))
        if width >= 2:
            return Plan(width, cache.max_len, width)
    return Plan(min(AUTO_WIDTH, budget // slot), cache.max_len, 0)


class Batches:
    """Bind batch constructors to the resident weights, cache layout and draft."""

    def __init__(self, family: Model, model: ChatModel, settings: ChatOptions):
        self.family = family
        self.settings = settings
        self.paged = isinstance(current_pool.get(), DynamicPool)
        self.draft = model.backend.drafter if settings.backend == "megakernel-spec" else None
        target = model.backend if family == "qwen4" else model
        self.cache = target.cache
        self.packed = family == "glimmer" and target.weights.packed
        options = {}
        if family == "qwen4":
            self.plan = qwen_plan
            self.draft_cache = self.draft.context.cache if self.draft is not None else None
        elif family == "glimmer":
            self.plan = glimmer_plan
            self.draft_cache = self.draft.cache if self.draft is not None else None
            options["kv"] = self.cache.kv_format
        else:
            self.plan = inkling_plan
            self.draft_cache = self.draft.cache if self.draft is not None else None
            if self.draft is not None:
                options["prompt"] = model.backend
        self.create = partial(
            batch_driver(family), target.weights, sampling=settings.sampling, **options
        )

    def fixed(self, width: int, free: int) -> DecodeBatch | None:
        """Return None if the requested dense caches alone exceed free memory."""
        if not self.paged:
            slot = cache_bytes(self.cache)
            if self.draft_cache is not None:
                slot += cache_bytes(self.draft_cache)
            if width * slot > free:
                return None
        return self.create(width, self.settings.max_len, draft=self.draft)

    def automatic(self, budget: int) -> DecodeBatch | None:
        plan = self.plan(self.cache, self.draft_cache, budget)
        if plan is None:
            return None
        width, length, drafts = plan
        if self.packed and not drafts:
            raise UnsupportedBatch(PACKED_OOM)
        if width < 2:
            raise UnsupportedBatch("Not enough free memory for two full contexts")

        # Each narrower graph shares the widest allocation's leading slots,
        # but has private launch epochs and scratch. If capture fails, that
        # width runs on the next wider graph, including its draft mode.
        wide = None
        mode = "target-only"
        modes: dict[str, list[int]] = {"drafts": [], "target-only": []}
        for size in range(width, 1, -1):
            draft = self.draft if size <= drafts else None
            # Prefer a smaller resumable Qwen batch to dropping draft state.
            shrink = self.family == "qwen4" and self.paged and size > 2
            attempts = (draft,)
            if wide is None and draft is not None and not self.packed and not shrink:
                attempts = (draft, None)
            for candidate in attempts:
                try:
                    wide = self.capture(size, length, candidate, wide)
                except (torch.OutOfMemoryError, UnsupportedBatch) as error:
                    # Leave the handler before retrying: the traceback owns any
                    # tensors allocated by a partially constructed batch.
                    if wide is None and size == 2 and candidate is attempts[-1]:
                        if self.packed and isinstance(error, torch.OutOfMemoryError):
                            raise UnsupportedBatch(PACKED_OOM) from error
                        raise
                    continue
                if candidate is not draft:
                    drafts = 2 if size > 2 and self.family != "glimmer" else 0
                mode = "drafts" if candidate is not None else "target-only"
                break
            if wide is not None:
                modes[mode].append(size)
        # A drafter dropped for memory or an unsupported width otherwise shows only as slower decode.
        report = "; ".join(
            f"{mode} for {', '.join(map(str, reversed(sizes)))} agents"
            for mode, sizes in modes.items()
            if sizes
        )
        print(f"Concurrent decode: {report}", file=sys.stderr)
        return wide

    def capture(self, width: int, length: int, draft, wider: DecodeBatch | None) -> DecodeBatch:
        options = {}
        if self.family == "inkling" and draft is not None:
            # At most eight verifier rows; admission checks the final write.
            options["verify_tokens"] = min(4, self.settings.verify_tokens) if width == 2 else 2
        return self.create(width, length, draft=draft, wider=wider, **options)
