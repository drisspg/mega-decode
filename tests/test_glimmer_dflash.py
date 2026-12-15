"""Check DFlash against HF's candidate generator and replay a moving KV window."""

import copy
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import GenerationConfig, MuseGlimmerAssistantConfig, MuseGlimmerAssistantModel
from transformers.cache_utils import DFlashCache
from transformers.generation.candidate_generator import DFlashTokenCandidateGenerator

from mega_decode.glimmer import ref
from mega_decode.glimmer.dflash import ReferenceDFlash as DFlash
from mega_decode.megakernel.sampling import Sampling, categorical, probabilities
from mega_decode.megakernel.spec import SamplingDrafter

from .test_glimmer_ref import assert_bf16_accuracy, tiny_model  # noqa: F401


@pytest.fixture
def models(tmp_path, tiny_model):  # noqa: F811
    config = MuseGlimmerAssistantConfig(
        hidden_size=tiny_model.config.text_config.hidden_size,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        mask_token_id=117,
        sliding_window=19,
        target_layer_ids=[2, 0],
    )
    model = MuseGlimmerAssistantModel._from_config(config, dtype=torch.bfloat16).eval()
    model.save_pretrained(tmp_path)
    return tiny_model, model


# Pin both sides of this bitwise CPU comparison: HF and the chunked reference
# can otherwise select different SDPA kernels for the same visible keys on x86.
@pytest.mark.parametrize("tokens", [2, 7, 16])
@sdpa_kernel(SDPBackend.MATH)
@torch.no_grad()
def test_chunked_prefill_and_proposals_match_hf_generator(tmp_path, models, tokens):
    target, assistant = models
    weights = ref.weights_from_state_dict(target.config.text_config, target.state_dict())
    draft = DFlash(tmp_path, weights, 64, tokens)
    generator = DFlashTokenCandidateGenerator(
        assistant,
        target.get_input_embeddings(),
        target.get_output_embeddings(),
        GenerationConfig(max_length=64),
    )
    ids = torch.randint(3, weights.config.vocab_size, (1, 26))
    candidates, logits = generator.get_candidates(
        ids,
        {"position_ids": torch.arange(ids.shape[1])[None], "attention_mask": None},
        target(ids[:, :-1], output_hidden_states=True),
        is_first_iteration=False,
        n_last_matches=0,
    )
    cache = ref.Cache.empty(weights.config, 64, device="cpu")
    for start, end in ((0, 12), (12, 25)):
        _, features = ref.forward_tokens(weights, cache, ids[0, start:end], start, taps=draft.taps)
        draft.commit(features, torch.arange(start, end))
    anchor, pos = ids[0, -1:], torch.tensor([25])
    expected = logits[0, : tokens - 1].float()
    torch.testing.assert_close(draft.logits(anchor, pos), expected, rtol=0, atol=0)
    assert torch.equal(draft.propose(anchor, pos), candidates[0, 26 : 26 + tokens - 1])
    assert isinstance(draft, SamplingDrafter)
    policy = Sampling(0.7, 8, 0.5)
    q = probabilities(expected, *policy)
    assert ((q > 0).sum(-1) < 8).any()  # top-p cuts inside the top 8
    state = torch.get_rng_state()
    draws, probs = draft.sample(anchor, pos, policy)
    assert torch.equal(probs, q)
    torch.set_rng_state(state)
    assert torch.equal(draws, categorical(q))


@pytest.mark.parametrize(
    "change,reason", [({"hidden_act": "gelu"}, "SiLU"), ({"target_layer_ids": [3, 0]}, "taps")]
)
def test_unsupported_assistant(tmp_path, models, change, reason):
    target, assistant = models
    weights = ref.weights_from_state_dict(target.config.text_config, target.state_dict())
    assistant.config.update(change)
    assistant.config.save_pretrained(tmp_path)
    with pytest.raises(ValueError, match=reason):
        DFlash(tmp_path, weights, 64, 16)


def test_assistant_loads_on_the_targets_device_not_the_default(tmp_path, models):
    """Here the default device is meta, which Transformers refuses to load onto; the drafter's
    buffers follow the weights too."""
    target, _ = models
    weights = ref.weights_from_state_dict(target.config.text_config, target.state_dict())
    with torch.device("meta"):
        draft = DFlash(tmp_path, weights, 64, 2)
    assert {p.device for p in draft.model.parameters()} == {weights.embed.device}
    buffers = draft.offsets, draft.masks, draft.cache.k, draft.cu_q
    assert {t.device for t in buffers} == {weights.embed.device}
    elsewhere = replace(
        weights, embed=weights.embed.to("meta"), lm_head=weights.lm_head.to("meta")
    )
    draft = DFlash(tmp_path, elsewhere, 64, 2)
    buffers = draft.offsets, draft.masks, draft.cache.k, draft.cu_q
    assert {t.device for t in (*draft.model.parameters(), *buffers)} == {torch.device("meta")}


def test_assistant_names_the_targets_gpu_with_its_index(tmp_path, models, cuda_on_cpu):
    """Moving the assistant and making its buffers request the target's GPU 1, not "cuda",
    which names the current GPU."""
    target, _ = models
    weights = ref.weights_from_state_dict(target.config.text_config, target.state_dict())
    gpu = torch.device("cuda", 1)
    DFlash(tmp_path, replace(weights, embed=SimpleNamespace(device=gpu)), 64, 2)
    assert cuda_on_cpu.requested and set(cuda_on_cpu.requested) == {gpu}


def test_invalid_verify_width(tmp_path, models):
    target, _ = models
    weights = ref.weights_from_state_dict(target.config.text_config, target.state_dict())
    for tokens in (1, 17):
        with pytest.raises(ValueError, match="verify tokens"):
            DFlash(tmp_path, weights, 64, tokens)


def hf_logits(model, weights, anchor, pos, context, tokens):
    """Recompute the entire live context with HF, including its own sliding mask."""
    config = model.config
    cache = DFlashCache(config=config)
    cache.set_previous_accepted_tokens(len(context))
    noise = torch.cat((anchor, anchor.new_full((config.block_size - 1,), config.mask_token_id)))
    positions = torch.arange(pos - len(context), pos + config.block_size, device=anchor.device)
    out = model(
        noise_embeds=weights.embed[noise][None].to(model.dtype),
        context_hidden_states=context.flatten(1)[None].to(model.dtype),
        position_ids=positions[None],
        cache=cache,
    )
    return F.linear(out.last_hidden_state[0, 1:tokens], weights.lm_head.to(model.dtype))


@pytest.mark.parametrize("tokens", [2, 16])
@torch.no_grad()
def test_graph_replays_commit_rejection_and_rewind(requires_cuda, tmp_path, models, tokens):
    target, assistant = models
    weights = ref.weights_from_state_dict(target.config.text_config, target.cuda().state_dict())
    capacity = 131072
    draft = DFlash(tmp_path, weights, capacity, tokens)
    assistant.cuda().set_attn_implementation("eager")
    precise = copy.deepcopy(assistant).double()
    window = assistant.config.sliding_window
    anchor = torch.zeros(1, device="cuda", dtype=torch.long)
    positions = torch.arange(tokens, device="cuda")
    last = torch.zeros((), device="cuda", dtype=torch.long)
    block = weights.embed.new_zeros((tokens, len(draft.taps), weights.config.hidden_size))

    def step():
        draft.commit(block, positions, last)
        pos = positions[:1] + last + 1
        return draft.logits(anchor, pos), draft.sample(anchor, pos, Sampling(1.0))

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        step()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        logits, (draws, q) = step()

    # Prepopulate only the window before the final two blocks. The last replay
    # rewinds to the first replay's accepted row, replacing its rejected suffix.
    far = capacity - 2 * tokens
    context = torch.randn(window + tokens, *block.shape[1:], dtype=block.dtype).cuda()
    draft.cache.k.fill_(torch.nan)
    draft.cache.v.fill_(torch.nan)
    draft.commit(context[:window], torch.arange(far - window, far, device="cuda"))
    for start, accepted in ((0, 0), (far, tokens - 1), (1, 1)):
        pos = start + accepted + 1
        prefix = min(window, start)
        block.copy_(context[prefix : prefix + tokens])
        block[accepted + 1 :].fill_(torch.nan)
        positions.copy_(torch.arange(start, start + tokens, device="cuda"))
        last.fill_(accepted)
        anchor.fill_(pos % weights.config.vocab_size)
        graph.replay()
        inputs = weights, anchor, pos, context[: prefix + accepted + 1], tokens
        assert_bf16_accuracy(logits, hf_logits(assistant, *inputs), hf_logits(precise, *inputs))
        assert torch.equal(q, logits.softmax(-1))
        assert (q.gather(1, draws[:, None]) > 0).all()
