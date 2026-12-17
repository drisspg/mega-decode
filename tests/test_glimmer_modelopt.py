"""ModelOpt projection numerics and replay of a mixed Glimmer block."""

import json

import pytest
import torch
from safetensors.torch import load_file, save_file
from transformers import MuseGlimmerTextConfig, MuseGlimmerTextModel

from mega_decode.glimmer import modelopt, ref


@pytest.fixture
def mixed(tmp_path, seed_cpu):
    config = MuseGlimmerTextConfig(
        num_hidden_layers=2,
        hidden_size=128,
        intermediate_size=256,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        vocab_size=192,
        sliding_window=5,
        layer_types=["sliding_attention", "full_attention"],
        layer_rope_theta=[500000.0, 0],
        eos_token_id=1,
        bos_token_id=2,
    )
    model = MuseGlimmerTextModel._from_config(config, dtype=torch.bfloat16)
    state = model.state_dict(prefix=ref.TEXT_PREFIX)
    state["lm_head.weight"] = model.embed_tokens.weight.clone()
    save_mixed(tmp_path, config, state)
    return tmp_path


def save_mixed(tmp_path, config, state):
    recipes = {}
    for name in [
        ref.TEXT_PREFIX + "layers.0.mlp.gate_proj",
        ref.TEXT_PREFIX + "layers.0.mlp.up_proj",
        ref.TEXT_PREFIX + "layers.0.mlp.down_proj",
        "lm_head",
    ]:
        rows, cols = state[name + ".weight"].shape
        recipes[name] = {"quant_algo": "W4A16_NVFP4", "group_size": 16}
        state[name + ".weight"] = torch.randint(256, (rows, cols // 2), dtype=torch.uint8)
        state[name + ".weight_scale"] = torch.rand(rows, cols // 16).to(torch.float8_e4m3fn)
        state[name + ".weight_scale_2"] = torch.tensor(0.013)
    for projection in (
        "self_attn.q",
        "self_attn.k",
        "self_attn.v",
        "self_attn.gate",
        "self_attn.o",
        "mlp.gate",
        "mlp.up",
        "mlp.down",
    ):
        name = ref.TEXT_PREFIX + f"layers.1.{projection}_proj"
        recipes[name] = {"quant_algo": "FP8"}
        state[name + ".weight"] = torch.randn(state[name + ".weight"].shape).to(
            torch.float8_e4m3fn
        )
        state[name + ".weight_scale"] = torch.tensor(0.024)
        state[name + ".input_scale"] = torch.tensor(0.003)
    metadata = {
        "text_config": config.to_dict(),
        "quantization_config": {
            "quant_method": "modelopt",
            "quant_algo": "MIXED_PRECISION",
            "quantized_layers": recipes,
        },
    }
    (tmp_path / "config.json").write_text(json.dumps(metadata))
    for i in range(2):
        save_file(dict(list(state.items())[i::2]), tmp_path / f"model-{i}.safetensors")


def test_config_selects_modelopt_projections(mixed):
    """config.json's quantization_config, not the caller, selects the projections, and ModelOpt
    weights keep their checkpoint layout even where BF16 would be packed."""
    weights = ref.load_weights(mixed, device="cpu", pack_if=lambda _: True)
    assert isinstance(weights.lm_head, modelopt.NVFP4)
    assert isinstance(weights.layers[0].down_proj, modelopt.NVFP4)
    assert isinstance(weights.layers[1].q, modelopt.FP8)
    assert weights.layers[0].q.shape == (128, 128)  # BF16, unpacked


def test_requires_matching_recipe(mixed):
    path = mixed / "config.json"
    config = json.loads(path.read_text())
    config["quantization_config"]["quantized_layers"]["lm_head"]["group_size"] = 32
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="lm_head: unsupported ModelOpt"):
        ref.load_weights(mixed, device="cpu")


@pytest.mark.parametrize(
    "suffix, bad", [("input_scale", 0.0), ("weight_scale_2", float("nan")), ("weight_scale", None)]
)
def test_invalid_calibration(mixed, suffix, bad):
    name = "lm_head" if suffix != "input_scale" else ref.TEXT_PREFIX + "layers.1.self_attn.q_proj"
    key = f"{name}.{suffix}"
    for shard in mixed.glob("*.safetensors"):
        state = load_file(shard)
        if key in state:
            if bad is None:
                del state[key]
            else:
                state[key] = torch.tensor(bad)
            shard.unlink()
            save_file(state, shard)
            break
    with pytest.raises(ValueError, match=key):
        ref.load_weights(mixed, device="cpu")


@pytest.fixture
def weights(requires_sm100_or_sm121, mixed):
    return ref.load_weights(mixed, device="cuda")


@pytest.mark.parametrize("invalid", ["shape", "stride", "device"])
def test_direct_nvfp4_requires_matching_storage(invalid):
    codes = torch.empty(64, 512, dtype=torch.uint8)
    blocks = torch.empty(64, 64, dtype=torch.float8_e4m3fn)
    scale = torch.ones(())
    if invalid == "shape":
        blocks = blocks[:, :32].contiguous()
    elif invalid == "stride":
        codes = torch.empty(512, 64, dtype=torch.uint8).T
    else:
        scale = scale.to("meta")
    with pytest.raises(ValueError, match="NVFP4"):
        modelopt.NVFP4(codes, blocks, scale)


def test_fp8_requires_e4m3_storage():
    codes = torch.empty(64, 128, dtype=torch.float8_e5m2)
    with pytest.raises(ValueError, match="E4M3FN"):
        modelopt.FP8(codes, torch.ones(()), torch.ones(()))


def nvfp4_values(projection: modelopt.NVFP4) -> torch.Tensor:
    """Decode the nibbles and per-group scales in FP64, before the global scale."""
    weight = projection.weight
    table = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float64, device=weight.device)
    codes = torch.stack((weight & 15, weight >> 4), dim=-1).flatten(1).long()
    values = torch.cat((table, -table))[codes]
    return values * projection.weight_scale.double().repeat_interleave(16, dim=1)


def assert_projection_accuracy(actual: torch.Tensor, expected: torch.Tensor) -> None:
    # Allow one BF16 rounding unit per row, including FP32 dot error.
    error = (actual - expected).abs()
    eps = torch.finfo(torch.bfloat16).eps
    assert (error.norm(dim=-1) <= eps * expected.norm(dim=-1)).all()
    assert (error.amax(dim=-1) <= eps * expected.abs().amax(dim=-1)).all()


def test_projection_rounding_and_saturation(weights):
    head = weights.lm_head
    assert isinstance(head, modelopt.NVFP4)
    w = nvfp4_values(head)
    # One-hot rows isolate both nibbles and every block scale with no reduction error.
    identity = torch.eye(128, device="cuda", dtype=torch.bfloat16)
    torch.testing.assert_close(
        head.linear(identity), (w.T * head.weight_scale_2).bfloat16(), rtol=0, atol=0
    )
    q = weights.layers[1].q
    for m in (1, 15, 16, 33):
        x = torch.randn(m, 128, dtype=torch.bfloat16, device="cuda")
        x[:, :2] = torch.tensor([100, -100], device="cuda")
        a = (x.float() / q.input_scale).clamp(-448, 448).to(torch.float8_e4m3fn)
        fp8 = (a.double() @ q.weight.double().T) * q.input_scale * q.weight_scale
        fp4 = (x.double() @ w.T) * head.weight_scale_2
        assert_projection_accuracy(q.linear(x), fp8)
        assert_projection_accuracy(head.linear(x), fp4)


# Both seeds failed the old bitwise comparison across the 16/17-row boundary on GB200.
@pytest.mark.parametrize("seed", [39, 55])
def test_short_blocks_and_prefill_across_scale_tiles(requires_sm100_or_sm121, seed):
    """Speculation verifies a fixed-width block, not a slice of a longer prefill.
    On SM100 the short and prefill tiles use mma.sync and tcgen05.mma respectively;
    their FP32 dot products can round differently even before the global scale.
    """
    # Exercise multiple 512-column tiles, including the first and last scale in each.
    rng = torch.Generator(device="cuda").manual_seed(seed)
    wide = modelopt.NVFP4(
        torch.randint(256, (64, 512), dtype=torch.uint8, device="cuda", generator=rng),
        torch.rand(64, 64, device="cuda", generator=rng).to(torch.float8_e4m3fn),
        torch.tensor(0.013, device="cuda"),
    )
    x = torch.randn(17, 1024, dtype=torch.bfloat16, device="cuda", generator=rng)
    expected = (x.double() @ nvfp4_values(wide).T) * wide.weight_scale_2
    for rows in (1, 15, 16, 17):
        actual = wide.linear(x[:rows])
        assert_projection_accuracy(actual, expected[:rows])
        if rows > 1:
            # Replacing a rejected suffix at fixed width must not change the prefix.
            changed = x[:rows].clone()
            changed[-1].fill_(torch.nan)
            torch.testing.assert_close(wide.linear(changed)[:-1], actual[:-1], rtol=0, atol=0)


@torch.no_grad()
def test_mixed_block_replay_after_rejection(weights):
    cache, oracle = (
        ref.Cache.empty(weights.config, 32, device=weights.embed.device) for _ in range(2)
    )
    for c in (cache, oracle):
        c.k.fill_(torch.nan)
        c.v.fill_(torch.nan)
    target = ref.ReferenceTarget(weights, cache, 4, (0,))
    ids = torch.zeros(4, device="cuda", dtype=torch.long)
    pos = torch.zeros(1, device="cuda", dtype=torch.long)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        target(ids, pos)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            outputs = target(ids, pos)
    torch.cuda.current_stream().wait_stream(stream)
    for start in (0, 4, 5, 9, 2):
        pos.fill_(start)
        ids.random_(0, weights.config.vocab_size)
        graph.replay()
        expected = ref.forward_tokens(weights, oracle, ids, start, taps=target.taps)
        for actual, want in zip(outputs, expected, strict=True):
            torch.testing.assert_close(actual, want, rtol=0, atol=0)
        for actual, want in ((cache.k, oracle.k), (cache.v, oracle.v)):
            torch.testing.assert_close(
                actual[:, : start + 4], want[:, : start + 4], rtol=0, atol=0
            )
