"""ModelOpt projection numerics and replay of a mixed Glimmer block."""

import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from huggingface_hub import try_to_load_from_cache
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from transformers import MuseGlimmerTextConfig, MuseGlimmerTextModel

from mega_decode.glimmer import chat, modelopt, ref, serve
from mega_decode.glimmer.dims import H

# A Glimmer 1.5 input scale: its reciprocal, the NVFP4 global scale, is not a power of two.
INPUT_SCALE = 0.0455729179084301
E2M1 = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float64)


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


def test_checkpoint_recipes_accepts_w4a4_and_skips_vision_mxfp8():
    metadata = {
        "quantization_config": {
            "quant_method": "modelopt",
            "quant_algo": "MIXED_PRECISION",
            "quantized_layers": {
                "model.vision_tower.layers.0.mlp.fc1": {"quant_algo": "MXFP8"},
                "model.vision_projector.linear": {"quant_algo": "MXFP8"},
                ref.TEXT_PREFIX + "embed_tokens": modelopt.W4A16_RECIPE,
                ref.TEXT_PREFIX + "layers.0.mlp.gate_proj": modelopt.W4A4_RECIPE,
                ref.TEXT_PREFIX + "layers.1.self_attn.q_proj": modelopt.FP8_RECIPE,
                "lm_head": modelopt.W4A16_RECIPE,
            },
        }
    }
    recipes = modelopt.checkpoint_recipes(metadata)
    assert recipes == {
        ref.TEXT_PREFIX + "embed_tokens": modelopt.W4A16_RECIPE,
        ref.TEXT_PREFIX + "layers.0.mlp.gate_proj": modelopt.W4A4_RECIPE,
        ref.TEXT_PREFIX + "layers.1.self_attn.q_proj": modelopt.FP8_RECIPE,
        "lm_head": modelopt.W4A16_RECIPE,
    }
    # Unsupported text recipes and quantized KV caches are still rejected.
    bad_text = json.loads(json.dumps(metadata))
    bad_text["quantization_config"]["quantized_layers"]["lm_head"] = {"quant_algo": "MXFP8"}
    with pytest.raises(ValueError, match="lm_head: unsupported ModelOpt"):
        modelopt.checkpoint_recipes(bad_text)
    bad_kv = json.loads(json.dumps(metadata))
    bad_kv["quantization_config"]["kv_cache_quant_algo"] = "FP8"
    with pytest.raises(ValueError, match="BF16 KV cache"):
        modelopt.checkpoint_recipes(bad_kv)


KV_LAYERS = [1, 3]
KV_CACHE = {
    "format": "nvfp4",
    "bits": 4,
    "element_format": "fp4_e2m1",
    "block_size": 16,
    "block_scale_format": "fp8_e4m3fn",
    "global_scale": "unit (1.0 fixed; no dynamic global scale)",
    "axis": "head_dim (per token, per KV head)",
    "layer_scope": "global_nope_only (2 layers: 1,3; 2 SWA-2048 layers stay BF16)",
    "placement": "post qk_norm for K; post v_proj for V",
}
NOPE = (500000.0, 0, 500000.0, 0)  # layer_rope_theta without RoPE on KV_LAYERS


def declared_kv(tmp_path, spec: object, rope_theta=NOPE) -> str | None:
    """``kv_cache_spec`` of a four-layer model with full attention on ``KV_LAYERS``."""
    (tmp_path / modelopt.KV_SPEC).write_text(json.dumps(spec))
    layer_types = ["full_attention" if i in KV_LAYERS else "sliding_attention" for i in range(4)]
    config = SimpleNamespace(layer_types=layer_types, layer_rope_theta=list(rope_theta))
    return modelopt.kv_cache_spec(tmp_path, config)


def test_kv_cache_spec_reads_a_declared_nvfp4_cache(tmp_path):
    assert modelopt.kv_cache_spec(tmp_path, None) is None  # no file
    assert declared_kv(tmp_path, {"global_nope_layer_indices": KV_LAYERS}) is None
    spec = {"global_nope_layer_indices": KV_LAYERS, "kv_cache": KV_CACHE}
    assert declared_kv(tmp_path, spec) == "nvfp4"
    # A remark may follow the leading word of a free-text field, or be absent.
    terse = {"global_scale": "unit", "axis": "head_dim", "layer_scope": "global_nope_only"}
    assert declared_kv(tmp_path, {**spec, "kv_cache": {**KV_CACHE, **terse}}) == "nvfp4"


@pytest.mark.parametrize(
    "change, error",
    [
        ({"format": "mxfp8"}, "format must be 'nvfp4', not 'mxfp8'"),
        ({"bits": 8}, "bits must be 4, not 8"),
        ({"bits": 4.0}, "bits must be 4, not 4.0"),
        ({"bits": None}, "bits must be 4, not None"),
        ({"element_format": "fp8_e4m3fn"}, "element_format must be 'fp4_e2m1'"),
        ({"block_size": 32}, "block_size must be 16, not 32"),
        ({"block_size": True}, "block_size must be 16, not True"),
        ({"block_scale_format": "e8m0"}, "block_scale_format must be 'fp8_e4m3fn'"),
        ({"placement": "pre qk_norm for K"}, "placement must be 'post qk_norm for K; post v_proj"),
        ({"global_scale": True}, "global_scale must start with 'unit': True"),
        ({"global_scale": 1}, "global_scale must start with 'unit': 1"),
        ({"global_scale": "dynamic per_token fp32"}, "global_scale must start with 'unit'"),
        ({"global_scale": "unitless"}, "global_scale must start with 'unit'"),
        ({"global_scale": ""}, "global_scale must start with 'unit'"),
        ({"axis": "sequence"}, "axis must start with 'head_dim': 'sequence'"),
        ({"axis": None}, "axis must start with 'head_dim': None"),
        ({"layer_scope": "all layers"}, "layer_scope must start with 'global_nope_only'"),
        (
            {"layer_scope": "global_nope_only_and_sliding"},
            "layer_scope must start with 'global_nope_only': 'global_nope_only_and_sliding'",
        ),
    ],
)
def test_kv_cache_spec_rejects_another_format_or_placement(tmp_path, change, error):
    spec = {"global_nope_layer_indices": KV_LAYERS, "kv_cache": {**KV_CACHE, **change}}
    with pytest.raises(ValueError, match=re.escape(f"{modelopt.KV_SPEC}: kv_cache {error}")):
        declared_kv(tmp_path, spec)


@pytest.mark.parametrize(
    "layers, rope_theta, error",
    [
        ([3], NOPE, "global_nope_layer_indices [3] are not the model's full-attention"),
        ([1, 2, 3], NOPE, "are not the model's full-attention layers [1, 3]"),
        ([], NOPE, "must list the NVFP4 layers, not []"),
        (None, NOPE, "must list the NVFP4 layers, not None"),
        ([True, 3], NOPE, "must list the NVFP4 layers, not [True, 3]"),
        ("1, 3", NOPE, "must list the NVFP4 layers, not '1, 3'"),
        (KV_LAYERS, (1.0, 0, 1.0, 500000.0), "layer_rope_theta is not 0 on layers [3]"),
        (KV_LAYERS, (1.0, 1.0, 1.0, 1.0), "layer_rope_theta is not 0 on layers [1, 3]"),
    ],
)
def test_kv_cache_spec_needs_exactly_the_full_attention_layers_without_rope(
    tmp_path, layers, rope_theta, error
):
    spec = {"global_nope_layer_indices": layers, "kv_cache": KV_CACHE}
    with pytest.raises(ValueError, match=re.escape(error)):
        declared_kv(tmp_path, spec, rope_theta)


def test_kv_cache_spec_rejects_a_model_without_full_attention(tmp_path):
    """No layer to store in NVFP4 is not an NVFP4 cache: the cache would silently be BF16."""
    (tmp_path / modelopt.KV_SPEC).write_text(
        json.dumps({"global_nope_layer_indices": [], "kv_cache": KV_CACHE})
    )
    config = SimpleNamespace(layer_types=["sliding_attention"] * 2, layer_rope_theta=[1.0, 1.0])
    with pytest.raises(ValueError, match="must list the NVFP4 layers"):
        modelopt.kv_cache_spec(tmp_path, config)


@pytest.mark.parametrize("malformed", [[], {"kv_cache": "nvfp4"}])
def test_kv_cache_spec_rejects_a_malformed_file(tmp_path, malformed):
    with pytest.raises(TypeError, match="JSON object"):
        declared_kv(tmp_path, malformed)


def test_scalar_scale_normalization_and_device_property():
    w4 = torch.randint(256, (64, 64), dtype=torch.uint8)
    s4 = torch.rand(64, 8).to(torch.float8_e4m3fn)
    state = {
        "w4a16.weight": w4,
        "w4a16.weight_scale": s4,
        "w4a16.weight_scale_2": torch.tensor([0.02]),
        "w4a4.weight": w4,
        "w4a4.weight_scale": s4,
        "w4a4.weight_scale_2": torch.tensor(0.02),
        "w4a4.input_scale": torch.tensor([0.05]),
        "fp8.weight": torch.randn(64, 128).to(torch.float8_e4m3fn),
        "fp8.weight_scale": torch.tensor([0.03]),
        "fp8.input_scale": torch.tensor(0.04),
    }
    p_w4a16 = modelopt.projection(state, "w4a16", 64, 128, modelopt.W4A16_RECIPE)
    p_w4a4 = modelopt.projection(state, "w4a4", 64, 128, modelopt.W4A4_RECIPE)
    p_fp8 = modelopt.projection(state, "fp8", 64, 128, modelopt.FP8_RECIPE)
    assert isinstance(p_w4a16, modelopt.NVFP4) and p_w4a16.input_scale is None
    assert p_w4a16.weight_scale_2.shape == () and p_w4a16.device == torch.device("cpu")
    assert isinstance(p_w4a4, modelopt.NVFP4) and p_w4a4.input_scale is not None
    assert p_w4a4.weight_scale_2.shape == () and p_w4a4.input_scale.shape == ()
    assert isinstance(p_fp8, modelopt.FP8) and p_fp8.device == torch.device("cpu")
    assert p_fp8.weight_scale.shape == () and p_fp8.input_scale.shape == ()


@pytest.mark.parametrize(
    "suffix, bad",
    [
        ("input_scale", 0.0),
        ("input_scale", 1e-39),  # Subnormal: its reciprocal overflows FP32.
        ("weight_scale_2", float("nan")),
        ("weight_scale_2", [float("inf")]),
        ("weight_scale", None),
    ],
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


@pytest.mark.parametrize("invalid", ["shape", "stride", "device", "input_scale"])
def test_direct_nvfp4_requires_matching_storage(invalid):
    codes = torch.empty(64, 512, dtype=torch.uint8)
    blocks = torch.empty(64, 64, dtype=torch.float8_e4m3fn)
    scale = torch.ones(())
    input_scale = None
    if invalid == "shape":
        blocks = blocks[:, :32].contiguous()
    elif invalid == "stride":
        codes = torch.empty(512, 64, dtype=torch.uint8).T
    elif invalid == "input_scale":
        input_scale = torch.ones((1,))
    else:
        scale = scale.to("meta")
    with pytest.raises(ValueError, match="NVFP4"):
        modelopt.NVFP4(codes, blocks, scale, input_scale)


def test_w4a4_activation_quantization_math_cpu():
    # input_scale = 0.25 => global_scale = 4.0.
    input_scale = torch.tensor(0.25)
    # Block 0: all zeros -> s_block == 0 -> all zeros (no NaN).
    b0 = torch.zeros(16, dtype=torch.bfloat16)
    # Block 1: amax = 1.5 -> global_scale * 1.5 / 6.0 = 1.0 (exact in E4M3FN).
    # Scaled values are x * 4.0; test exact E2M1 RTNE midpoints and signs.
    # Midpoints in scaled space: 0.25->0, 0.75->1, 1.25->1, 1.75->2, 2.5->2, 3.5->4, 5.0->4, 6.0->6.
    scaled_targets = torch.tensor(
        [
            0.25,
            -0.25,
            0.75,
            -0.75,
            1.25,
            -1.25,
            1.75,
            -1.75,
            2.5,
            -2.5,
            3.5,
            -3.5,
            5.0,
            -5.0,
            6.0,
            -6.0,
        ]
    )
    b1 = (scaled_targets / 4.0).to(torch.bfloat16)
    # Block 2: huge values -> s_block saturates at 448.0, scaled clamps at +-6.0.
    # x_q = +-6.0 * 448.0 = +-2688.0.
    b2 = torch.full((16,), 1e4, dtype=torch.bfloat16)
    b2[1::2] = -1e4
    x = torch.stack([b0, b1, b2], dim=0).reshape(1, 48)
    actual = modelopt.quantize_nvfp4_activations(x, input_scale).reshape(3, 16)
    assert torch.equal(actual[0], torch.zeros(16, dtype=torch.bfloat16))
    expected_b1 = torch.tensor(
        [0.0, 0.0, 1.0, -1.0, 1.0, -1.0, 2.0, -2.0, 2.0, -2.0, 4.0, -4.0, 4.0, -4.0, 6.0, -6.0],
        dtype=torch.bfloat16,
    )
    torch.testing.assert_close(actual[1], expected_b1, rtol=0, atol=0)
    expected_b2 = torch.tensor([2688.0, -2688.0] * 8, dtype=torch.bfloat16)
    torch.testing.assert_close(actual[2], expected_b2, rtol=0, atol=0)


def quantize_on(device: str, x: torch.Tensor, input_scale: float, request) -> torch.Tensor:
    if device == "cuda":
        request.getfixturevalue("requires_cuda")
    scale = torch.tensor(input_scale, device=device)
    return modelopt.quantize_nvfp4_activations(x.to(device)[None], scale)[0].cpu()


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_nvfp4_activations_underflowing_block_scale(device, request):
    """A nonzero block whose scale rounds to E4M3 zero quantizes to +0, not NaN."""
    # global_scale * amax / 6 stays below 2**-10, half the smallest E4M3 subnormal.
    amax = 0.9 * 2**-10 * 6 * INPUT_SCALE
    x = torch.linspace(-amax, amax, 16).to(torch.bfloat16)
    assert x.abs().amax() > 0
    actual = quantize_on(device, x, INPUT_SCALE, request)
    assert torch.equal(actual, torch.zeros_like(actual)) and not actual.signbit().any()


@pytest.mark.parametrize("block_scale", [2**-9, 5 * 2**-9, 7 * 2**-9])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_nvfp4_activations_subnormal_block_scale(device, block_scale, request):
    """Every signed E2M1 value survives a subnormal E4M3 block scale in [2**-9, 2**-6)."""
    values = torch.cat((E2M1, -E2M1)) * block_scale
    # Within a BF16 rounding of each value, so 6 sets the block scale and nothing rounds away.
    x = (values * INPUT_SCALE).to(torch.bfloat16)
    actual = quantize_on(device, x, INPUT_SCALE, request)
    torch.testing.assert_close(actual, values.to(torch.bfloat16), rtol=0, atol=0)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_nvfp4_activations_round_e2m1_ties_to_even(device, request):
    """Scaled values halfway between E2M1 values round to the even one."""
    # 1 / fl32(1/3) rounds to exactly 3. The amax 1.5 sets block scale 0.75, so every value
    # scales exactly to 3 * x / 0.75 = 4 * x.
    input_scale = 1 / 3
    assert 1 / torch.tensor(input_scale) == 3
    ties = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0])
    rounded = torch.tensor([0.0, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0, 6.0])
    x = (torch.cat((ties, -ties)) / 4).to(torch.bfloat16)
    actual = quantize_on(device, x, input_scale, request)
    expected = (torch.cat((rounded, -rounded)) * 0.75).to(torch.bfloat16)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_nvfp4_activations_divide_once_at_an_e2m1_tie(device, request):
    """The rule is two IEEE divisions, code = e2m1(x / D / s) with s = e4m3(m / D / 6). For layer
    29's down projection (D = 1/64) this block scales to s = 0.46875 and x to exactly 5 s, a tie
    that rounds to the even 4. A product with fp32(1 / s), as in ModelOpt's kernels, lands above
    the tie and gives 6."""
    x = torch.zeros(16, dtype=torch.bfloat16)
    x[0], x[1], x[2] = 0.0439453125, 0.03662109375, -0.03662109375
    actual = quantize_on(device, x, 1 / 64, request)
    assert actual[:3].tolist() == [6 * 0.46875, 4 * 0.46875, -4 * 0.46875]
    assert not actual[3:].any()
    reciprocal = torch.tensor(0.03662109375 * 64) * (1 / torch.tensor(0.46875))
    assert reciprocal > 5  # the upstream arithmetic picks the other neighbour


def cached_shard(repo: str, revision: str, key: str) -> Path:
    """The cached safetensors shard holding ``key``, or skip."""
    index = try_to_load_from_cache(repo, "model.safetensors.index.json", revision=revision)
    if isinstance(index, str):
        name = json.loads(Path(index).read_text())["weight_map"][key]
        shard = try_to_load_from_cache(repo, name, revision=revision)
        if isinstance(shard, str):
            return Path(shard)
    pytest.skip(f"needs cached {repo}@{revision}")


@torch.no_grad()
def test_glimmer_1_5_nvfp4_shard_matches_bf16_release():
    """64 rows of every projection in the cached NVFP4 embedding's shard load with scalar
    scales, and the embedding rows decode close to the BF16 release, low nibble first."""
    name = ref.TEXT_PREFIX + "embed_tokens"
    nvfp4 = cached_shard(chat.NVFP4_MODEL, chat.NVFP4_REVISION, name + ".weight")
    bf16 = cached_shard(serve.MODEL, chat.REVISION, name + ".weight")
    recipes = modelopt.checkpoint_recipes(json.loads((nvfp4.parent / "config.json").read_text()))
    rows = slice(192, 256)  # The last rows of the smallest (K and V) projections.
    projections = {}
    with safe_open(nvfp4, framework="pt") as source:
        keys = set(source.keys())
        for prefix in {key.removesuffix(".weight") for key in keys} & recipes.keys():
            state = {}
            for key in keys:
                if key.rsplit(".", 1)[0] == prefix:
                    tensor = source.get_slice(key)
                    if len(tensor.get_shape()) == 2:
                        state[key] = tensor[rows]
                    else:
                        state[key] = source.get_tensor(key)
                        modelopt.check_scale(key, state[key])
            fp8 = recipes[prefix] == modelopt.FP8_RECIPE
            cols = state[prefix + ".weight"].shape[1] * (1 if fp8 else 2)
            p = modelopt.projection(state, prefix, 64, cols, recipes[prefix])
            scales = (p.weight_scale if fp8 else p.weight_scale_2, p.input_scale)
            assert all(scale.shape == () for scale in scales if scale is not None)
            projections[prefix] = p
    assert len(projections) > 200

    embed = projections[name]
    with safe_open(bf16, framework="pt") as source:
        expected = source.get_slice(name + ".weight")[rows].float()

    def relative_rms(table: modelopt.NVFP4) -> float:
        actual = table.embedding(torch.arange(64)).float()
        return ((actual - expected).norm() / expected.norm()).item()

    assert relative_rms(embed) < 0.1  # 0.093 at this revision
    codes = embed.weight
    swapped = (codes & 15) << 4 | codes >> 4
    assert relative_rms(modelopt.NVFP4(swapped, embed.weight_scale, embed.weight_scale_2)) > 1


def test_nvfp4_embedding_parity_cpu(seed_cpu):
    table = modelopt.NVFP4(
        torch.randint(256, (64, 64), dtype=torch.uint8),
        torch.rand(64, 8).to(torch.float8_e4m3fn),
        torch.tensor(0.017),
    )
    # The exact block values times the global scale in FP32, as the lookup rounds: once to
    # FP32, then to BF16.
    full = (nvfp4_values(table).float() * table.weight_scale_2).to(torch.bfloat16)
    ids = torch.tensor([63, 0, 17, 17, 5])
    torch.testing.assert_close(table.embedding(ids), full[ids], rtol=0, atol=0)
    torch.testing.assert_close(modelopt.embedding(ids, table), full[ids], rtol=0, atol=0)
    ids_2d = torch.tensor([[1, 2], [3, 4]])
    torch.testing.assert_close(table.embedding(ids_2d), full[ids_2d], rtol=0, atol=0)
    empty = torch.empty(0, dtype=torch.long)
    assert table.embedding(empty).shape == (0, 128)
    with pytest.raises(IndexError):
        table.embedding(torch.tensor([3, -1]))  # not row 63
    # Shape inference on a meta table never reads the ids.
    meta = modelopt.NVFP4(
        *(t.to("meta") for t in (table.weight, table.weight_scale)), torch.empty((), device="meta")
    )
    assert meta.embedding(torch.empty(1, 2, dtype=torch.long, device="meta")).shape == (1, 2, 128)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_nvfp4_embedding_needs_integral_ids(device, request):
    """Ids address rows, so a fractional id is an error, not a truncated row."""
    if device == "cuda":
        request.getfixturevalue("requires_sm100_or_sm121")
    table = modelopt.NVFP4(
        torch.zeros(64, 64, dtype=torch.uint8, device=device),
        torch.zeros(64, 8, device=device).to(torch.float8_e4m3fn),
        torch.tensor(1.0, device=device),
    )
    for dtype in (torch.float32, torch.bfloat16, torch.bool):
        with pytest.raises(ValueError, match="int32 or int64"):
            table.embedding(torch.ones(2, dtype=dtype, device=device))
    assert table.embedding(torch.ones(2, dtype=torch.int32, device=device)).shape == (2, 128)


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


@pytest.mark.parametrize("w4a4", [False, True], ids=["w4a16", "w4a4"])
def test_nvfp4_linear_runs_on_the_cpu(seed_cpu, w4a4):
    """The oracles' NVFP4 projections: the decoded weights times (quantized) activations, then
    the tensor scales, as the CUDA kernel computes them."""
    projection = modelopt.NVFP4(
        torch.randint(256, (64, 128), dtype=torch.uint8),
        torch.rand(64, 16).to(torch.float8_e4m3fn),
        torch.tensor(0.013),
        torch.tensor(0.07) if w4a4 else None,
    )
    x = operand = torch.randn(5, 256, dtype=torch.bfloat16)
    scale = projection.weight_scale_2.double()
    if w4a4:
        operand = modelopt.quantize_nvfp4_activations(x, projection.input_scale)
        scale = scale * projection.input_scale.double()
    expected = (operand.double() @ nvfp4_values(projection).T) * scale
    assert_projection_accuracy(projection.linear(x), expected)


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
def test_spark_vocab_tiles(requires_gb10, monkeypatch):
    """The Spark and datacenter tiles must give identical logits on the same GPU."""
    n, k = modelopt.VOCAB, H
    rng = torch.Generator(device="cuda").manual_seed(841)
    head = modelopt.NVFP4(
        torch.randint(256, (n, k // 2), dtype=torch.uint8, device="cuda", generator=rng),
        torch.rand(n, k // 16, device="cuda", generator=rng).to(torch.float8_e4m3fn),
        torch.tensor(0.013, device="cuda"),
    )
    x = torch.randn(16, k, dtype=torch.bfloat16, device="cuda", generator=rng)
    for rows in (1, 15, 16):
        actual = head.linear(x[:rows])
        with monkeypatch.context() as patch:
            patch.setattr(modelopt, "hardware", lambda device: SimpleNamespace(gb10=False))
            expected = head.linear(x[:rows])
        assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


@torch.no_grad()
def test_spark_prefill_tiles(requires_gb10):
    rng = torch.Generator(device="cuda").manual_seed(15)
    for k in (6656, 19968):
        weight = modelopt.NVFP4(
            torch.randint(256, (128, k // 2), dtype=torch.uint8, device="cuda", generator=rng),
            torch.rand(128, k // 16, device="cuda", generator=rng).to(torch.float8_e4m3fn),
            torch.tensor(0.013, device="cuda"),
            torch.tensor(0.07, device="cuda"),
        )
        x = torch.randn(1025, k, dtype=torch.bfloat16, device="cuda", generator=rng)
        actual = weight.linear(x, wide=True)
        assert torch.isfinite(actual).all()
        assert torch.equal(actual.view(torch.int16), weight.linear(x).view(torch.int16))


@torch.no_grad()
def test_w4a4_linear_and_nvfp4_embedding_cuda(requires_sm100_or_sm121):
    rng = torch.Generator(device="cuda").manual_seed(7)
    w4a4 = modelopt.NVFP4(
        torch.randint(256, (128, 256), dtype=torch.uint8, device="cuda", generator=rng),
        torch.rand(128, 32, device="cuda", generator=rng).to(torch.float8_e4m3fn),
        torch.tensor(0.013, device="cuda"),
        torch.tensor(0.07, device="cuda"),
    )
    w_ref = nvfp4_values(w4a4)
    for m in (1, 15, 16, 33):
        x = torch.randn(m, 512, dtype=torch.bfloat16, device="cuda", generator=rng)
        x[:, :16] = 0.0  # Zero block.
        x[:, 16:32] = 1e4  # Saturated block scale and clipped activations.
        x_q_cuda = modelopt.quantize_nvfp4_activations(x, w4a4.input_scale)
        x_q_cpu = modelopt.quantize_nvfp4_activations(x.cpu(), w4a4.input_scale.cpu()).cuda()
        torch.testing.assert_close(x_q_cuda, x_q_cpu, rtol=0, atol=0)
        expected = (x_q_cuda.double() @ w_ref.T) * (
            w4a4.weight_scale_2.double() * w4a4.input_scale.double()
        )
        assert_projection_accuracy(w4a4.linear(x), expected)

    # Exercise both BLOCK_H = 128 (H = 256) and BLOCK_H = 512 (H = 6656) on CUDA.
    for h in (256, H):
        codes = torch.randint(256, (64, h // 2), dtype=torch.uint8, device="cuda", generator=rng)
        scales = torch.rand(64, h // 16, device="cuda", generator=rng)
        # Every row starts with 3 at block scale 1. With this global scale its FP32 product
        # lies halfway between two BF16 values and rounds to 0.04736328125, while the FP64
        # product rounds to 0.047607421875.
        codes[:, 0] = 0x55
        scales[:, 0] = 1
        embed = modelopt.NVFP4(
            codes,
            scales.to(torch.float8_e4m3fn),
            torch.tensor(0.01582845114171505, device="cuda"),
        )
        ids = torch.randint(0, 64, (16,), device="cuda", generator=rng)
        # The exact block values times the global scale in FP32, then BF16, as the kernel.
        full = (nvfp4_values(embed).float() * embed.weight_scale_2).to(torch.bfloat16)
        assert (full[:, :2] == 0.04736328125).all()
        expected = full[ids]
        torch.testing.assert_close(embed.embedding(ids), expected, rtol=0, atol=0)
        # CUDA-graph capture and replay with updated ids.
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            embed.embedding(ids)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                out = modelopt.embedding(ids, embed)
        torch.cuda.current_stream().wait_stream(stream)
        ids.random_(0, 64)
        graph.replay()
        torch.testing.assert_close(out, full[ids], rtol=0, atol=0)


@torch.no_grad()
def test_glimmer_1_5_recipe_block_replay(requires_sm100_or_sm121, tmp_path, seed_cpu):
    """Load a Glimmer 1.5 recipe checkpoint (W4A16 embed_tokens + lm_head with [1] scales,
    W4A4 NVFP4 decoder layers with [] scales, vision MXFP8 ignored) and verify CUDA graph
    replay against forward_tokens."""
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
    recipes: dict[str, dict] = {"model.vision_tower.layers.0.fc": {"quant_algo": "MXFP8"}}
    for name in (ref.TEXT_PREFIX + "embed_tokens", "lm_head"):
        rows, cols = state[name + ".weight"].shape
        recipes[name] = modelopt.W4A16_RECIPE
        state[name + ".weight"] = torch.randint(256, (rows, cols // 2), dtype=torch.uint8)
        state[name + ".weight_scale"] = torch.rand(rows, cols // 16).to(torch.float8_e4m3fn)
        state[name + ".weight_scale_2"] = torch.tensor([0.013])
    for name in (
        ref.TEXT_PREFIX + "layers.0.mlp.gate_proj",
        ref.TEXT_PREFIX + "layers.0.mlp.up_proj",
        ref.TEXT_PREFIX + "layers.0.mlp.down_proj",
        ref.TEXT_PREFIX + "layers.1.self_attn.q_proj",
    ):
        rows, cols = state[name + ".weight"].shape
        recipes[name] = modelopt.W4A4_RECIPE
        state[name + ".weight"] = torch.randint(256, (rows, cols // 2), dtype=torch.uint8)
        state[name + ".weight_scale"] = torch.rand(rows, cols // 16).to(torch.float8_e4m3fn)
        state[name + ".weight_scale_2"] = torch.tensor(0.014)
        state[name + ".input_scale"] = torch.tensor(0.05)
    metadata = {
        "text_config": config.to_dict(),
        "quantization_config": {
            "quant_method": "modelopt",
            "quant_algo": "MIXED_PRECISION",
            "quantized_layers": recipes,
        },
    }
    (tmp_path / "config.json").write_text(json.dumps(metadata))
    save_file(state, tmp_path / "model.safetensors")

    weights = ref.load_weights(tmp_path, device="cuda")
    assert isinstance(weights.embed, modelopt.NVFP4) and weights.embed.input_scale is None
    assert isinstance(weights.lm_head, modelopt.NVFP4) and weights.lm_head.input_scale is None
    assert (
        isinstance(weights.layers[0].gate_proj, modelopt.NVFP4)
        and weights.layers[0].gate_proj.input_scale is not None
    )
    assert (
        isinstance(weights.layers[1].q, modelopt.NVFP4)
        and weights.layers[1].q.input_scale is not None
    )

    cache, oracle = (
        ref.Cache.empty(weights.config, 32, device=weights.embed.device) for _ in range(2)
    )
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
    for start in (0, 4, 2):
        pos.fill_(start)
        ids.random_(0, weights.config.vocab_size)
        graph.replay()
        expected = ref.forward_tokens(weights, oracle, ids, start, taps=target.taps)
        for actual, want in zip(outputs, expected, strict=True):
            torch.testing.assert_close(actual, want, rtol=0, atol=0)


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
