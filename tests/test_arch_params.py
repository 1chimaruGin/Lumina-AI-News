import pytest
from conftest import hub_config

from radar.gpufit import parse_config
from radar.gpufit.params import count_params, estimate_from_arch, from_name

# (model, published total in billions, published active in billions)
KNOWN = [
    ("Qwen/Qwen3-8B", 8.19, 8.19),
    ("Qwen/Qwen3-30B-A3B", 30.53, 3.3),
    ("mistralai/Mixtral-8x7B-Instruct-v0.1", 46.7, 12.9),
    ("deepseek-ai/DeepSeek-V3", 671, 37),
    ("Qwen/Qwen3-Next-80B-A3B-Instruct", 80, 3),
    ("Qwen/Qwen2.5-VL-7B-Instruct", 8.29, 8.29),
    ("nvidia/Nemotron-Labs-Cascade-3-30B-A3B", 31.58, 3.5),
]


@pytest.mark.parametrize("model,total,active", KNOWN)
def test_config_estimate_matches_published_sizes(model, total, active):
    a = parse_config(hub_config(model))
    est_total, est_active = estimate_from_arch(a)
    assert est_total / 1e9 == pytest.approx(total, rel=0.04)
    assert est_active / 1e9 == pytest.approx(active, rel=0.15)


def test_layer_mix():
    gpt = parse_config(hub_config("openai/gpt-oss-20b"))
    assert (gpt.full_layers, gpt.sliding_layers, gpt.window) == (12, 12, 128)
    nxt = parse_config(hub_config("Qwen/Qwen3-Next-80B-A3B-Instruct"))
    assert (nxt.full_layers, nxt.other_layers) == (12, 36)
    nem = parse_config(hub_config("nvidia/Nemotron-Labs-Cascade-3-30B-A3B"))
    assert (nem.full_layers, nem.other_layers) == (6, 23)
    muse = parse_config(hub_config("meta-models/Muse-Glimmer-1.5-30B"))
    assert (muse.full_layers, muse.sliding_layers) == (13, 39)
    vl = parse_config(hub_config("Qwen/Qwen2.5-VL-7B-Instruct"))
    assert vl.full_layers == 28 and vl.sliding_layers == 0  # use_sliding_window is false
    assert vl.has_vision and vl.vision_params > 0


def test_nested_text_config_and_mla():
    q4 = parse_config(hub_config("Qwen/Qwen4-35B-A3B"))
    assert q4.hidden == 2048 and q4.moe.experts == 256 and not q4.params_exact  # n-gram tables
    ds = parse_config(hub_config("deepseek-ai/DeepSeek-V3"))
    assert ds.is_mla and ds.kv_lora_rank == 512 and ds.moe.layers == 58


def test_exotic_kv_is_flagged():
    a = parse_config(hub_config("deepseek-ai/DeepSeek-V4.1-Flash-1214"))
    assert not a.exact and any("upper bound" in n for n in a.notes)


def test_mistral_params_json():
    a = parse_config(hub_config("mistralai/NemoChonk-Nano-95B-A7B-Preview"))
    assert a.model_type == "mistral-native" and a.full_layers == 8 and a.moe.experts == 512
    pc = count_params("mistralai/NemoChonk-Nano-95B-A7B-Preview", a)
    assert pc.source == "name" and pc.total_b == pytest.approx(95) and pc.active_b == pytest.approx(7)


@pytest.mark.parametrize(
    "name,total,active",
    [
        ("Qwen/Qwen3-30B-A3B", 30e9, 3e9),
        ("google/embeddinggemma-300M", 300e6, 300e6),
        ("meta-llama/Llama-3.1-8B-Instruct", 8e9, 8e9),
        ("org/Thing-1.5B-chat", 1.5e9, 1.5e9),
    ],
)
def test_from_name(name, total, active):
    assert from_name(name) == (pytest.approx(total), pytest.approx(active))


def test_from_name_mixtral_style_and_none():
    t, a = from_name("mistralai/Mixtral-8x7B-v0.1")
    assert 40e9 < t < 50e9 and a < t
    assert from_name("apple/FLiTo") is None


def test_safetensors_total_wins_and_active_is_derived():
    a = parse_config(hub_config("Qwen/Qwen3-30B-A3B"))
    pc = count_params(
        "Qwen/Qwen3-30B-A3B", a, safetensors={"total": 30_532_122_624, "parameters": {"BF16": 30_532_122_624}}
    )
    assert pc.source == "safetensors"
    assert pc.active_b == pytest.approx(3.35, rel=0.05)
    assert pc.native_bytes == pytest.approx(30_532_122_624 * 2)


def test_unknown_model_returns_none():
    assert count_params("apple/FLiTo") is None
