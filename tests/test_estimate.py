import pytest
from conftest import hub_config

from radar.gpufit import Settings, analyze, get_gpu, judge, parse_config
from radar.gpufit.estimate import GIB, kv_bytes_per_token


def fp_for(model, total=None, **kw):
    st = {"total": total} if total else None
    return analyze(model, hub_config(model), st, settings=Settings(**kw))


def test_kv_per_token_gqa():
    a = parse_config(hub_config("Qwen/Qwen3-8B"))
    full, _ = kv_bytes_per_token(a)
    assert full == 36 * 2 * 8 * 128 * 2  # 144 KiB per token


def test_kv_per_token_mla():
    a = parse_config(hub_config("deepseek-ai/DeepSeek-V3"))
    full, _ = kv_bytes_per_token(a)
    assert full == 61 * (512 + 64) * 2


def test_sliding_window_caps_cache():
    fp = fp_for("openai/gpt-oss-20b")
    assert fp.kv_per_token_bytes == 12 * 2 * 8 * 64 * 2
    assert fp.kv_window_bytes == 12 * 2 * 8 * 64 * 2 * 128
    # doubling context doubles only the full-attention part
    assert fp.kv_gb(65536) - fp.kv_gb(32768) == pytest.approx(fp.kv_per_token_bytes * 32768 / GIB)


def test_linear_attention_layers_have_no_growing_cache():
    fp = fp_for("Qwen/Qwen3-Next-80B-A3B-Instruct")
    assert fp.kv_per_token_bytes == 12 * 2 * 2 * 256 * 2


def test_8bit_cache_halves_kv():
    a = fp_for("Qwen/Qwen3-8B")
    b = fp_for("Qwen/Qwen3-8B", kv_bytes=1.0)
    assert b.kv_per_token_bytes == a.kv_per_token_bytes / 2


def test_weights_per_precision():
    fp = fp_for("Qwen/Qwen3-8B", total=8e9)
    assert fp.weights_gb["fp16"] == pytest.approx(8e9 * 2 / GIB)
    assert fp.weights_gb["q4"] == pytest.approx(8e9 * 4.5 / 8 / GIB)


def test_verdicts_on_16gb_card():
    gpu = get_gpu("rtx-5070-ti")
    s = Settings(context=32768, ram_gb=32)
    small = judge(fp_for("Qwen/Qwen3-8B"), gpu, s)
    assert small.verdict == "yes" and small.best == "q8"
    moe = judge(fp_for("Qwen/Qwen3-30B-A3B", 30.53e9), gpu, s)
    assert moe.verdict == "tight" and "still usable" in moe.note
    huge = judge(fp_for("deepseek-ai/DeepSeek-V3", 671e9), gpu, s)
    assert huge.verdict == "no"
    assert judge(None, gpu, s).verdict == "cloud"


def test_bigger_gpu_fits_more():
    s = Settings()
    fp = fp_for("Qwen/Qwen3-30B-A3B", 30.53e9)
    assert judge(fp, get_gpu("rtx-4090"), s).verdict == "yes"
    assert judge(fp, get_gpu("h100-80"), s).best == "fp16"


def test_max_context_respects_model_limit_and_vram():
    s = Settings()
    fp = fp_for("Qwen/Qwen3-8B")
    big = judge(fp, get_gpu("h200"), s)
    assert big.max_context_q4 == 40960  # model's own limit
    small = judge(fp, get_gpu("rtx-3080-10"), s)
    expected = int(((10 - 0.5 - 1.0 - fp.weights_gb["q4"]) * GIB) / fp.kv_per_token_bytes)
    assert small.max_context_q4 == expected


def test_context_clamped_to_model_max():
    s = Settings(context=1_000_000)
    fp = fp_for("Qwen/Qwen3-8B")
    fit = judge(fp, get_gpu("h200"), s)
    assert "40K context" in fit.note


def test_unknown_gpu_message():
    with pytest.raises(KeyError, match="Known GPUs"):
        get_gpu("rtx-9999")


def test_macs_use_part_of_unified_memory_and_never_offload():
    s = Settings()
    fp = fp_for("Qwen/Qwen3-30B-A3B", 30.53e9)
    # needs ~20 GB at 4-bit with a 32K context
    assert judge(fp, get_gpu("mac-24"), s).verdict == "no"  # 0.67 x 24 - 0.5 = 15.6 GB usable, no RAM to spill into
    assert judge(fp, get_gpu("rtx-4060-ti-16"), s).verdict == "tight"  # a PC card can offload instead
    assert judge(fp, get_gpu("mac-32"), s).best == "q4"  # 0.67 x 32 - 0.5 = 20.9 GB usable
    assert judge(fp, get_gpu("mac-64"), s).best == "q8"  # 0.75 x 64 - 0.5 = 47.5 GB usable


def test_catalog_covers_common_consumer_memory_sizes():
    from radar.gpufit import tiers

    names = [t.tier for t in tiers()]
    for t in ["8 GB", "12 GB", "16 GB", "24 GB", "32 GB", "Mac 16 GB", "Mac 64 GB", "Mac 128 GB"]:
        assert t in names
