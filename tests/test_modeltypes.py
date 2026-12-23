"""Model type tags come from each model's own metadata; non-text models get a rough working-memory add."""

from radar import modeltypes, store
from radar.gpufit import Settings, analyze, get_gpu, judge
from radar.models import Item
from radar.sources.hf_models import weight_bytes


def test_types_from_hugging_face_metadata():
    assert modeltypes.from_hf("text-generation") == ["llm"]
    assert modeltypes.from_hf("image-text-to-text") == ["vlm"]
    assert modeltypes.from_hf("text-generation", config={"vision_config": {}}) == ["vlm"]
    assert modeltypes.from_hf("any-to-any", config={"vision_config": {}, "audio_config": {}}) == ["vlm", "omni"]
    assert modeltypes.from_hf("robotics", ["lerobot"]) == ["vla"]
    assert modeltypes.from_hf("image-to-video", ["world-model"]) == ["world", "video"]
    assert modeltypes.from_hf("image-to-3d") == ["3d"]
    assert modeltypes.from_hf("text-to-speech") == ["speech"]
    assert modeltypes.from_hf("") == []


def test_weight_bytes_takes_one_copy_of_the_weights():
    files = [
        {"type": "file", "path": "transformer/diffusion_pytorch_model.safetensors", "lfs": {"size": 8e9}},
        {"type": "file", "path": "transformer/diffusion_pytorch_model.fp16.safetensors", "lfs": {"size": 4e9}},
        {"type": "file", "path": "vae/diffusion_pytorch_model.safetensors", "lfs": {"size": 0.3e9}},
        {"type": "file", "path": "vae/diffusion_pytorch_model.bin", "lfs": {"size": 0.3e9}},
        {"type": "file", "path": "optimizer.safetensors", "lfs": {"size": 9e9}},
        {"type": "file", "path": "README.md", "size": 2000},
        {"type": "directory", "path": "vae"},
    ]
    assert weight_bytes(files) == 4.3e9


def test_weight_bytes_skips_quantized_copies_and_alternative_checkpoints():
    single = [
        {"path": "Model_bf16.safetensors", "lfs": {"size": 66e9}},
        {"path": "Model_int8.safetensors", "lfs": {"size": 34e9}},
        {"path": "Model_pruned_int8.safetensors", "lfs": {"size": 21e9}},
    ]
    assert weight_bytes(single) == 66e9
    parts = [
        {"path": "dit/weights.safetensors", "lfs": {"size": 5.9e9}},
        {"path": "lm/model.safetensors", "lfs": {"size": 3.9e9}},
        {"path": "lm-int4/model.safetensors", "lfs": {"size": 1.9e9}},
        {"path": "lm-mlx-8bit/model.safetensors", "lfs": {"size": 2.1e9}},
        {"path": "lm-fp8/model.safetensors", "lfs": {"size": 2.5e9}},
    ]
    assert round(weight_bytes(parts) / 1e9, 1) == 9.8
    ckpts = [
        {"path": "a_1step.ckpt", "lfs": {"size": 4.0e9}},
        {"path": "a_4step.ckpt", "lfs": {"size": 3.6e9}},
        {"path": "a_teacher.ckpt", "lfs": {"size": 7.0e9}},
        {"path": "a_stage1.ckpt", "lfs": {"size": 8.6e9}},
    ]
    assert weight_bytes(ckpts) == 4.0e9
    shards = [{"path": f"model-0000{k}-of-00003.safetensors", "lfs": {"size": 5e9}} for k in (1, 2, 3)]
    assert weight_bytes(shards) == 15e9


def test_video_model_gets_working_memory_and_a_rough_note():
    fp = analyze("acme/video-gen", None, {"total": 5e9})
    item = Item(id="hf:acme/video-gen", kind="model", date="", title="V", types=["video"], fit=fp.to_json())
    gpu, s = get_gpu("rtx-5070-ti"), Settings()
    before = judge(fp, gpu, s).need_gb
    store.apply_fit(item, "rtx-5070-ti", s)
    assert item.fit["work_gb"] == 4.0 and item.fit["exact"] is False
    assert any(n.startswith("Rough estimate:") for n in item.fit["notes"])
    after = judge(store.footprint_from_json(item.fit), gpu, s).need_gb
    assert round(after - before, 2) == 4.0
    store.apply_fit(item, "rtx-5070-ti", s)  # no duplicate note
    assert sum(n.startswith("Rough estimate:") for n in item.fit["notes"]) == 1


def test_text_models_get_no_extra():
    fp = analyze("acme/llm-8b", None, {"total": 8e9})
    item = Item(id="hf:acme/llm-8b", kind="model", date="", title="L", types=["llm"], fit=fp.to_json())
    store.apply_fit(item, "rtx-5070-ti", Settings())
    assert item.fit["work_gb"] == 0 and not any("Rough" in n for n in item.fit["notes"])
