"""What kind of model a story is about: LLM, VLM, VLA, Omni, world model, 3D, image, video ...

Hugging Face models are tagged from their own metadata (pipeline tag, repo tags and config), not
from the name. Other stories about a model (lab posts, papers) are tagged by the LLM from the source
text. A model can have several types, e.g. an omni model that is also a VLM.
"""

from __future__ import annotations

TYPES = {
    "llm": "LLM",
    "vlm": "VLM",
    "vla": "VLA",
    "omni": "Omni",
    "world": "World model",
    "3d": "3D",
    "image": "Image gen",
    "video": "Video gen",
    "speech": "Speech",
    "audio": "Audio & music",
    "embedding": "Embedding",
}

PIPELINE = {
    "text-generation": ["llm"],
    "text2text-generation": ["llm"],
    "image-text-to-text": ["vlm"],
    "visual-question-answering": ["vlm"],
    "video-text-to-text": ["vlm"],
    "image-to-text": ["vlm"],
    "document-question-answering": ["vlm"],
    "any-to-any": ["omni"],
    "audio-text-to-text": ["speech", "llm"],
    "robotics": ["vla"],
    "reinforcement-learning": ["vla"],
    "image-to-3d": ["3d"],
    "text-to-3d": ["3d"],
    "text-to-image": ["image"],
    "image-to-image": ["image"],
    "unconditional-image-generation": ["image"],
    "text-to-video": ["video"],
    "image-to-video": ["video"],
    "video-to-video": ["video"],
    "text-to-speech": ["speech"],
    "automatic-speech-recognition": ["speech"],
    "audio-to-audio": ["speech"],
    "text-to-audio": ["audio"],
    "audio-classification": ["audio"],
    "feature-extraction": ["embedding"],
    "sentence-similarity": ["embedding"],
}
TAGS = {
    "vla": "vla",
    "vision-language-action": "vla",
    "robotics": "vla",
    "lerobot": "vla",
    "world-model": "world",
    "world-models": "world",
    "omni": "omni",
    "omni-modal": "omni",
    "3d": "3d",
    "gaussian-splatting": "3d",
    "text-to-speech": "speech",
    "tts": "speech",
    "asr": "speech",
    "music": "audio",
}
ORDER = list(TYPES)

# Extra GPU memory for work that isn't weights or KV cache, in GiB. A rough guide: image and video
# models hold latents and activations for the picture or frames; 3D and world models render views.
WORK_GB = {"image": 1.5, "video": 4.0, "3d": 2.0, "world": 3.0, "vla": 0.5, "speech": 0.5, "audio": 1.0}


def sort_types(types) -> list[str]:
    seen = {t for t in types if t in TYPES}
    return [t for t in ORDER if t in seen]


def from_hf(pipeline_tag: str = "", tags=(), config: dict | None = None) -> list[str]:
    """Types from a Hugging Face model's own metadata."""
    out: list[str] = list(PIPELINE.get(pipeline_tag or "", []))
    for t in tags or ():
        t = str(t).lower()
        if t in TAGS:
            out.append(TAGS[t])
    cfg = config or {}
    has_vision = any(cfg.get(k) is not None for k in ("vision_config", "vision_tower", "mm_vision_tower"))
    has_audio = any(cfg.get(k) is not None for k in ("audio_config", "audio_encoder"))
    if has_vision and ("llm" in out or "omni" in out):
        out = [t for t in out if t != "llm"] + ["vlm"]
    if has_vision and has_audio:
        out.append("omni")
    if "omni" in out and has_vision:
        out.append("vlm")
    if "vla" in out:
        out = [t for t in out if t != "llm"]
    return sort_types(out)


def clean(types) -> list[str]:
    return sort_types(types if isinstance(types, list) else [])


def work_gb(types) -> float:
    """Working memory to add on top of weights for this kind of model (largest one that applies)."""
    return max((WORK_GB.get(t, 0.0) for t in types or ()), default=0.0)


def rough_note(types) -> str:
    kinds = [t for t in sort_types(types) if WORK_GB.get(t, 0) >= 1.0]
    if not kinds:
        return ""
    plain = {"image": "image", "video": "video", "3d": "3D", "world": "world", "audio": "audio"}
    names = " and ".join(plain[k] for k in kinds)
    return (
        f"Rough estimate: {names} models also need working memory for the output, so about "
        f"{work_gb(types):.1f} GB is added. Real use depends on resolution, length and settings."
    )
