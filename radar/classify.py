"""Rule-based area tags and "hot" flags. Used on its own when no LLM key is set,
and as the fallback whenever the LLM step fails."""

from __future__ import annotations

import re

from .models import Item

MEDIA_TASKS = {
    "text-to-image",
    "image-to-image",
    "text-to-video",
    "image-to-video",
    "text-to-speech",
    "text-to-audio",
    "audio-to-audio",
    "image-to-3d",
    "text-to-3d",
    "unconditional-image-generation",
}
OMNI_TASKS = {"any-to-any", "audio-text-to-text", "automatic-speech-recognition", "voice-activity-detection"}
LLM_TASKS = {
    "text-generation",
    "image-text-to-text",
    "video-text-to-text",
    "visual-question-answering",
    "text2text-generation",
    "feature-extraction",
    "sentence-similarity",
}

KEYWORDS = [
    (
        "vlm",
        r"\b(vla|vision[- ]language[- ]action|world model|robots?|embodied|driving|autonomous|manipulation|humanoid)\b",
    ),
    ("omni", r"\b(omni|full[- ]duplex|real[- ]time voice|live (voice|video)|speech[- ]to[- ]speech)\b"),
    (
        "media",
        r"\b(text[- ]to[- ](image|video|speech|music|audio|3d)|image generation|video generation|diffusion|tts|gaussian splat)\b",
    ),
    ("agents", r"\b(agent|agentic|coding assistant|computer[- ]use|tool use|mcp)\b"),
    ("frontier", r"\b(gpt[-\u2010\u2011]\d|claude|gemini|grok|frontier model)\b"),
]


def area_for(item: Item) -> str:
    text = f"{item.title} {item.text[:600]}".lower()
    if item.kind == "model":
        task = (item.extra or {}).get("pipeline_tag", "")
        if task in MEDIA_TASKS:
            return "media"
        if task in OMNI_TASKS:
            return "omni"
        if re.search(KEYWORDS[0][1], text):
            return "vlm"
        if task == "robotics":
            return "vlm"
        return "open"
    if item.kind == "paper":
        if re.search(KEYWORDS[0][1], text):
            return "vlm"
        return "research"
    for area, pattern in KEYWORDS:
        if area == "frontier":
            # a blog post only counts as a model launch when it announces one
            if re.match(r"(introducing|announcing|meet)\b", item.title.lower()) and re.search(pattern, text):
                return area
            continue
        if re.search(pattern, text):
            return area
    return "other"


def is_hot(item: Item) -> bool:
    if item.kind == "model":
        return item.score >= 1000
    if item.kind == "paper":
        return item.score >= 40
    return False
