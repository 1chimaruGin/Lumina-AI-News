"""The one record type that flows through the pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

AREAS = {
    "frontier": "Frontier models",
    "open": "Open-weight models",
    "omni": "Omni and live models",
    "vlm": "VLM, VLA and world models",
    "media": "Image, video and voice",
    "agents": "Agents and coding",
    "research": "Research",
    "other": "Other news",
}


@dataclass
class Item:
    id: str  # stable key, e.g. "hf:Qwen/Qwen3-8B", "paper:2612.35593", "feed:ab12cd34ef56"
    kind: str  # model | paper | post
    date: str  # YYYY-MM-DD the thing was released or published
    title: str
    url: str = ""  # main source page (https only)
    urls: list[dict[str, str]] = field(default_factory=list)  # [{name, url}] when a story has more than one source
    org: str = ""
    src: str = ""  # human-readable source name
    text: str = ""  # raw description given to the summarizer; not published
    area: str = "other"
    what: str = ""  # one or two sentences: the card summary
    body: str = ""  # a few short paragraphs for the story page, separated by blank lines
    why: str = ""  # one sentence: why it matters
    points: list[str] = field(default_factory=list)
    types: list[str] = field(
        default_factory=list
    )  # model types: llm, vlm, vla, omni, world, 3d, ...  # 3-4 short bullets for the story page
    size: str = ""
    license: str = ""
    score: float = 0.0  # popularity signal from the source (likes, upvotes)
    hot: bool = False
    top: bool = False
    fit: dict[str, Any] | None = None  # Footprint.to_json() for open-weight models
    pc: str = ""  # verdict for the configured GPU: yes | tight | no | cloud
    pcnote: str = ""
    seen: str = ""  # YYYY-MM-DD the radar first collected it (digests use this)
    by: str = ""  # who wrote the summary: claude | rules | curated
    image: dict[str, str] | None = None  # {url, credit, license, source}, only where reuse is allowed
    art: str = ""  # path of generated card art under docs/, e.g. "art/ab12.webp"
    art_by: str = ""  # which model made the art: grok | flux
    my: dict[str, Any] | None = None  # Burmese headline and bullets: {title, points, by}
    extra: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("text", None)
        return {
            k: v for k, v in d.items() if v not in ("", None, {}, [], False) or k in ("id", "date", "title", "area")
        }

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> Item:
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in d.items() if k in known})
