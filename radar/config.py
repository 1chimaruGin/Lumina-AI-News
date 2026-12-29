"""Settings from ``config.toml``. Every field has a default, so an empty file works."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from .gpufit import Settings


@dataclass
class Config:
    gpu: str = "rtx-5070-ti"
    ram_gb: float = 32
    context: int = 32_768
    timezone: str = "Asia/Tokyo"
    output: str = "docs/news.json"
    keep_days: int = 30
    max_items: int = 250
    weekly_day: str = "saturday"
    focus: str = "VLM, VLA and world models"
    focus_label: str = "For VLM, VLA and world models"
    focus_areas: tuple[str, ...] = ("vlm",)
    llm_provider: str = "anthropic"  # anthropic | none
    llm_model: str = "claude-opus-5-6"
    llm_effort: str = "low"
    hf_models: dict = field(default_factory=lambda: {"enabled": True, "limit": 40, "new_days": 14, "min_likes": 50})
    hf_papers: dict = field(default_factory=lambda: {"enabled": True, "min_upvotes": 10})
    arxiv: dict = field(default_factory=lambda: {"enabled": False, "query": "", "max_results": 25})
    feeds: list[dict] = field(default_factory=list)
    feeds_enabled: bool = True
    images: bool = True  # real images, only where the licence allows reuse
    images_per_run: int = 80
    grok_usd_per_run: float = 0.6  # spending cap per run for Grok Imagine art (needs GROK_API_KEY)
    art_per_run: int = 0  # generated card art per run (FLUX Schnell on Cloudflare); 0 = off
    points_per_run: int = 200  # stories given bullet points per run (one Claude call per 25)
    burmese: bool = False  # Burmese headline and bullets for new stories
    burmese_model: str = "claude-sonnet-5-6"
    burmese_since: str = ""  # only stories first collected on or after this day (YYYY-MM-DD)
    burmese_per_run: int = 120
    reshape_per_run: int = 16  # older briefings rewritten in the short-block layout per run
    burmese_style: str = ""  # "formal" or "spoken"; empty leaves the register to the model

    @property
    def fit_settings(self) -> Settings:
        return Settings(context=self.context, ram_gb=self.ram_gb)


def load(path: str | Path = "config.toml") -> Config:
    p = Path(path)
    if not p.exists():
        return Config()
    raw = tomllib.loads(p.read_text(encoding="utf-8"))
    c = Config()
    hw = raw.get("hardware", {})
    c.gpu = hw.get("gpu", c.gpu)
    c.ram_gb = float(hw.get("ram_gb", c.ram_gb))
    c.context = int(hw.get("context", c.context))
    site = raw.get("site", {})
    for key in (
        "timezone",
        "output",
        "keep_days",
        "max_items",
        "weekly_day",
        "focus",
        "focus_label",
        "images",
        "images_per_run",
        "art_per_run",
        "grok_usd_per_run",
    ):
        if key in site:
            setattr(c, key, site[key])
    if "focus_areas" in site:
        c.focus_areas = tuple(site["focus_areas"])
    my = raw.get("burmese", {})
    c.burmese = bool(my.get("enabled", c.burmese))
    c.burmese_model = my.get("model", c.burmese_model)
    c.burmese_since = str(my.get("since", c.burmese_since))
    c.burmese_per_run = int(my.get("per_run", c.burmese_per_run))
    c.burmese_style = str(my.get("style", c.burmese_style))
    llm = raw.get("llm", {})
    c.llm_provider = llm.get("provider", c.llm_provider)
    c.llm_model = llm.get("model", c.llm_model)
    c.llm_effort = llm.get("effort", c.llm_effort)
    src = raw.get("sources", {})
    c.hf_models.update(src.get("huggingface_models", {}))
    c.hf_papers.update(src.get("huggingface_papers", {}))
    c.arxiv.update(src.get("arxiv", {}))
    feeds = src.get("feeds", {})
    c.feeds_enabled = feeds.get("enabled", True)
    c.feeds = list(feeds.get("list", []))
    return c
