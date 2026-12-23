"""Summarizers: turn raw items into short, plain-English cards and write digests."""

from __future__ import annotations

from .base import Summarizer
from .heuristic import HeuristicSummarizer


def make_summarizer(
    provider: str, model: str = "", effort: str = "low", focus_areas: tuple[str, ...] = ("vlm",)
) -> Summarizer:
    """``provider`` is "anthropic" or "none". Anthropic falls back to rules if no key or SDK."""
    if provider == "anthropic":
        from .anthropic_llm import AnthropicSummarizer, available

        if available():
            s = AnthropicSummarizer(model=model or "claude-opus-5-6", effort=effort)
            s.fallback = HeuristicSummarizer(focus_areas)
            return s
    return HeuristicSummarizer(focus_areas)


__all__ = ["HeuristicSummarizer", "Summarizer", "make_summarizer"]
