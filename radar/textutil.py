"""Small helpers for cleaning text from model cards, feeds and APIs."""

from __future__ import annotations

import html
import re
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime

_TAG = re.compile(r"<[^>]+>")
_MD_LINK = re.compile(r"!?\[([^\]]*)\]\([^)]*\)")
_WS = re.compile(r"\s+")
_META_LINE = re.compile(r"^\*\*[^*]{1,40}:\*\*")  # "**License:** MIT" style card metadata
_INTRO = re.compile(r"\b(is an?|are an?|introduces?|we (introduce|present|release)|presents?)\b", re.I)


def strip_frontmatter(md: str) -> str:
    if md.startswith("---"):
        end = md.find("\n---", 3)
        if end != -1:
            return md[end + 4 :]
    return md


def clean(text: str, limit: int = 1200) -> str:
    """Turn HTML or Markdown into one plain line of at most ``limit`` characters."""
    t = html.unescape(_TAG.sub(" ", text or ""))
    t = _MD_LINK.sub(r"\1", t)
    t = re.sub(r"[#*_`>|]+", " ", t)
    t = _WS.sub(" ", t).strip()
    return t[:limit].rsplit(" ", 1)[0] + "…" if len(t) > limit else t


def card_summary(md: str, limit: int = 1500) -> str:
    """Pull the readable part of a model card: drop frontmatter, badges, tables and code."""
    body = strip_frontmatter(md)
    body = re.sub(r"```.*?```", " ", body, flags=re.S)
    skip = ("|", "<img", "<a", "<p", "<div", "[![", ">", "#", "<!--", "</")
    lines = []
    for ln in body.splitlines():
        t = ln.strip()
        if not t or t.startswith(skip) or _META_LINE.match(t):
            continue
        lines.append(t if t.endswith((".", "!", "?", ":")) else t + ".")
    return clean("\n".join(lines), limit)


def sentences(text: str) -> list[str]:
    t = clean(text, 3000)
    return [m.group(1).strip() for m in re.finditer(r"(.+?[.!?])(\s|$)", t)] or ([t] if t else [])


def first_sentence(text: str, limit: int = 220) -> str:
    """The first sentence that introduces the thing ("X is a ..."), else the first sentence."""
    t = clean(text, 3000)
    sents = [m.group(1).strip() for m in re.finditer(r"(.+?[.!?])(\s|$)", t)] or [t]
    s = next((x for x in sents[:8] if _INTRO.search(x) and len(x) > 30), sents[0])
    return s if len(s) <= limit else s[:limit].rsplit(" ", 1)[0] + "…"


def parse_date(value: str) -> datetime | None:
    """Parse ISO 8601 or RFC 822 dates into an aware UTC datetime."""
    if not value:
        return None
    v = value.strip()
    try:
        dt = datetime.fromisoformat(v.replace("Z", "+00:00"))
    except ValueError:
        try:
            dt = parsedate_to_datetime(v)
        except (TypeError, ValueError):
            return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def size_label(params_b: float, active_b: float, llm: bool = True) -> str:
    def fmt(x: float) -> str:
        if x >= 100:
            return f"{x:.0f}B"
        if x >= 1:
            return f"{x:.1f}B".replace(".0B", "B")
        return f"{x * 1000:.0f}M"

    if active_b < params_b * 0.9:
        return f"{fmt(params_b)} MoE, {fmt(active_b)} active"
    return f"{fmt(params_b)} dense" if llm else f"{fmt(params_b)} parameters"
