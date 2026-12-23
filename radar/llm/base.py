from __future__ import annotations

from typing import Protocol

from ..models import Item


class Summarizer(Protocol):
    name: str

    def summarize(self, items: list[Item], focus: str) -> None:
        """Fill ``area``, ``what`` and ``hot`` (and tidy ``title``) on each item, in place."""

    def digest(self, items: list[Item], kind: str, period: str, focus: str) -> dict:
        """Return ``{"lead", "trend", "focus"}`` for a daily or weekly summary."""
