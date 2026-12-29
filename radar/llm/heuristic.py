"""No-API fallback: rules for the area, the first sentence of the card for the summary."""

from __future__ import annotations

from collections import Counter

from ..classify import area_for, is_hot
from ..models import AREAS, Item
from ..textutil import first_sentence, sentences


class HeuristicSummarizer:
    name = "rules"

    def __init__(self, focus_areas: tuple[str, ...] = ("vlm",)):
        self.focus_areas = focus_areas

    def summarize(self, items: list[Item], focus: str) -> None:
        for it in items:
            if it.kind in ("model", "paper") or it.area in ("", "other"):
                it.area = area_for(it)
            if not it.what:
                it.what = first_sentence(it.text) if it.text else ""
            if not it.body and it.text:
                parts = [x for x in sentences(it.text)[:6] if x not in it.what]
                it.body = " ".join(parts[:4])
            it.hot = it.hot or is_hot(it)
            it.by = it.by or "rules"

    def digest(self, items: list[Item], kind: str, period: str, focus: str) -> dict:
        if not items:
            return {"lead": "A quiet stretch: nothing new passed the filters.", "trend": "", "focus": ""}
        ranked = sorted(items, key=lambda i: (i.hot, i.score), reverse=True)
        names = ", ".join(i.title for i in ranked[:3])
        counts = Counter(i.area for i in items)
        busiest = ", ".join(f"{AREAS.get(a, a).lower()} ({n})" for a, n in counts.most_common(3))
        local = [i.title for i in items if i.pc in ("yes", "tight")][:3]
        lead = f"{len(items)} new items. The most talked about: {names}."
        trend = f"Busiest areas: {busiest}."
        if local:
            trend += f" Runs on your GPU: {', '.join(local)}."
        focus_items = [i.title for i in ranked if i.area in self.focus_areas][:3]
        named = (
            ranked[:3]
            + [i for i in items if i.pc in ("yes", "tight")][:3]
            + [i for i in ranked if i.area in self.focus_areas][:3]
        )
        blocks = [
            {
                "id": i.id,
                "area": i.area,
                "head": i.title,
                "text": (i.what.split(". ")[0].rstrip(".") + ".") if i.what else "",
            }
            for i in ranked[:4]
            if i.what
        ]
        return {
            "lead": lead,
            "point": lead,
            "blocks": blocks,
            "trend": trend,
            "focus": (f"Worth a look: {', '.join(focus_items)}." if focus_items else ""),
            "ids": list(dict.fromkeys([b["id"] for b in blocks] + [i.id for i in named])),
        }
