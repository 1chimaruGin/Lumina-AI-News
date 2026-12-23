"""Read, merge and write ``news.json``, the one file the page reads."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict
from datetime import date, timedelta
from pathlib import Path

from . import modeltypes
from .gpufit import CATALOG, Footprint, Settings, get_gpu, judge
from .gpufit.estimate import BITS
from .models import Item


def load(path: str | Path) -> dict:
    p = Path(path)
    if not p.exists():
        return {"items": [], "digests": []}
    doc = json.loads(p.read_text(encoding="utf-8"))
    doc.setdefault("items", [])
    doc.setdefault("digests", [])
    return doc


def save(path: str | Path, doc: dict) -> None:
    """Write atomically so a crashed run never leaves a half-written file for the page."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=p.parent, suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False, indent=1)
        f.write("\n")
    os.replace(tmp, p)


def footprint_from_json(d: dict) -> Footprint:
    known = set(Footprint.__dataclass_fields__)
    return Footprint(**{k: v for k, v in d.items() if k in known})


def _set_work(item: Item) -> None:
    """Add working memory for image, video, 3D and other non-text models, and say it is rough."""
    wg = modeltypes.work_gb(item.types)
    item.fit["work_gb"] = wg
    notes = [n for n in item.fit.get("notes", []) if not n.startswith("Rough estimate:")]
    note = modeltypes.rough_note(item.types)
    if note:
        notes.append(note)
        item.fit["exact"] = False
    item.fit["notes"] = notes


def apply_fit(item: Item, gpu_id: str, settings: Settings) -> None:
    """Set ``pc`` and ``pcnote`` on an item for the configured GPU."""
    if item.fit:
        _set_work(item)
        fit = judge(footprint_from_json(item.fit), get_gpu(gpu_id), settings)
        item.pc, item.pcnote = fit.verdict, fit.note
    elif item.area == "frontier" and not item.pc:
        item.pc = "cloud"


def merge(existing: list[Item], new: list[Item]) -> tuple[list[Item], list[Item]]:
    """Return ``(all items, items that were really new)``. Existing ids are never re-added."""
    seen = {i.id for i in existing}
    added = []
    for it in new:
        if it.id not in seen:
            seen.add(it.id)
            added.append(it)
    return existing + added, added


def refresh_rule_written(items: list[Item], fresh: list[Item]) -> list[Item]:
    """Items whose summary came from the rules and whose source text was fetched again this run.

    Their text is put back (it is never stored) and the rule-written fields are cleared, so the LLM
    writes them from scratch. Curated and LLM-written items are left alone.
    """
    texts = {f.id: f.text for f in fresh if f.text}
    out = []
    for it in items:
        if it.by in ("claude", "curated") or it.id.startswith("curated:"):
            continue
        text = texts.get(it.id) or ("" if it.what else it.title)  # a post with no summary gets one from its title
        if not text:
            continue
        it.text, it.what, it.body, it.why, it.by = text, "", "", "", ""
        out.append(it)
    return out


def prune(items: list[Item], today: date, keep_days: int, max_items: int) -> list[Item]:
    cutoff = (today - timedelta(days=keep_days)).isoformat()
    kept = [i for i in items if i.date >= cutoff]
    kept.sort(key=lambda i: (i.date, i.hot, i.score), reverse=True)
    return kept[:max_items]


def pick_top(items: list[Item], today: date) -> None:
    """Exactly one headline card: the most popular hot item of the last three days."""
    recent = (today - timedelta(days=3)).isoformat()
    candidates = [i for i in items if (i.seen or i.date) >= recent and i.hot and i.score > 0 and len(i.what) >= 60]
    if not candidates:
        return  # keep whatever headline is already set
    best = max(candidates, key=lambda i: i.score)
    for i in items:
        i.top = i is best


def build(
    items: list[Item],
    digests: list[dict],
    *,
    updated: str,
    gpu_id: str,
    settings: Settings,
    focus_label: str,
    summarizer: str,
) -> dict:
    return {
        "updated": updated,
        "generator": {"name": "lumina-ai-news", "summarizer": summarizer},
        "hardware": {"gpu": gpu_id, "ram_gb": settings.ram_gb, "context": settings.context},
        "fit_settings": {k: v for k, v in asdict(settings).items() if k not in ("context", "ram_gb")} | {"bits": BITS},
        "gpus": [
            {"id": g.id, "name": g.name, "vram_gb": g.vram_gb, "kind": g.kind, "gpu_share": g.gpu_share, "tier": g.tier}
            for g in CATALOG
        ],
        "focus_label": focus_label,
        "digests": digests,
        "items": [i.to_json() for i in items],
    }
