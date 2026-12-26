"""Reuse earlier Grok card art for stories that have no picture.

Grok Image 2.0 made a few hundred illustrations before its credit ran out. Copies live in
docs/art/library/ with a small index (library.json) that records each picture's area, model
types and the title it was made for. When a story has neither a real image nor its own art
(for example because the free FLUX allowance is used up), it borrows the library picture whose
topic fits best. Borrowed art is marked ``art_by="reuse"`` so that a later run can still give
the story its own picture when an image maker is available again.
"""

from __future__ import annotations

import json
import logging
import re
import shutil
from pathlib import Path

from .models import Item

log = logging.getLogger(__name__)

LIBRARY = "art/library"
STOP = {
    "with",
    "from",
    "that",
    "this",
    "into",
    "over",
    "about",
    "their",
    "your",
    "they",
    "than",
    "after",
    "more",
    "model",
    "models",
    "open",
    "says",
    "will",
    "have",
    "adds",
    "makes",
    "news",
}


def words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z][a-z0-9]+", text.lower()) if len(w) > 3 and w not in STOP}


def load(docs: Path) -> list[dict]:
    idx = docs / LIBRARY / "library.json"
    if not idx.is_file():
        return []
    entries = json.loads(idx.read_text())
    return [e for e in entries if (docs / e["file"]).is_file()]


def save(docs: Path, entries: list[dict]) -> None:
    folder = docs / LIBRARY
    folder.mkdir(parents=True, exist_ok=True)
    entries = sorted(entries, key=lambda e: e["file"])
    (folder / "library.json").write_text(json.dumps(entries, indent=1, ensure_ascii=False) + "\n")


def keep_grok_art(docs: Path, items: list[Item]) -> int:
    """Copy each story's Grok art into the library, so it outlives the story."""
    entries = load(docs)
    have = {Path(e["file"]).name for e in entries}
    added = 0
    for it in items:
        if it.art_by != "grok" or not it.art or not (docs / it.art).is_file():
            continue
        name = Path(it.art).name
        if name in have:
            continue
        dest = docs / LIBRARY / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(docs / it.art, dest)
        entries.append({"file": f"{LIBRARY}/{name}", "area": it.area, "types": list(it.types), "title": it.title})
        have.add(name)
        added += 1
    if added:
        save(docs, entries)
    return added


def score(entry: dict, it: Item, uses: int) -> float:
    s = 3.0 if entry.get("area") == it.area else 0.0
    s += 2.0 * len(set(entry.get("types") or []) & set(it.types))
    s += 1.0 * len(words(entry.get("title", "")) & words(f"{it.title} {it.what}"))
    return s - 4.0 * uses


def fill(docs: Path, items: list[Item], today: str = "") -> int:
    """Give every story without a picture the best-fitting library picture. Returns the count."""
    entries = load(docs)
    if not entries:
        return 0
    uses = {e["file"]: 0 for e in entries}
    by_name = {Path(e["file"]).name: e["file"] for e in entries}
    for it in items:  # a picture already on the page, as its own story's art or borrowed, counts as used
        if it.art and Path(it.art).name in by_name:
            uses[by_name[Path(it.art).name]] += 1
    filled = 0
    todo = [i for i in items if not i.image and not i.art]
    todo.sort(key=lambda i: (i.hot, i.date), reverse=True)
    for it in todo:
        best = max(entries, key=lambda e: (score(e, it, uses[e["file"]]), -uses[e["file"]], e["file"]))
        it.art, it.art_by = best["file"], "reuse"
        it.extra["art_ok"] = today or "yes"
        it.extra.pop("art_failed", None)
        it.extra.pop("art_failed_by", None)
        uses[best["file"]] += 1
        filled += 1
    if filled:
        log.info("Card art: reused earlier Grok pictures for %d stories", filled)
    return filled
