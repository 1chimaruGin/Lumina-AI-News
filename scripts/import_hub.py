"""Sync stories from the Claude news hub (its news.json) into the site as curated stories.

Usage: python scripts/import_hub.py HUB_JSON [--days 7] [--skip "title" ...] [--dry-run]

Every hub story from the last --days days that the site doesn't have yet is added, so a missed sync
catches up. A hub story counts as already on the site when:
  - its title matches a site story's title,
  - a site story's title is named in the hub story's source or summary
    (the hub often cites the post the collector found, e.g. "OpenAI post Animating worlds"), or
  - it shares most of its key words with a site story from within two days.
Each decision is kept in data/hub_sync.json, so a story is judged once and never added twice.
The next collector run writes the bullets, model type tags and card art (same image rule and Grok cap).
Hub stories carry no links, so none are added.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from radar import store  # noqa: E402
from radar.models import AREAS, Item  # noqa: E402

OUT = ROOT / "docs" / "news.json"
STATE = ROOT / "data" / "hub_sync.json"
STOP = set(
    [
        "about",
        "after",
        "also",
        "and",
        "are",
        "based",
        "been",
        "but",
        "can",
        "each",
        "first",
        "for",
        "from",
        "has",
        "have",
        "into",
        "its",
        "more",
        "new",
        "not",
        "now",
        "only",
        "open",
        "other",
        "over",
        "says",
        "such",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "through",
        "uses",
        "using",
        "via",
        "was",
        "were",
        "what",
        "when",
        "which",
        "while",
        "will",
        "with",
        "would",
        "your",
        "model",
        "models",
    ]
)


def norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (text or "").lower())


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:60]


def words(*texts: str) -> set[str]:
    return {w for t in texts for w in re.findall(r"[a-z0-9][a-z0-9.\-]{3,}", (t or "").lower()) if w not in STOP}


def near(a: str, b: str, days: int = 2) -> bool:
    try:
        return abs((date.fromisoformat(a) - date.fromisoformat(b)).days) <= days
    except ValueError:
        return False


def spaced(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", (text or "").lower()))


def has(text: str, part: str) -> bool:
    """Whether part appears in text as whole words ("Memor" is not in "memory")."""
    text, part = spaced(text), spaced(part)
    return bool(part) and f" {part} " in f" {text} "


def find_match(h: dict, site: list[dict]) -> str:
    """Id of the site story this hub story duplicates, or ""."""
    title = h.get("title", "")
    key = title.split("(")[0]
    cited = h.get("src", "") + " " + h.get("what", "")
    hw = words(title, h.get("what", ""))
    size = norm(h.get("size", ""))
    for s in site:
        st = s["title"]
        if norm(st) == norm(title):
            return s["id"]
        # A different size means a different release of the same model, such as a smaller copy.
        if size and norm(s.get("size", "")) and norm(s.get("size", "")) != size:
            continue
        if key.strip() and has(st, key):
            return s["id"]
        # A site title inside a longer hub title is the same story only when it came out around the same day;
        # days later it is a follow-up, such as "EverWorld-Omni 1.0, shrunk for 16 GB cards".
        if has(title, st) and near(h.get("date", ""), s.get("date", "")):
            return s["id"]
        if len(norm(st)) >= 12 and has(cited, st):
            return s["id"]
        if near(h.get("date", ""), s.get("date", "")):
            sw = words(s["title"], s.get("what", ""), " ".join(s.get("points", [])))
            shared = hw & sw
            if len(shared) >= 5 and len(shared) / max(1, min(len(hw), len(sw))) >= 0.5:
                return s["id"]
    return ""


def https(url: object) -> str:
    """A source address from the hub, kept only when it is a plain https address."""
    url = url.strip() if isinstance(url, str) else ""
    return url if re.fullmatch(r"https://[^\s\"'<>]+", url) else ""


def links(h: dict) -> tuple[str, list[dict]]:
    """The hub item's main source page and, when it has several, every named source."""
    many = []
    for x in h.get("urls") or []:
        if isinstance(x, dict) and https(x.get("url")):
            many.append({"name": str(x.get("name") or "").strip()[:60], "url": https(x.get("url"))})
    main = https(h.get("url")) or (many[0]["url"] if many else "")
    if not many and main:
        many = [{"name": "", "url": main}]
    return main, [x for x in many if x["name"] or len(many) > 1]


def add_links(hub: list[dict], doc: dict, state: dict) -> int:
    """Copy source links onto stories already on the site that were synced without one."""
    by_id = {i["id"]: i for i in doc["items"]}
    n = 0
    for h in hub:
        mark = state.get("seen", {}).get(norm(h.get("title", "")), "")
        it = by_id.get(mark.split(":", 1)[1]) if mark.startswith(("added:", "dup:")) else None
        if not it or it.get("url"):
            continue
        main, many = links(h)
        if main:
            it["url"] = main
            if many:
                it["urls"] = many
            n += 1
    return n


def sync(hub: list[dict], doc: dict, state: dict, *, since: str, today: str, skip: set[str]) -> list[dict]:
    seen = state.setdefault("seen", {})
    ids = {i["id"] for i in doc["items"]}
    added = []
    for h in hub:
        title = h.get("title", "").strip()
        t = norm(title)
        if not title or h.get("date", "") < since or t in seen:
            continue
        if t in skip:
            seen[t] = "skip"
            continue
        match = find_match(h, doc["items"] + added)
        if match:
            seen[t] = "dup:" + match
            print("same as", match, "|", title)
            continue
        main, many = links(h)
        it = Item(
            id="curated:" + slug(title),
            url=main,
            urls=many,
            kind="post",
            date=h["date"],
            title=title,
            org=h.get("org", ""),
            src=h.get("src", ""),
            area=h.get("area") if h.get("area") in AREAS else "other",
            what=h.get("what", ""),
            hot=bool(h.get("hot")),
            pc=h.get("pc", ""),
            pcnote=h.get("pcnote", "") if h.get("pc") in ("yes", "tight", "no") else "",
            size=h.get("size", ""),
            seen=today,
            by="curated",
        )
        n = 2
        while it.id in ids:
            it.id = f"curated:{slug(title)}-{n}"
            n += 1
        ids.add(it.id)
        seen[t] = "added:" + it.id
        added.append(it.to_json())
        print("add", it.date, it.area, "|", title)
    return added


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("hub")
    ap.add_argument("--days", type=int, default=7)
    ap.add_argument("--skip", action="append", default=[])
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    hub = json.loads(Path(a.hub).read_text())["items"]
    doc = store.load(OUT)
    state = json.loads(STATE.read_text()) if STATE.exists() else {}
    now = datetime.now(ZoneInfo("Asia/Tokyo")).date()
    added = sync(
        hub,
        doc,
        state,
        since=(now - timedelta(days=a.days)).isoformat(),
        today=now.isoformat(),
        skip={norm(s) for s in a.skip},
    )
    linked = add_links(hub, doc, state)
    if not a.dry_run:
        if added:
            doc["items"] = added + doc["items"]
        if added or linked:
            store.save(OUT, doc)
        text = json.dumps(state, indent=1, sort_keys=True) + "\n"
        if not STATE.exists() or STATE.read_text() != text:  # no commit when nothing changed
            STATE.parent.mkdir(exist_ok=True)
            STATE.write_text(text)
    print(f"{len(added)} added, {linked} source links added")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
