"""Add stories from a Claude news hub export (news.json with an "items" list) as curated stories.

Usage: python scripts/import_hub.py HUB_JSON [--since YYYY-MM-DD] [--skip "title" ...] [--dry-run]

A hub story is added only when the site has no story with the same title. The next collector run
writes its bullets, model type tags and card art. Hub stories carry no links, so none are added.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from radar import store  # noqa: E402
from radar.models import AREAS, Item  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "docs" / "news.json"


def norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:60]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("hub")
    ap.add_argument("--since", default="")
    ap.add_argument("--skip", action="append", default=[])
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    hub = json.loads(Path(a.hub).read_text())["items"]
    doc = store.load(OUT)
    have = [norm(i["title"]) for i in doc["items"]]
    ids = {i["id"] for i in doc["items"]}
    skip = {norm(s) for s in a.skip}
    today = datetime.now(ZoneInfo("Asia/Tokyo")).date().isoformat()
    added = []
    for h in hub:
        title = h.get("title", "").strip()
        key = norm(title.split("(")[0])
        if not title or h.get("date", "") < a.since or norm(title) in skip:
            continue
        if any(key and (key in t or t in norm(title)) for t in have):
            continue
        it = Item(
            id="curated:" + slug(title),
            kind="post",
            date=h["date"],
            title=title,
            org=h.get("org", ""),
            src=h.get("src", ""),
            area=h.get("area") if h.get("area") in AREAS else "other",
            what=h.get("what", ""),
            hot=bool(h.get("hot")),
            pc=h.get("pc", ""),
            seen=today,
            by="curated",
        )
        if it.id in ids:
            continue
        ids.add(it.id)
        added.append(it.to_json())
        print("add", it.date, it.area, title)
    if added and not a.dry_run:
        doc["items"] = added + doc["items"]
        store.save(OUT, doc)
    print(f"{len(added)} added")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
