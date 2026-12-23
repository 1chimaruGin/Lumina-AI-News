"""Daily papers picked by the Hugging Face community."""

from __future__ import annotations

import logging
from datetime import UTC, datetime

from ..http import Fetcher, HttpError
from ..models import Item
from ..textutil import clean, parse_date

log = logging.getLogger(__name__)
URL = "https://huggingface.co/api/daily_papers?limit={limit}"


def collect(fetcher: Fetcher, *, limit: int = 50, min_upvotes: int = 10) -> list[Item]:
    try:
        rows = fetcher.json(URL.format(limit=limit))
    except (HttpError, ValueError) as e:
        log.warning("Daily papers failed: %s", e)
        return []
    items = []
    for row in rows if isinstance(rows, list) else []:
        p = row.get("paper") or row
        pid = p.get("id")
        upvotes = int(p.get("upvotes") or row.get("upvotes") or 0)
        if not pid or upvotes < min_upvotes:
            continue
        when = parse_date(p.get("publishedAt") or row.get("publishedAt") or "") or datetime.now(UTC)
        org = (p.get("organization") or {}).get("fullname") or ""
        items.append(
            Item(
                id=f"paper:{pid}",
                kind="paper",
                date=when.date().isoformat(),
                title=clean(p.get("title") or row.get("title") or "", 200),
                url=f"https://huggingface.co/papers/{pid}",
                org=org,
                src="Hugging Face Papers",
                text=clean(p.get("ai_summary") or p.get("summary") or "", 1500),
                area="research",
                score=upvotes,
            )
        )
    log.info("Daily papers: %d", len(items))
    return items
