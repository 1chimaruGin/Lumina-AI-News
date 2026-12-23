"""Daily papers picked by the Hugging Face community."""

from __future__ import annotations

import logging
from datetime import UTC, datetime

from ..http import Fetcher, HttpError
from ..models import Item
from ..textutil import clean, parse_date

log = logging.getLogger(__name__)
URL = "https://huggingface.co/api/daily_papers?limit={limit}"


def collect(
    fetcher: Fetcher, *, limit: int = 50, min_upvotes: int = 10, days: list[str] | None = None, per_day: int = 6
) -> list[Item]:
    """Today's list, or with ``days`` (YYYY-MM-DD) the top ``per_day`` papers of each of those days."""
    if not days:
        return _collect_url(fetcher, URL.format(limit=limit), min_upvotes)
    out: list[Item] = []
    for day in days:
        got = _collect_url(fetcher, URL.format(limit=limit) + f"&date={day}", min_upvotes)
        out += sorted(got, key=lambda i: i.score, reverse=True)[:per_day]
    return out


def _collect_url(fetcher: Fetcher, url: str, min_upvotes: int) -> list[Item]:
    try:
        rows = fetcher.json(url)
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


def fetch_text(fetcher: Fetcher, paper_id: str) -> str:
    """The abstract (or the Hub's short summary) of one paper, for rewriting an old summary."""
    try:
        p = fetcher.json(f"https://huggingface.co/api/papers/{paper_id}")
    except (HttpError, ValueError) as e:
        log.warning("Paper %s failed: %s", paper_id, e)
        return ""
    return clean((p or {}).get("ai_summary") or (p or {}).get("summary") or "", 1500)
