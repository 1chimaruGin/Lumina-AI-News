"""arXiv search via the public Atom API."""

from __future__ import annotations

import logging
import xml.etree.ElementTree as ET
from datetime import UTC, datetime, timedelta
from urllib.parse import quote

from ..http import Fetcher, HttpError
from ..models import Item
from ..textutil import clean, parse_date

log = logging.getLogger(__name__)
NS = {"a": "http://www.w3.org/2005/Atom"}
URL = "https://export.arxiv.org/api/query?search_query={q}&sortBy=submittedDate&sortOrder=descending&max_results={n}"


def collect(
    fetcher: Fetcher, *, query: str, max_results: int = 25, new_days: int = 3, now: datetime | None = None
) -> list[Item]:
    now = now or datetime.now(UTC)
    try:
        xml = fetcher.text(URL.format(q=quote(query), n=max_results))
        root = ET.fromstring(xml)
    except (HttpError, ET.ParseError) as e:
        log.warning("arXiv failed: %s", e)
        return []
    items = []
    for e in root.findall("a:entry", NS):
        link = (e.findtext("a:id", "", NS) or "").strip()
        when = parse_date(e.findtext("a:published", "", NS) or "")
        if not link or (when and when < now - timedelta(days=new_days)):
            continue
        arxiv_id = link.rsplit("/abs/", 1)[-1]
        authors = [clean(a.findtext("a:name", "", NS), 80) for a in e.findall("a:author", NS)]
        items.append(
            Item(
                id=f"arxiv:{arxiv_id.split('v')[0]}",
                kind="paper",
                date=(when or now).date().isoformat(),
                title=clean(e.findtext("a:title", "", NS), 200),
                url=link,
                org=(authors[0] + " et al.") if len(authors) > 1 else (authors[0] if authors else ""),
                src="arXiv",
                text=clean(e.findtext("a:summary", "", NS), 1500),
                area="research",
            )
        )
    log.info("arXiv: %d", len(items))
    return items
