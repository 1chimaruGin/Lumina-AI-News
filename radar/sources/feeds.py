"""RSS 2.0 and Atom feeds from lab and company blogs."""

from __future__ import annotations

import hashlib
import logging
import xml.etree.ElementTree as ET
from datetime import UTC, datetime, timedelta

from ..http import Fetcher, HttpError
from ..models import Item
from ..textutil import clean, parse_date

log = logging.getLogger(__name__)
ATOM = "{http://www.w3.org/2005/Atom}"


def _entries(root: ET.Element):
    if root.tag == f"{ATOM}feed":
        for e in root.findall(f"{ATOM}entry"):
            link_el = next((lk for lk in e.findall(f"{ATOM}link") if lk.get("rel", "alternate") == "alternate"), None)
            yield (
                e.findtext(f"{ATOM}title", ""),
                link_el.get("href", "") if link_el is not None else "",
                e.findtext(f"{ATOM}published") or e.findtext(f"{ATOM}updated") or "",
                e.findtext(f"{ATOM}summary") or e.findtext(f"{ATOM}content") or "",
            )
    else:
        for e in root.iter("item"):
            yield (
                e.findtext("title", ""),
                e.findtext("link", ""),
                e.findtext("pubDate", ""),
                e.findtext("description", ""),
            )


def parse(xml: str, name: str, *, new_days: int, now: datetime) -> list[Item]:
    root = ET.fromstring(xml)
    items = []
    for title, link, date, summary in _entries(root):
        link = (link or "").strip()
        when = parse_date(date)
        if not link or not title or (when and when < now - timedelta(days=new_days)):
            continue
        items.append(
            Item(
                id="feed:" + hashlib.sha1(link.encode(), usedforsecurity=False).hexdigest()[:12],
                kind="post",
                date=(when or now).date().isoformat(),
                title=clean(title, 200),
                url=link,
                org=name,
                src=name,
                text=clean(summary, 1500),
            )
        )
    return items


def collect(fetcher: Fetcher, feeds: list[dict], *, new_days: int = 3, now: datetime | None = None) -> list[Item]:
    """Each feed gives at most its `limit` newest posts (default 8), so busy news sites can't crowd out the rest."""
    now = now or datetime.now(UTC)
    out: list[Item] = []
    for f in feeds:
        try:
            got = parse(fetcher.text(f["url"]), f["name"], new_days=new_days, now=now)
            got.sort(key=lambda i: i.date, reverse=True)
            out += got[: int(f.get("limit", 8))]
        except (HttpError, ET.ParseError, KeyError) as e:
            log.warning("Feed %s failed: %s", f.get("name"), e)
    log.info("Feeds: %d", len(out))
    return out
