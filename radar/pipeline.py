"""One run: collect -> GPU-fit -> summarize -> merge -> digests -> write ``news.json``."""

from __future__ import annotations

import logging
from datetime import UTC, date, datetime, timedelta
from zoneinfo import ZoneInfo

from . import store
from .config import Config
from .http import Fetcher
from .llm import Summarizer
from .models import Item
from .sources import arxiv, feeds, hf_models, hf_papers

log = logging.getLogger(__name__)
WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]


def collect(cfg: Config, fetcher: Fetcher, now: datetime) -> list[Item]:
    items: list[Item] = []
    m = cfg.hf_models
    if m.get("enabled", True):
        items += hf_models.collect(
            fetcher,
            limit=int(m.get("limit", 40)),
            new_days=int(m.get("new_days", 14)),
            min_likes=int(m.get("min_likes", 50)),
            include_derivatives=bool(m.get("include_derivatives", False)),
            settings=cfg.fit_settings,
            now=now,
        )
    p = cfg.hf_papers
    if p.get("enabled", True):
        items += hf_papers.collect(fetcher, min_upvotes=int(p.get("min_upvotes", 10)))
    a = cfg.arxiv
    if a.get("enabled") and a.get("query"):
        items += arxiv.collect(fetcher, query=a["query"], max_results=int(a.get("max_results", 25)), now=now)
    if cfg.feeds_enabled and cfg.feeds:
        items += feeds.collect(fetcher, cfg.feeds, now=now)
    return items


def _period(start: date, end: date) -> str:
    if start.month == end.month:
        return f"{start:%b} {start.day} – {end.day}"
    return f"{start:%b} {start.day} – {end:%b} {end.day}"


def update_digests(
    digests: list[dict], items: list[Item], today: date, cfg: Config, summarizer: Summarizer, changed: bool
) -> list[dict]:
    def have(kind: str) -> bool:
        return any(d.get("type") == kind and d.get("date") == today.isoformat() for d in digests)

    out = list(digests)
    if changed or not have("daily"):
        day_items = [i for i in items if (i.seen or i.date) == today.isoformat()]
        d = summarizer.digest(day_items, "daily", f"{today:%b} {today.day}", cfg.focus)
        out = [x for x in out if not (x.get("type") == "daily" and x.get("date") == today.isoformat())]
        out.append({"type": "daily", "date": today.isoformat(), "period": f"{today:%b} {today.day}", **d})
    if WEEKDAYS[today.weekday()] == cfg.weekly_day.lower() and (changed or not have("weekly")):
        start = today - timedelta(days=7)
        week_items = [i for i in items if (i.seen or i.date) > start.isoformat()]
        period = _period(start, today)
        d = summarizer.digest(week_items, "weekly", period, cfg.focus)
        out = [x for x in out if not (x.get("type") == "weekly" and x.get("date") == today.isoformat())]
        out.append({"type": "weekly", "date": today.isoformat(), "period": period, **d})
    daily = sorted((x for x in out if x.get("type") == "daily"), key=lambda x: x["date"], reverse=True)[:14]
    weekly = sorted((x for x in out if x.get("type") == "weekly"), key=lambda x: x["date"], reverse=True)[:8]
    return weekly + daily


def run(
    cfg: Config, fetcher: Fetcher, summarizer: Summarizer, now: datetime | None = None, dry_run: bool = False
) -> dict:
    now = now or datetime.now(UTC)
    today = now.astimezone(ZoneInfo(cfg.timezone)).date()
    doc = store.load(cfg.output)
    existing = [Item.from_json(d) for d in doc["items"]]

    fresh = collect(cfg, fetcher, now)
    items, added = store.merge(existing, fresh)
    log.info("Collected %d, new %d", len(fresh), len(added))
    for it in added:
        it.seen = today.isoformat()
    if added:
        summarizer.summarize(added, cfg.focus)
    settings = cfg.fit_settings
    for it in items:
        store.apply_fit(it, cfg.gpu, settings)
    items = store.prune(items, today, cfg.keep_days, cfg.max_items)
    store.pick_top(items, today)
    digests = update_digests(doc.get("digests", []), items, today, cfg, summarizer, changed=bool(added))
    out = store.build(
        items,
        digests,
        updated=now.astimezone(ZoneInfo(cfg.timezone)).isoformat(timespec="minutes"),
        gpu_id=cfg.gpu,
        settings=settings,
        focus_label=cfg.focus_label,
        summarizer=getattr(summarizer, "name", "rules"),
    )
    if not dry_run:
        store.save(cfg.output, out)
    return {"collected": len(fresh), "added": len(added), "total": len(items), "doc": out}
