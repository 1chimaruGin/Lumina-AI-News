"""One run: collect -> GPU-fit -> summarize -> merge -> digests -> write ``news.json``."""

from __future__ import annotations

import logging
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from . import art, briefrefs, images, modeltypes, reuse, share, store
from .config import Config
from .http import Fetcher
from .llm import Summarizer
from .models import Item
from .sources import arxiv, feeds, hf_models, hf_papers

log = logging.getLogger(__name__)
WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]


def collect(cfg: Config, fetcher: Fetcher, now: datetime, backfill_days: int = 0) -> list[Item]:
    """Gather fresh items. ``backfill_days`` widens every source's look-back window to that many days."""
    items: list[Item] = []
    window = max(3, backfill_days)
    m = cfg.hf_models
    if m.get("enabled", True):
        items += hf_models.collect(
            fetcher,
            limit=int(m.get("limit", 40)),
            new_days=max(int(m.get("new_days", 14)), backfill_days),
            min_likes=int(m.get("min_likes", 50)),
            include_derivatives=bool(m.get("include_derivatives", False)),
            settings=cfg.fit_settings,
            now=now,
        )
    p = cfg.hf_papers
    if p.get("enabled", True):
        days = None
        if backfill_days:
            days = [(now - timedelta(days=n)).date().isoformat() for n in range(backfill_days, -1, -1)]
        items += hf_papers.collect(fetcher, min_upvotes=int(p.get("min_upvotes", 10)), days=days)
    a = cfg.arxiv
    if a.get("enabled") and a.get("query"):
        items += arxiv.collect(
            fetcher, query=a["query"], max_results=int(a.get("max_results", 25)), new_days=window, now=now
        )
    if cfg.feeds_enabled and cfg.feeds:
        items += feeds.collect(fetcher, cfg.feeds, new_days=window, now=now)
    return items


def _period(start: date, end: date) -> str:
    if start.month == end.month:
        return f"{start:%b} {start.day} – {end.day}"
    return f"{start:%b} {start.day} – {end:%b} {end.day}"


def update_digests(
    digests: list[dict],
    items: list[Item],
    today: date,
    cfg: Config,
    summarizer: Summarizer,
    changed: bool,
    backfill_days: int = 0,
) -> list[dict]:
    out = list(digests)

    def have(kind: str) -> bool:
        return any(d.get("type") == kind and d.get("date") == today.isoformat() for d in out)

    by = getattr(summarizer, "name", "rules")
    for n in range(
        backfill_days, -1 if backfill_days else 0, -1
    ):  # rewrite this week's briefings from the backfilled items
        day = today - timedelta(days=n)
        day_items = [i for i in items if (i.seen or i.date) == day.isoformat()]
        if not day_items:
            continue
        period = f"{day:%b} {day.day}"
        d = summarizer.digest(day_items, "daily", period, cfg.focus)
        out = [x for x in out if not (x.get("type") == "daily" and x.get("date") == day.isoformat())]
        out.append({"type": "daily", "date": day.isoformat(), "period": period, "by": by, **d})
    if backfill_days:  # and this week's briefing, so the front page has one written from the full week
        start = today - timedelta(days=7)
        week_items = [i for i in items if (i.seen or i.date) > start.isoformat()]
        period = _period(start, today)
        d = summarizer.digest(week_items, "weekly", period, cfg.focus)
        out = [x for x in out if not (x.get("type") == "weekly" and x.get("date") > start.isoformat())]
        out.append({"type": "weekly", "date": today.isoformat(), "period": period, "by": by, **d})
    if (changed and not backfill_days) or not have("daily"):
        day_items = [i for i in items if (i.seen or i.date) == today.isoformat()]
        d = summarizer.digest(day_items, "daily", f"{today:%b} {today.day}", cfg.focus)
        out = [x for x in out if not (x.get("type") == "daily" and x.get("date") == today.isoformat())]
        out.append({"type": "daily", "date": today.isoformat(), "period": f"{today:%b} {today.day}", "by": by, **d})
    if WEEKDAYS[today.weekday()] == cfg.weekly_day.lower() and ((changed and not backfill_days) or not have("weekly")):
        start = today - timedelta(days=7)
        week_items = [i for i in items if (i.seen or i.date) > start.isoformat()]
        period = _period(start, today)
        d = summarizer.digest(week_items, "weekly", period, cfg.focus)
        out = [x for x in out if not (x.get("type") == "weekly" and x.get("date") == today.isoformat())]
        out.append({"type": "weekly", "date": today.isoformat(), "period": period, "by": by, **d})
    daily = sorted((x for x in out if x.get("type") == "daily"), key=lambda x: x["date"], reverse=True)[:14]
    weekly = sorted((x for x in out if x.get("type") == "weekly"), key=lambda x: x["date"], reverse=True)[:8]
    return weekly + daily


def _reshape_old(digests: list[dict], items: list[Item], docs: Path, summarizer: Summarizer, cfg: Config) -> None:
    """Rewrite briefings written before the short-block layout, newest first, from their own text and
    stories. One that can't be rewritten is marked so it isn't paid for again."""
    if not hasattr(summarizer, "shape"):
        return
    todo = [d for d in digests if d.get("lead") and not d.get("blocks") and not d.get("shape_fail")]
    if not todo:
        return
    todo.sort(key=lambda d: (d.get("date", ""), d.get("type") == "weekly"), reverse=True)
    pool = {i.id: i.to_json() for i in items}
    for s in briefrefs.archive(docs):
        pool.setdefault(s["id"], s)
    model = cfg.burmese_model
    cost0 = summarizer.cost(model)
    done = 0
    for d in todo[: cfg.reshape_per_run]:
        lo, hi = briefrefs._window(d)
        first = [pool[r["id"]] for r in d.get("refs") or [] if r.get("id") in pool]
        more = [s for s in pool.values() if lo <= (s.get("seen") or s.get("date") or "") <= hi and s.get("hot")]
        stories = list({s["id"]: s for s in first + more}.values())[:40]
        kind = d.get("type", "daily")
        out = summarizer.shape(
            stories, kind, f"{kind.title()} briefing for {d.get('period', '')}.", cfg.focus, d, model
        )
        if not out:
            d["shape_fail"] = True
            continue
        ids = out.pop("ids", [])
        d.update(out)
        d["refs"] = [briefrefs.ref(pool[i]) for i in ids if i in pool] or d.get("refs", [])
        done += 1
    log.info(
        "Briefing layout: %d of %d older briefings rewritten with %s ($%.3f)",
        done,
        len(todo),
        model,
        summarizer.cost(model) - cost0,
    )


def _burmese_briefings(digests: list[dict], summarizer: Summarizer, cfg: Config, dry_run: bool) -> None:
    """Burmese for each briefing, made again whenever its English changes. A Burmese copy that no longer
    matches its English is removed first, so the site never shows an old translation beside new English."""
    from .llm.anthropic_llm import brief_src

    for d in digests:
        my = d.get("my")
        if my and my.get("src") != brief_src(d):
            del d["my"]
    if dry_run or not hasattr(summarizer, "translate_briefings_my"):
        return
    todo = [d for d in digests if d.get("lead") and not d.get("my") and d.get("my_fail") != brief_src(d)]
    if not todo:
        return
    before = list(summarizer.usage.get(cfg.burmese_model, [0, 0]))
    cost0 = summarizer.cost(cfg.burmese_model)
    n = summarizer.translate_briefings_my(todo, cfg.burmese_model, cfg.burmese_style)
    for d in todo:
        if not d.get("my"):
            d["my_fail"] = brief_src(d)  # don't pay again for the same English; a rewrite tries again
    tin, tout = summarizer.usage.get(cfg.burmese_model, [0, 0])
    log.info(
        "Burmese briefings: %d of %d translated with %s (%d input, %d output tokens, $%.3f)",
        n,
        len(todo),
        cfg.burmese_model,
        tin - before[0],
        tout - before[1],
        summarizer.cost(cfg.burmese_model) - cost0,
    )


def _drop_unused_art(docs: Path, items: list[Item]) -> None:
    """Delete card art for stories that fell off the site, so the repo doesn't grow forever."""
    keep = {i.art for i in items if i.art}
    folder = docs / "art"
    if not folder.is_dir():
        return
    for f in folder.iterdir():
        if f.is_file() and f"art/{f.name}" not in keep:
            f.unlink()


def run(
    cfg: Config,
    fetcher: Fetcher,
    summarizer: Summarizer,
    now: datetime | None = None,
    dry_run: bool = False,
    backfill_days: int = 0,
    art_limit: int | None = None,
    art_redo: bool = False,
    grok_usd: float | None = None,
) -> dict:
    """``backfill_days``: look back that far, date new finds by their own release day, and rewrite
    rule-written summaries with the LLM where the source still has the text."""
    now = now or datetime.now(UTC)
    today = now.astimezone(ZoneInfo(cfg.timezone)).date()
    doc = store.load(cfg.output)
    existing = [Item.from_json(d) for d in doc["items"]]

    fresh = collect(cfg, fetcher, now, backfill_days)
    items, added = store.merge(existing, fresh)
    log.info("Collected %d, new %d", len(fresh), len(added))
    earliest = (today - timedelta(days=backfill_days)).isoformat()
    for it in added:
        it.seen = min(today.isoformat(), max(it.date, earliest)) if backfill_days else today.isoformat()
    # The site keeps the newest ``max_items``. A story dated before that line would be summarized,
    # translated and given a picture, then dropped at the end of the run and collected again next run.
    keep = {i.id for i in store.prune(items, today, cfg.keep_days, cfg.max_items)}
    late = [i for i in added if i.id not in keep]
    if late:
        dates = sorted(i.date for i in late)
        log.info(
            "Left out %d new stories dated %s to %s: older than the newest %d on the site",
            len(late),
            dates[0],
            dates[-1],
            cfg.max_items,
        )
        gone = {i.id for i in late}
        items = [i for i in items if i.id not in gone]
        added = [i for i in added if i.id not in gone]
    redo: list[Item] = []
    if backfill_days and getattr(summarizer, "name", "") == "claude":
        extra = [
            Item(id=i.id, kind=i.kind, date=i.date, title=i.title, text=hf_papers.fetch_text(fetcher, i.id[6:]))
            for i in items
            if i.kind == "paper"
            and i.id.startswith("paper:")
            and i.by not in ("claude", "curated")
            and not any(f.id == i.id for f in fresh)
            and i.date >= earliest
        ]
        redo = store.refresh_rule_written(items, fresh + extra)
        log.info("Rewriting %d rule-written summaries", len(redo))
    if added or redo:
        summarizer.summarize(added + redo, cfg.focus)
    for it in items:  # Hugging Face models: type and size from their own metadata
        if it.kind == "model" and it.id.startswith("hf:"):
            if not it.types:
                it.types = modeltypes.from_hf(it.extra.get("pipeline_tag", ""), it.extra.get("tags", []))
            by_files = bool(it.fit) and it.fit.get("param_source") == "file size"
            stale = by_files and it.extra.get("fit_v") != 2  # sizes before variants were de-duplicated
            if (not it.fit and "fit_checked" not in it.extra or stale) and not dry_run:
                if stale:
                    it.fit = None
                hf_models.fill_fit(fetcher, it, cfg.fit_settings)
                it.extra["fit_checked"] = today.isoformat()
                it.extra["fit_v"] = 2
    if hasattr(summarizer, "classify_types"):
        todo = [i for i in items if not i.types and "types_checked" not in i.extra and i.kind != "model"]
        if todo:
            log.info("Model types: %d stories tagged", summarizer.classify_types(todo[:200]))
    if hasattr(summarizer, "condense"):
        todo = [i for i in items if not i.points and (i.what or i.body)]
        if todo:
            log.info("Bullet points: %d written", summarizer.condense(todo[: cfg.points_per_run]))
    if cfg.burmese and hasattr(summarizer, "translate_my") and not dry_run:
        since = cfg.burmese_since or today.isoformat()
        todo = [
            i for i in items if not i.my and i.points and (i.seen or i.date) >= since and i.extra.get("my_tries", 0) < 2
        ][: cfg.burmese_per_run]
        if todo:
            for i in todo:
                i.extra["my_tries"] = i.extra.get("my_tries", 0) + 1
            n = summarizer.translate_my(todo, cfg.burmese_model, cfg.burmese_style)
            tin, tout = summarizer.usage.get(cfg.burmese_model, [0, 0])
            log.info(
                "Burmese: %d of %d translated with %s (%d input, %d output tokens, $%.3f)",
                n,
                len(todo),
                cfg.burmese_model,
                tin,
                tout,
                summarizer.cost(cfg.burmese_model),
            )
    if cfg.images:
        images.add_images(fetcher, items, today.isoformat(), limit=cfg.images_per_run)
    docs = Path(cfg.output).parent
    if not dry_run:
        n = cfg.art_per_run if art_limit is None else art_limit
        art.generate(
            items,
            docs,
            n,
            checker=getattr(summarizer, "check_art", None),
            today=today.isoformat(),
            neuron_budget=min(8500.0, max(n, 1) * 2 * art.NEURONS_PER_IMAGE),
            grok_usd=cfg.grok_usd_per_run if grok_usd is None else grok_usd,
            redo=art_redo,
        )
        reuse.keep_grok_art(docs, items)
        reuse.fill(docs, items, today.isoformat())
    settings = cfg.fit_settings
    for it in items:
        store.apply_fit(it, cfg.gpu, settings)
    items = store.prune(items, today, cfg.keep_days, cfg.max_items)
    store.pick_top(items, today)
    if not dry_run:
        _drop_unused_art(docs, items)
    digests = update_digests(
        doc.get("digests", []), items, today, cfg, summarizer, changed=bool(added), backfill_days=backfill_days
    )
    try:
        as_json = [i.to_json() for i in items]
        n = briefrefs.add_refs(digests, as_json, docs)
        briefrefs.fill_urls(digests, as_json)
        if n:
            log.info("Briefing sources: %d briefings linked to their stories", n)
    except Exception as e:  # noqa: BLE001 - links are a nice-to-have, never stop the news run
        log.warning("Briefing sources failed: %s", e)
    if not dry_run:
        try:
            _reshape_old(digests, items, docs, summarizer, cfg)
        except Exception as e:  # noqa: BLE001 - the old layout still shows, so never stop the news run
            log.warning("Briefing layout rewrite failed: %s", e)
    if cfg.burmese:
        _burmese_briefings(digests, summarizer, cfg, dry_run)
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
        try:
            n = share.build(docs, out)
            store.save(cfg.output, out)  # again, now with each story's share folder
            log.info("Share pages: %d files written", n)
        except Exception as e:  # noqa: BLE001 - share pages must never stop the news run
            log.warning("Share pages failed: %s", e)
    return {"collected": len(fresh), "added": len(added), "total": len(items), "doc": out}
