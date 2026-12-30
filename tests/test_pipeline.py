import json
from datetime import UTC, datetime, timedelta

from radar import store
from radar.config import Config
from radar.fixtures import FixtureFetcher
from radar.llm import HeuristicSummarizer
from radar.models import Item
from radar.pipeline import run


class CountingSummarizer(HeuristicSummarizer):
    def __init__(self):
        super().__init__()
        self.seen = []

    def summarize(self, items, focus):
        self.seen += [i.id for i in items]
        super().summarize(items, focus)


def make_cfg(tmp_path):
    c = Config(output=str(tmp_path / "news.json"))
    c.hf_models["new_days"] = 21
    c.arxiv["enabled"] = False
    c.feeds_enabled = False
    return c


def test_end_to_end_writes_page_data(tmp_path, fixtures_dir, now):
    cfg = make_cfg(tmp_path)
    s = CountingSummarizer()
    res = run(cfg, FixtureFetcher(fixtures_dir), s, now=now)
    doc = json.loads((tmp_path / "news.json").read_text())
    assert res["added"] == 8 and len(doc["items"]) == 8
    assert doc["hardware"]["gpu"] == "rtx-5070-ti"
    assert any(g["id"] == "rtx-4090" for g in doc["gpus"])
    by = {i["id"]: i for i in doc["items"]}
    assert by["hf:nvidia/Nemotron-Labs-Cascade-3-30B-A3B"]["pc"] == "tight"
    assert by["hf:deepseek-ai/DeepSeek-V4.1-Flash-1214"]["pc"] == "no"
    assert by["paper:2612.35514"]["area"] == "vlm"  # humanoid robots
    assert all("text" not in i for i in doc["items"])  # raw card text is never published
    assert sum(1 for i in doc["items"] if i.get("top")) == 1
    assert doc["digests"][0]["type"] == "daily"


def test_second_run_adds_nothing_and_does_not_resummarize(tmp_path, fixtures_dir, now):
    cfg = make_cfg(tmp_path)
    run(cfg, FixtureFetcher(fixtures_dir), CountingSummarizer(), now=now)
    s = CountingSummarizer()
    res = run(cfg, FixtureFetcher(fixtures_dir), s, now=now + timedelta(hours=3))
    assert res["added"] == 0 and s.seen == []


def test_gpu_change_rejudges_existing_items(tmp_path, fixtures_dir, now):
    cfg = make_cfg(tmp_path)
    run(cfg, FixtureFetcher(fixtures_dir), HeuristicSummarizer(), now=now)
    cfg.gpu = "rtx-4090"
    run(cfg, FixtureFetcher(fixtures_dir), HeuristicSummarizer(), now=now)
    doc = json.loads((tmp_path / "news.json").read_text())
    nem = next(i for i in doc["items"] if "Cascade" in i["id"])
    assert nem["pc"] == "yes"


def test_weekly_digest_on_configured_day(tmp_path, fixtures_dir):
    cfg = make_cfg(tmp_path)
    saturday = datetime(2026, 12, 26, 12, 0, tzinfo=UTC)  # Sat in Tokyo
    run(cfg, FixtureFetcher(fixtures_dir), HeuristicSummarizer(), now=saturday)
    doc = json.loads((tmp_path / "news.json").read_text())
    weekly = [d for d in doc["digests"] if d["type"] == "weekly"]
    assert weekly and weekly[0]["period"] == "Dec 19 – 26"


def test_prune_drops_old_items():
    today = datetime(2026, 12, 23).date()
    items = [
        Item(id=str(n), kind="post", date=(today - timedelta(days=n)).isoformat(), title=str(n))
        for n in range(0, 60, 10)
    ]
    kept = store.prune(items, today, keep_days=30, max_items=100)
    assert [i.id for i in kept] == ["0", "10", "20", "30"]


def test_legacy_items_keep_their_static_tags(tmp_path, fixtures_dir, now):
    cfg = make_cfg(tmp_path)
    legacy = {
        "items": [
            {
                "id": "legacy:1",
                "kind": "post",
                "date": "2026-12-21",
                "area": "frontier",
                "title": "Some closed model",
                "what": "x",
            }
        ],
        "digests": [],
    }
    store.save(cfg.output, legacy)
    run(cfg, FixtureFetcher(fixtures_dir), HeuristicSummarizer(), now=now)
    doc = json.loads((tmp_path / "news.json").read_text())
    assert next(i for i in doc["items"] if i["id"] == "legacy:1")["pc"] == "cloud"


class FakeClaude(HeuristicSummarizer):
    name = "claude"

    def __init__(self):
        super().__init__()
        self.seen = []

    def summarize(self, items, focus):
        self.seen += [i.id for i in items]
        for it in items:
            it.what, it.by = f"Claude wrote this for {it.title}.", "claude"
        super().summarize(items, focus)

    def digest(self, items, kind, period, focus):
        return {"lead": f"Claude {kind} for {period}", "trend": "", "focus": ""}


def test_backfill_rewrites_rule_summaries_and_past_briefings(tmp_path, fixtures_dir, now):
    cfg = make_cfg(tmp_path)
    run(cfg, FixtureFetcher(fixtures_dir), HeuristicSummarizer(), now=now)
    doc = json.loads((tmp_path / "news.json").read_text())
    assert all(i.get("by") == "rules" for i in doc["items"])
    doc["items"].append(
        {
            "id": "curated:x",
            "kind": "post",
            "date": doc["items"][0]["date"],
            "title": "X",
            "what": "Hand-written.",
            "area": "other",
            "by": "curated",
        }
    )
    (tmp_path / "news.json").write_text(json.dumps(doc))

    s = FakeClaude()
    run(cfg, FixtureFetcher(fixtures_dir), s, now=now + timedelta(hours=1), backfill_days=7)
    doc = json.loads((tmp_path / "news.json").read_text())
    by = {i["id"]: i for i in doc["items"]}
    papers = [i for i in doc["items"] if i["kind"] == "paper"]
    assert papers and all(p["by"] == "claude" and p["what"].startswith("Claude wrote") for p in papers)
    assert by["curated:x"]["what"] == "Hand-written." and "curated:x" not in s.seen
    weekly = [d for d in doc["digests"] if d["type"] == "weekly"]
    assert len(weekly) == 1 and weekly[0]["lead"].startswith("Claude weekly") and weekly[0]["by"] == "claude"
    assert all(d["lead"].startswith("Claude daily") for d in doc["digests"] if d["type"] == "daily")


def test_backfill_needs_claude_to_rewrite(tmp_path, fixtures_dir, now):
    cfg = make_cfg(tmp_path)
    run(cfg, FixtureFetcher(fixtures_dir), HeuristicSummarizer(), now=now)
    s = CountingSummarizer()
    run(cfg, FixtureFetcher(fixtures_dir), s, now=now + timedelta(hours=1), backfill_days=7)
    assert s.seen == []  # without an LLM there is nothing better to write


class FakePoints(FakeClaude):
    def __init__(self):
        super().__init__()
        self.condensed = []

    def condense(self, items):
        self.condensed += [i.id for i in items]
        for it in items:
            it.points = [f"{it.title} came out.", "It is small."]
        return len(items)


def test_stories_without_points_get_them_once(tmp_path, fixtures_dir, now):
    cfg = make_cfg(tmp_path)
    s = FakePoints()
    run(cfg, FixtureFetcher(fixtures_dir), s, now=now)
    doc = json.loads((tmp_path / "news.json").read_text())
    assert s.condensed and all(i.get("points") for i in doc["items"] if i.get("what"))
    s2 = FakePoints()
    run(cfg, FixtureFetcher(fixtures_dir), s2, now=now)
    assert s2.condensed == []  # already done, no second call


def test_rules_summarizer_writes_no_points(tmp_path, fixtures_dir, now):
    cfg = make_cfg(tmp_path)
    run(cfg, FixtureFetcher(fixtures_dir), HeuristicSummarizer(), now=now)
    doc = json.loads((tmp_path / "news.json").read_text())
    assert not any(i.get("points") for i in doc["items"])


def test_new_stories_older_than_the_cap_are_not_summarized(tmp_path, fixtures_dir, now):
    """With the site full of newer stories, a fresh story dated before the cut would be summarized,
    then dropped at the end of the run and collected again next run. It is left out up front."""
    cfg = make_cfg(tmp_path)
    cfg.max_items = 8
    newer = (now + timedelta(days=1)).date().isoformat()
    filler = [
        Item(id=f"feed:new{n}", kind="post", date=newer, title=f"Newer story {n}", what="x", by="claude").to_json()
        for n in range(8)
    ]
    store.save(tmp_path / "news.json", {"items": filler, "digests": []})
    s = CountingSummarizer()
    res = run(cfg, FixtureFetcher(fixtures_dir), s, now=now)
    assert s.seen == [] and res["added"] == 0
    doc = json.loads((tmp_path / "news.json").read_text())
    assert {i["id"] for i in doc["items"]} == {i["id"] for i in filler}
