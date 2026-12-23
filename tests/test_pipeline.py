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
