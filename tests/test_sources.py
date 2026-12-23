from radar.fixtures import FixtureFetcher
from radar.sources import arxiv, feeds, hf_models, hf_papers


def test_hf_models_filters_and_tags_fit(fixtures_dir, now):
    items = hf_models.collect(FixtureFetcher(fixtures_dir), new_days=21, now=now)
    ids = {i.id for i in items}
    assert "hf:unsloth/Muse-Glimmer-1.5-30B-GGUF" not in ids  # derivative
    assert "hf:Lightricks/LTX-2.5" not in ids  # older than new_days
    muse = next(i for i in items if i.id == "hf:meta-models/Muse-Glimmer-1.5-30B")
    assert muse.fit["params_b"] == 29.78 and muse.size == "29.8B dense"
    assert muse.license == "apache-2.0" and muse.url.endswith("/meta-models/Muse-Glimmer-1.5-30B")
    assert "30-billion-parameter" in muse.text
    flito = next(i for i in items if i.id == "hf:apple/FLiTo")
    assert flito.fit is None  # no size information
    nemo = next(i for i in items if "NemoChonk" in i.id)
    assert nemo.license == "mistral-5-ecosystem-open-weight-license"


def test_hf_models_new_days_window(fixtures_dir, now):
    items = hf_models.collect(FixtureFetcher(fixtures_dir), new_days=14, now=now)
    assert "hf:Qwen/Qwen4-35B-A3B" not in {i.id for i in items}


def test_hf_models_survives_listing_failure(tmp_path, now):
    assert hf_models.collect(FixtureFetcher(tmp_path), now=now) == []


def test_daily_papers_threshold(fixtures_dir):
    items = hf_papers.collect(FixtureFetcher(fixtures_dir), min_upvotes=10)
    assert [i.id for i in items] == ["paper:2612.35593", "paper:2612.35514"]
    assert items[0].score == 34 and items[0].url == "https://huggingface.co/papers/2612.35593"


def test_feeds_rss_and_atom(fixtures_dir, now):
    f = FixtureFetcher(
        fixtures_dir,
        {"https://example.com/rss": "feeds/example_rss.xml", "https://example.org/atom": "feeds/example_atom.xml"},
    )
    items = feeds.collect(
        f,
        [
            {"name": "Example Lab", "url": "https://example.com/rss"},
            {"name": "Example Research", "url": "https://example.org/atom"},
            {"name": "Broken", "url": "https://example.net/missing"},
        ],
        now=now,
    )
    titles = [i.title for i in items]
    assert titles == ["Introducing Example-1, an open coding agent", "A world model for warehouse robots"]
    assert items[0].text == "Example-1 is an open agent for coding tasks."
    assert items[0].date == "2026-12-22" and items[0].id.startswith("feed:")


def test_arxiv_parse(fixtures_dir, now):
    url = arxiv.URL.format(q="x", n=5)
    f = FixtureFetcher(fixtures_dir, {url: "feeds/arxiv_query.xml"})
    items = arxiv.collect(f, query="x", max_results=5, now=now)
    assert len(items) == 1 and items[0].id == "arxiv:2612.00001" and items[0].org == "A. Author et al."


def test_community_finetunes_are_skipped():
    official = {"id": "Qwen/Qwen3-8B", "tags": ["base_model:finetune:Qwen/Qwen3-8B-Base"]}
    community = {
        "id": "someone/DeepSeek-V4.1-Flash-Uncensored",
        "tags": ["base_model:finetune:deepseek-ai/DeepSeek-V4.1-Flash"],
    }
    assert not hf_models.is_derivative(official)
    assert hf_models.is_derivative(community)


def test_customer_story_is_not_a_frontier_launch():
    from radar.classify import area_for
    from radar.models import Item

    story = Item(id="feed:1", kind="post", date="2026-12-23", title="Hebbia gets answers faster with GPT-6.3")
    launch = Item(id="feed:2", kind="post", date="2026-12-23", title="Introducing GPT-7")
    assert area_for(story) != "frontier"
    assert area_for(launch) == "frontier"
