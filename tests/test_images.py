"""Real images are used only where the licence clearly allows it."""

from radar import images
from radar.fixtures import FixtureFetcher
from radar.models import Item

OAI = images.ARXIV_OAI.format(id="{}")


def fetcher(fixtures_dir, extra):
    return FixtureFetcher(fixtures_dir, {k: f"images/{v}" for k, v in extra.items()})


def test_open_licence_paper_gets_its_first_figure(fixtures_dir):
    f = fetcher(
        fixtures_dir,
        {OAI.format("2612.35514"): "oai_ccby.xml", "https://arxiv.org/html/2612.35514v2/": "paper.html"},
    )
    item = Item(id="paper:2612.35514", kind="paper", date="2026-12-21", title="SIMON", org="Tsinghua")
    img = images.find_image(f, item)
    assert img == {
        "url": "https://arxiv.org/html/2612.35514v2/x1.png",  # the logo outside <figure> is skipped
        "credit": "Figure from the paper by Tsinghua, arXiv 2612.35514",
        "license": "CC BY 4.0",
        "source": "https://arxiv.org/abs/2612.35514",
    }


def test_default_arxiv_licence_keeps_colour_art(fixtures_dir):
    f = fetcher(fixtures_dir, {OAI.format("2612.36998"): "oai_default.xml"})
    item = Item(id="paper:2612.36998", kind="paper", date="2026-12-22", title="Looping")
    assert images.find_image(f, item) is None
    assert not any("arxiv.org/html" in u for u in f.requested)  # no figure lookup without a licence


def test_model_card_image_only_from_the_repo_itself(fixtures_dir):
    f = fetcher(fixtures_dir, {"https://huggingface.co/acme/Model-7B/resolve/main/README.md": "card.md"})
    item = Item(id="hf:acme/Model-7B", kind="model", date="2026-12-21", title="Model-7B", license="apache-2.0")
    img = images.find_image(f, item)
    # badge (other host), logo (name) and an upload outside the repo are all skipped
    assert img["url"] == "https://huggingface.co/acme/Model-7B/resolve/main/assets/bench.png"
    assert img["license"] == "Apache 2.0"


def test_restrictive_model_licence_keeps_colour_art(fixtures_dir):
    f = fetcher(fixtures_dir, {"https://huggingface.co/acme/Model-7B/resolve/main/README.md": "card.md"})
    item = Item(id="hf:acme/Model-7B", kind="model", date="2026-12-21", title="Model-7B", license="llama3")
    assert images.find_image(f, item) is None and f.requested == []


def test_posts_are_never_given_images_and_checks_happen_once(fixtures_dir):
    f = fetcher(fixtures_dir, {})
    items = [
        Item(id="feed:abc", kind="post", date="2026-12-22", title="Blog"),
        Item(id="paper:2612.11111", kind="paper", date="2026-12-22", title="P"),
    ]
    assert images.add_images(f, items, "2026-12-23") == 0
    assert "image_checked" not in items[0].extra and items[1].extra["image_checked"] == "2026-12-23"
    n = len(f.requested)
    images.add_images(f, items, "2026-12-24")
    assert len(f.requested) == n  # not looked up again


def test_relative_repo_paths_resolve_inside_the_repo():
    card = '![chart](./figs/chart.png) <img src="../../evil.png">'
    assert images.repo_image(card, "a/b") == "https://huggingface.co/a/b/resolve/main/figs/chart.png"
    assert images.repo_image("![x](https://huggingface.co/other/repo/resolve/main/x.png)", "a/b") == ""
