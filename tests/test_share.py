import json

from radar import share

ITEM = {
    "id": "hf:Org/Model-<7B>",
    "date": "2026-12-29",
    "title": 'A "new" model <b>',
    "org": "Org",
    "what": "It does things.",
    "points": ["One.", "Two."],
    "url": "https://huggingface.co/Org/Model",
    "my": {"title": "မော်ဒယ်အသစ်", "points": ["တစ်", "နှစ်"]},
}


def test_slug_is_stable_and_safe():
    s = share.slug("hf:Org/Model-<7B>")
    assert s == share.slug("hf:Org/Model-<7B>")
    assert s.startswith("hf-org-model-7b-") and len(s.rsplit("-", 1)[1]) == 8
    assert share.slug("hf:a/B") != share.slug("hf:A/b")  # same lowercase text, different stories
    assert share.fnv("") == "811c9dc5"  # FNV-1a offset basis; the page's fnv() must agree


def test_story_page_has_its_own_preview_and_escapes_text():
    page = share.story_page(ITEM, "en", share.DEFAULT_IMAGE)
    assert '<meta property="og:title" content="A &quot;new&quot; model &lt;b&gt;">' in page
    assert 'og:image" content="https://1chimarugin.github.io/Lumina-AI-News/assets/share-default.jpg"' in page
    assert "#/s/hf%3AOrg%2FModel-%3C7B%3E" in page  # forwards to the story on the site
    assert "<b>" not in page.split("<body>")[1].split("<h1>")[1].split("</h1>")[0]


def test_burmese_page_uses_burmese_headline():
    page = share.story_page(ITEM, "my", share.DEFAULT_IMAGE)
    assert '<html lang="my">' in page and 'og:title" content="မော်ဒယ်အသစ်"' in page and "/my/" in page


def test_build_keeps_pages_of_stories_that_left(tmp_path):
    doc = {"items": [ITEM], "digests": [{"type": "daily", "date": "2026-12-29", "lead": "Big day."}]}
    share.build(tmp_path, doc, today="2026-12-29")
    page = tmp_path / share.story_path(ITEM["id"]) / "index.html"
    assert page.is_file() and (tmp_path / share.story_path(ITEM["id"], "my") / "index.html").is_file()
    assert (tmp_path / "b" / "daily-2026-12-29" / "index.html").is_file()
    share.build(tmp_path, {"items": [], "digests": []}, today="2026-12-30")
    assert page.is_file()
    json.loads((tmp_path.parent / "data" / "share_images.json").read_text())


def test_share_pages_link_owner_github():
    from radar import share

    html = share.byme("my")
    assert share.GH_URL in html and "ဖန်တီးသူ" in html
    assert 'class="byme"' in share.byme("en")
