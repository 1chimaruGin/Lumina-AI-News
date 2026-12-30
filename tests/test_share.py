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
    folder = doc["items"][0]["share"]
    page = tmp_path / share.story_path(ITEM["id"], share=folder) / "index.html"
    assert page.is_file() and (tmp_path / share.story_path(ITEM["id"], "my", folder) / "index.html").is_file()
    assert (tmp_path / "b" / "daily-2026-12-29" / "index.html").is_file()
    share.build(tmp_path, {"items": [], "digests": []}, today="2026-12-30")
    assert page.is_file()
    json.loads((tmp_path.parent / "data" / "share_images.json").read_text())


def test_share_pages_link_owner_github():
    from radar import share

    html = share.byme("my")
    assert share.GH_URL in html and "ဖန်တီးသူ" in html
    assert 'class="byme"' in share.byme("en")


def test_new_stories_go_in_day_folders_and_old_pages_stay(tmp_path):
    old = dict(ITEM, id="hf:Old/One", seen="2026-12-20")
    (tmp_path / "s" / share.slug(old["id"])).mkdir(parents=True)  # an existing flat page
    new = dict(ITEM, id="hf:New/One", seen="2026-12-31")
    doc = {
        "items": [old, new],
        "digests": [
            {"type": "daily", "date": "2026-12-31", "lead": "x", "refs": [{"id": new["id"]}, {"id": "hf:Gone/One"}]}
        ],
    }
    share.build(tmp_path, doc, today="2026-12-31")
    assert old["share"] == f"s/{share.slug(old['id'])}/"
    assert new["share"] == f"s/2026-12/31/{share.slug(new['id'])}/"
    assert (tmp_path / new["share"] / "index.html").is_file() and (
        tmp_path / new["share"] / "my" / "index.html"
    ).is_file()
    page = (tmp_path / new["share"] / "index.html").read_text(encoding="utf-8")
    assert f'og:url" content="https://1chimarugin.github.io/Lumina-AI-News/{new["share"]}"' in page
    refs = doc["digests"][0]["refs"]
    assert refs[0]["share"] == new["share"] and refs[1]["share"] == f"s/{share.slug('hf:Gone/One')}/"
    where = json.loads((tmp_path / "s" / "where.json").read_text(encoding="utf-8"))
    assert where == {share.slug(new["id"]): "2026-12/31"}
    assert (tmp_path / "s" / "index.html").is_file()  # finds a page from the id alone
    # a later run with a new date keeps the same folder for the same story
    new2 = dict(new, seen="2027-01-02")
    share.build(tmp_path, {"items": [new2], "digests": []}, today="2027-01-02")
    assert new2["share"] == new["share"]


def test_old_preview_pictures_in_day_folders_are_pruned(tmp_path):
    pic = tmp_path / "share" / "img" / "2026-11" / "01" / "a.jpg"
    pic.parent.mkdir(parents=True)
    pic.write_bytes(b"x")
    idx = tmp_path / "idx.json"
    idx.write_text(json.dumps({"share/img/2026-11/01/a.jpg": "2026-11-01"}))
    assert share._prune_images(tmp_path, set(), "2026-12-30", idx) == 1
    assert not pic.exists() and not pic.parent.exists()


def test_share_page_shows_named_source_links():
    one = dict(ITEM, url="https://huggingface.co/x/one", src="Hugging Face model card")
    html = share.story_page(one, "en", "")
    assert "Read the source" in html and "· Hugging Face" in html
    assert '<a href="https://huggingface.co/x/one" rel="noopener">Hugging Face model card</a>' in html
    many = dict(
        ITEM, urls=[{"name": "Card", "url": "https://a.example/1"}, {"name": "Paper", "url": "https://arxiv.org/abs/1"}]
    )
    html = share.story_page(many, "my", "")
    assert html.count("မူရင်းကို ဖတ်ရန်") == 2 and "· Paper" in html
    assert share.source_links(dict(ITEM, url="javascript:x")) == []
