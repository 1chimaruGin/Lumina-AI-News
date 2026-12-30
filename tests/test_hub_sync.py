import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("import_hub", Path(__file__).parent.parent / "scripts" / "import_hub.py")
ih = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ih)

SITE = [
    {
        "id": "feed:1",
        "date": "2026-12-23",
        "title": "Animating worlds",
        "what": "An OpenAI post that previews how artists can make editable animations.",
    },
    {"id": "hf:x/Relic", "date": "2026-12-18", "title": "Relic-Y2K-20B-Chat", "what": "A chat model."},
]


def hub(title, what="", src="", day="2026-12-24"):
    return {"date": day, "area": "media", "title": title, "what": what, "src": src}


def test_cited_site_title_is_a_duplicate():
    h = hub("GPT-Ada makes editable 3D animation", "OpenAI previewed it.", "OpenAI post Animating worlds")
    assert ih.find_match(h, SITE) == "feed:1"


def test_same_title_is_a_duplicate():
    assert ih.find_match(hub("Relic-Y2K-20B-Chat", day="2026-12-18"), SITE) == "hf:x/Relic"


def test_new_story_is_added_once_and_remembered():
    doc, state = {"items": list(SITE)}, {}
    new = [hub("Waymo passes 7,000 robotaxis", "Waymo runs more than 7,000 cars.")]
    added = ih.sync(new, doc, state, since="2026-12-17", today="2026-12-24", skip=set())
    assert [a["id"] for a in added] == ["curated:waymo-passes-7-000-robotaxis"]
    assert added[0]["by"] == "curated" and added[0]["seen"] == "2026-12-24"
    doc["items"] = added + doc["items"]
    assert ih.sync(new, doc, state, since="2026-12-17", today="2026-12-24", skip=set()) == []


def test_old_stories_are_left_out():
    doc = {"items": list(SITE)}
    old = [hub("Something old", day="2026-12-01")]
    assert ih.sync(old, doc, {}, since="2026-12-17", today="2026-12-24", skip=set()) == []


def test_short_site_title_inside_a_word_is_not_a_duplicate():
    hub = {"title": "SK hynix starts making HBM4E memory", "what": "Fast memory for AI chips.", "date": "2026-12-27"}
    site = [{"id": "paper:1", "title": "Memor", "date": "2026-12-23"}]
    assert ih.find_match(hub, site) == ""


def test_follow_up_days_later_is_not_a_duplicate():
    h = {"title": "EverWorld-Omni 1.0, shrunk for 16 GB cards", "what": "Smaller official files.", "date": "2026-12-29"}
    site = [{"id": "curated:everworld", "title": "EverWorld-Omni 1.0", "date": "2026-12-23"}]
    assert ih.find_match(h, site) == ""


def test_same_story_retitled_the_same_day_is_a_duplicate():
    h = {"title": "EverWorld-Omni 1.0 opens its weights", "what": "Open video model.", "date": "2026-12-23"}
    site = [{"id": "curated:everworld", "title": "EverWorld-Omni 1.0", "date": "2026-12-23"}]
    assert ih.find_match(h, site) == "curated:everworld"


def test_other_size_is_another_release():
    what = "A shrunk version of Sand.ai's huge video and sound model that streams from a fast SSD on home cards."
    h = {
        "title": "MAGI-2 timed on real home graphics cards",
        "what": what,
        "date": "2026-12-29",
        "size": "482B, 272 GB file",
    }
    site = [
        {
            "id": "c:m",
            "title": "MAGI-2 shrunk for home graphics cards",
            "what": what,
            "date": "2026-12-29",
            "size": "482B, 275 GB file",
        }
    ]
    assert ih.find_match(h, site) == ""


def test_source_links_come_across_https_only():
    doc, state = {"items": list(SITE)}, {}
    h = hub("Pixel model ships", "A model.") | {
        "url": "https://huggingface.co/x/pixel",
        "urls": [
            {"name": "Model card", "url": "https://huggingface.co/x/pixel"},
            {"name": "Paper", "url": "https://arxiv.org/abs/2612.00001"},
            {"name": "Bad", "url": "javascript:alert(1)"},
        ],
    }
    added = ih.sync([h], doc, state, since="2026-12-17", today="2026-12-24", skip=set())
    assert added[0]["url"] == "https://huggingface.co/x/pixel"
    assert [x["name"] for x in added[0]["urls"]] == ["Model card", "Paper"]
    plain = ih.sync([hub("No link story", "x.")], doc, state, since="2026-12-17", today="2026-12-24", skip=set())
    assert "url" not in plain[0] and "urls" not in plain[0]


def test_story_already_on_site_gains_its_link_later():
    doc, state = {"items": list(SITE)}, {}
    h = hub("Waymo passes 7,000 robotaxis", "Waymo runs more than 7,000 cars.")
    doc["items"] = ih.sync([h], doc, state, since="2026-12-17", today="2026-12-24", skip=set()) + doc["items"]
    assert ih.add_links([h], doc, state) == 0
    h["url"] = "https://waymo.com/blog/7000"
    assert ih.add_links([h], doc, state) == 1
    assert doc["items"][0]["url"] == "https://waymo.com/blog/7000"
