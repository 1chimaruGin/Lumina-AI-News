from radar import share
from radar.config import Config
from radar.llm.anthropic_llm import AnthropicSummarizer, brief_src
from radar.pipeline import _burmese_briefings


class FakeClaude(AnthropicSummarizer):
    def __init__(self, answer):
        self.usage = {}
        self.answer = answer
        self.calls = 0

    def _ask(self, system, user, schema, max_tokens=16000, model=""):
        self.calls += 1
        return self.answer(user)


def _d(lead="Big news today.", trend="More robots.", focus=""):
    return {"type": "daily", "date": "2026-12-29", "period": "Dec 29", "lead": lead, "trend": trend, "focus": focus}


def ok(user):
    return {"items": [{"key": "daily-2026-12-29", "lead": "သတင်းကြီး 62%", "trend": "စက်ရုပ်များ", "focus": ""}]}


def test_translates_and_tags_source():
    d = _d()
    llm = FakeClaude(ok)
    _burmese_briefings([d], llm, Config(), dry_run=False)
    assert d["my"]["lead"].startswith("သတင်း") and d["my"]["src"] == brief_src(d)


def test_stale_burmese_is_removed_and_redone_only_once():
    d = _d()
    llm = FakeClaude(ok)
    _burmese_briefings([d], llm, Config(), dry_run=False)
    d["lead"] = "The briefing was rewritten."
    bad = FakeClaude(lambda u: {"items": []})
    _burmese_briefings([d], bad, Config(), dry_run=False)
    assert "my" not in d and d["my_fail"] == brief_src(d)
    _burmese_briefings([d], bad, Config(), dry_run=False)
    assert bad.calls == 1  # same English is not paid for twice


def test_dropped_field_is_rejected():
    d = _d(focus="For VLM fans.")
    llm = FakeClaude(ok)  # answer has empty focus while English has one
    _burmese_briefings([d], llm, Config(), dry_run=False)
    assert "my" not in d


def test_share_page_in_burmese(tmp_path):
    d = _d()
    d["my"] = {"lead": "သတင်းကြီး", "trend": "", "focus": "", "src": brief_src(d)}
    html = share.brief_page(d, lang="my", ui={"Daily AI briefing": "နေ့စဉ် AI သတင်းအကျဉ်း"})
    assert 'lang="my"' in html and "နေ့စဉ် AI" in html and "/b/daily-2026-12-29/my/" in html
    en = share.brief_page(d)
    assert "Big news today." in en and "/my/" not in en.split("og:url")[1][:80]


def test_briefing_refs_by_name_and_by_id(tmp_path):
    from radar import briefrefs

    stories = [
        {"id": "a", "title": "Coding-WAM", "date": "2026-12-29", "url": "https://x/a", "src": "arXiv"},
        {"id": "b", "title": "Litchi World", "date": "2026-12-29", "url": "", "src": ""},
        {"id": "c", "title": "Litchi World v2", "date": "2026-12-29", "url": "", "src": ""},
        {"id": "d", "title": "Compass 1 weights", "date": "2026-12-01", "url": "", "src": ""},
    ]
    d = {
        "type": "daily",
        "date": "2026-12-29",
        "lead": "Coding-WAM tests plans; Litchi World runs.",
        "trend": "",
        "focus": "Compass 1 too.",
    }
    briefrefs.add_refs([d], stories, tmp_path)
    assert [r["id"] for r in d["refs"]] == ["a"]  # Litchi World fits two stories, Compass 1 is outside the days
    d2 = {"type": "daily", "date": "2026-12-29", "lead": "x", "ids": ["b", "zz"]}
    briefrefs.add_refs([d2], stories, tmp_path)
    assert [r["id"] for r in d2["refs"]] == ["b"] and "ids" not in d2
