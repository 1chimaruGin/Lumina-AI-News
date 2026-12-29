import json
from types import SimpleNamespace

import pytest

from radar.models import Item

anthropic = pytest.importorskip("anthropic")
from radar.llm.anthropic_llm import AnthropicSummarizer  # noqa: E402


class FakeMessages:
    def __init__(self, payloads, stop_reason="end_turn"):
        self.payloads, self.stop_reason, self.calls = list(payloads), stop_reason, []

    def create(self, **kw):
        self.calls.append(kw)
        text = json.dumps(self.payloads.pop(0))
        return SimpleNamespace(stop_reason=self.stop_reason, content=[SimpleNamespace(type="text", text=text)])


def client_with(messages):
    return SimpleNamespace(beta=SimpleNamespace(messages=messages))


def items():
    return [
        Item(
            id="hf:a/b",
            kind="model",
            date="2026-12-22",
            title="b-Instruct",
            text="B is a model.",
            extra={"pipeline_tag": "text-generation"},
        )
    ]


def test_summarize_applies_structured_output():
    msgs = FakeMessages(
        [{"items": [{"id": "hf:a/b", "area": "agents", "title": "B", "what": "An agent model.", "hot": True}]}]
    )
    s = AnthropicSummarizer(client=client_with(msgs))
    it = items()
    s.summarize(it, "VLMs")
    assert (it[0].area, it[0].title, it[0].what, it[0].hot) == ("agents", "B", "An agent model.", True)
    call = msgs.calls[0]
    assert call["model"] == "claude-opus-5-6" and call["fallbacks"] == "default"
    assert call["output_config"]["format"]["type"] == "json_schema"
    assert "thinking" not in call and "temperature" not in call


def test_bad_stop_reason_falls_back_to_rules():
    msgs = FakeMessages([{"items": []}], stop_reason="refusal")
    s = AnthropicSummarizer(client=client_with(msgs))
    it = items()
    s.summarize(it, "VLMs")
    assert it[0].area == "open" and it[0].what == "B is a model."


def test_digest_uses_schema_output():
    viz_bad = {"kind": "stat", "title": "t", "unit": "%", "rows": [{"label": "made up", "value": 73, "note": ""}]}
    none = {"kind": "none", "title": "", "unit": "", "rows": []}
    blocks = [
        {"n": 1, "head": "H", "text": "T1.", "viz": viz_bad},
        {"n": 1, "head": "dup", "text": "x", "viz": none},
        {"n": 99, "head": "out of range", "text": "x", "viz": none},
    ]
    msgs = FakeMessages([{"point": "P", "blocks": blocks, "trend": "T", "focus": "F"}])
    s = AnthropicSummarizer(client=client_with(msgs))
    its = items()
    d = s.digest(its, "daily", "Dec 23", "VLMs")
    assert d["lead"] == d["point"] == "P" and (d["trend"], d["focus"]) == ("T", "F")
    assert d["ids"] == [its[0].id] and len(d["blocks"]) == 1
    assert "viz" not in d["blocks"][0]  # 73 is not in the story, so no picture


def test_viz_kept_only_with_numbers_from_the_story():
    from radar.briefshape import clean_viz

    text = "Scores rose from 41.5% to 62% on 7 new tasks."
    ok = {
        "kind": "compare",
        "title": "Score",
        "unit": "%",
        "rows": [{"label": "Before", "value": 41.5, "note": ""}, {"label": "After", "value": 62, "note": ""}],
    }
    assert clean_viz(ok, text)["rows"][1]["value"] == 62
    bad = {**ok, "rows": [{"label": "Before", "value": 40, "note": ""}, {"label": "After", "value": 62, "note": ""}]}
    assert clean_viz(bad, text) is None
    steps = {"kind": "steps", "title": "How", "unit": "", "rows": [{"label": "Plan", "value": 0, "note": ""}]}
    assert clean_viz(steps, text) is None  # one step is not a flow


def test_make_summarizer_without_key_uses_rules(monkeypatch):
    from radar.llm import make_summarizer

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    assert make_summarizer("anthropic").name == "rules"


def test_clean_points_trims_bullets_and_duplicates():
    from radar.llm.anthropic_llm import clean_points

    assert clean_points(["- One  thing.", "• One thing.", "Two", "", "3", "4", "5"]) == ["One thing.", "Two", "3", "4"]
    assert clean_points("not a list") == []


def test_check_art_sends_image_and_fails_closed():
    from radar.llm.anthropic_llm import AnthropicSummarizer
    from radar.models import Item

    class Resp:
        def __init__(self, text):
            self.stop_reason = "end_turn"
            self.content = [type("B", (), {"type": "text", "text": text})()]

    class Msgs:
        def __init__(self, outs):
            self.outs, self.calls = list(outs), []

        def create(self, **kw):
            self.calls.append(kw)
            out = self.outs.pop(0)
            if isinstance(out, Exception):
                raise out
            return Resp(out)

    msgs = Msgs(['{"ok": true, "reason": "fine"}', "not json"])
    client = type("C", (), {"beta": type("B", (), {"messages": msgs})()})()
    s = AnthropicSummarizer(client=client)
    it = Item(id="x", kind="post", date="2026-12-23", title="T", what="A robot story.")
    assert s.check_art(b"img", "image/webp", it) == (True, "fine")
    block = msgs.calls[0]["messages"][0]["content"][0]
    assert block["type"] == "image" and block["source"]["media_type"] == "image/webp"
    assert s.check_art(b"img", "image/webp", it)[0] is False  # bad output never passes


def test_translate_my_keeps_good_burmese_and_skips_bad_rows():
    msgs = FakeMessages(
        [
            {
                "items": [
                    {"id": "a", "title": "မော်ဒယ်အသစ်", "points": ["တစ်", "နှစ်"]},
                    {"id": "b", "title": "Still English", "points": ["one", "two"]},
                    {"id": "c", "title": "ခေါင်းစဉ်", "points": ["တစ်"]},
                ]
            }
        ]
    )
    s = AnthropicSummarizer(client=client_with(msgs))
    stories = [Item(id=x, kind="post", date="2026-12-25", title="T", points=["one", "two"]) for x in ("a", "b", "c")]
    assert s.translate_my(stories, "claude-sonnet-5-6") == 1
    assert stories[0].my == {"title": "မော်ဒယ်အသစ်", "points": ["တစ်", "နှစ်"], "by": "claude-sonnet-5-6"}
    assert stories[1].my is None  # no Burmese text
    assert stories[2].my is None  # wrong number of points
    assert msgs.calls[0]["model"] == "claude-sonnet-5-6"
