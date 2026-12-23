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
    msgs = FakeMessages([{"lead": "L", "trend": "T", "focus": "F"}])
    s = AnthropicSummarizer(client=client_with(msgs))
    assert s.digest(items(), "daily", "Dec 23", "VLMs") == {"lead": "L", "trend": "T", "focus": "F"}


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
