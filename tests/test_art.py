"""Generated card art: only for stories without a real image, never past the limit, safe on failure."""

from radar import art
from radar.models import Item

JPEG = bytes.fromhex(
    "ffd8ffe000104a46494600010100000100010000ffdb004300080606070605080707070909080a0c140d0c0b0b0c1912130f141d1a1f1e1d1a1c1c20242e2720222c231c1c2837292c30313434341f27393d38323c2e333432ffc0000b080001000101011100ffc4001f0000010501010101010100000000000000000102030405060708090a0bffc400b5100002010303020403050504040000017d01020300041105122131410613516107227114328191a1082342b1c11552d1f02433627282090a161718191a25262728292a3435363738393a434445464748494a535455565758595a636465666768696a737475767778797a838485868788898a92939495969798999aa2a3a4a5a6a7a8a9aab2b3b4b5b6b7b8b9bac2c3c4c5c6c7c8c9cad2d3d4d5d6d7d8d9dae1e2e3e4e5e6e7e8e9eaf1f2f3f4f5f6f7f8f9faffda0008010100003f00fbd3ffd9"
)


def items():
    return [
        Item(id="hf:a/One-7B", kind="model", date="2026-12-22", title="One", what="A 7B model from Acme for coding."),
        Item(id="paper:1", kind="paper", date="2026-12-22", title="P", image={"url": "x", "license": "CC BY 4.0"}),
        Item(id="feed:2", kind="post", date="2026-12-21", title="Two", what="Acme raised money for chips."),
        Item(id="feed:3", kind="post", date="2026-12-20", title="Three", art="art/old.webp"),
    ]


def test_art_only_where_no_real_image_and_within_limit(tmp_path):
    prompts = []
    its = items()
    st = art.generate(its, tmp_path, per_run=1, caller=lambda p, s: prompts.append(p) or JPEG)
    assert st["made"] == 1 and its[0].art and (tmp_path / its[0].art).is_file()
    assert not its[1].art and not its[2].art and its[3].art == "art/old.webp"
    assert "No text" in prompts[0] and "7B" not in prompts[0]


def test_limit_stops_and_errors_keep_colour_art(tmp_path):
    def limited(p, s):
        raise art.LimitReached("429")

    its = items()
    assert art.generate(its, tmp_path, per_run=5, caller=limited)["made"] == 0
    assert not any(i.art for i in its[:3])

    def broken(p, s):
        raise RuntimeError("boom")

    assert art.generate(its, tmp_path, per_run=5, caller=broken)["made"] == 0


def test_off_without_keys_or_limit(tmp_path, monkeypatch):
    monkeypatch.delenv("CLOUDFLARE_API_TOKEN", raising=False)
    assert art.generate(items(), tmp_path, per_run=5)["made"] == 0
    assert art.generate(items(), tmp_path, per_run=0, caller=lambda p, s: JPEG)["made"] == 0


def test_concept_drops_names_and_numbers():
    it = Item(
        id="x", kind="model", date="", title="", what="A 30B-parameter model from Meta (Muse) for GPT-style chat."
    )
    assert art.concept(it) == "A model from Meta for chat"


def test_failed_check_retries_once_then_keeps_colour_art(tmp_path):
    verdicts = iter([(False, "text"), (True, "fine"), (False, "blank"), (False, "logo")])
    checks = []

    def checker(data, mt, it):
        checks.append(it.id)
        return next(verdicts)

    its = items()
    st = art.generate(its, tmp_path, per_run=5, caller=lambda p, s: JPEG, checker=checker, today="2026-12-23")
    assert st["made"] == 1 and st["passed_retry"] == 1 and st["failed"] == 1 and st["calls"] == 4
    assert its[0].art and its[0].extra["art_ok"] == "2026-12-23"
    assert not its[2].art and its[2].extra["art_failed"] == "2026-12-23"
    st2 = art.generate(its, tmp_path, per_run=5, caller=lambda p, s: JPEG, checker=lambda *a: (True, "fine"))
    assert st2["calls"] == 0  # a story that failed twice is not tried again


def test_old_art_is_checked_and_bad_art_removed(tmp_path):
    (tmp_path / "art").mkdir()
    (tmp_path / "art" / "old.webp").write_bytes(JPEG)
    its = items()
    st = art.generate(its, tmp_path, per_run=0, checker=lambda *a: (False, "garbled text"))
    assert st["removed"] == 1 and its[3].art == "" and not (tmp_path / "art" / "old.webp").exists()


def test_budget_stops_before_the_free_limit(tmp_path):
    its = [Item(id=f"feed:{n}", kind="post", date="2026-12-22", title=str(n), what="Chips.") for n in range(10)]
    st = art.generate(its, tmp_path, per_run=10, caller=lambda p, s: JPEG, neuron_budget=3 * art.NEURONS_PER_IMAGE)
    assert st["calls"] == 3 and st["made"] == 3


def test_grok_first_then_flux_when_its_cap_runs_out(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setenv("GROK_API_KEY", "k")
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "a")
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "t")
    monkeypatch.setattr(art, "_call_grok", lambda tok, p: calls.append("grok") or (JPEG, 0.04))
    monkeypatch.setattr(art, "_call", lambda a, t, p, s: calls.append("flux") or JPEG)
    its = [Item(id=f"feed:{n}", kind="post", date="2026-12-22", title=str(n), what="Chips.") for n in range(4)]
    st = art.generate(its, tmp_path, per_run=4, grok_usd=0.08)
    assert calls == ["grok", "grok", "flux", "flux"] and st["grok_usd"] == 0.08
    assert [i.art_by for i in its].count("grok") == 2 and [i.art_by for i in its].count("flux") == 2


def test_grok_out_of_credit_falls_back_to_flux(tmp_path, monkeypatch):
    monkeypatch.setenv("GROK_API_KEY", "k")
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "a")
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "t")

    def broke(tok, p):
        raise art.LimitReached("402 no credit")

    monkeypatch.setattr(art, "_call_grok", broke)
    monkeypatch.setattr(art, "_call", lambda a, t, p, s: JPEG)
    its = items()
    st = art.generate(its, tmp_path, per_run=5, grok_usd=5)
    assert st["made"] == 2 and its[0].art_by == "flux"


def test_redo_remakes_flux_art_with_grok_and_removes_the_old_file(tmp_path, monkeypatch):
    monkeypatch.setenv("GROK_API_KEY", "k")
    monkeypatch.delenv("CLOUDFLARE_API_TOKEN", raising=False)
    monkeypatch.setattr(art, "_call_grok", lambda tok, p: (JPEG, 0.04))
    (tmp_path / "art").mkdir()
    (tmp_path / "art" / "old.webp").write_bytes(JPEG)
    its = items()
    its[3].extra["art_ok"] = "yes"
    st = art.generate(its, tmp_path, per_run=10, grok_usd=1, redo=True)
    assert its[3].art_by == "grok" and its[3].art != "art/old.webp" and not (tmp_path / "art" / "old.webp").exists()
    assert st["grok_images"] == 3
    st2 = art.generate(its, tmp_path, per_run=10, grok_usd=1, redo=True)
    assert st2["calls"] == 0  # already made by Grok
