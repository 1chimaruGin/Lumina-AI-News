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
    n = art.generate(its, tmp_path, per_run=1, caller=lambda p, s: prompts.append(p) or JPEG)
    assert n == 1 and its[0].art and (tmp_path / its[0].art).is_file()
    assert not its[1].art and not its[2].art and its[3].art == "art/old.webp"
    assert "No text" in prompts[0] and "7B" not in prompts[0]


def test_limit_stops_and_errors_keep_colour_art(tmp_path):
    def limited(p, s):
        raise art.LimitReached("429")

    its = items()
    assert art.generate(its, tmp_path, per_run=5, caller=limited) == 0
    assert not any(i.art for i in its[:3])

    def broken(p, s):
        raise RuntimeError("boom")

    assert art.generate(its, tmp_path, per_run=5, caller=broken) == 0


def test_off_without_keys_or_limit(tmp_path, monkeypatch):
    monkeypatch.delenv("CLOUDFLARE_API_TOKEN", raising=False)
    assert art.generate(items(), tmp_path, per_run=5) == 0
    assert art.generate(items(), tmp_path, per_run=0, caller=lambda p, s: JPEG) == 0


def test_concept_drops_names_and_numbers():
    it = Item(
        id="x", kind="model", date="", title="", what="A 30B-parameter model from Meta (Muse) for GPT-style chat."
    )
    assert art.concept(it) == "A model from Meta for chat"
