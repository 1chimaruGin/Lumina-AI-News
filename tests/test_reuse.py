import json

from radar import reuse
from radar.models import Item


def _item(i, area, title, **kw):
    return Item(id=i, kind="post", date="2026-12-26", title=title, area=area, **kw)


def _library(docs, entries):
    lib = docs / "art" / "library"
    lib.mkdir(parents=True)
    for e in entries:
        (docs / e["file"]).write_bytes(b"RIFF....WEBP")
    (lib / "library.json").write_text(json.dumps(entries))


def test_fill_picks_matching_area_and_spreads_pictures(tmp_path):
    _library(
        tmp_path,
        [
            {"file": "art/library/a.webp", "area": "vlm", "types": ["vla"], "title": "Robot arm policy"},
            {"file": "art/library/b.webp", "area": "other", "types": [], "title": "Chip export rules"},
            {"file": "art/library/c.webp", "area": "vlm", "types": [], "title": "World model scenes"},
        ],
    )
    items = [
        _item("1", "vlm", "New robot policy", types=["vla"], hot=True),
        _item("2", "vlm", "Another world model"),
        _item("3", "other", "Export bill signed"),
        _item("4", "vlm", "Has a real image", image="https://example.org/x.png"),
    ]
    assert reuse.fill(tmp_path, items, "2026-12-27") == 3
    assert items[0].art == "art/library/a.webp" and items[0].art_by == "reuse"
    assert items[1].art == "art/library/c.webp"
    assert items[2].art == "art/library/b.webp"
    assert items[3].art == ""
    assert items[0].extra["art_ok"] == "2026-12-27"


def test_keep_grok_art_copies_only_grok(tmp_path):
    (tmp_path / "art").mkdir()
    (tmp_path / "art" / "g.webp").write_bytes(b"grok")
    (tmp_path / "art" / "f.webp").write_bytes(b"flux")
    items = [
        _item("1", "open", "Grok one", art="art/g.webp", art_by="grok"),
        _item("2", "open", "Flux one", art="art/f.webp", art_by="flux"),
    ]
    assert reuse.keep_grok_art(tmp_path, items) == 1
    assert reuse.keep_grok_art(tmp_path, items) == 0
    entries = reuse.load(tmp_path)
    assert [e["file"] for e in entries] == ["art/library/g.webp"]
    assert (tmp_path / "art" / "library" / "g.webp").read_bytes() == b"grok"
