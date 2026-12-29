"""Burmese for the site's fixed interface words (menus, buttons, labels), kept in docs/i18n/my.json.

Collects every string the page passes to U()/UH(), the data-u texts and the section names, and asks
Claude (the same model as the story translations) only for strings that have no Burmese yet. When
nothing is new it makes no request, so it costs nothing on an ordinary run.

    python scripts/translate_ui.py            # translate what is missing
    python scripts/translate_ui.py --list     # print the strings, no request
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAGE = ROOT / "docs" / "index.html"
OUT = ROOT / "docs" / "i18n" / "my.json"
EXTRA = [  # strings reached only through variables
    "From",
    "Published",
    "Size",
    "License",
    "Parameters",
    "Download",
    "Max context",
    "Source",
    "PC graphics cards",
    "Apple Silicon Macs",
    "Macs",
    "Data center",
    "Runs on my GPU",
    "Runs at home",
    "Vision & robotics",
    "Research",
    "Agents & coding",
    "Industry & policy",
    "Focus",
    "Trend",
    "Read on Lumina AI News",
    "Open on the site →",
    "The week in AI",
    "Daily AI briefing",
    "All",
]
LIT = re.compile(r'"((?:[^"\\]|\\.)*)"')


def _calls(src: str) -> list[str]:
    out = []
    for m in re.finditer(r"\bUH?\(", src):
        depth, i = 1, m.end()
        while i < len(src) and depth:
            depth += {"(": 1, ")": -1}.get(src[i], 0)
            i += 1
        for lit in LIT.findall(src[m.end() : i - 1]):
            out.append(bytes(lit, "utf-8").decode("unicode_escape").encode("latin-1").decode("utf-8"))
    return out


def collect() -> list[str]:
    src = PAGE.read_text(encoding="utf-8")
    found = _calls(src)
    found += re.findall(r"<[^>]*\bdata-u\b[^>]*>([^<]+)<", src)
    for name in ("AREAS", "BLURB", "TYPES", "VLABEL"):
        m = re.search(r"const " + name + r"=\{(.*?)\};", src)
        if m:
            found += [v for v in re.findall(r':"([^"]+)"', m.group(1))]
    m = re.search(r"const NAV=\[(.*?)\];", src)
    if m:
        found += re.findall(r'\["[^"]*","([^"]+)"\]', m.group(1))
    news = ROOT / "docs" / "news.json"
    if news.is_file():
        label = json.loads(news.read_text(encoding="utf-8")).get("focus_label")
        if label:
            found.append(label)
    found += EXTRA
    keep = []
    for s in found:
        s = s.strip()
        if s and (re.search(r"[A-Z ]", s)) and s not in keep:
            keep.append(s)
    return keep


def main() -> int:
    strings = collect()
    if "--list" in sys.argv:
        print("\n".join(strings))
        print(len(strings), "strings", file=sys.stderr)
        return 0
    have = json.loads(OUT.read_text(encoding="utf-8")) if OUT.is_file() else {"strings": {}}
    todo = [s for s in strings if s not in have["strings"]]
    if not todo:
        print("Interface words: nothing new")
        return 0
    sys.path.insert(0, str(ROOT))
    import os

    from radar.config import load
    from radar.llm.anthropic_llm import AnthropicSummarizer

    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("Interface words: no API key, skipped")
        return 0
    cfg = load(ROOT / "config.toml")
    llm = AnthropicSummarizer()
    got = llm.translate_ui_my(todo, cfg.burmese_model)
    have["strings"].update(got)
    have["model"] = cfg.burmese_model
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(have, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    tin, tout = llm.usage.get(cfg.burmese_model, [0, 0])
    print(
        f"Interface words: {len(got)} of {len(todo)} translated ({tin} input, {tout} output tokens, ${llm.cost(cfg.burmese_model):.3f})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
