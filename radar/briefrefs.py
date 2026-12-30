"""Which stories a briefing talks about, so the site can link them ("Read more") with their sources.

New briefings get their story ids from the model that writes them. Older ones, and any briefing whose
writer gave none, are matched by the names in the text: a story counts only when a distinctive name
from its title (like "Coding-WAM" or "Compass 1") appears in the briefing and belongs to no other story
from the same days. Anything unsure is left out rather than guessed.
"""

from __future__ import annotations

import html
import json
import re
from datetime import date, timedelta
from pathlib import Path

# Names too common to point at one story on their own
COMMON = {
    "OpenAI",
    "Anthropic",
    "Google",
    "DeepMind",
    "Meta",
    "NVIDIA",
    "Nvidia",
    "Microsoft",
    "Apple",
    "Amazon",
    "Claude",
    "GPT",
    "Gemini",
    "Llama",
    "Qwen",
    "Mistral",
    "xAI",
    "Grok",
    "AI",
    "GPU",
    "GPUs",
    "GB",
    "RTX",
    "LLM",
    "VLM",
    "VLA",
    "VLMs",
    "VLAs",
    "LLMs",
    "API",
    "US",
    "UK",
    "EU",
    "CEO",
    "HF",
    "MoE",
    "RL",
    "SOTA",
    "Hugging",
    "Face",
    "GitHub",
    "arXiv",
    "TPU",
    "CUDA",
    "ROS",
    "ROS2",
    "Reuters",
    "China",
    "Japan",
}
TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9.+\-]*[A-Za-z0-9+]|[A-Za-z0-9]")


GENERIC = {
    "Study",
    "Japan",
    "Singapore",
    "North",
    "South",
    "Researcher",
    "Researchers",
    "Trump",
    "Dutch",
    "Suspected",
    "New",
    "The",
    "A",
    "An",
    "Report",
    "Reports",
    "How",
    "Why",
    "What",
    "Viral",
    "Paper",
}


def _distinctive(tok: str) -> bool:
    if tok in COMMON or len(tok) < 3:
        return False
    has_digit = any(c.isdigit() for c in tok) and any(c.isalpha() for c in tok)
    camel = any(c.isupper() for c in tok[1:]) and any(c.islower() for c in tok)
    caps = tok.isupper() and tok.isalpha() and len(tok) >= 4
    hyphen = "-" in tok and (any(c.isupper() for c in tok) or any(c.isdigit() for c in tok))
    return has_digit or camel or caps or hyphen


def _namey(word: str) -> bool:
    return bool(word) and (
        word[0].isupper() or word[0].isdigit() or _distinctive(word) or re.fullmatch(r"v\d[\w.]*", word) is not None
    )


def names(title: str) -> list[str]:
    """Names in a story title that could identify it: leading runs of capitalised words that carry a
    digit, a distinctive token or at least two words (like "Litchi World" or "Compass 1"), and any
    distinctive token such as a model name with digits, hyphens or inner capitals."""
    out: list[str] = []
    words = [w.strip(",:;()\"'’") for w in re.split(r"\s+", title.strip())]
    if words and words[0] not in GENERIC and words[0] not in COMMON:
        for k in range(1, min(4, len(words)) + 1):
            run = words[:k]
            if not all(_namey(w) for w in run):
                break
            phrase = " ".join(run)
            if len(phrase) >= 4 and (k >= 2 or any(_distinctive(w) for w in run)) and phrase not in out:
                out.append(phrase)
    for t in TOKEN.findall(title):
        if _distinctive(t) and t not in out:
            out.append(t)
    return out


def _window(d: dict) -> tuple[str, str]:
    end = date.fromisoformat(d["date"])
    start = end - timedelta(days=7 if d.get("type") == "weekly" else 1)
    return start.isoformat(), end.isoformat()


def archive(docs: Path) -> list[dict]:
    """Stories that left the front list but still have a share page."""
    out = []
    for page in (Path(docs) / "s").glob("*/index.html"):
        text = page.read_text(encoding="utf-8", errors="ignore")
        m_id = re.search(r'"id": "([^"]+)"', text)
        m_t = re.search(r'<meta property="og:title" content="([^"]*)"', text)
        m_d = re.search(r'<div class="meta">[^<]*?(\d{4}-\d{2}-\d{2})', text)
        m_u = re.search(r'<a class="btn ghost" href="([^"]+)"', text)
        m_s = re.search(r"via ([^<·]+)</div>", text)
        if m_id and m_t and m_d:
            out.append(
                {
                    "id": html.unescape(m_id.group(1)),
                    "title": html.unescape(m_t.group(1)),
                    "date": m_d.group(1),
                    "url": html.unescape(m_u.group(1)) if m_u else "",
                    "src": html.unescape(m_s.group(1)).strip() if m_s else "",
                }
            )
    return out


def ref(story: dict) -> dict:
    return {k: story.get(k, "") for k in ("id", "title", "url", "src")}


def fill_urls(digests: list[dict], items: list[dict]) -> int:
    """Give briefing sources the source link their story has gained since. Returns how many."""
    by_id = {i["id"]: i for i in items if i.get("url")}
    n = 0
    for d in digests:
        for r in d.get("refs") or []:
            it = by_id.get(r.get("id"))
            if it and not r.get("url"):
                r["url"] = it["url"]
                n += 1
    return n


def match(d: dict, pool: list[dict]) -> list[dict]:
    """Stories from the briefing's days whose names appear in its English text, in reading order."""
    text = " ".join([d.get("lead", ""), d.get("trend", ""), d.get("focus") or d.get("vlm") or ""])
    lo, hi = _window(d)
    cands = [s for s in pool if lo <= (s.get("seen") or s.get("date") or "") <= hi]
    hits: dict[str, list[tuple[int, dict]]] = {}
    for s in cands:
        for n in names(s.get("title", "")):
            m = re.search(r"(?<![\w-])" + re.escape(n) + r"(?![\w-])", text)
            if m:
                hits.setdefault(n, []).append((m.start(), s))
    chosen: dict[str, tuple[int, dict]] = {}
    for _n, found in hits.items():
        ids = {s["id"] for _, s in found}
        if len(ids) != 1:  # the same name fits more than one story: unsure, leave it out
            continue
        pos, s = found[0]
        if s["id"] not in chosen or pos < chosen[s["id"]][0]:
            chosen[s["id"]] = (pos, s)
    return [ref(s) for _, s in sorted(chosen.values(), key=lambda x: x[0])]


def add_refs(digests: list[dict], items: list[dict], docs: Path) -> int:
    """Fill ``refs`` on briefings that have none yet. Returns how many briefings got at least one."""
    todo = [d for d in digests if "refs" not in d and d.get("date") and d.get("lead")]
    if not todo:
        return 0
    have = {i["id"] for i in items}
    pool = list(items) + [s for s in archive(docs) if s["id"] not in have]
    by_id = {s["id"]: s for s in pool}
    n = 0
    for d in todo:
        ids = d.pop("ids", None)
        if ids:
            d["refs"] = [ref(by_id[i]) for i in ids if i in by_id]
        else:
            d["refs"] = match(d, pool)
        n += bool(d["refs"])
    return n


if __name__ == "__main__":  # print what would be matched, without saving
    import sys

    docs = Path(sys.argv[1] if len(sys.argv) > 1 else "docs")
    doc = json.loads((docs / "news.json").read_text(encoding="utf-8"))
    ds = [dict(d) for d in doc["digests"]]
    for d in ds:
        d.pop("refs", None)
    add_refs(ds, doc["items"], docs)
    for d in ds:
        print(d["type"], d["date"], len(d["refs"]), [r["title"][:40] for r in d["refs"]])
