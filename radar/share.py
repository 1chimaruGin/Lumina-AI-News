"""Share pages: one small static page per story and briefing, so a shared link gets its own preview.

The site itself is one page with hash routes (``#/s/<id>``), and link previews (Facebook, Messenger,
Viber, Telegram, X, LinkedIn) never see what follows ``#``. So each story also gets
``s/<slug>/index.html`` (and ``s/<slug>/my/index.html`` in Burmese) with its own Open Graph title,
summary and picture. The page holds the story itself, so a shared link keeps working after the story
leaves the site; while the story is still on the site, the page forwards readers to it.
"""

from __future__ import annotations

import html
import json
import re
from pathlib import Path

SITE_URL = "https://1chimarugin.github.io/Lumina-AI-News/"
DEFAULT_IMAGE = "assets/share-default.jpg"
IMG_DIR = "share/img"
W, H = 1200, 630


def slug(item_id: str) -> str:
    """Stable, unique, address-safe name for a story id such as ``hf:Org/Model``."""
    clean = re.sub(r"[^a-z0-9]+", "-", item_id.lower()).strip("-")[:80].strip("-")
    return f"{clean}-{fnv(item_id)}"


def fnv(text: str) -> str:
    """32-bit FNV-1a of the UTF-8 bytes, as 8 hex digits. docs/index.html has the same function."""
    h = 0x811C9DC5
    for b in text.encode("utf-8"):
        h = ((h ^ b) * 0x01000193) & 0xFFFFFFFF
    return f"{h:08x}"


def brief_slug(d: dict) -> str:
    return f"{d.get('type', 'brief')}-{d.get('date', '')}"


def story_path(item_id: str, lang: str = "en", share: str = "") -> str:
    """Address of a story's share page under the site. ``share`` is the page's folder as ``build``
    set it (``s/2026-12/31/<slug>/``); without it, the flat ``s/<slug>/`` that older stories keep."""
    return (share or f"s/{slug(item_id)}/") + ("my/" if lang == "my" else "")


WHERE = "s/where.json"  # slug -> "YYYY-MM/DD" for every story page in a day folder; read by s/index.html


def _day(seen: str, today: str) -> str:
    d = seen if re.fullmatch(r"\d{4}-\d{2}-\d{2}", seen or "") else today
    return f"{d[:7]}/{d[8:10]}"


def share_folder(docs: Path, item_id: str, seen: str, today: str, where: dict) -> str:
    """Folder of a story's share page. A story that already has a flat page keeps it, so links already
    shared keep working and no story gets two addresses. New stories go in month and day folders,
    because GitHub allows at most 3,000 entries in one folder."""
    s = slug(item_id)
    if (docs / "s" / s).is_dir():
        return f"s/{s}/"
    where.setdefault(s, _day(seen, today))
    return f"s/{where[s]}/{s}/"


RESOLVER = """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="robots" content="noindex">
<title>Lumina AI News</title></head><body><p>Opening the story…</p><script>
(function(){var k=(new URLSearchParams(location.search).get("k")||"").replace(/[^a-z0-9-]/g,""),b=location.pathname.replace(/[^/]*$/,"");
function go(w){location.replace(k?(b+(w&&w[k]?w[k]+"/":"")+k+"/"):b+"../")}
fetch(b+"where.json",{cache:"no-store"}).then(function(r){return r.json()}).then(go).catch(function(){go(null)});})();
</script></body></html>
"""


def _esc(text: object) -> str:
    return html.escape(str(text or ""), quote=True)


def _safe_url(url: str) -> str:
    return url if re.fullmatch(r"https://[^\s\"'<>]+", url or "") else ""


SITE_NAMES = {
    "huggingface.co": "Hugging Face",
    "arxiv.org": "arXiv",
    "github.com": "GitHub",
    "openai.com": "OpenAI",
    "anthropic.com": "Anthropic",
    "x.com": "X",
    "youtube.com": "YouTube",
    "blog.google": "Google",
    "deepmind.google": "Google DeepMind",
    "nvidia.com": "NVIDIA",
    "techcrunch.com": "TechCrunch",
    "theverge.com": "The Verge",
    "reuters.com": "Reuters",
    "bloomberg.com": "Bloomberg",
}


def site_name(url: str) -> str:
    """A short name for the site a source link goes to, e.g. Hugging Face, arXiv, or the bare host."""
    from urllib.parse import urlparse

    host = (urlparse(url).hostname or "").removeprefix("www.")
    return SITE_NAMES.get(host) or SITE_NAMES.get(".".join(host.split(".")[-2:])) or host


def source_links(item: dict) -> list[dict]:
    """Every source a story names, as [{name, url}]: its list when it has several, else its one link."""
    many = [
        {"name": x.get("name") or site_name(x["url"]), "url": x["url"]}
        for x in item.get("urls") or []
        if isinstance(x, dict) and _safe_url(x.get("url", ""))
    ]
    if len(many) > 1:
        return many
    url = _safe_url(item.get("url", "")) or (many[0]["url"] if many else "")
    name = many[0]["name"] if many and many[0]["url"] == url else site_name(url)
    return [{"name": name, "url": url}] if url else []


def _clip(text: str, n: int = 200) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= n else text[: n - 1].rsplit(" ", 1)[0] + "…"


def _burmese(item: dict) -> dict | None:
    my = item.get("my") or {}
    return my if my.get("title") and isinstance(my.get("points"), list) and my["points"] else None


def card_image(docs: Path, item: dict) -> str:
    """Site-relative path or https address of the 1200x630 preview picture for a story."""
    img = item.get("image") or {}
    if isinstance(img, dict) and _safe_url(img.get("url", "")):
        return img["url"]  # an open-licence figure, already shown on the site from this address
    art = item.get("art") or ""
    src = docs / art
    if not art or not src.is_file():
        return DEFAULT_IMAGE
    out_rel = f"{IMG_DIR}/{Path(art).stem}.jpg"
    if not (docs / out_rel).is_file():  # new pictures go in day folders, like the pages
        out_rel = f"{IMG_DIR}/{_day(item.get('seen') or item.get('date') or '', __import__('datetime').date.today().isoformat())}/{Path(art).stem}.jpg"
    out = docs / out_rel
    if not out.is_file():
        try:
            from PIL import Image

            with Image.open(src) as im:
                im = im.convert("RGB")
                scale = max(W / im.width, H / im.height)
                im = im.resize((round(im.width * scale), round(im.height * scale)), Image.LANCZOS)
                left, top = (im.width - W) // 2, (im.height - H) // 2
                out.parent.mkdir(parents=True, exist_ok=True)
                im.crop((left, top, left + W, top + H)).save(out, "JPEG", quality=74, optimize=True, progressive=True)
        except Exception:  # noqa: BLE001 - a missing preview picture must not stop the run
            return DEFAULT_IMAGE
    return out_rel


def _abs(site: str, rel: str) -> str:
    return rel if rel.startswith("https://") else site + rel


CSS = """:root{color-scheme:light dark;--bg:light-dark(#f6f5f1,#0d0e11);--card:light-dark(#fff,#16181d);
--ink:light-dark(#16171a,#ecebe7);--mute:light-dark(#6c6e75,#8d8f96);--rule:light-dark(#e6e3dc,#25282f);
--brand:light-dark(#8a5a17,#e3b566);--glass:light-dark(rgba(255,255,255,.62),rgba(22,24,29,.58))}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);
font:16px/1.6 system-ui,-apple-system,"Segoe UI",Roboto,"Noto Sans Myanmar","Myanmar Text",sans-serif}
main{max-width:720px;margin:0 auto;padding:0 16px 48px}a{color:var(--ink)}
.top{position:sticky;top:0;display:flex;align-items:center;justify-content:space-between;gap:12px;margin:0 -16px 18px;
padding:10px 16px;background:var(--glass);backdrop-filter:blur(18px);-webkit-backdrop-filter:blur(18px);
border-bottom:1px solid var(--rule);font-weight:600;font-size:14px}
.top a{text-decoration:none;display:inline-flex;align-items:center;gap:8px}.top a:first-child{font-weight:700;font-size:16px}
.top img{width:28px;height:28px;border-radius:50%;aspect-ratio:1;background:none}
h1{font-size:clamp(24px,6vw,34px);line-height:1.2;margin:6px 0 10px;letter-spacing:-.01em}
.meta{color:var(--mute);font-size:14px;margin-bottom:14px}.pic,main>img[width="1200"]{width:100%;height:auto;border-radius:16px;display:block;
aspect-ratio:1200/630;object-fit:cover;background:var(--rule)}.cap{color:var(--mute);font-size:12.5px;margin:6px 0 16px}
.box{background:var(--card);border:1px solid var(--rule);border-radius:16px;padding:14px 18px;margin:16px 0}
.box b{display:block;margin-bottom:4px;font-size:12px;letter-spacing:.08em;text-transform:uppercase;color:var(--mute)}
ul{margin:0;padding-left:20px}li{margin:4px 0}
.acts{display:flex;flex-wrap:wrap;gap:8px;margin-top:8px}
.btn{display:inline-flex;align-items:center;height:40px;padding:0 18px;border-radius:999px;background:var(--ink);color:var(--bg);
font-weight:600;font-size:14.5px;text-decoration:none;border:1px solid var(--ink);margin:8px 8px 0 0}
.acts .btn{margin:0}
.src{margin:4px 0 16px}.src .sn{opacity:.72;font-weight:500}.meta a{color:inherit}
.ghost{background:var(--card);color:var(--ink);border-color:var(--rule)}
.note{color:var(--mute);font-size:14px}
.refs{margin:8px 0 0;padding-left:22px}.refs li{margin:10px 0}.refs a.t{font-weight:600;text-decoration:none}
.refs .s{display:block;color:var(--mute);font-size:13.5px}.refs .s a{color:var(--brand);text-decoration:none;font-weight:600}
h2{font-size:18px;margin:24px 0 4px}
html[lang=my] body{font-family:"Noto Sans","Noto Sans Myanmar","Myanmar Text",sans-serif;line-height:1.85}
html[lang=my] h1,html[lang=my] h2{font-family:"Noto Serif","Noto Serif Myanmar","Noto Sans Myanmar",serif;line-height:1.55;letter-spacing:0}
html[lang=my] h1{font-size:clamp(21px,5.2vw,30px)}
html[lang=my] .box b{letter-spacing:0;text-transform:none;font-size:13.5px}
.byme{display:flex;flex-wrap:wrap;align-items:center;gap:12px 14px;margin:28px 0 0;padding:14px 16px;border:1px solid var(--rule);border-radius:20px;background:var(--card)}
.byme img{width:48px;height:48px;border-radius:50%}.byme div{flex:1;min-width:180px}.byme .k{display:block;font-size:12.5px;color:var(--mute)}
.byme .n{font-weight:700;font-size:17px;color:var(--ink);text-decoration:none}.byme p{margin:2px 0 0;font-size:14px}"""
MY_FONTS = (
    '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Noto+Sans+Myanmar:wght@400;600'
    "&family=Noto+Serif+Myanmar:wght@600;700&family=Noto+Sans:wght@400;600&family=Noto+Serif:wght@600;700"
    '&display=swap">'
)


GH_URL = "https://github.com/1chimaruGin"
GH_AV = "https://avatars.githubusercontent.com/u/35499653?v=4&s=96"
BYME_TEXT = {
    "en": (
        "Built by",
        "Lumina AI News is an open-source project. See the code and more projects on GitHub.",
        "Follow on GitHub",
    ),
    "my": (
        "ဖန်တီးသူ",
        "Lumina AI News သည် open-source project တစ်ခု ဖြစ်သည်။ Code နှင့် အခြား project များကို GitHub တွင် ကြည့်ရှုနိုင်သည်။",
        "GitHub တွင် Follow လုပ်ရန်",
    ),
}


def byme(lang: str = "en") -> str:
    """The "Built by" card with a link to the owner's GitHub, at the end of every share page."""
    k, t, b = BYME_TEXT.get(lang, BYME_TEXT["en"])
    return (
        f'<aside class="byme"><img src="{GH_AV}" width="48" height="48" alt="" loading="lazy" referrerpolicy="no-referrer">'
        f'<div><span class="k">{_esc(k)}</span><a class="n" href="{GH_URL}" rel="noopener">1chimaruGin</a><p>{_esc(t)}</p></div>'
        f'<a class="btn gh" href="{GH_URL}" rel="noopener">{_esc(b)}</a></aside>'
    )


def _page(*, lang: str, title: str, desc: str, url: str, image: str, body: str, forward: str, item_id: str) -> str:
    locale = "my_MM" if lang == "my" else "en_US"
    data = json.dumps({"id": item_id, "to": forward, "lang": lang})
    return f"""<!doctype html>
<html lang="{lang}">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{_esc(title)} · Lumina AI News</title>
<meta name="description" content="{_esc(desc)}">
<link rel="canonical" href="{_esc(url)}">
<meta property="og:site_name" content="Lumina AI News">
<meta property="og:type" content="article">
<meta property="og:locale" content="{locale}">
<meta property="og:title" content="{_esc(title)}">
<meta property="og:description" content="{_esc(desc)}">
<meta property="og:url" content="{_esc(url)}">
<meta property="og:image" content="{_esc(image)}">
<meta property="og:image:alt" content="{_esc(title)}">
<meta name="twitter:card" content="summary_large_image">
<meta name="twitter:title" content="{_esc(title)}">
<meta name="twitter:description" content="{_esc(desc)}">
<meta name="twitter:image" content="{_esc(image)}">
<link rel="icon" href="{SITE_URL}assets/brand/favicon.ico" sizes="any">
<link rel="apple-touch-icon" href="{SITE_URL}assets/brand/apple-touch-icon.png">
{MY_FONTS if lang == "my" else ""}<style>{CSS}</style>
</head>
<body>
<main>
{body}
{byme(lang)}
</main>
<script>
(function(){{var d={data};
fetch("{SITE_URL}news.json",{{cache:"no-store"}}).then(function(r){{return r.json()}}).then(function(j){{
var on=!d.id||(j.items||[]).some(function(i){{return i.id===d.id}});
if(on){{try{{localStorage.setItem("lumina-lang",d.lang)}}catch(e){{}}location.replace(d.to)}}
}}).catch(function(){{}});}})();
</script>
</body>
</html>
"""


def story_page(item: dict, lang: str, image: str, site: str = SITE_URL) -> str:
    my = _burmese(item) if lang == "my" else None
    title = (my or item).get("title", "")
    points = (my or item).get("points") or []
    what = item.get("what", "")
    desc = _clip(" ".join(points) if my else (what or " ".join(points)))
    url = site + story_path(item["id"], lang, item.get("share", ""))
    forward = site + "#/s/" + _url_part(item["id"])
    links = source_links(item)
    read = "မူရင်းကို ဖတ်ရန်" if my else "Read the source"
    src_row = (
        '<div class="acts src">'
        + "".join(
            f'<a class="btn" href="{_esc(x["url"])}" rel="noopener">{read}<span class="sn"> · {_esc(x["name"])}</span>&nbsp;↗</a>'
            for x in links
        )
        + "</div>"
        if links
        else ""
    )
    via = _esc(item.get("src") or "")
    if via and len(links) == 1:
        via = f'<a href="{_esc(links[0]["url"])}" rel="noopener">{via}</a>'
    img = item.get("image") if isinstance(item.get("image"), dict) else None
    if img and image.startswith("https://"):
        cap = f"{img.get('credit') or 'Image'}. Licence: {img.get('license', '')}."
    elif item.get("art"):
        cap = "Illustration made by AI to go with this story. It is not a real photo or figure."
    else:
        cap = ""
    short = "အကျဉ်းချုပ်" if my else "In short"
    bits = [
        f'<div class="top"><a href="{_esc(site)}"><img src="{_esc(site)}assets/brand/logo-64.png" alt="" width="28" height="28">Lumina AI News</a><a href="{_esc(forward)}">Open on the site →</a></div>',
        f"<h1>{_esc(title)}</h1>",
        f'<div class="meta">{_esc(item.get("org") or "")}{" · " if item.get("org") else ""}{_esc(item.get("date", ""))}'
        f"{' · via ' + via if via else ''}</div>",
        f'<img class="pic" src="{_esc(_abs(site, image))}" alt="" width="1200" height="630" onerror="this.remove()">',
        f'<p class="cap">{_esc(cap)}</p>' if cap else "",
        f'<div class="box"><b>{short}</b><ul>{"".join(f"<li>{_esc(p)}</li>" for p in points)}</ul></div>'
        if points
        else "",
        src_row,
        f"<p>{_esc(what)}</p>" if what and not my else "",
        f'<p class="note">{_esc(item.get("pcnote"))}</p>' if item.get("pcnote") else "",
        '<div class="acts">' + f'<a class="btn" href="{_esc(forward)}">Read on Lumina AI News</a>' + "</div>",
        '<p class="note">Headline and bullets translated into Burmese by Claude. Other text is in English.</p>'
        if my
        else "",
    ]
    return _page(
        lang=lang,
        title=title,
        desc=desc,
        url=url,
        image=_abs(site, image),
        body="\n".join(b for b in bits if b),
        forward=forward,
        item_id=item["id"],
    )


def brief_page(
    d: dict, site: str = SITE_URL, focus_label: str = "Focus", lang: str = "en", ui: dict | None = None
) -> str:
    """Share page of one briefing. With lang "my" it uses the briefing's Burmese copy and the Burmese
    interface words (``ui``), falling back to English labels where a word has no Burmese yet."""
    ui = ui or {}
    my = d.get("my") if lang == "my" else None
    t = (lambda s: ui.get(s, s)) if my else (lambda s: s)
    kind = t("The week in AI" if d.get("type") == "weekly" else "Daily AI briefing")
    when = d.get("period") or d.get("date", "")
    title = f"{kind}: {when}"
    url = f"{site}b/{brief_slug(d)}/" + ("my/" if my else "")
    forward = site + "#/b/" + _url_part(f"{d.get('type', 'brief')}-{d.get('date', '')}")
    src = my or d
    refs = [x for x in d.get("refs") or [] if x.get("id")]
    ref_html = ""
    if refs:
        rows = []
        for x in refs:
            here = site + story_path(x["id"], share=x.get("share", ""))
            orig = _safe_url(x.get("url", ""))
            rows.append(
                f'<li><a class="t" href="{_esc(here)}">{_esc(x.get("title"))}</a><span class="s">'
                + (_esc(x.get("src")) if x.get("src") else "")
                + (
                    f'{" · " if x.get("src") else ""}<a href="{_esc(orig)}" rel="noopener">{_esc(t("Original source"))} ↗</a>'
                    if orig
                    else ""
                )
                + "</span></li>"
            )
        ref_html = f'<h2>{_esc(t("Stories in this briefing"))}</h2><ol class="refs">{"".join(rows)}</ol>'
    focus = src.get("focus") or (None if my else d.get("vlm"))
    body = "\n".join(
        b
        for b in [
            f'<div class="top"><a href="{_esc(site)}"><img src="{_esc(site)}assets/brand/logo-64.png" alt="" width="28" height="28">Lumina AI News</a><a href="{_esc(forward)}">{_esc(t("All briefings"))} →</a></div>',
            f"<h1>{_esc(title)}</h1>",
            f'<img class="pic" src="{_esc(site + DEFAULT_IMAGE)}" alt="" width="1200" height="630">',
            f"<p><b>{_esc(src.get('lead'))}</b></p>",
            (
                "<ul>"
                + "".join(
                    f"<li><b>{_esc(b.get('head'))}.</b> {_esc(b.get('text'))}</li>" for b in src.get("blocks") or []
                )
                + "</ul>"
            )
            if src.get("blocks")
            else "",
            f"<p>{_esc(src.get('trend'))}</p>" if src.get("trend") else "",
            f"<p><b>{_esc(t(focus_label))}.</b> {_esc(focus)}</p>" if focus else "",
            ref_html,
            f'<div class="acts"><a class="btn" href="{_esc(forward)}">{_esc(t("Read more"))} →</a></div>',
            f'<p class="note">{_esc(t("Translated into Burmese by Claude."))}</p>' if my else "",
        ]
        if b
    )
    return _page(
        lang=lang if my else "en",
        title=title,
        desc=_clip(src.get("lead", "")),
        url=url,
        image=site + DEFAULT_IMAGE,
        body=body,
        forward=forward,
        item_id="",
    )


def _url_part(text: str) -> str:
    """Same as JavaScript's encodeURIComponent, which the site uses in its links."""
    from urllib.parse import quote

    return quote(text, safe="-_.!~*'()")


def _write(path: Path, text: str) -> bool:
    if path.is_file() and path.read_text(encoding="utf-8") == text:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return True


KEEP_DAYS = 30  # a preview picture no story on the site uses is deleted after this many days


def _prune_images(docs: Path, used: set[str], today: str, index_path: Path) -> int:
    """Keep the share folder from growing forever: forget preview pictures that no story on the site
    has used for KEEP_DAYS. Pages of old stories stay; their picture is hidden when it is gone."""
    from datetime import date

    try:
        seen = json.loads(index_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        seen = {}
    for rel in used:
        seen[rel] = today
    removed = 0
    folder = docs / IMG_DIR
    for f in sorted(folder.rglob("*.jpg")) if folder.is_dir() else []:
        rel = f.relative_to(docs).as_posix()
        last = seen.setdefault(rel, today)
        if rel not in used and (date.fromisoformat(today) - date.fromisoformat(last)).days > KEEP_DAYS:
            f.unlink()
            seen.pop(rel, None)
            removed += 1
    for d in sorted(folder.rglob("*"), reverse=True) if folder.is_dir() else []:
        if d.is_dir() and not any(d.iterdir()):
            d.rmdir()
    seen = {k: v for k, v in seen.items() if (docs / k).is_file()}
    index_path.parent.mkdir(parents=True, exist_ok=True)
    index_path.write_text(json.dumps(dict(sorted(seen.items())), indent=0) + "\n", encoding="utf-8")
    return removed


def restyle_old(docs: Path) -> int:
    """Pages of stories that left the site are kept; give them the current look."""
    n = 0
    for page in list((docs / "s").glob("**/index.html")) + list((docs / "b").glob("**/index.html")):
        html = page.read_text(encoding="utf-8")
        if CSS in html:
            continue
        new = re.sub(r"<style>.*?</style>", lambda m: "<style>" + CSS + "</style>", html, count=1, flags=re.S)
        new = new.replace(
            f'<div class="top"><a href="{SITE_URL}">Lumina AI News</a>',
            f'<div class="top"><a href="{SITE_URL}"><img src="{SITE_URL}assets/brand/logo-64.png" alt="" width="28" height="28">Lumina AI News</a>',
        )
        if 'class="byme"' not in new and "</main>" in new:
            new = new.replace("</main>", byme("my" if '<html lang="my"' in new else "en") + "\n</main>", 1)
        if new != html:
            page.write_text(new, encoding="utf-8")
            n += 1
    return n


def build(docs: Path, doc: dict, site: str = SITE_URL, today: str | None = None) -> int:
    """Write share pages for every story and briefing in ``doc``. Pages of stories that left the site
    stay, so links already shared keep working, and get the current look. Returns how many files changed."""
    from datetime import date

    docs = Path(docs)
    today = today or (doc.get("updated") or date.today().isoformat())[:10]
    changed = 0
    used: set[str] = set()
    where_file = docs / WHERE
    try:
        where = json.loads(where_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        where = {}
    folders = {}
    for item in doc.get("items", []):
        item["share"] = folders[item["id"]] = share_folder(docs, item["id"], item.get("seen") or "", today, where)
    for d in doc.get("digests", []):
        for r in d.get("refs") or []:
            if r.get("id"):
                s = slug(r["id"])
                r["share"] = folders.get(r["id"]) or (f"s/{where[s]}/{s}/" if s in where else f"s/{s}/")
    changed += _write(where_file, json.dumps(dict(sorted(where.items())), indent=0) + "\n")
    changed += _write(docs / "s" / "index.html", RESOLVER)
    for item in doc.get("items", []):
        image = card_image(docs, item)
        if image.startswith(IMG_DIR):
            used.add(image)
        changed += _write(
            docs / story_path(item["id"], share=item["share"]) / "index.html", story_page(item, "en", image, site)
        )
        if _burmese(item):
            changed += _write(
                docs / story_path(item["id"], "my", item["share"]) / "index.html", story_page(item, "my", image, site)
            )
    label = doc.get("focus_label") or "Focus"
    ui_file = docs / "i18n" / "my.json"
    ui = json.loads(ui_file.read_text(encoding="utf-8")).get("strings", {}) if ui_file.is_file() else {}
    for d in doc.get("digests", []):
        if d.get("date") and d.get("lead"):
            changed += _write(docs / "b" / brief_slug(d) / "index.html", brief_page(d, site, label))
            my_page = docs / "b" / brief_slug(d) / "my" / "index.html"
            if (d.get("my") or {}).get("lead"):
                changed += _write(my_page, brief_page(d, site, label, "my", ui))
            elif my_page.is_file():  # its Burmese no longer matches the English: take it down
                my_page.unlink()
                changed += 1
    changed += _prune_images(docs, used, today, docs.parent / "data" / "share_images.json")
    changed += restyle_old(docs)
    return changed
