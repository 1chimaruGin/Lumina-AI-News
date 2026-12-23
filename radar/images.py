"""Find a real image for a story, but only where the licence clearly allows reuse.

Two sources qualify:

* **arXiv papers under an open licence** (CC BY, CC BY-SA or CC0). The licence comes from arXiv's
  own OAI-PMH record; the image is the paper's first figure in arXiv's HTML version.
* **Hugging Face model cards** whose repo licence is permissive (Apache 2.0, MIT, BSD, CC BY,
  CC BY-SA, CC0). Only images stored in that same repo count; pictures linked from elsewhere, and
  logos and badges, are skipped, because the repo licence does not cover them.

Everything else (news photos, lab blog images, papers under arXiv's default licence) keeps the
generated colour art. Images are linked, not copied, and every one carries a credit line.
"""

from __future__ import annotations

import logging
import re
import xml.etree.ElementTree as ET
from html.parser import HTMLParser
from urllib.parse import quote, urljoin, urlparse

from .http import Fetcher, HttpError
from .models import Item

log = logging.getLogger(__name__)

ARXIV_OAI = "https://oaipmh.arxiv.org/oai?verb=GetRecord&identifier=oai:arXiv.org:{id}&metadataPrefix=arXivRaw"
ARXIV_HTML = "https://arxiv.org/html/{id}{v}/"
HF = "https://huggingface.co"

# arXiv licence URL fragment -> short name. Only these allow reuse with credit.
ARXIV_OPEN = {
    "creativecommons.org/licenses/by/4.0": "CC BY 4.0",
    "creativecommons.org/licenses/by/3.0": "CC BY 3.0",
    "creativecommons.org/licenses/by-sa/4.0": "CC BY-SA 4.0",
    "creativecommons.org/publicdomain/zero/1.0": "CC0 1.0",
}
# Hugging Face licence ids that allow reuse of repo files with credit.
HF_OPEN = {
    "apache-2.0": "Apache 2.0",
    "mit": "MIT",
    "bsd-2-clause": "BSD 2-Clause",
    "bsd-3-clause": "BSD 3-Clause",
    "cc-by-4.0": "CC BY 4.0",
    "cc-by-sa-4.0": "CC BY-SA 4.0",
    "cc0-1.0": "CC0 1.0",
}
IMG_EXT = (".png", ".jpg", ".jpeg", ".webp", ".gif")
SKIP_NAME = re.compile(r"logo|badge|icon|avatar|qr[-_]?code|banner_small|favicon", re.I)
_ARXIV_ID = re.compile(r"^\d{4}\.\d{4,5}$")


def arxiv_id(item: Item) -> str:
    if item.kind != "paper":
        return ""
    pid = item.id.split(":", 1)[-1]
    return pid if _ARXIV_ID.match(pid) else ""


def arxiv_licence(xml: str) -> tuple[str, str]:
    """(short licence name or "", latest version like "v2") from an arXivRaw OAI record."""
    try:
        root = ET.fromstring(xml)
    except ET.ParseError:
        return "", ""
    lic, versions = "", []
    for el in root.iter():
        tag = el.tag.rsplit("}", 1)[-1]
        if tag == "license" and el.text:
            lic = el.text.strip()
        elif tag == "version" and el.get("version"):
            versions.append(el.get("version"))
    name = next((v for k, v in ARXIV_OPEN.items() if k in lic), "")
    return name, (versions[-1] if versions else "v1")


class _FigureFinder(HTMLParser):
    """First <img> inside a <figure> that is not tiny, in document order."""

    def __init__(self):
        super().__init__()
        self.depth = 0
        self.found: str = ""
        self.alt: str = ""

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "figure":
            self.depth += 1
        elif tag == "img" and self.depth and not self.found:
            src = (a.get("src") or "").strip()
            try:
                w = int(re.sub(r"\D", "", a.get("width") or "") or 0)
            except ValueError:
                w = 0
            if src and src.lower().endswith(IMG_EXT) and not SKIP_NAME.search(src) and (w == 0 or w >= 160):
                self.found, self.alt = src, (a.get("alt") or "").strip()

    def handle_endtag(self, tag):
        if tag == "figure" and self.depth:
            self.depth -= 1


def first_figure(html: str, base: str) -> str:
    p = _FigureFinder()
    try:
        p.feed(html)
    except Exception:  # malformed HTML: treat as no figure
        return ""
    if not p.found:
        return ""
    src = p.found
    if re.match(r"\d{4}\.\d{4,5}v\d+/", src):  # some pages give the path from /html/
        base = "https://arxiv.org/html/"
    url = urljoin(base, src)
    return url if urlparse(url).netloc == "arxiv.org" and url.startswith("https://") else ""


def paper_image(fetcher: Fetcher, item: Item) -> dict | None:
    pid = arxiv_id(item)
    if not pid:
        return None
    try:
        lic, version = arxiv_licence(fetcher.text(ARXIV_OAI.format(id=pid)))
    except HttpError as e:
        log.info("arXiv licence for %s: %s", pid, e)
        return None
    if not lic:
        return None
    base = ARXIV_HTML.format(id=pid, v=version)
    try:
        url = first_figure(fetcher.text(base), base)
    except HttpError:
        return None
    if not url:
        return None
    who = item.org if item.org and item.org not in ("Paper",) else "the authors"
    return {
        "url": url,
        "credit": f"Figure from the paper by {who}, arXiv {pid}",
        "license": lic,
        "source": f"https://arxiv.org/abs/{pid}",
    }


_MD_IMG = re.compile(r"!\[[^\]]*\]\(\s*<?([^)\s>]+)>?(?:\s+\"[^\"]*\")?\s*\)")
_HTML_IMG = re.compile(r"<img\b[^>]*?\bsrc\s*=\s*[\"']([^\"']+)[\"']", re.I)


def repo_image(card: str, repo: str) -> str:
    """First image in a model card that is a file inside ``repo`` itself."""
    prefix = f"{HF}/{repo}/"
    for m in sorted([*_MD_IMG.finditer(card), *_HTML_IMG.finditer(card)], key=lambda m: m.start()):
        src = m.group(1).strip()
        if src.startswith(("http://", "//")):
            continue
        if src.startswith("https://"):
            if not src.startswith(prefix):
                continue  # hosted elsewhere: the repo licence does not cover it
            path = src[len(prefix) :]
            for kind in ("resolve/", "blob/", "raw/"):
                if path.startswith(kind):
                    path = path[len(kind) :].split("/", 1)[-1]
                    break
            else:
                continue
        else:
            path = src.lstrip("./")
        path = path.split("?", 1)[0].split("#", 1)[0]
        if not path or ".." in path or not path.lower().endswith(IMG_EXT) or SKIP_NAME.search(path):
            continue
        return f"{HF}/{repo}/resolve/main/{quote(path)}"
    return ""


def model_image(fetcher: Fetcher, item: Item) -> dict | None:
    if item.kind != "model" or not item.id.startswith("hf:"):
        return None
    lic = HF_OPEN.get((item.license or "").lower())
    if not lic:
        return None
    repo = item.id[3:]
    try:
        card = fetcher.text(f"{HF}/{quote(repo)}/resolve/main/README.md")
    except HttpError:
        return None
    url = repo_image(card, repo)
    if not url:
        return None
    return {
        "url": url,
        "credit": f"Image from the {repo} model card",
        "license": lic,
        "source": f"{HF}/{repo}",
    }


def find_image(fetcher: Fetcher, item: Item) -> dict | None:
    try:
        return paper_image(fetcher, item) or model_image(fetcher, item)
    except Exception as e:  # never let an image lookup stop a run
        log.warning("Image lookup for %s failed: %s", item.id, e)
        return None


def add_images(fetcher: Fetcher, items: list[Item], today: str, limit: int = 80) -> int:
    """Look up images for papers and models not checked yet. Returns how many were found."""
    found = 0
    todo = [i for i in items if i.kind in ("paper", "model") and not i.image and "image_checked" not in i.extra]
    for it in todo[:limit]:
        img = find_image(fetcher, it)
        it.extra["image_checked"] = today
        if img:
            it.image = img
            found += 1
    log.info("Images: checked %d, found %d", min(len(todo), limit), found)
    return found
