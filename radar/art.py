"""Generated card art with FLUX.1 [schnell] on Cloudflare Workers AI.

FLUX.1 [schnell] is released under Apache 2.0 for personal, scientific and commercial use.
Cloudflare's free plan gives 10,000 neurons a day; one 1024x1024 image at 4 steps costs about
4 tiles x 4.8 + 4 steps x 9.6 = 57.6 neurons, so roughly 170 images a day. The collector runs four
times a day and makes at most ``per_run`` images each time, which keeps it well inside that.

Only stories without a real licensed image get art. Any failure (no keys, rate limit, the daily
allowance used up, a bad response) stops the step quietly and the site shows the colour art.
Prompts never name products or include numbers, because FLUX draws text badly.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import logging
import os
import re
import urllib.error
import urllib.request
from pathlib import Path

from .models import Item

log = logging.getLogger(__name__)

MODEL = "@cf/black-forest-labs/flux-1-schnell"
URL = "https://api.cloudflare.com/client/v4/accounts/{account}/ai/run/" + MODEL
NEURONS_PER_IMAGE = 57.6
OUT_W, OUT_H = 960, 540

STYLE = {
    "frontier": "glowing neural network core floating in a dark violet void, soft volumetric light",
    "open": "an open glass box releasing streams of light particles, emerald and teal tones",
    "omni": "sound waves and light ribbons flowing around a glowing sphere, cyan and blue",
    "vlm": "a sleek robot arm and camera eye in a calm lab, warm amber light, shallow depth of field",
    "media": "flowing paint, film frames and colour gradients swirling together, magenta and orange",
    "agents": "many small glowing nodes linked by bright paths like a city at night, indigo and gold",
    "research": "elegant geometric diagrams and glowing curves on dark paper, blue and white",
    "other": "a modern data centre corridor with soft blue light and reflections",
}
TAIL = (
    "Editorial illustration for a technology news site, abstract, cinematic lighting, depth, "
    "high detail, clean composition. No text, no letters, no words, no numbers, no logos, "
    "no watermark, no signature."
)
_NAMEISH = re.compile(r"\S*\d\S*|\b[A-Z]{2,}\S*|\b\w*[a-z][A-Z]\w*\b|\([^)]*\)")


def concept(item: Item) -> str:
    """The story's idea in plain words, with product names and numbers taken out."""
    text = item.what or item.title
    text = _NAMEISH.sub("", text)
    text = re.sub(r"\s+([,.;:])", r"\1", re.sub(r"\s{2,}", " ", text)).strip(" ,.;:-")
    return text[:300]


def prompt_for(item: Item) -> str:
    return f"{STYLE.get(item.area, STYLE['other'])}. The idea: {concept(item)}. {TAIL}"


def art_path(item: Item) -> str:
    return f"art/{hashlib.sha1(item.id.encode()).hexdigest()[:14]}.webp"


def _shrink(data: bytes) -> tuple[bytes, str]:
    """Crop to 16:9 and save as WebP when Pillow is installed; otherwise keep the JPEG."""
    try:
        from PIL import Image
    except ImportError:
        return data, "jpg"
    im = Image.open(io.BytesIO(data)).convert("RGB")
    w, h = im.size
    th = int(w * OUT_H / OUT_W)
    if th < h:
        top = (h - th) // 2
        im = im.crop((0, top, w, top + th))
    im = im.resize((OUT_W, OUT_H), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "WEBP", quality=80, method=6)
    return buf.getvalue(), "webp"


class LimitReached(RuntimeError):
    pass


def _call(account: str, token: str, prompt: str, seed: int, timeout: float = 90) -> bytes:
    body = json.dumps({"prompt": prompt, "steps": 4}).encode()  # this model takes no seed
    req = urllib.request.Request(
        URL.format(account=account),
        data=body,
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            out = json.loads(r.read(20_000_000))
    except urllib.error.HTTPError as e:
        detail = e.read(2000).decode("utf-8", "replace")
        if e.code == 429 or "3036" in detail or "neurons" in detail.lower():
            raise LimitReached(f"{e.code} {detail[:200]}") from None
        raise RuntimeError(f"HTTP {e.code}: {detail[:200]}") from None
    img = (out.get("result") or {}).get("image") if isinstance(out, dict) else None
    if not img:
        raise RuntimeError(f"no image in response: {str(out)[:200]}")
    return base64.b64decode(img)


def generate(items: list[Item], docs_dir: str | Path, per_run: int, caller=None) -> int:
    """Make art for up to ``per_run`` stories that have neither a real image nor art yet."""
    if per_run <= 0:
        return 0
    account = os.environ.get("CLOUDFLARE_ACCOUNT_ID", "").strip()
    token = os.environ.get("CLOUDFLARE_API_TOKEN", "").strip()
    if not caller and not (account and token):
        log.info("Card art: no Cloudflare keys, keeping colour art")
        return 0
    call = caller or (lambda p, s: _call(account, token, p, s))
    docs = Path(docs_dir)
    todo = sorted(
        (i for i in items if not i.image and not i.art),
        key=lambda i: (i.hot, i.date, i.score),
        reverse=True,
    )[:per_run]
    made = 0
    for it in todo:
        seed = int(hashlib.sha1(it.id.encode()).hexdigest()[:8], 16) % 1_000_000
        try:
            data, ext = _shrink(call(prompt_for(it), seed))
        except LimitReached as e:
            log.warning("Card art: daily limit reached, stopping (%s)", e)
            break
        except Exception as e:
            log.warning("Card art for %s failed: %s", it.id, e)
            continue
        rel = art_path(it)
        if ext != "webp":
            rel = rel[: -len("webp")] + ext
        (docs / rel).parent.mkdir(parents=True, exist_ok=True)
        (docs / rel).write_bytes(data)
        it.art = rel
        made += 1
    log.info("Card art: made %d (about %.0f neurons)", made, made * NEURONS_PER_IMAGE)
    return made
