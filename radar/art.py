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
import time
import urllib.error
import urllib.request
from pathlib import Path

from .models import Item

log = logging.getLogger(__name__)

MODEL = "@cf/black-forest-labs/flux-1-schnell"
URL = "https://api.cloudflare.com/client/v4/accounts/{account}/ai/run/" + MODEL
NEURONS_PER_IMAGE = 70  # measured: a full day of 10,000 ran out after about 147 images
OUT_W, OUT_H = 960, 540

STYLE = {
    "frontier": "glowing neural network core floating in a dark violet void, soft volumetric light",
    "open": "an open glass box releasing streams of light particles, emerald and teal tones",
    "omni": "sound waves and light ribbons flowing around a glowing sphere, cyan and blue",
    "vlm": "a sleek robot arm and camera eye in a calm lab, warm amber light, shallow depth of field",
    "media": "flowing paint, soft light ripples and colour gradients swirling together, magenta and orange",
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


def _call(account: str, token: str, prompt: str, seed: int, timeout: float = 90) -> bytes:  # noqa: ARG001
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


def _media_type(data: bytes) -> str:
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    return "image/jpeg"


GROK_URL = "https://api.grok.com/v1/images/generations"
GROK_MODEL = "grok-imagine-image-2.0"
GROK_USD = 0.04  # per image at 1K, low quality
LABEL = {"grok": "Grok Imagine Image 2.0", "flux": "FLUX.1 schnell"}


def _call_grok(token: str, prompt: str, timeout: float = 180) -> tuple[bytes, float]:
    """One 16:9 image at 1K, low quality. Returns (image bytes, cost in USD)."""
    body = {
        "model": GROK_MODEL,
        "prompt": prompt,
        "n": 1,
        "aspect_ratio": "16:9",
        "resolution": "1k",
        "quality": "low",
        "response_format": "b64_json",
    }
    req = urllib.request.Request(
        GROK_URL,
        data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            out = json.loads(r.read(30_000_000))
    except urllib.error.HTTPError as e:
        detail = e.read(2000).decode("utf-8", "replace")
        if e.code in (402, 403, 429) or "credit" in detail.lower() or "balance" in detail.lower():
            raise LimitReached(f"{e.code} {detail[:200]}") from None
        raise RuntimeError(f"HTTP {e.code}: {detail[:200]}") from None
    rows = out.get("data") or []
    if not rows or not rows[0].get("b64_json"):
        raise RuntimeError(f"no image in response: {str(out)[:200]}")
    ticks = ((out.get("usage") or {}).get("cost_in_usd_ticks")) or 0
    return base64.b64decode(rows[0]["b64_json"]), (ticks / 1e10 if ticks else GROK_USD)


def _providers(caller, grok_usd: float, neuron_budget: float) -> list[dict]:
    """Image makers in order of preference. Grok first while its spending cap lasts, then free FLUX."""
    if caller:
        return [
            {
                "name": "test",
                "call": lambda p, s: (caller(p, s), NEURONS_PER_IMAGE),
                "cost": NEURONS_PER_IMAGE,
                "budget": neuron_budget,
            }
        ]
    out = []
    grok = os.environ.get("GROK_API_KEY", "").strip()
    if grok and grok_usd > 0:
        out.append({"name": "grok", "call": lambda p, s: _call_grok(grok, p), "cost": GROK_USD, "budget": grok_usd})
    account = os.environ.get("CLOUDFLARE_ACCOUNT_ID", "").strip()
    token = os.environ.get("CLOUDFLARE_API_TOKEN", "").strip()
    if account and token:
        flux = {
            "name": "flux",
            "call": lambda p, s: (_call(account, token, p, s), NEURONS_PER_IMAGE),
            "cost": NEURONS_PER_IMAGE,
            "budget": neuron_budget,
        }
        out.append(flux)
    return out


def generate(
    items: list[Item],
    docs_dir: str | Path,
    per_run: int,
    caller=None,
    checker=None,
    today: str = "",
    neuron_budget: float = 8500,
    grok_usd: float = 0.0,
    redo: bool = False,
    max_minutes: float = 35.0,
) -> dict:
    """Make art for up to ``per_run`` stories that have neither a real image nor art yet.

    Grok Imagine Image 2.0 is used while ``grok_usd`` (this run's spending cap) lasts, then free
    FLUX on Cloudflare. ``checker(image_bytes, media_type, item) -> (ok, reason)`` reviews each image
    (Claude vision): a failed image is made once more, and if that fails too the story keeps its
    colour art. ``redo`` also remakes FLUX art with Grok. Art made before the checker existed is
    checked once."""
    stats = {"made": 0, "passed_first": 0, "passed_retry": 0, "failed": 0, "rechecked": 0, "removed": 0, "calls": 0}
    stats.update({"grok_images": 0, "grok_usd": 0.0, "flux_images": 0})
    docs = Path(docs_dir)
    if checker:  # check art from before the checker existed
        for it in items:
            if it.art and "art_ok" not in it.extra and (docs / it.art).is_file():
                data = (docs / it.art).read_bytes()
                ok, why = checker(data, _media_type(data), it)
                stats["rechecked"] += 1
                if ok:
                    it.extra["art_ok"] = today or "yes"
                else:
                    log.info("Card art for %s failed its check (%s); making it again", it.id, why)
                    (docs / it.art).unlink()
                    it.art = ""
                    stats["removed"] += 1
    if per_run <= 0:
        return stats
    providers = _providers(caller, grok_usd, neuron_budget)
    if not providers:
        log.info("Card art: no image keys, keeping colour art")
        return stats
    spent = {p["name"]: 0.0 for p in providers}
    has_grok = any(p["name"] == "grok" for p in providers)

    def wanted(i: Item) -> bool:
        if i.image:
            return False
        if not i.art or i.art_by == "reuse":  # borrowed art can still get its own picture
            return "art_failed" not in i.extra or (has_grok and i.extra.get("art_failed_by") != "grok")
        return redo and has_grok and i.art_by != "grok"

    todo = sorted((i for i in items if wanted(i)), key=lambda i: (not i.art, i.hot, i.date, i.score), reverse=True)
    todo = todo[:per_run]

    def pick():
        while providers:
            p = providers[0]
            if spent[p["name"]] + p["cost"] <= p["budget"]:
                return p
            log.info("Card art: %s spending cap reached for this run", p["name"])
            providers.pop(0)
        return None

    stop_at = time.monotonic() + max_minutes * 60  # leave time to save before the job's time limit
    for it in todo:
        if time.monotonic() > stop_at:
            log.info("Card art: time is up for this run; the rest wait for the next one")
            break
        good = None
        tried_by = ""
        for attempt in (1, 2):
            prov = pick()
            if not prov:
                break
            seed = int(hashlib.sha1(f"{it.id}:{attempt}".encode()).hexdigest()[:8], 16) % 1_000_000
            try:
                stats["calls"] += 1
                raw, cost = prov["call"](prompt_for(it), seed)
                spent[prov["name"]] += cost
                if prov["name"] == "grok":
                    stats["grok_usd"] += cost
                data, ext = _shrink(raw)
            except LimitReached as e:
                log.warning("Card art: %s limit reached (%s); trying the next maker", prov["name"], e)
                providers.remove(prov)
                continue
            except Exception as e:
                log.warning("Card art for %s failed: %s", it.id, e)
                continue
            tried_by = prov["name"]
            if checker:
                ok, why = checker(data, _media_type(data), it)
                if not ok:
                    log.info("Card art for %s, try %d (%s), failed the check: %s", it.id, attempt, tried_by, why)
                    continue
                stats["passed_first" if attempt == 1 else "passed_retry"] += 1
            good = (data, ext, tried_by)
            break
        if good:
            data, ext, by = good
            old = it.art
            rel = art_path(it)
            if ext != "webp":
                rel = rel[: -len("webp")] + ext
            (docs / rel).parent.mkdir(parents=True, exist_ok=True)
            (docs / rel).write_bytes(data)
            if old and old != rel and not old.startswith("art/library/") and (docs / old).is_file():
                (docs / old).unlink()
            it.art, it.art_by = rel, by
            it.extra.pop("art_failed", None)
            it.extra.pop("art_failed_by", None)
            if checker:
                it.extra["art_ok"] = today or "yes"
            stats["made"] += 1
            stats[f"{by}_images"] = stats.get(f"{by}_images", 0) + 1
        elif tried_by and not it.art:
            it.extra["art_failed"] = today or "yes"
            it.extra["art_failed_by"] = tried_by
            stats["failed"] += 1
        if not providers:
            break
    stats["grok_usd"] = round(stats["grok_usd"], 2)
    log.info("Card art: %s", stats)
    return stats
