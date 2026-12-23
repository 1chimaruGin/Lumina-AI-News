"""New and trending models from the Hugging Face Hub API."""

from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta
from urllib.parse import quote

from ..gpufit import Settings, analyze
from ..http import Fetcher, HttpError
from ..models import Item
from ..textutil import card_summary, parse_date, size_label

log = logging.getLogger(__name__)
HF = "https://huggingface.co"
EXPAND = [
    "author",
    "createdAt",
    "likes",
    "downloads",
    "pipeline_tag",
    "tags",
    "safetensors",
    "gguf",
    "cardData",
    "trendingScore",
    "gated",
]
DERIVED = ("base_model:quantized:", "base_model:adapter:", "base_model:merge:")


def listing_url(limit: int, sort: str = "trendingScore") -> str:
    expand = "".join(f"&expand%5B%5D={e}" for e in EXPAND)
    return f"{HF}/api/models?sort={sort}&direction=-1&limit={limit}{expand}"


def _license(m: dict) -> str:
    card = m.get("cardData") or {}
    lic = card.get("license_name") or card.get("license") or ""
    if isinstance(lic, list):
        lic = lic[0] if lic else ""
    if not lic:
        lic = next((t.split(":", 1)[1] for t in m.get("tags", []) if t.startswith("license:")), "")
    return str(lic)


def is_derivative(m: dict) -> bool:
    """Quantized copies, adapters, merges, and fine-tunes of another org's model."""
    tags = m.get("tags") or []
    if any(t.startswith(DERIVED) for t in tags):
        return True
    org = (m.get("id") or "").split("/")[0].lower()
    for t in tags:
        if t.startswith("base_model:finetune:"):
            base_org = t.split(":", 2)[2].split("/")[0].lower()
            if base_org and base_org != org:
                return True
    name = m.get("id", "").lower()
    return name.endswith(("-gguf", "-awq", "-gptq", "-mlx", "-exl2", "-fp8", "-4bit", "-8bit"))


def fetch_config(fetcher: Fetcher, model_id: str) -> dict | None:
    for fname in ("config.json", "params.json"):
        try:
            cfg = fetcher.json(f"{HF}/{quote(model_id)}/resolve/main/{fname}")
            if isinstance(cfg, dict):
                return cfg
        except (HttpError, ValueError):
            continue
    return None


def fetch_card(fetcher: Fetcher, model_id: str) -> str:
    try:
        return card_summary(fetcher.text(f"{HF}/{quote(model_id)}/resolve/main/README.md"))
    except HttpError:
        return ""


def to_item(fetcher: Fetcher, m: dict, settings: Settings) -> Item:
    model_id = m["id"]
    created = parse_date(m.get("createdAt", "")) or datetime.now(UTC)
    cfg = fetch_config(fetcher, model_id)
    fp = analyze(model_id, cfg, m.get("safetensors"), m.get("gguf"), settings=settings)
    item = Item(
        id=f"hf:{model_id}",
        kind="model",
        date=created.date().isoformat(),
        title=model_id.split("/")[-1],
        url=f"{HF}/{model_id}",
        org=m.get("author") or model_id.split("/")[0],
        src="Hugging Face",
        text=fetch_card(fetcher, model_id),
        license=_license(m),
        score=float(m.get("likes") or 0),
        extra={
            "pipeline_tag": m.get("pipeline_tag") or "",
            "tags": (m.get("tags") or [])[:30],
            "downloads": m.get("downloads") or 0,
        },
    )
    if fp:
        item.fit = fp.to_json()
        item.size = size_label(fp.params_b, fp.active_b, llm=bool(cfg))
    return item


def collect(
    fetcher: Fetcher,
    *,
    limit: int = 40,
    new_days: int = 14,
    min_likes: int = 50,
    include_derivatives: bool = False,
    settings: Settings | None = None,
    now: datetime | None = None,
) -> list[Item]:
    now = now or datetime.now(UTC)
    settings = settings or Settings()
    try:
        listing = fetcher.json(listing_url(limit))
    except (HttpError, ValueError) as e:
        log.warning("Hugging Face listing failed: %s", e)
        return []
    cutoff = now - timedelta(days=new_days)
    items: list[Item] = []
    for m in listing if isinstance(listing, list) else []:
        if not isinstance(m, dict) or not m.get("id"):
            continue
        created = parse_date(m.get("createdAt", ""))
        if created and created < cutoff:
            continue
        if (m.get("likes") or 0) < min_likes:
            continue
        if not include_derivatives and is_derivative(m):
            continue
        try:
            items.append(to_item(fetcher, m, settings))
        except Exception as e:  # one bad model card must not stop the run
            log.warning("Skipping %s: %s", m.get("id"), e)
    log.info("Hugging Face models: %d new", len(items))
    return items
