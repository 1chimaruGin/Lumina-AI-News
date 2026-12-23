"""One-off: make card art for a few stories with each xAI Grok image model, to compare quality.

Uses the same prompt as the art pipeline. Writes images to ``compare/`` (uploaded as a workflow
artifact); it does not touch docs/ or the live site. Needs GROK_API_KEY.

    python scripts/compare_image_models.py curated:openai-pauses-eim1-tests paper:2612.36781
"""

from __future__ import annotations

import base64
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from radar.art import prompt_for  # noqa: E402
from radar.models import Item  # noqa: E402

URL = "https://api.grok.com/v1/images/generations"
MODELS = {
    "old": {"model": "grok-imagine-image"},  # $0.02 an image at 1K
    "new": {"model": "grok-imagine-image-2.0", "quality": "low"},  # $0.04 an image at 1K, low quality
}


def generate(token: str, body: dict) -> tuple[bytes, dict]:
    req = urllib.request.Request(
        URL,
        data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=180) as r:
            out = json.loads(r.read())
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"HTTP {e.code}: {e.read(500).decode('utf-8', 'replace')}") from None
    row = out["data"][0]
    return base64.b64decode(row["b64_json"]), {"usage": out.get("usage"), "mime": row.get("mime_type")}


def main(ids: list[str]) -> int:
    token = os.environ.get("GROK_API_KEY", "").strip()
    if not token:
        print("GROK_API_KEY is not set")
        return 1
    doc = json.loads(Path("docs/news.json").read_text())
    items = {d["id"]: Item.from_json(d) for d in doc["items"]}
    out_dir = Path("compare")
    out_dir.mkdir(exist_ok=True)
    report = []
    for n, story_id in enumerate(ids, 1):
        it = items[story_id]
        prompt = prompt_for(it)
        if it.art and Path("docs", it.art).is_file():
            (out_dir / f"story{n}_current{Path(it.art).suffix}").write_bytes(Path("docs", it.art).read_bytes())
        for label, extra in MODELS.items():
            body = {
                "prompt": prompt,
                "n": 1,
                "aspect_ratio": "16:9",
                "resolution": "1k",
                "response_format": "b64_json",
                **extra,
            }
            try:
                data, info = generate(token, body)
            except Exception as e:  # report and go on to the next one
                print(f"{story_id} {label}: failed: {e}")
                report.append({"story": it.title, "model": extra["model"], "error": str(e)[:300]})
                continue
            ext = ".png" if (info.get("mime") or "").endswith("png") else ".jpg"
            (out_dir / f"story{n}_{label}{ext}").write_bytes(data)
            report.append({"story": it.title, "model": extra["model"], **info})
            print(f"{story_id} {label}: ok {len(data)} bytes, usage {info.get('usage')}")
    (out_dir / "report.json").write_text(json.dumps({"ids": ids, "results": report}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
