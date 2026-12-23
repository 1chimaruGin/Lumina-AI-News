"""Offline fetcher that serves saved files instead of the network.

Used by the tests and by ``python -m radar run --fixtures tests/fixtures`` so anyone can try
the whole pipeline without network access or API keys.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .http import HttpError

_HUB_FILE = re.compile(r"^https://huggingface\.co/([^/]+)/([^/]+)/resolve/main/(.+)$")


class FixtureFetcher:
    def __init__(self, root: str | Path, urls: dict[str, str] | None = None):
        self.root = Path(root)
        self.urls = urls or {}
        self.requested: list[str] = []

    def _path(self, url: str) -> Path:
        if url in self.urls:
            return self.root / self.urls[url]
        if url.startswith("https://huggingface.co/api/models?"):
            return self.root / "api" / "models_trending.json"
        if url.startswith("https://huggingface.co/api/daily_papers"):
            return self.root / "api" / "daily_papers.json"
        m = _HUB_FILE.match(url)
        if m:
            org, name, fname = m.groups()
            return self.root / "hub" / f"{org}__{name}" / fname
        raise HttpError(url, 404, "no fixture")

    def text(self, url: str, headers: dict[str, str] | None = None) -> str:
        self.requested.append(url)
        p = self._path(url)
        if not p.is_file():
            raise HttpError(url, 404, "no fixture")
        return p.read_text(encoding="utf-8")

    def json(self, url: str, headers: dict[str, str] | None = None) -> Any:
        return json.loads(self.text(url, headers))
