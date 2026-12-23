"""Tiny HTTP layer on the standard library, so the pipeline has no required dependencies."""

from __future__ import annotations

import json
import logging
import os
import urllib.error
import urllib.request
from typing import Any, Protocol

log = logging.getLogger(__name__)
USER_AGENT = "lumina-ai-news/0.1"


class HttpError(RuntimeError):
    def __init__(self, url: str, status: int | None, message: str):
        super().__init__(f"{url}: {status or ''} {message}".strip())
        self.url, self.status = url, status


class Fetcher(Protocol):
    def text(self, url: str, headers: dict[str, str] | None = None) -> str: ...
    def json(self, url: str, headers: dict[str, str] | None = None) -> Any: ...


class UrlFetcher:
    """Real network fetcher. Adds ``HF_TOKEN`` for huggingface.co when it is set."""

    def __init__(self, timeout: float = 45.0, max_bytes: int = 5_000_000):
        self.timeout = timeout
        self.max_bytes = max_bytes
        self.hf_token = os.environ.get("HF_TOKEN", "")

    def text(self, url: str, headers: dict[str, str] | None = None) -> str:
        h = {"User-Agent": USER_AGENT, "Accept": "*/*"}
        if self.hf_token and url.startswith("https://huggingface.co/"):
            h["Authorization"] = f"Bearer {self.hf_token}"
        h.update(headers or {})
        req = urllib.request.Request(url, headers=h)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                data = r.read(self.max_bytes)
                charset = r.headers.get_content_charset() or "utf-8"
                return data.decode(charset, errors="replace")
        except urllib.error.HTTPError as e:
            raise HttpError(url, e.code, e.reason) from None
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            raise HttpError(url, None, str(e)) from None

    def json(self, url: str, headers: dict[str, str] | None = None) -> Any:
        return json.loads(self.text(url, {"Accept": "application/json", **(headers or {})}))
