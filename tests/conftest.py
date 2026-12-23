import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

FIX = Path(__file__).parent / "fixtures"
NOW = datetime(2026, 12, 23, 3, 30, tzinfo=UTC)


def hub_config(name: str) -> dict:
    d = FIX / "hub" / name.replace("/", "__")
    f = d / "config.json"
    return json.loads((f if f.exists() else d / "params.json").read_text())


@pytest.fixture
def fixtures_dir() -> Path:
    return FIX


@pytest.fixture
def now() -> datetime:
    return NOW
