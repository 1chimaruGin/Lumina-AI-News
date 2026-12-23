"""GPU-fit check: will this model run on my GPU?"""

from __future__ import annotations

from .arch import Arch, parse_config
from .estimate import Fit, Footprint, Settings, footprint, judge
from .gpus import CATALOG, GPU, get_gpu, tiers
from .params import ParamCount, count_params

__all__ = [
    "Arch",
    "CATALOG",
    "Fit",
    "Footprint",
    "GPU",
    "ParamCount",
    "Settings",
    "analyze",
    "count_params",
    "footprint",
    "get_gpu",
    "judge",
    "parse_config",
    "tiers",
]


def analyze(
    name: str,
    config: dict | None = None,
    safetensors: dict | None = None,
    gguf: dict | None = None,
    weight_file_bytes: float = 0.0,
    settings: Settings | None = None,
) -> Footprint | None:
    """Build a :class:`Footprint` from whatever metadata is available. ``None`` = unknown size."""
    arch = parse_config(config) if config else None
    params = count_params(name, arch, safetensors, gguf, weight_file_bytes)
    if params is None:
        return None
    return footprint(params, arch, settings)
