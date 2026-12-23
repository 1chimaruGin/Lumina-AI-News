"""Consumer GPUs (and Apple Silicon Macs) people run local models on.

VRAM is in GiB, as sold. For Macs, ``vram_gb`` is the unified memory, and ``gpu_share`` is the
part macOS lets the GPU use by default (about two thirds up to 36 GB, three quarters above).
Macs have no separate system RAM to spill into, so they never get the "tight" verdict.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class GPU:
    id: str
    name: str
    vram_gb: float
    kind: str = "nvidia"  # nvidia | amd | intel | apple | datacenter
    gpu_share: float = 1.0  # share of vram_gb the GPU can use (Apple unified memory < 1)

    @property
    def unified(self) -> bool:
        return self.kind == "apple"

    @property
    def tier(self) -> str:
        """Memory class used to group cards that behave the same, e.g. '16 GB' or 'Mac 64 GB'."""
        size = f"{self.vram_gb:g} GB"
        return f"Mac {size}" if self.unified else size


def _mac(gb: int) -> GPU:
    return GPU(f"mac-{gb}", f"Mac with {gb} GB unified memory", gb, "apple", 0.67 if gb <= 36 else 0.75)


CATALOG: list[GPU] = [
    # 8 GB
    GPU("rtx-3060-ti", "RTX 3060 Ti 8 GB", 8),
    GPU("rtx-3070", "RTX 3070 8 GB", 8),
    GPU("rtx-4060", "RTX 4060 8 GB", 8),
    GPU("rtx-4060-ti-8", "RTX 4060 Ti 8 GB", 8),
    GPU("rtx-5060", "RTX 5060 8 GB", 8),
    GPU("rx-7600", "Radeon RX 7600 8 GB", 8, "amd"),
    # 10-12 GB
    GPU("rtx-3080-10", "RTX 3080 10 GB", 10),
    GPU("rtx-3060-12", "RTX 3060 12 GB", 12),
    GPU("rtx-4070", "RTX 4070 12 GB", 12),
    GPU("rtx-4070-super", "RTX 4070 Super 12 GB", 12),
    GPU("rtx-4070-ti", "RTX 4070 Ti 12 GB", 12),
    GPU("rtx-5070", "RTX 5070 12 GB", 12),
    GPU("arc-b580", "Intel Arc B580 12 GB", 12, "intel"),
    # 16 GB
    GPU("rtx-4060-ti-16", "RTX 4060 Ti 16 GB", 16),
    GPU("rtx-4070-ti-super", "RTX 4070 Ti Super 16 GB", 16),
    GPU("rtx-4080", "RTX 4080 16 GB", 16),
    GPU("rtx-4080-super", "RTX 4080 Super 16 GB", 16),
    GPU("rtx-5060-ti-16", "RTX 5060 Ti 16 GB", 16),
    GPU("rtx-5070-ti", "RTX 5070 Ti 16 GB", 16),
    GPU("rtx-5080", "RTX 5080 16 GB", 16),
    GPU("rx-7800-xt", "Radeon RX 7800 XT 16 GB", 16, "amd"),
    GPU("rx-9070-xt", "Radeon RX 9070 XT 16 GB", 16, "amd"),
    # 24-32 GB
    GPU("rtx-3090", "RTX 3090 24 GB", 24),
    GPU("rtx-4090", "RTX 4090 24 GB", 24),
    GPU("rx-7900-xtx", "Radeon RX 7900 XTX 24 GB", 24, "amd"),
    GPU("rtx-5090", "RTX 5090 32 GB", 32),
    # Apple Silicon
    _mac(16),
    _mac(24),
    _mac(32),
    _mac(36),
    _mac(48),
    _mac(64),
    _mac(96),
    _mac(128),
    # For reference
    GPU("rtx-a6000", "RTX A6000 48 GB", 48, "datacenter"),
    GPU("a100-80", "A100 80 GB", 80, "datacenter"),
    GPU("h100-80", "H100 80 GB", 80, "datacenter"),
    GPU("h200", "H200 141 GB", 141, "datacenter"),
]

BY_ID = {g.id: g for g in CATALOG}


def get_gpu(gpu_id: str) -> GPU:
    try:
        return BY_ID[gpu_id]
    except KeyError:
        known = ", ".join(sorted(BY_ID))
        raise KeyError(f"Unknown GPU '{gpu_id}'. Known GPUs: {known}") from None


def tiers() -> list[GPU]:
    """One representative per memory class, consumer cards first, then Macs, then datacenter."""
    seen: dict[str, GPU] = {}
    for g in CATALOG:
        seen.setdefault(g.tier, g)
    return list(seen.values())
