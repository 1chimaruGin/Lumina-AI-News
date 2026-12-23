"""Work out how many parameters a model has, and how many are active per token.

Sources, best first:

1. ``safetensors.total`` from the Hub API (the Hub counts every tensor in the checkpoint).
2. ``gguf.total`` from the Hub API, for GGUF-only repos.
3. An estimate from ``config.json`` (attention + MLP/MoE + embeddings).
4. The model name, e.g. ``Qwen3-30B-A3B`` -> 30B total, 3B active.
5. The size of the weight files divided by bytes per parameter.

Active parameters (for MoE) come from the config estimate when the architecture is fully
understood, otherwise from the name.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .arch import Arch

DTYPE_BYTES = {
    "F64": 8,
    "I64": 8,
    "F32": 4,
    "I32": 4,
    "U32": 4,
    "BF16": 2,
    "F16": 2,
    "I16": 2,
    "U16": 2,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "F8_E8M0": 1,
    "I8": 1,
    "U8": 1,
    "BOOL": 1,
    "F4": 0.5,
    "MXFP4": 0.5,
}

_NAME_RE = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)([BM])(?:[-_]A(\d+(?:\.\d+)?)([BM]))?(?![a-zA-Z])", re.I)
_MOE_NAME_RE = re.compile(r"(\d+)x(\d+(?:\.\d+)?)B", re.I)


@dataclass
class ParamCount:
    total: float  # parameters
    active: float  # parameters used per token (== total for dense models)
    source: str  # where `total` came from
    native_bytes: float = 0.0  # checkpoint size on disk, if known

    @property
    def total_b(self) -> float:
        return self.total / 1e9

    @property
    def active_b(self) -> float:
        return self.active / 1e9

    @property
    def is_moe(self) -> bool:
        return self.active < self.total * 0.9


def _attn_params(a: Arch) -> float:
    h = a.hidden
    if a.is_mla:
        qk = a.nope_dim + a.rope_dim
        q = (h * a.q_lora_rank + a.q_lora_rank * a.heads * qk) if a.q_lora_rank else h * a.heads * qk
        kv = h * (a.kv_lora_rank + a.rope_dim) + a.kv_lora_rank * a.heads * (a.nope_dim + a.v_head_dim)
        o = a.heads * a.v_head_dim * h
        return q + kv + o
    q = h * a.heads * a.head_dim
    kv = 2 * h * a.kv_heads * a.head_dim
    o = a.heads * a.head_dim * h
    return q + kv + o


def _mlp_params(a: Arch, ffn: int) -> float:
    return (3 if a.gated_mlp else 2) * a.hidden * ffn


def _mamba_params(a: Arch) -> float:
    """Rough Mamba-2 block size: in_proj + out_proj. Used for hybrid models."""
    d_inner = 2 * a.hidden
    return a.hidden * (2 * d_inner + 2 * 8 * 128 + d_inner // 64) + d_inner * a.hidden


def estimate_from_arch(a: Arch) -> tuple[float, float]:
    """Return ``(total, active)`` parameters estimated from the architecture alone."""
    emb = a.vocab * a.hidden * (1 if a.tied else 2)
    attn = _attn_params(a)
    total = emb
    inactive = 0.0
    if a.pattern:
        # Hybrid block pattern (Nemotron-H style): '*' attention, 'M' Mamba, 'E' MoE, '-' MLP.
        total += a.pattern.count("*") * attn
        total += a.pattern.count("M") * _mamba_params(a)
        total += a.pattern.count("-") * _mlp_params(a, a.ffn)
    else:
        total += a.layers * attn
    if a.moe:
        m = a.moe
        per_expert = _mlp_params(a, m.expert_ffn)
        moe_block = m.experts * per_expert + _mlp_params(a, m.shared_ffn) + a.hidden * m.experts
        total += m.layers * moe_block
        inactive = m.layers * (m.experts - m.active) * per_expert
        if not a.pattern:
            total += (a.layers - m.layers) * _mlp_params(a, a.ffn)
    elif not a.pattern:
        total += a.layers * _mlp_params(a, a.ffn)
    total += a.vision_params
    return total, total - inactive


def from_name(name: str) -> tuple[float, float] | None:
    """Parse sizes like ``8B``, ``30B-A3B``, ``8x7B`` or ``270M`` from a model name."""
    base = name.split("/")[-1]
    m = _MOE_NAME_RE.search(base)
    if m:  # e.g. Mixtral-8x7B: roughly 8 experts sharing attention
        n, size = int(m.group(1)), float(m.group(2)) * 1e9
        total = size * n * 0.83
        return total, total * 2 / n
    best = None
    for m in _NAME_RE.finditer(base):
        unit = 1e9 if m.group(2).upper() == "B" else 1e6
        total = float(m.group(1)) * unit
        active = total
        if m.group(3):
            unit_a = 1e9 if m.group(4).upper() == "B" else 1e6
            active = float(m.group(3)) * unit_a
        if best is None or total > best[0]:
            best = (total, active)
    return best


def native_bytes(safetensors: dict | None) -> float:
    if not safetensors:
        return 0.0
    params = safetensors.get("parameters") or {}
    return float(sum(n * DTYPE_BYTES.get(dt.upper(), 2) for dt, n in params.items()))


def count_params(
    name: str,
    arch: Arch | None = None,
    safetensors: dict | None = None,
    gguf: dict | None = None,
    weight_file_bytes: float = 0.0,
) -> ParamCount | None:
    """Combine every source we have into one :class:`ParamCount`."""
    est = estimate_from_arch(arch) if arch else None
    named = from_name(name)
    total, source = 0.0, ""
    if safetensors and safetensors.get("total"):
        total, source = float(safetensors["total"]), "safetensors"
    elif gguf and gguf.get("total"):
        total, source = float(gguf["total"]), "gguf"
    elif est and arch and arch.params_exact:
        total, source = est[0], "config"
    elif named:
        total, source = named[0], "name"
    elif est:
        total, source = est[0], "config"
    elif weight_file_bytes:
        total, source = weight_file_bytes / 2, "file size"
    if not total:
        return None

    active = total
    if arch and arch.moe:
        if est and arch.params_exact:
            inactive = est[0] - est[1]
            active = max(total - inactive, total * 0.02)
        elif named and named[1] < named[0]:
            active = named[1]
        elif est and est[0] > 0:  # keep the config's active share even if its total is off
            active = total * est[1] / est[0]
    elif named and named[1] < named[0]:
        active = named[1]
    return ParamCount(
        total=total, active=active, source=source, native_bytes=native_bytes(safetensors) or weight_file_bytes
    )
