"""Estimate the memory a model needs, and whether it fits a given GPU.

    total = weights(precision) + KV cache(context) + runtime overhead

* **Weights** = parameters x bits per weight / 8. Bits per weight include the scales that
  quantized formats store: fp16 = 16, 8-bit = 8.5, 4-bit = 4.5 (between GPTQ/AWQ at ~4.25 and
  llama.cpp Q4_K_M at ~4.85).
* **KV cache** per token = layers with a growing cache x (2 x KV heads x head dim) x bytes.
  MLA models store one latent vector instead: (kv_lora_rank + rope dim) x bytes.
  Sliding-window layers stop growing at the window size. Linear-attention and Mamba layers
  keep a fixed state, which is small enough to fold into the overhead.
* **Overhead** covers the CUDA context and compute buffers (default 1 GiB).

The verdicts:

* ``yes``   - fits in VRAM at 4-bit or better; ``best`` says the highest precision that fits.
* ``tight`` - fits only if some layers sit in system RAM (llama.cpp / Ollama offload). Works,
  but slower; MoE models with few active parameters cope with this best. Never used for Macs,
  whose memory is already shared.
* ``no``    - more than VRAM plus usable RAM even at 4-bit.
* ``cloud`` - no downloadable weights.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from .arch import Arch
from .gpus import GPU
from .params import ParamCount

GIB = 1024**3
BITS = {"fp16": 16.0, "q8": 8.5, "q4": 4.5}
PRECISION_LABEL = {"fp16": "16-bit", "q8": "8-bit", "q4": "4-bit"}


@dataclass
class Settings:
    context: int = 32_768
    ram_gb: float = 32.0
    kv_bytes: float = 2.0  # fp16 cache; 1.0 for an 8-bit cache
    overhead_gb: float = 1.0
    reserve_gb: float = 0.5  # VRAM kept free for the desktop and driver
    ram_fraction: float = 0.75  # share of system RAM usable for offloaded layers


@dataclass
class Footprint:
    """Everything needed to judge fit for any GPU. This is what ``news.json`` stores."""

    params_b: float
    active_b: float
    param_source: str
    weights_gb: dict[str, float]  # GiB per precision
    kv_per_token_bytes: float  # growing part of the KV cache
    kv_window_bytes: float  # sliding-window part once the window is full
    max_context: int = 0
    native_gb: float = 0.0
    exact: bool = True
    notes: list[str] = field(default_factory=list)
    work_gb: float = 0.0  # working memory for image/video/3D output, on top of weights and KV

    def kv_gb(self, context: int) -> float:
        return (self.kv_per_token_bytes * context + self.kv_window_bytes) / GIB

    def to_json(self) -> dict:
        d = asdict(self)
        d["params_b"] = round(self.params_b, 2)
        d["active_b"] = round(self.active_b, 2)
        d["weights_gb"] = {k: round(v, 2) for k, v in self.weights_gb.items()}
        d["native_gb"] = round(self.native_gb, 1)
        d["kv_per_token_bytes"] = round(self.kv_per_token_bytes)
        d["kv_window_bytes"] = round(self.kv_window_bytes)
        return d


@dataclass
class Fit:
    verdict: str  # yes | tight | no | cloud
    best: str | None  # fp16 | q8 | q4 when verdict == "yes"
    need_gb: float  # total at the chosen precision (4-bit unless `best` is set)
    vram_gb: float
    max_context_q4: int  # longest context that fits in VRAM at 4-bit (0 if none)
    note: str


def kv_bytes_per_token(a: Arch, kv_bytes: float = 2.0) -> tuple[float, float]:
    """Return ``(bytes per token for full-attention layers, bytes per token per sliding layer)``."""
    if a.is_mla:
        per_layer = (a.kv_lora_rank + a.rope_dim) * kv_bytes
    else:
        per_layer = 2 * a.kv_heads * a.head_dim * kv_bytes
    return a.full_layers * per_layer, per_layer


def footprint(params: ParamCount, arch: Arch | None, settings: Settings | None = None) -> Footprint:
    s = settings or Settings()
    weights = {p: params.total * bits / 8 / GIB for p, bits in BITS.items()}
    per_tok, window_bytes = 0.0, 0.0
    notes: list[str] = []
    max_ctx = 0
    exact = True
    if arch:
        per_tok, per_sliding_layer = kv_bytes_per_token(arch, s.kv_bytes)
        window_bytes = arch.sliding_layers * per_sliding_layer * arch.window
        max_ctx = arch.max_context
        exact = arch.exact
        notes = list(arch.notes)
    else:
        notes.append("No language-model config found, so only the weights are counted.")
    if params.source in ("name", "file size"):
        exact = False
        notes.append(f"Parameter count taken from the {params.source}.")
    return Footprint(
        params_b=params.total_b,
        active_b=params.active_b,
        param_source=params.source,
        weights_gb=weights,
        kv_per_token_bytes=per_tok,
        kv_window_bytes=window_bytes,
        max_context=max_ctx,
        native_gb=params.native_bytes / GIB,
        exact=exact,
        notes=notes,
    )


def judge(fp: Footprint | None, gpu: GPU, settings: Settings | None = None) -> Fit:
    """Decide whether ``fp`` fits ``gpu`` at ``settings.context`` tokens."""
    s = settings or Settings()
    if fp is None:
        return Fit("cloud", None, 0.0, gpu.vram_gb, 0, "No open weights to download.")
    ctx = min(s.context, fp.max_context) if fp.max_context else s.context
    kv = fp.kv_gb(ctx)
    usable = gpu.vram_gb * gpu.gpu_share - s.reserve_gb
    for prec in ("fp16", "q8", "q4"):
        need = fp.weights_gb[prec] + kv + s.overhead_gb + fp.work_gb
        if need <= usable:
            note = f"Fits at {PRECISION_LABEL[prec]}: about {need:.1f} GB with {ctx // 1024}K context."
            return Fit("yes", prec, round(need, 2), gpu.vram_gb, _max_context(fp, usable, s), note)
    need = fp.weights_gb["q4"] + kv + s.overhead_gb + fp.work_gb
    spill = need - usable
    if not gpu.unified and need <= usable + s.ram_gb * s.ram_fraction:
        speed = "still usable" if fp.active_b < fp.params_b * 0.3 else "slow"
        note = (
            f"About {need:.1f} GB at 4-bit, {spill:.1f} GB over your VRAM. "
            f"Runs with layers in RAM; {speed} since {fp.active_b:.1f}B of {fp.params_b:.1f}B are active."
        )
        return Fit("tight", None, round(need, 2), gpu.vram_gb, _max_context(fp, usable, s), note)
    if gpu.unified:
        note = f"About {need:.0f} GB at 4-bit, more than this Mac lets the GPU use."
    else:
        note = f"About {need:.0f} GB even at 4-bit: needs a bigger GPU or several."
    return Fit("no", None, round(need, 2), gpu.vram_gb, 0, note)


def _max_context(fp: Footprint, usable: float, s: Settings) -> int:
    free = (usable - s.overhead_gb - fp.work_gb - fp.weights_gb["q4"]) * GIB - fp.kv_window_bytes
    if free <= 0:
        return 0
    if fp.kv_per_token_bytes <= 0:
        return fp.max_context or 0
    ctx = int(free / fp.kv_per_token_bytes)
    return min(ctx, fp.max_context) if fp.max_context else ctx
