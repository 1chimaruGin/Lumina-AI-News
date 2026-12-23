"""Read a model's architecture from its Hugging Face ``config.json`` (or Mistral ``params.json``).

The goal is not to rebuild the model. It is to pull out the handful of numbers that decide
memory use: hidden size, layer count, attention heads, KV heads, MoE experts, and which
layers keep a growing KV cache (full attention), a capped one (sliding window) or a fixed
state (linear attention, Mamba).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

FULL_KINDS = {"full_attention", "attention", "global_attention", "global"}
SLIDING_KINDS = {"sliding_attention", "local_attention", "chunked_attention", "local", "window_attention"}

# Config keys that mean "this model compresses or shares its KV cache in a way the simple
# formula does not model". The estimate is then an upper bound and is flagged as such.
EXOTIC_KV_KEYS = ("compress_ratios", "kv_source_layer_ids", "kv_sharing", "index_topk", "dsa", "o_lora_rank")

NON_GATED_ACTS = ("relu2", "squared_relu", "gelu_new_nongated")


@dataclass
class MoE:
    experts: int
    active: int
    expert_ffn: int
    shared: int = 0
    shared_ffn: int = 0
    layers: int = 0


@dataclass
class Arch:
    """Memory-relevant facts about a transformer-style language model."""

    model_type: str = ""
    hidden: int = 0
    layers: int = 0
    heads: int = 0
    kv_heads: int = 0
    head_dim: int = 0
    vocab: int = 0
    tied: bool = False
    ffn: int = 0
    gated_mlp: bool = True
    moe: MoE | None = None
    # Multi-head latent attention (DeepSeek style)
    kv_lora_rank: int = 0
    q_lora_rank: int = 0
    rope_dim: int = 0
    nope_dim: int = 0
    v_head_dim: int = 0
    # Layer mix
    full_layers: int = 0
    sliding_layers: int = 0
    other_layers: int = 0  # linear attention / Mamba: fixed-size state, no growing cache
    window: int = 0
    max_context: int = 0
    has_vision: bool = False
    pattern: str = ""
    notes: list[str] = field(default_factory=list)
    exact: bool = True  # False when the KV formula is only an upper bound or an approximation
    params_exact: bool = True  # False when the config-based parameter estimate is unreliable
    vision_params: float = 0.0

    @property
    def is_mla(self) -> bool:
        return self.kv_lora_rank > 0

    @property
    def attention_layers(self) -> int:
        return self.full_layers + self.sliding_layers


def _first(d: dict, *keys: str, default: Any = 0) -> Any:
    for k in keys:
        v = d.get(k)
        if v is not None:
            return v
    return default


def _text_config(cfg: dict) -> dict:
    for key in ("text_config", "llm_config", "language_config"):
        sub = cfg.get(key)
        if isinstance(sub, dict) and sub.get("hidden_size"):
            return sub
    thinker = cfg.get("thinker_config")
    if isinstance(thinker, dict) and isinstance(thinker.get("text_config"), dict):
        return thinker["text_config"]
    return cfg


def parse_config(cfg: dict) -> Arch | None:
    """Return an :class:`Arch` for a language-model config, or ``None`` if it isn't one."""
    if not isinstance(cfg, dict):
        return None
    if "dim" in cfg and "n_layers" in cfg:
        return _parse_mistral_params(cfg)

    t = _text_config(cfg)
    hidden = int(_first(t, "hidden_size", "d_model", "n_embd"))
    layers = int(_first(t, "num_hidden_layers", "n_layer", "num_layers"))
    if not hidden or not layers:
        return None
    heads = int(_first(t, "num_attention_heads", "n_head"))
    a = Arch(
        model_type=str(_first(t, "model_type", default="") or cfg.get("model_type", "")),
        hidden=hidden,
        layers=layers,
        heads=heads,
        kv_heads=int(_first(t, "num_key_value_heads", "num_kv_heads", default=heads) or heads),
        vocab=int(_first(t, "vocab_size")),
        tied=bool(_first(t, "tie_word_embeddings", default=cfg.get("tie_word_embeddings", False))),
        ffn=int(_first(t, "intermediate_size", "ffn_dim", "n_inner")),
        max_context=int(_first(t, "max_position_embeddings", "max_seq_len")),
        has_vision=isinstance(cfg.get("vision_config"), dict),
    )
    a.head_dim = int(_first(t, "head_dim", default=0) or (hidden // heads if heads else 0))
    act = str(_first(t, "mlp_hidden_act", "hidden_act", "hidden_activation", default="silu"))
    a.gated_mlp = not any(x in act for x in NON_GATED_ACTS)

    # Multi-head latent attention
    a.kv_lora_rank = int(_first(t, "kv_lora_rank"))
    a.q_lora_rank = int(_first(t, "q_lora_rank"))
    a.rope_dim = int(_first(t, "qk_rope_head_dim"))
    a.nope_dim = int(_first(t, "qk_nope_head_dim"))
    a.v_head_dim = int(_first(t, "v_head_dim", default=a.head_dim))

    _parse_moe(t, a)
    _parse_layer_mix(t, a)

    if any(k in t for k in EXOTIC_KV_KEYS):
        a.exact = False
        a.notes.append("Compressed or shared KV cache: the KV figure is an upper bound.")
    if t.get("ngram_vocab_size_base") or t.get("engram_layer_ids"):
        a.params_exact = False
        a.notes.append("Has n-gram embedding tables: the parameter count includes large lookup tables.")
    if not a.exact:
        a.params_exact = False
    a.vision_params = _vision_params(cfg.get("vision_config"))
    return a


def _vision_params(v: dict | None) -> float:
    """Rough ViT size: per layer 4*h^2 for attention plus the MLP."""
    if not isinstance(v, dict):
        return 0.0
    depth = int(_first(v, "depth", "num_hidden_layers", "num_layers"))
    h = int(_first(v, "hidden_size", "embed_dim"))
    ffn = int(_first(v, "intermediate_size", default=4 * h))
    if not depth or not h:
        return 0.0
    gated = "silu" in str(v.get("hidden_act", ""))
    return float(depth * (4 * h * h + (3 if gated else 2) * h * ffn))


def _parse_moe(t: dict, a: Arch) -> None:
    experts = int(_first(t, "num_local_experts", "num_experts", "n_routed_experts", "moe_num_experts"))
    if experts <= 1:
        return
    active = int(_first(t, "num_experts_per_tok", "experts_per_token", "moe_top_k", "num_selected_experts"))
    expert_ffn = int(_first(t, "moe_intermediate_size", "expert_intermediate_size", default=a.ffn))
    shared = int(_first(t, "n_shared_experts", "num_shared_experts"))
    shared_ffn = int(_first(t, "shared_expert_intermediate_size", "moe_shared_expert_intermediate_size"))
    if shared and not shared_ffn:
        shared_ffn = expert_ffn * shared
        shared = 1
    elif shared_ffn and not shared:
        shared = 1
    pattern = str(t.get("hybrid_override_pattern") or "")
    if pattern:
        moe_layers = pattern.count("E")
    else:
        first_dense = int(_first(t, "first_k_dense_replace"))
        dense_only = len(t.get("mlp_only_layers") or [])
        step = int(_first(t, "decoder_sparse_step", "moe_layer_freq", default=1) or 1)
        moe_layers = max(0, (a.layers - first_dense - dense_only) // step)
    a.moe = MoE(experts, active, expert_ffn, shared, shared_ffn, moe_layers)


def _parse_layer_mix(t: dict, a: Arch) -> None:
    window = int(_first(t, "sliding_window", "attention_chunk_size"))
    a.window = window
    layer_types = t.get("layer_types")
    pattern = str(t.get("hybrid_override_pattern") or t.get("hybrid_layer_pattern") or "")
    if isinstance(layer_types, list) and layer_types:
        a.full_layers = sum(1 for x in layer_types if x in FULL_KINDS)
        a.sliding_layers = sum(1 for x in layer_types if x in SLIDING_KINDS) if window else 0
        if not window:
            a.full_layers += sum(1 for x in layer_types if x in SLIDING_KINDS)
        a.other_layers = len(layer_types) - a.full_layers - a.sliding_layers
    elif pattern:
        a.pattern = pattern
        a.full_layers = pattern.count("*")
        a.other_layers = pattern.count("M")
    elif t.get("full_attention_interval"):
        interval = int(t["full_attention_interval"])
        a.full_layers = a.layers // interval
        a.other_layers = a.layers - a.full_layers
    elif window and t.get("use_sliding_window"):
        a.sliding_layers = a.layers
    else:
        a.full_layers = a.layers
    if a.other_layers:
        a.notes.append(f"{a.other_layers} of {a.layers} layers use linear attention or Mamba with a fixed-size state.")
    if a.sliding_layers:
        a.notes.append(f"{a.sliding_layers} layers use a {window:,}-token sliding window.")


def _parse_mistral_params(p: dict) -> Arch:
    heads = int(p.get("n_heads") or 0)
    a = Arch(
        model_type="mistral-native",
        hidden=int(p["dim"]),
        layers=int(p["n_layers"]),
        heads=heads,
        kv_heads=int(p.get("n_kv_heads") or heads),
        head_dim=int(p.get("head_dim") or (int(p["dim"]) // heads if heads else 0)),
        vocab=int(p.get("vocab_size") or 0),
        tied=bool(p.get("tied_embeddings", False)),
        ffn=int(p.get("hidden_dim") or 0),
        max_context=int(p.get("max_position_embeddings") or 0),
        has_vision=isinstance(p.get("vision_encoder"), dict),
    )
    a.kv_lora_rank = int(p.get("kv_lora_rank") or 0)
    a.rope_dim = int(p.get("qk_rope_head_dim") or 0)
    a.gated_mlp = "relu" not in str(p.get("ffn_type", ""))
    moe = p.get("moe")
    pattern = str(p.get("hybrid_layer_pattern") or "")
    if isinstance(moe, dict) and int(moe.get("num_experts") or 0) > 1:
        moe_layers = pattern.count("E") if pattern else a.layers - int(moe.get("first_k_dense_replace") or 0)
        shared = int(moe.get("num_shared_experts") or 0)
        eff = int(moe.get("expert_hidden_dim") or a.ffn)
        a.moe = MoE(
            int(moe["num_experts"]), int(moe.get("num_experts_per_tok") or 1), eff, shared, eff * shared, moe_layers
        )
        if moe.get("expert_latent_dim"):
            a.params_exact = False
            a.notes.append("Latent-space experts: parameter estimate from config is rough.")
    if pattern:
        a.pattern = pattern
        a.full_layers = pattern.count("*")
        a.other_layers = pattern.count("M")
        a.notes.append(f"{a.other_layers} Mamba-style blocks with a fixed-size state.")
    else:
        a.full_layers = a.layers
    if isinstance(p.get("dsa"), dict):
        a.exact = False
        a.params_exact = False
        a.notes.append("Sparse attention with its own KV layout: the KV figure is an upper bound.")
    return a
