"""KV-cache size accounting. RUNNABLE NOW.

Turns the Q6 formula into a function:
    bytes/token = 2 (K and V) * n_layers * n_kv_heads * head_dim * bytes_per_elem
    total       = bytes/token * ctx_tokens

bytes_per_elem depends on the KV cache type the server was launched with:
    f16  -> 2,  q8_0 -> 1 (effective),  q4_0 -> 0.5 (effective)
(quantized KV also carries a little per-block scale metadata; we ignore that small
overhead and note it, so the number is a clean lower bound.)

This is the "watch the cache grow linearly, see when it hits the budget" metric.
"""

from __future__ import annotations

# effective bytes per element by llama.cpp cache type
KV_BYTES_PER_ELEM = {
    "f16": 2.0,
    "f32": 4.0,
    "q8_0": 1.0,
    "q5_1": 0.625,
    "q5_0": 0.625,
    "q4_1": 0.5,
    "q4_0": 0.5,
}


def bytes_per_token(n_layers: int, n_kv_heads: int, head_dim: int, kv_type: str) -> float:
    bpe = KV_BYTES_PER_ELEM.get(kv_type.lower(), 2.0)
    return 2.0 * n_layers * n_kv_heads * head_dim * bpe


def total_kv_bytes(n_layers, n_kv_heads, head_dim, kv_type, ctx_tokens) -> float:
    return bytes_per_token(n_layers, n_kv_heads, head_dim, kv_type) * ctx_tokens


def max_context_for_budget(
    n_layers, n_kv_heads, head_dim, kv_type, budget_bytes
) -> int:
    """Largest ctx that fits a given cache budget — the Q6 context-ceiling estimate."""
    bpt = bytes_per_token(n_layers, n_kv_heads, head_dim, kv_type)
    if bpt <= 0:
        return 0
    return int(budget_bytes // bpt)


def describe(meta: dict, kv_type: str, ctx_tokens: int) -> dict:
    """Convenience: full snapshot given model meta + current ctx. Returns None-safe dict.

    If meta is missing architecture numbers (server didn't report them), returns the
    inputs with computed=None so the caller can log "unavailable" rather than crash.
    """
    nl, nkv, hd = meta.get("n_layers"), meta.get("n_kv_heads"), meta.get("head_dim")
    if not all(isinstance(x, int) and x > 0 for x in (nl, nkv, hd)):
        return {
            "kv_type": kv_type,
            "ctx_tokens": ctx_tokens,
            "bytes_per_token": None,
            "total_kv_mb": None,
            "note": "model meta incomplete; KV math unavailable (see backend.model_meta)",
        }
    bpt = bytes_per_token(nl, nkv, hd, kv_type)
    return {
        "kv_type": kv_type,
        "ctx_tokens": ctx_tokens,
        "bytes_per_token": bpt,
        "total_kv_mb": bpt * ctx_tokens / (1024 * 1024),
    }
