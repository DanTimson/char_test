"""Read model architecture from a GGUF file's metadata header.

Needed because some llama.cpp server builds (e.g. b9712) don't expose layer/head/dim
counts via /props — only the model path. We read them straight from the GGUF instead,
which is more robust anyway (independent of what any server version chooses to emit).

Requires the `gguf` package: pip install gguf
Values in GGUF fields come back as single-element lists, so we unwrap.
"""

from __future__ import annotations


def read_gguf_arch(model_path: str) -> dict:
    """Return {n_layers, n_kv_heads, head_dim, n_ctx_train} from a GGUF file.

    Returns None values (not raising) if the file can't be read or a field is absent,
    so the caller degrades gracefully exactly like the /props path.
    """
    out = {"n_layers": None, "n_kv_heads": None, "head_dim": None, "n_ctx_train": None}
    try:
        from gguf import GGUFReader
    except ImportError:
        return out  # gguf not installed; caller logs "unavailable"

    try:
        r = GGUFReader(model_path)
    except (OSError, ValueError):
        return out

    def get(key):
        f = r.fields.get(key)
        if f is None or not f.data:
            return None
        val = f.parts[f.data[0]]
        # gguf returns numpy arrays / lists; unwrap single-element to a Python int
        try:
            return int(val[0]) if hasattr(val, "__len__") else int(val)
        except (TypeError, ValueError, IndexError):
            return None

    # architecture prefix is the model family; llama-family models use "llama.*"
    # but the prefix varies (qwen2.*, gemma.*, ...). Find it from general.architecture.
    arch = None
    af = r.fields.get("general.architecture")
    if af is not None and af.data:
        try:
            raw = af.parts[af.data[0]]
            arch = bytes(raw).decode("utf-8") if hasattr(raw, "__len__") else str(raw)
        except (TypeError, ValueError, UnicodeDecodeError):
            arch = None

    prefixes = [p for p in (arch, "llama", "qwen2", "gemma", "gemma2", "phi3") if p]
    n_layers = n_head = n_head_kv = n_embd = n_ctx = None
    for p in prefixes:
        n_layers = n_layers or get(f"{p}.block_count")
        n_head = n_head or get(f"{p}.attention.head_count")
        n_head_kv = n_head_kv or get(f"{p}.attention.head_count_kv")
        n_embd = n_embd or get(f"{p}.embedding_length")
        n_ctx = n_ctx or get(f"{p}.context_length")

    out["n_layers"] = n_layers
    out["n_kv_heads"] = n_head_kv
    out["n_ctx_train"] = n_ctx
    # head_dim = embedding_length / head_count (query heads)
    if n_embd and n_head:
        try:
            out["head_dim"] = int(n_embd) // int(n_head)
        except (TypeError, ValueError, ZeroDivisionError):
            out["head_dim"] = None
    return out
