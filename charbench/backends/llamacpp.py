"""llama.cpp / koboldcpp HTTP backend. RUNNABLE NOW.

Talks to a running `llama-server` (llama.cpp) or koboldcpp instance over its
OpenAI-compatible /v1/chat/completions endpoint, plus llama.cpp's /props for model
metadata. Works identically whether the server was built with CUDA (laptop) or
ROCm (desktop) — the backend doesn't know or care, which is the point.

Start the server separately, e.g. (laptop, Pascal):
    llama-server -m model.gguf -ngl 99 --ctx-size 8192 \
        --cache-type-k q8_0 --cache-type-v q8_0 --port 8080

The --cache-type-{k,v} flags are how we vary KV quantization in the sweep.
"""

from __future__ import annotations

import time

import requests

from .base import Backend, GenResult, SamplingParams


class LlamaCppServerBackend:
    def __init__(self, base_url: str = "http://localhost:8080", timeout: float = 300.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def health(self) -> bool:
        try:
            r = requests.get(f"{self.base_url}/health", timeout=5)
            return r.status_code == 200
        except requests.RequestException:
            return False

    def model_meta(self) -> dict:
        """Read architecture numbers from llama.cpp's /props endpoint.

        /props exposes the loaded model's metadata under default_generation_settings
        and a top-level model path. Field names have shifted across llama.cpp
        versions, so we probe a few and leave None where unknown — KV math degrades
        gracefully and the sweep will note it rather than crash.
        """
        meta = {
            "n_layers": None,
            "n_kv_heads": None,
            "head_dim": None,
            "n_ctx_train": None,
            "kv_cache_type": None,
        }
        try:
            r = requests.get(f"{self.base_url}/props", timeout=10)
            r.raise_for_status()
            props = r.json()
        except (requests.RequestException, ValueError):
            return meta

        # llama.cpp keys vary by build; check the common locations.
        # Newer builds expose a "model" dict with these; older flatten them.
        candidates = {}
        if isinstance(props.get("model"), dict):
            candidates.update(props["model"])
        candidates.update(props)
        gen = props.get("default_generation_settings", {})
        if isinstance(gen, dict):
            candidates.update(gen)

        def pick(*names):
            for n in names:
                if n in candidates and candidates[n] is not None:
                    return candidates[n]
            return None

        meta["n_layers"] = pick("n_layer", "block_count", "n_layers")
        meta["n_kv_heads"] = pick("n_head_kv", "attention.head_count_kv", "n_kv_heads")
        # head_dim often must be derived: n_embd / n_head
        n_embd = pick("n_embd", "embedding_length")
        n_head = pick("n_head", "attention.head_count")
        hd = pick("head_dim")
        if hd is None and n_embd and n_head:
            try:
                hd = int(n_embd) // int(n_head)
            except (TypeError, ValueError, ZeroDivisionError):
                hd = None
        meta["head_dim"] = hd
        meta["n_ctx_train"] = pick("n_ctx_train", "context_length", "n_ctx")
        # KV cache type is a server launch flag, not always echoed; caller may inject it.
        meta["kv_cache_type"] = pick("cache_type_k", "type_k")

        # Fallback: some server builds (e.g. b9712) don't expose architecture via
        # /props at all. Read it from the GGUF the server reported, keyed off model_path.
        # We keep the server's runtime n_ctx but take arch numbers from the file.
        if not all(isinstance(meta.get(k), int) for k in ("n_layers", "n_kv_heads", "head_dim")):
            model_path = props.get("model_path")
            if model_path:
                from .gguf_meta import read_gguf_arch

                g = read_gguf_arch(model_path)
                for k in ("n_layers", "n_kv_heads", "head_dim"):
                    if meta.get(k) is None and g.get(k) is not None:
                        meta[k] = g[k]
                if meta.get("n_ctx_train") is None:
                    meta["n_ctx_train"] = g.get("n_ctx_train")
        return meta

    def chat(self, messages: list[dict], params: SamplingParams) -> GenResult:
        payload = {
            "messages": messages,
            "max_tokens": params.max_tokens,
            "temperature": params.temperature,
            "top_p": params.top_p,
            "repeat_penalty": params.repeat_penalty,
            "stop": params.stop or None,
            "stream": False,
        }
        if params.seed is not None:
            payload["seed"] = params.seed

        t0 = time.perf_counter()
        r = requests.post(
            f"{self.base_url}/v1/chat/completions",
            json=payload,
            timeout=self.timeout,
        )
        wall = time.perf_counter() - t0
        r.raise_for_status()
        data = r.json()

        text = data["choices"][0]["message"]["content"]
        usage = data.get("usage", {})
        prompt_toks = usage.get("prompt_tokens", 0)
        completion_toks = usage.get("completion_tokens", 0)

        # llama.cpp puts detailed timings in "timings" (ms). Convert to seconds.
        timings = data.get("timings", {})
        prefill_s = _ms(timings.get("prompt_ms"))
        decode_s = _ms(timings.get("predicted_ms"))
        decode_tok_s = timings.get("predicted_per_second")
        if decode_tok_s is None and decode_s and completion_toks:
            decode_tok_s = completion_toks / decode_s

        return GenResult(
            text=text,
            prompt_tokens=prompt_toks,
            completion_tokens=completion_toks,
            prefill_s=prefill_s,
            decode_s=decode_s,
            wall_s=wall,
            decode_tok_s=decode_tok_s,
            raw=data,
        )


def _ms(v):
    return (v / 1000.0) if isinstance(v, (int, float)) else None
