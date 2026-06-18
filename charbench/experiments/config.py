"""Config loading + derived values. RUNNABLE NOW."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from ..backends.base import SamplingParams


def load_config(path: str) -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    # derive cache budget in bytes from the budget block
    b = cfg.get("budget", {})
    total = b.get("total_vram_mb", 0)
    weights = b.get("reserve_weights_mb", 0)
    overhead = b.get("reserve_overhead_mb", 0)
    cache_mb = max(total - weights - overhead, 0)
    cfg["_cache_budget_bytes"] = cache_mb * 1024 * 1024
    return cfg


def load_persona(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def sampling_from_cfg(cfg: dict) -> SamplingParams:
    s = cfg.get("sampling", {})
    return SamplingParams(
        max_tokens=s.get("max_tokens", 200),
        temperature=s.get("temperature", 0.8),
        top_p=s.get("top_p", 0.9),
        repeat_penalty=s.get("repeat_penalty", 1.1),
        seed=s.get("seed"),
    )


def make_backend(cfg: dict):
    btype = cfg.get("backend", {}).get("type", "llamacpp")
    url = cfg.get("backend", {}).get("base_url", "http://localhost:8080")
    if btype == "llamacpp":
        from ..backends.llamacpp import LlamaCppServerBackend

        return LlamaCppServerBackend(base_url=url)
    if btype == "vllm":
        from ..backends.vllm import VLLMBackend

        return VLLMBackend(base_url=url)
    raise ValueError(f"unknown backend type: {btype}")


def ensure_results_dir() -> Path:
    p = Path("results")
    p.mkdir(exist_ok=True)
    return p
