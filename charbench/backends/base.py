"""Inference backend abstraction.

A backend is anything that, given a list of chat messages and sampling params,
returns generated text plus timing/token metadata. We define one interface so the
rest of the harness never cares whether it's talking to llama.cpp (laptop, CUDA),
the same llama.cpp built for ROCm (desktop), or vLLM later.

RUNNABLE NOW: LlamaCppServerBackend (talks to a llama-server / koboldcpp HTTP API).
LATER (stubbed): VLLMBackend.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol


@dataclass
class GenResult:
    """Everything one generation call gives us back.

    timing fields come from the server when available; we fall back to wall-clock
    in the backend if a field is missing so metrics never crash on a sparse response.
    """
    text: str
    prompt_tokens: int
    completion_tokens: int
    # seconds; prompt eval (prefill) vs generation (decode) split when the server reports it
    prefill_s: float | None = None
    decode_s: float | None = None
    wall_s: float | None = None
    # tokens/sec for the decode phase; computed if not provided
    decode_tok_s: float | None = None
    raw: dict = field(default_factory=dict)  # untouched server payload, for debugging


@dataclass
class SamplingParams:
    max_tokens: int = 200
    temperature: float = 0.8
    top_p: float = 0.9
    repeat_penalty: float = 1.1
    stop: list[str] = field(default_factory=list)
    seed: int | None = None


class Backend(Protocol):
    """Minimal contract every backend implements."""

    def health(self) -> bool:
        """True if the server is reachable and a model is loaded."""
        ...

    def model_meta(self) -> dict:
        """Architecture numbers we need for KV math, read from the loaded model.

        Required keys (best-effort; None if the server can't report them):
          n_layers, n_kv_heads, head_dim, n_ctx_train, kv_cache_type
        """
        ...

    def chat(self, messages: list[dict], params: SamplingParams) -> GenResult:
        """messages: [{"role": "system"|"user"|"assistant", "content": str}, ...]"""
        ...
