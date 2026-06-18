"""vLLM backend. PLACEHOLDER — not implemented yet.

Reason it's stubbed and not built now:
  - On the laptop (4 GB Pascal) vLLM is overkill and Pascal support is poor.
  - On the desktop (RX 7900 XTX, ROCm) vLLM *does* exist but ROCm support is
    patchier than CUDA; we reach for it only if/when we want continuous batching
    or higher throughput than llama.cpp gives.

The interface matches Backend so swapping it in later requires no changes elsewhere.
When implemented, this should talk to a running `vllm serve` OpenAI-compatible server,
so much of LlamaCppServerBackend.chat() can be reused — only model_meta() and the
launch assumptions differ.
"""

from __future__ import annotations

from .base import GenResult, SamplingParams


class VLLMBackend:
    def __init__(self, base_url: str = "http://localhost:8000"):
        self.base_url = base_url

    def health(self) -> bool:
        raise NotImplementedError("VLLMBackend is a placeholder for the desktop/ROCm phase.")

    def model_meta(self) -> dict:
        raise NotImplementedError("VLLMBackend is a placeholder for the desktop/ROCm phase.")

    def chat(self, messages: list[dict], params: SamplingParams) -> GenResult:
        raise NotImplementedError("VLLMBackend is a placeholder for the desktop/ROCm phase.")
