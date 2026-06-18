#!/usr/bin/env bash
# Desktop bootstrap — PLACEHOLDER (ROCm phase). RX 7900 XTX (RDNA3), 24 GB, ROCm.
# Not for running yet; documents the intended per-machine setup so the desktop phase
# is a fill-in, not a redesign. Same harness, different build flags + VRAM tool.
set -euo pipefail

echo "== step 0: verify ROCm sees the GPU =="
# rocm-smi must list the 7900 XTX. (You've run ROCm on this box before for HNSW/Spark.)
if ! command -v rocm-smi >/dev/null; then
  echo "rocm-smi not found. Install ROCm and confirm the 7900 XTX is visible. Aborting."
  exit 1
fi
rocm-smi || true

echo "== step 1: build llama.cpp with HIP/ROCm =="
# Key difference from laptop: -DGGML_HIP=ON instead of -DGGML_CUDA=ON.
# RDNA3 gfx target is typically gfx1100; set AMDGPU_TARGETS accordingly.
LLAMA_DIR="${LLAMA_DIR:-$HOME/llama.cpp}"
echo "TODO (desktop): clone llama.cpp and:"
echo "  cmake -B build -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1100"
echo "  cmake --build build --config Release -j\$(nproc)"

echo "== step 2: models =="
echo "TODO: download a 3B Q4 (shared baseline with laptop) AND a larger model"
echo "      (14B-Q5 or 32B-Q4) that only 24 GB can hold — the cross-machine contrast."

echo "== step 3: verify metrics/vram.py rocm parse =="
echo "TODO: run 'rocm-smi --showmeminfo vram --json' and confirm the field name"
echo "      matched in charbench/metrics/vram.py:_amd_used_mb (marked PLACEHOLDER-VERIFY)."

echo "Placeholder only — see docs/EXTENSION_PLAN.md for the desktop phase checklist."
