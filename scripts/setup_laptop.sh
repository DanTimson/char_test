#!/usr/bin/env bash
# Laptop bootstrap — RUNNABLE NOW. Edit the marked paths before running.
# Target: WSL2 Ubuntu, 1050Ti Mobile (Pascal sm_61), CUDA.
#
# This is per-machine: anything it builds/downloads is NOT in the repo (gitignored),
# so a fresh clone re-runs this. The desktop will need its own (ROCm) variant later.
set -euo pipefail

echo "== step 0: verify the GPU is visible in WSL =="
# In WSL you do NOT install a Linux NVIDIA driver — the Windows driver provides the GPU.
# nvidia-smi must show the 1050Ti or nothing else here matters.
if ! command -v nvidia-smi >/dev/null; then
  echo "nvidia-smi not found in WSL. Install a recent Windows NVIDIA driver and the"
  echo "CUDA toolkit inside Ubuntu, ensure WSL2 (not 1). Aborting."
  exit 1
fi
nvidia-smi || { echo "nvidia-smi failed — GPU not passed through to WSL."; exit 1; }

echo "== step 1: build llama.cpp with CUDA for Pascal (sm_61) =="
# EDIT: where you want llama.cpp to live
LLAMA_DIR="${LLAMA_DIR:-$HOME/llama.cpp}"
if [ ! -d "$LLAMA_DIR" ]; then
  git clone https://github.com/ggml-org/llama.cpp "$LLAMA_DIR"
fi
cd "$LLAMA_DIR"
# CMAKE_CUDA_ARCHITECTURES=61 is the Pascal target — without it newer builds may omit
# sm_61 kernels (the same class of issue as the cu118 PyTorch fix).
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=61
cmake --build build --config Release -j"$(nproc)"
echo "llama-server built at: $LLAMA_DIR/build/bin/llama-server"

echo "== step 2: download a 3B Q4 model =="
# EDIT: pick your model + dest. Example placeholder; use huggingface-cli or a direct URL.
MODEL_DIR="${MODEL_DIR:-$HOME/models}"
mkdir -p "$MODEL_DIR"
echo "Download a GGUF into $MODEL_DIR manually, e.g.:"
echo "  huggingface-cli download <repo> <file>.gguf --local-dir $MODEL_DIR"
echo "Suggested: a Llama-3.2-3B-Instruct or Qwen2.5-3B-Instruct Q4_K_M GGUF (~2 GB)."

echo "== step 3: launch command (run in a separate terminal) =="
echo "  $LLAMA_DIR/build/bin/llama-server -m $MODEL_DIR/<model>.gguf \\"
echo "      -ngl 99 --ctx-size 8192 --cache-type-k q8_0 --cache-type-v q8_0 --port 8080"
echo
echo "Then (in the project venv):"
echo "  python -m charbench.experiments.run_scene --config configs/laptop.yaml \\"
echo "      --persona personas/example_character.json --kv-type q8_0"
echo
echo "Setup checks done. The model download + server launch are manual by design."
