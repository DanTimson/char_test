# charbench

A small instrumented harness for running LLM-driven *character* models locally and
measuring how the inference-efficiency techniques (KV-cache growth, KV quantization,
context eviction, throughput/offload) behave in practice.

The use case is deliberately the *forgiving* one — playing a character (SillyTavern /
"Dungeon AI" style), not fact retrieval — so the failure modes we measure are persona
drift, context pressure, and repetition, not factual accuracy.

## Two-machine scope

This repo is designed to run the **same harness** across two very different machines,
parameterized by a per-machine profile (see `configs/`):

| Machine        | GPU            | VRAM  | Backend | Role |
|----------------|----------------|-------|---------|------|
| Laptop         | 1050Ti Mobile  | 4 GB  | CUDA (Pascal sm_61) | small models, where the limits *bite* and are visible |
| Remote desktop | RX 7900 XTX    | 24 GB | ROCm (RDNA3)        | larger models + LoRA training; limits recede |

**What runs today (laptop):** a 3B-Q4 model via a llama.cpp server, a fixed multi-turn
character scene, and the four metrics. Everything in `RUNNABLE NOW` below.

**Placeholders, interfaces defined (later phases):** ROCm build path, larger-model
profiles for the desktop, and the LoRA fine-tune -> merge -> quantize pipeline.
These are stubbed with clear `NotImplementedError`s and docstrings so the shape is
fixed but you don't run them yet.

## RUNNABLE NOW

```bash
# 0. one-time: build/install a llama.cpp server with CUDA for Pascal, download a model
bash scripts/setup_laptop.sh          # see script header: edits needed for your paths

# 1. start the backend (separate terminal), then:
python -m charbench.experiments.run_scene --config configs/laptop.yaml \
    --persona personas/example_character.json

# 2. the four metrics, swept over KV cache types:
python -m charbench.experiments.sweep --config configs/laptop.yaml \
    --persona personas/example_character.json
```

Results land in `results/` as CSV + JSON for later plotting.

## Layout

```
charbench/
  backends/        # how we talk to an inference server (llama.cpp now; vllm/ROCm later)
  metrics/         # the four measurements, each independent and testable
  experiments/     # orchestration: run a scene, sweep configs, collect metrics
personas/          # character cards + the consistency-probe definitions
configs/           # per-machine + per-experiment profiles (laptop.yaml runnable now)
scripts/           # setup/bootstrap, per-machine (gitignored deps reconstructed here)
results/           # CSV/JSON outputs (gitignored)
docs/              # design notes, the metric definitions, extension plan
```

## Why a harness and not just SillyTavern

SillyTavern lets you *play*; this lets you *measure*. The point is to turn the Q6
budgeting reasoning (weights vs KV, quantization ratios, context ceilings) into numbers
from your own GPUs, and to compare the same experiment on a 4 GB Pascal card and a
24 GB RDNA3 card. You can still point SillyTavern at the same backend for the play side.

See `docs/DESIGN.md` for the metric definitions and `docs/EXTENSION_PLAN.md` for phases.
