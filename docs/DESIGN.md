# charbench — design notes

## What it measures, and why these four

The project turns the Q6 inference-budgeting reasoning into measurements from real
GPUs, using the *forgiving* character-roleplay workload (no fact retrieval), so the
failure modes are persona drift and context pressure rather than factual error.

### 1. KV-cache growth (`metrics/kv_cache.py`)
`bytes/token = 2 * n_layers * n_kv_heads * head_dim * bytes_per_elem`, total scales
linearly with context. We log it per turn so you watch it grow and see where it would
hit the cache budget. Architecture numbers come from the loaded model (`model_meta`),
not hardcoded, so swapping models keeps the math correct.

### 2. KV quantization effect
Swept via the server's `--cache-type-k/v` flag (f16 / q8_0 / q4_0 — Pascal can't do
FP8, so these are llama.cpp's integer/f16 types). For each type we record per-token
cost, max-context-for-budget, peak VRAM, and the persona score, which is the direct
test of "cheaper KV buys more context, at what quality cost."

### 3. Persona consistency vs context depth (`metrics/persona.py`)
A *proxy*, stated as such in outputs. The persona defines concrete checkable traits
(uses a specific address word, knows its name, holds a stated attitude, doesn't break
character). At configured context depths a probe turn is injected and scored by simple
regex rules. Crude but reproducible and local. The judge-model alternative is stubbed
(`metrics/judge.py`) for the desktop, where a second model fits.

### 4. Throughput / offload
Decode tok/s from the server's `timings`, logged as context fills. The interesting
event is the cliff when layers spill to CPU (laptop, when `-ngl` exceeds what fits).

## Key design choices

- **Backend abstraction** (`backends/base.py`): the harness talks to an HTTP inference
  server through one interface, so llama.cpp-CUDA (laptop), llama.cpp-ROCm (desktop),
  and vLLM (later) are swappable with zero changes to experiments.
- **VRAM read from outside the process** (`metrics/vram.py`): shelling to nvidia-smi /
  rocm-smi, because in-process VRAM reads are unreliable (especially under WSL).
- **Graceful degradation**: if the server can't report architecture numbers, KV math
  returns None with a note instead of crashing — the scene still runs.
- **Fixed seed + scripted scene**: same turns every run, so cross-config and
  cross-machine comparisons are apples-to-apples.

## Known limitations (be honest in any writeup)

- The persona metric is a regex proxy, not a real consistency eval.
- Quantized-KV byte counts ignore small per-block scale metadata (clean lower bound).
- KV type requires a server restart to change (it's a launch flag), so the sweep is
  semi-manual in `--mode single` until auto-relaunch is implemented.
- llama.cpp `/props` field names drift across versions; `model_meta` probes several but
  may still miss numbers on some builds — verify once per llama.cpp update.
