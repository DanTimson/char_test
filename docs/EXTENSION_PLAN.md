# Extension plan — phases

The repo runs phase 1 now; phases 2–3 are scaffolded (stubs + placeholder configs/scripts)
so each is a fill-in, not a redesign.

## Phase 1 — Laptop harness (RUNNABLE NOW)
- 3B-Q4 via llama.cpp-CUDA server (Pascal sm_61).
- Scene runner + four metrics; KV sweep in `--mode single`.
- Output: per-turn CSV/JSON in `results/`.
- Status: complete and runnable. Entry points:
  - `scripts/setup_laptop.sh`
  - `python -m charbench.experiments.run_scene ...`
  - `python -m charbench.experiments.sweep ... --mode single`

### To finish phase 1 polish (small, optional)
- Implement `sweep.py` `--mode auto` (self-relaunch server per KV type) — local only.
- Add a plotting helper (CSV -> KV-growth curve, score-vs-depth, tok/s-vs-ctx).

## Phase 2 — Desktop / ROCm + larger models
- Build llama.cpp with `-DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1100` (`scripts/setup_desktop.sh`).
- Verify `metrics/vram.py:_amd_used_mb` against real `rocm-smi` output (PLACEHOLDER-VERIFY).
- `configs/desktop.yaml`: set model names + per-model weight reserves; deeper probe depths.
- Cross-machine comparison: run the SAME persona + probe on a 3B on BOTH machines, plus a
  14B/32B that only 24 GB holds. The contrast (limits bite vs limits recede) is the payoff.
- Optional: implement `metrics/judge.py` (a larger model scores persona consistency),
  and/or `backends/vllm.py` if you want continuous batching/throughput beyond llama.cpp.

## Phase 3 — LoRA character tuning (desktop) -> quantize -> run on laptop
Conceptual guardrail (important): LoRA *adapts behavior*, it does NOT shrink the model.
Size comes from quantization. So:
  1. LoRA-train a **3B** (target size the laptop can run quantized) on the desktop —
     not a 14B/32B, whose quantized form still won't fit 4 GB.
  2. Merge adapter -> base, then quantize merged 3B to Q4 GGUF.
  3. Run the tuned 3B on the laptop via the existing phase-1 harness.
- Data: a few hundred consistent in-character exchanges beat thousands of noisy ones.
  Optionally generate them with a larger desktop model (data-level distillation) — the
  big model's quality enters via the training data; the 3B absorbs what its capacity allows.
- IP note: use an ORIGINAL character (as in `personas/example_character.json`) to keep
  training data and outputs clean.
- Measurement payoff: add a third comparison axis — prompt-only 3B vs LoRA'd 3B vs larger
  base — through the same persona probe. This quantifies how much the LoRA closes the gap.
- Tooling: LoRA uses the PyTorch/PEFT path (axolotl/unsloth), NOT llama.cpp (which can't
  train). ROCm support for these is patchier than CUDA — budget setup time.

## Cross-cutting reminders
- Anything gitignored (models, llama.cpp build, venv, vendored deps) is per-machine and
  reconstructed by the setup scripts — a fresh clone on either box runs setup first.
- Keep persona + seed fixed across machines/phases so comparisons stay valid.
