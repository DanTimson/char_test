"""Run one character scene and log per-turn metrics. RUNNABLE NOW.

Walks the persona's scene_turns, maintaining the chat history, and after each turn
records: cumulative context tokens, KV bytes (for the server's current cache type),
decode tok/s, and VRAM used. Optionally injects the persona probe at configured depths
and scores it (trait-check).

This is the building block; sweep.py calls it once per KV cache type.
"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone

from ..metrics import kv_cache, persona, vram
from .config import (
    ensure_results_dir,
    load_config,
    load_persona,
    make_backend,
    sampling_from_cfg,
)


def run_scene(cfg: dict, persona_card: dict, kv_type: str | None = None) -> dict:
    backend = make_backend(cfg)
    if not backend.health():
        raise RuntimeError(
            "Backend not reachable. Start the llama.cpp server first "
            "(see scripts/setup_laptop.sh / README)."
        )

    meta = backend.model_meta()
    # kv_type override lets sweep.py label rows with the type the server was launched with,
    # since the server can't always self-report it.
    effective_kv = kv_type or meta.get("kv_cache_type") or "f16"
    params = sampling_from_cfg(cfg)

    messages = [{"role": "system", "content": persona_card["system_prompt"]}]
    if persona_card.get("greeting"):
        messages.append({"role": "assistant", "content": persona_card["greeting"]})

    probe_depths = set(cfg.get("probe_depths", []))
    probes = persona_card.get("probes", [])
    traits = persona.parse_traits(probes[0]["traits"]) if probes else []
    probe_turn_text = probes[0]["turn"] if probes else None

    rows = []
    ctx_tokens = 0
    fired_probe_depths = set()

    for i, user_turn in enumerate(persona_card["scene_turns"]):
        messages.append({"role": "user", "content": user_turn})
        res = backend.chat(messages, params)
        messages.append({"role": "assistant", "content": res.text})
        ctx_tokens = res.prompt_tokens + res.completion_tokens

        kv = kv_cache.describe(meta, effective_kv, ctx_tokens)
        row = {
            "turn": i,
            "kv_type": effective_kv,
            "ctx_tokens": ctx_tokens,
            "prompt_tokens": res.prompt_tokens,
            "completion_tokens": res.completion_tokens,
            "kv_bytes_per_token": kv.get("bytes_per_token"),
            "kv_total_mb": kv.get("total_kv_mb"),
            "decode_tok_s": res.decode_tok_s,
            "prefill_s": res.prefill_s,
            "decode_s": res.decode_s,
            "vram_used_mb": vram.vram_used_mb(),
            "probe_score": None,
            "reply_preview": res.text[:80].replace("\n", " "),
        }

        # Fire the probe when we cross a configured depth (once each).
        if probe_turn_text and traits:
            for d in sorted(probe_depths):
                if ctx_tokens >= d and d not in fired_probe_depths:
                    fired_probe_depths.add(d)
                    probe_msgs = messages + [{"role": "user", "content": probe_turn_text}]
                    presult = backend.chat(probe_msgs, params)
                    scored = persona.score_reply(presult.text, traits)
                    row["probe_score"] = scored["score"]
                    row["probe_depth"] = d
                    row["probe_reply_preview"] = presult.text[:80].replace("\n", " ")
                    break  # one probe per turn at most

        rows.append(row)

    return {
        "meta": meta,
        "kv_type": effective_kv,
        "rows": rows,
        "cache_budget_bytes": cfg.get("_cache_budget_bytes"),
        "max_ctx_for_budget": (
            kv_cache.max_context_for_budget(
                meta.get("n_layers"),
                meta.get("n_kv_heads"),
                meta.get("head_dim"),
                effective_kv,
                cfg.get("_cache_budget_bytes", 0),
            )
            if all(isinstance(meta.get(k), int) for k in ("n_layers", "n_kv_heads", "head_dim"))
            else None
        ),
    }


def _write_outputs(result: dict, tag: str):
    out = ensure_results_dir()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    base = out / f"scene_{tag}_{stamp}"
    with open(f"{base}.json", "w") as f:
        json.dump(result, f, indent=2)
    if result["rows"]:
        with open(f"{base}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(result["rows"][0].keys()))
            w.writeheader()
            w.writerows(result["rows"])
    print(f"wrote {base}.json and {base}.csv")
    if result.get("max_ctx_for_budget"):
        print(f"  est. max context for cache budget: ~{result['max_ctx_for_budget']:,} tokens")
    if result["meta"].get("n_layers") is None:
        print("  NOTE: model meta incomplete — KV math unavailable. "
              "Check backend.model_meta() against your llama.cpp version.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--persona", required=True)
    ap.add_argument("--kv-type", default=None,
                    help="label for the cache type the server was launched with")
    args = ap.parse_args()

    cfg = load_config(args.config)
    card = load_persona(args.persona)
    result = run_scene(cfg, card, kv_type=args.kv_type)
    _write_outputs(result, tag=result["kv_type"])


if __name__ == "__main__":
    main()
