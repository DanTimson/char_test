"""Sweep the scene across KV cache types. RUNNABLE NOW (semi-manual).

Important llama.cpp constraint: the KV cache type is a *server launch flag*
(--cache-type-k / --cache-type-v), not something we can change per-request. So a true
sweep means restarting the server once per type. We don't relaunch the server for you
by default (it may be remote, in tmux, or you may want to watch it), so this runner
operates in one of two modes:

  --mode single   run the scene once against the currently-running server, labeling
                  rows with --kv-type. Run this once per type, restarting the server
                  yourself between runs with the printed command. (Safe, explicit.)

  --mode auto     EXPERIMENTAL: if --server-cmd is given, the runner will start/stop
                  the server itself per type via subprocess. Only use locally where you
                  control the process. (Stubbed-guarded; see _auto_sweep.)

In both modes the per-type results are written by run_scene; this runner just prints the
launch commands and, in single mode, runs one type.
"""

from __future__ import annotations

import argparse

from .config import load_config, load_persona
from .run_scene import _write_outputs, run_scene


def _launch_cmd(model_path: str, kv_type: str, ctx: int, port: int = 8080) -> str:
    return (
        f"llama-server -m {model_path} -ngl 99 --ctx-size {ctx} "
        f"--cache-type-k {kv_type} --cache-type-v {kv_type} --port {port}"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--persona", required=True)
    ap.add_argument("--mode", choices=["single", "auto"], default="single")
    ap.add_argument("--kv-type", default=None,
                    help="(single mode) the type the running server was launched with")
    ap.add_argument("--model-path", default="<MODEL.gguf>",
                    help="only for printing launch commands")
    args = ap.parse_args()

    cfg = load_config(args.config)
    card = load_persona(args.persona)
    kv_types = cfg.get("kv_sweep", ["f16"])
    ctx = cfg.get("server_ctx_size", 8192)

    print("KV sweep plan — restart the server with each command, then run --mode single:")
    for t in kv_types:
        print(f"  [{t}]  {_launch_cmd(args.model_path, t, ctx)}")
    print()

    if args.mode == "single":
        kv = args.kv_type or kv_types[0]
        print(f"Running scene against current server, labeling KV type = {kv}")
        result = run_scene(cfg, card, kv_type=kv)
        _write_outputs(result, tag=result["kv_type"])
        print("\nTo cover the rest of the sweep: restart the server with the next "
              "command above and re-run with --kv-type <type>.")
    else:
        _auto_sweep(cfg, card, kv_types, ctx)


def _auto_sweep(cfg, card, kv_types, ctx):
    """EXPERIMENTAL automatic server relaunch per type. PLACEHOLDER-GUARDED.

    Intentionally not implemented yet: relaunching a server robustly (waiting for
    health, clean teardown, handling remote vs local) is fiddly and machine-specific.
    Implement on the laptop first where the server is local. Until then, use --mode single.
    """
    raise NotImplementedError(
        "auto mode (self-relaunching server per KV type) is not implemented yet; "
        "use --mode single and restart the server manually between types."
    )


if __name__ == "__main__":
    main()
