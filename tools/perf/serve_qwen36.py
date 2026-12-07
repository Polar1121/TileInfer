"""Start a Qwen3.6 OpenAI server with optional code-level patches.

Usage:
  python tools/perf/serve_qwen36.py --patch none --port 8360
  python tools/perf/serve_qwen36.py --patch gdn_merge --port 8361
"""

from __future__ import annotations

import argparse
import os
import sys


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--patch", default="none", help="comma-separated: none,gdn_merge,gdn_chunk")
    parser.add_argument("--port", type=int, default=8360)
    parser.add_argument("--max-model-len", type=int, default=9216)
    parser.add_argument("--gpu-mem", type=float, default=0.94)
    parser.add_argument("--profiler-dir", default=None)
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--kv-cache-memory", type=int, default=None)
    parser.add_argument("--tp", type=int, default=1, help="tensor-parallel size")
    parser.add_argument("--text-only", action="store_true", help="disable image/video inputs (required for TP>1 on this stack)")
    parser.add_argument("--bringup-plan", default=None, help="bring-up plan json for --patch bringup")
    args = parser.parse_args()

    # The bridge probes TILEINFER_TP_SIZE before vLLM parses --tensor-parallel-size.
    if args.tp != 1:
        os.environ.setdefault("TILEINFER_TP_SIZE", str(args.tp))

    for name in args.patch.split(","):
        if name == "gdn_merge":
            from tools.perf.vllm_gdn_merge_patch import apply as apply_merge

            apply_merge()
        elif name == "gdn_chunk":
            from tools.perf.vllm_gdn_chunk_patch import apply as apply_chunk

            apply_chunk()
        elif name == "rmsnorm":
            from tools.perf.vllm_rmsnorm_patch import apply as apply_rmsnorm

            apply_rmsnorm()
        elif name == "tilekernels":
            from tools.perf.vllm_tilekernels_patch import apply as apply_tk

            apply_tk()
        elif name == "rope":
            from tools.perf.vllm_rope_patch import apply as apply_rope

            apply_rope()
        elif name == "cann_chunk":
            from tools.perf.vllm_cann_chunk_patch import apply as apply_cann

            apply_cann()
        elif name == "bringup":
            plan_path = args.bringup_plan or "/tmp/qwen36_deepgemm_bringup.json"
            if not os.path.isfile(plan_path):
                raise SystemExit(f"bring-up plan missing: {plan_path}")
            os.environ["TILEINFER_PLAN"] = plan_path
            os.environ["TILEINFER_BRINGUP"] = "1"
            print(f"[bringup] TILEINFER_PLAN={plan_path} TILEINFER_BRINGUP=1", flush=True)
        elif name == "deepgemm_bringup":
            # Official TileInfer bring-up: export the candidate plan so the vLLM
            # general-plugins entry (tileinfer.bridge.install) re-applies it in EVERY
            # process (APIServer, EngineCore, workers).  A direct install_impl_table()
            # call here would only patch the APIServer process, never the EngineCore
            # child that actually runs the model.

            plan_path = "/tmp/qwen36_deepgemm_bringup.json"
            if not os.path.isfile(plan_path):
                raise SystemExit(f"bring-up plan missing: {plan_path}")
            os.environ["TILEINFER_PLAN"] = plan_path
            os.environ["TILEINFER_BRINGUP"] = "1"
            print(f"[bringup] TILEINFER_PLAN={plan_path} TILEINFER_BRINGUP=1", flush=True)

    sys.argv = [
        "api_server",
        "--model", "/home/models/Qwen3.6-35B-A3B",
        "--served-model-name", "qwen36",
        "--trust-remote-code",
        "--max-model-len", str(args.max_model_len),
        "--max-num-seqs", "16",
        "--tensor-parallel-size", str(args.tp),
    ]
    if args.text_only:
        sys.argv += ["--limit-mm-per-prompt", '{"image":0,"video":0}']
    sys.argv += [
        "--gpu-memory-utilization", str(args.gpu_mem),
        "--port", str(args.port),
    ]
    if args.enforce_eager:
        sys.argv.append("--enforce-eager")
    if args.kv_cache_memory:
        sys.argv += ["--kv-cache-memory", str(args.kv_cache_memory)]
    if args.profiler_dir:
        sys.argv += [
            "--profiler-config.profiler", "torch",
            "--profiler-config.torch_profiler_dir", args.profiler_dir,
        ]
    import runpy

    runpy.run_module("vllm.entrypoints.openai.api_server", run_name="__main__")


if __name__ == "__main__":
    main()
