"""Mega MoE feasibility + latency on Qwen3.6 shapes (FP8xFP4 experts).

Phase 2 experiment.  The stock DeepGEMM-Ascend 2026.11 Mega MoE kernel is compiled for the
950DT topology (``kNumAICores = 32``); this box is 950PR with 28 AI cores and refuses with
``runtime->get_num_sms() == kNumAICores``.  After rebuilding the research tree with
``kNumAICores = 28`` the kernel runs, and this script measures it with NPU events (the
stock ``bench_msprof`` path fails on ``aclrtDeviceL2CacheFlush`` here).

Qwen3.6 shapes: hidden 2048, expert intermediate 512, 256 experts, top-8, one 512-wide
shared expert.  Experts are FP4 and the shared expert FP8, exactly the Mega MoE contract.

Run under ``scripts/env-deepseek950.sh``:

    python tools/deepseek/bench_mega_moe.py --num-processes 1 --tokens 128 1024 4096
    python tools/deepseek/bench_mega_moe.py --num-processes 8 --tokens 128 1024 4096
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys

import torch
import torch.distributed as dist
import torch.multiprocessing
import torch_npu

import deep_gemm

SRC = os.environ.get("TILEINFER_DEEPGEMM_SRC", "")
if SRC:
    sys.path.insert(0, os.path.join(SRC, "tests"))

from deep_gemm.testing.envs import init_dist  # noqa: E402
from test_mega_moe import MegaMoECase  # noqa: E402

HIDDEN = 2048
INTER = 512
EXPERTS = 256
TOP_K = 8
SHARED = 1
WARMUP = 10
ITERS = 30


def _time(fn) -> float:
    for _ in range(WARMUP):
        fn()
    torch.npu.synchronize()
    times = []
    for _ in range(ITERS):
        start = torch.npu.Event(enable_timing=True)
        end = torch.npu.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.npu.synchronize()
        times.append(start.elapsed_time(end))
    return statistics.median(times)


def worker(local_rank: int, args: argparse.Namespace) -> None:
    rank, num_ranks, group = init_dist(local_rank, args.num_processes)
    capacity = max(args.tokens)
    base = deep_gemm.SymmBuffer(
        group, EXPERTS, capacity, TOP_K, HIDDEN, INTER, num_shared_experts=SHARED
    )
    case = MegaMoECase(
        group,
        HIDDEN,
        INTER,
        EXPERTS,
        TOP_K,
        capacity,
        SHARED,
        with_baseline=False,
        base=base,
        rms_norm=True,
        rms_eps=1e-6,
    )
    rows = []
    try:
        for tokens in args.tokens:
            case.buffer.destroy()
            case.buffer = deep_gemm.SymmBuffer(
                group, EXPERTS, tokens, TOP_K, HIDDEN, INTER,
                num_shared_experts=SHARED, base=base,
            )
            case.create_inputs(tokens)
            # compile / warm both variants
            case.run_fused()
            case.run_fused(use_rms_norm=False)

            ms_fused = _time(lambda: case.run_fused())
            ms_no_rms = _time(lambda: case.run_fused(use_rms_norm=False))
            ms_low_latency = None
            if tokens <= 4096:
                try:
                    case.run_fused(low_latency=True)
                    ms_low_latency = _time(lambda: case.run_fused(low_latency=True))
                except Exception as exc:  # noqa: BLE001
                    ms_low_latency = f"error: {type(exc).__name__}: {exc}"
            rows.append(
                {
                    "tokens": tokens,
                    "fused_rms_ms": round(ms_fused, 4),
                    "fused_no_rms_ms": round(ms_no_rms, 4),
                    "low_latency_ms": round(ms_low_latency, 4)
                    if isinstance(ms_low_latency, float)
                    else ms_low_latency,
                }
            )
        dist.barrier(group)
        payload = json.dumps(rows).encode()
        gathered = [None] * num_ranks
        dist.all_gather_object(gathered, payload, group=group)
        if rank == 0:
            per_rank = [json.loads(item.decode()) for item in gathered]
            merged = []
            for index, tokens in enumerate(args.tokens):
                fused = max(r[index]["fused_rms_ms"] for r in per_rank)
                no_rms = max(r[index]["fused_no_rms_ms"] for r in per_rank)
                ll_values = [
                    r[index]["low_latency_ms"]
                    for r in per_rank
                    if isinstance(r[index]["low_latency_ms"], float)
                ]
                merged.append(
                    {
                        "tokens": tokens,
                        "ranks": num_ranks,
                        "slowest_fused_rms_ms": round(fused, 4),
                        "slowest_fused_no_rms_ms": round(no_rms, 4),
                        "slowest_low_latency_ms": round(max(ll_values), 4) if ll_values else None,
                        "per_rank": per_rank,
                    }
                )
            out = {
                "device": torch.npu.get_device_name(0),
                "hidden": HIDDEN,
                "intermediate": INTER,
                "experts": EXPERTS,
                "top_k": TOP_K,
                "shared_experts": SHARED,
                "rows": merged,
            }
            print("RESULT " + json.dumps(out), flush=True)
            if args.json_out:
                with open(args.json_out, "w", encoding="utf-8") as fh:
                    json.dump(out, fh, indent=2, ensure_ascii=False)
    finally:
        case.destroy()
        base.destroy()
        dist.destroy_process_group()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-processes", type=int, default=1)
    parser.add_argument("--tokens", type=int, nargs="+", default=[128, 1024, 4096])
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args()
    torch.multiprocessing.spawn(worker, args=(args,), nprocs=args.num_processes)
    return 0


if __name__ == "__main__":
    sys.exit(main())
