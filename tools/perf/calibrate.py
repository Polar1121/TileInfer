"""Calibrate the hardware constants used by the Qwen3.6 hotspot table.

Everything here is measured on the local NPU, with NPU events, so the roofline table does
not rely on vendor paper numbers.  Run once per machine/driver/CANN stack:

    python tools/perf/calibrate.py --device npu:0 --json-out docs/notes/hardware-950pr.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys

import torch
import torch_npu


def _time(fn, warmup: int = 5, iters: int = 20) -> float:
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    samples = []
    for _ in range(iters):
        start = torch.npu.Event(enable_timing=True)
        end = torch.npu.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.npu.synchronize()
        samples.append(start.elapsed_time(end))
    return statistics.median(samples)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args()
    dev = args.device

    props = torch.npu.get_device_properties(0)
    name = torch.npu.get_device_name(0)

    # --- HBM bandwidth: device-to-device copy, read + write the same bytes.
    n_copy = 256 * 1024 * 1024  # 256M float32 = 1 GiB
    src = torch.empty(n_copy, dtype=torch.float32, device=dev)
    dst = torch.empty_like(src)
    src.fill_(1.0)
    copy_ms = _time(lambda: dst.copy_(src))
    copy_bw = (2 * n_copy * 4) / (copy_ms * 1e-3) / 1e12  # TB/s

    # Read-only and write-only: the weight-read bound uses the read bandwidth, which is
    # higher than a copy because decode reads weights and writes very little activation.
    src.fill_(1.0)
    read_ms = _time(lambda: torch.sum(src))
    read_bw = (n_copy * 4) / (read_ms * 1e-3) / 1e12
    write_ms = _time(lambda: dst.fill_(1.0))
    write_bw = (n_copy * 4) / (write_ms * 1e-3) / 1e12

    # --- Vector bandwidth: a + b -> c (read 2, write 1).
    a = torch.empty(n_copy, dtype=torch.float32, device=dev).fill_(1.0)
    b = torch.empty_like(a).fill_(2.0)
    c = torch.empty_like(a)
    add_ms = _time(lambda: torch.add(a, b, out=c))
    vec_bw = (3 * n_copy * 4) / (add_ms * 1e-3) / 1e12  # TB/s

    # --- BF16 MMA peak: large square GEMM through ACLNN.
    gemm_results = {}
    for size in (8192, 16384):
        x = torch.randn(size, size, dtype=torch.bfloat16, device=dev)
        w = torch.randn(size, size, dtype=torch.bfloat16, device=dev)
        gems = _time(lambda: torch.mm(x, w), warmup=3, iters=10)
        flops = 2 * size * size * size
        gemm_results[str(size)] = {
            "ms": round(gems, 4),
            "tflops": round(flops / (gems * 1e-3) / 1e12, 2),
        }
        del x, w
        torch.npu.empty_cache()
    mma_peak = max(item["tflops"] for item in gemm_results.values())

    # --- Launch overhead: many tiny ops between two events.
    one = torch.ones(1, device=dev)
    two = torch.ones(1, device=dev)
    launches = 1000
    start = torch.npu.Event(enable_timing=True)
    end = torch.npu.Event(enable_timing=True)
    start.record()
    for _ in range(launches):
        torch.add(one, two)
    end.record()
    torch.npu.synchronize()
    launch_us = start.elapsed_time(end) * 1000 / launches

    report = {
        "device": name,
        "aicore_count": props.multi_processor_count if hasattr(props, "multi_processor_count") else None,
        "hbm_total_mb": getattr(props, "total_memory", None),
        "hbm_copy_gib": round(n_copy * 4 / 2**30, 3),
        "hbm_copy_ms": round(copy_ms, 4),
        "hbm_copy_tbs": round(copy_bw, 3),
        "hbm_read_ms": round(read_ms, 4),
        "hbm_read_tbs": round(read_bw, 3),
        "hbm_write_ms": round(write_ms, 4),
        "hbm_write_tbs": round(write_bw, 3),
        # Weight-read dominated kernels use the read bandwidth.
        "hbm_bandwidth_tbs": round(read_bw, 3),
        "vector_add_ms": round(add_ms, 4),
        "vector_bandwidth_tbs": round(vec_bw, 3),
        "bf16_gemm": gemm_results,
        "bf16_mma_peak_tflops": round(mma_peak, 2),
        "launch_overhead_us": round(launch_us, 4),
        "notes": {
            "hbm_bandwidth": "read+write of a 1 GiB copy",
            "vector_bandwidth": "a+b->c, read2+write1",
            "mma_peak": "large square bf16 GEMM through ACLNN",
            "launch_overhead": f"mean gap of {launches} dependent tiny adds on the device timeline",
        },
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2, ensure_ascii=False)
        print("SAVED", args.json_out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
