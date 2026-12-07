"""Qwen3.6-shape BF16 GEMM microbenchmark: DeepGEMM vs ACLNN/torch on 950PR.

Phase 1 item 2.  It answers one question before any provider work:

    on Qwen3.6's real GEMM shapes, is DeepGEMM-Ascend 0.1.6 at least 10% faster than the
    vendor path, with matching output?

Dense shapes come from /home/models/Qwen3.6-35B-A3B/config.json (hidden 2048, 16 Q / 2 KV
heads at head_dim 256, 256 experts with intermediate 512, shared expert 512, vocab 248320).
Grouped shapes model the routed experts; note that DeepGEMM's m-grouped kernel uses a
psum layout with 256-row alignment, so a decode batch of 16 tokens over 256 experts pays
256x padding -- the benchmark prints that instead of hiding it.

Run under ``scripts/env-deepseek950.sh``:

    python tools/deepseek/bench_gemm_qwen36.py --device npu:0 --json-out /tmp/gemm.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys

import torch
import torch_npu

import deep_gemm

WARMUP = 10
ITERS = 30

# The stock bench_msprof L2 flush fails on this CANN/device (aclrtDeviceL2CacheFlush
# 207000), so evict L2 with a 512 MiB write outside the timed interval.  Without this,
# small weight matrices stay in L2 and the per-module numbers are not HBM-bound.
_FLUSH = None


def _flush_l2() -> None:
    # A 2 GiB read evicts L2; writes do not allocate/evict reliably on this device.
    global _FLUSH
    if _FLUSH is None:
        _FLUSH = torch.empty(512 * 1024 * 1024, dtype=torch.float32, device="npu")
    return torch.sum(_FLUSH)


def _time(fn, warmup: int = WARMUP, iters: int = ITERS) -> float:
    for _ in range(warmup):
        _flush_l2()
        fn()
    torch.npu.synchronize()
    times = []
    for _ in range(iters):
        _flush_l2()
        start = torch.npu.Event(enable_timing=True)
        end = torch.npu.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.npu.synchronize()
        times.append(start.elapsed_time(end))
    return statistics.median(times)


def _dense_case(m: int, n: int, k: int, device: str) -> dict:
    a = torch.randn(m, k, dtype=torch.bfloat16, device=device)
    b = torch.randn(n, k, dtype=torch.bfloat16, device=device)
    d = torch.empty(m, n, dtype=torch.bfloat16, device=device)
    b_t = b.t()

    dg_ms = _time(lambda: deep_gemm.bf16_gemm_nt(a, b, d))
    aclnn_ms = _time(lambda: deep_gemm.aclnn_bf16_gemm_nt(a, b, d))
    torch.npu.synchronize()
    ref = torch.mm(a, b_t)
    # correctness of the DeepGEMM kernel against the ACLNN/torch result
    deep_gemm.bf16_gemm_nt(a, b, d)
    torch.npu.synchronize()
    diff = (d.float() - ref.float()).abs()
    max_abs = diff.max().item()
    rel = (max_abs / ref.float().abs().max().clamp_min(1e-6)).item()
    return {
        "m": m,
        "n": n,
        "k": k,
        "flops": 2 * m * n * k,
        "deep_gemm_ms": round(dg_ms, 4),
        "aclnn_ms": round(aclnn_ms, 4),
        "ratio_dg_over_aclnn": round(dg_ms / aclnn_ms, 3) if aclnn_ms else None,
        "max_abs_diff": max_abs,
        "max_rel_diff": rel,
    }


def _psum_layout(group_sizes: list[int], alignment: int = 256) -> tuple[int, list[int]]:
    psum = 0
    layout = []
    for size in group_sizes:
        psum += size
        layout.append(psum)
        psum = (psum + alignment - 1) // alignment * alignment
    return psum, layout


def _grouped_case(groups: int, per_group: int, n: int, k: int, device: str) -> dict:
    total_m, layout = _psum_layout([per_group] * groups)
    a = torch.zeros(total_m, k, dtype=torch.bfloat16, device=device)
    b = torch.randn(groups, n, k, dtype=torch.bfloat16, device=device)
    d = torch.empty(total_m, n, dtype=torch.bfloat16, device=device)
    grouped_layout = torch.tensor(layout, dtype=torch.int32, device=device)

    def run_dg() -> None:
        deep_gemm.m_grouped_bf16_gemm_nt_contiguous(
            a, b, d, grouped_layout, use_psum_layout=True, ensure_zero_padding=True
        )

    run_dg()
    torch.npu.synchronize()
    dg_ms = _time(run_dg)

    # Vendor comparison: torch_npu grouped matmul over per-group tensors.
    xs = [torch.randn(per_group, k, dtype=torch.bfloat16, device=device) for _ in range(groups)]
    # torch_npu's list API is x [m, k] @ weight [k, n], while DeepGEMM's b is [n, k].
    ws = [b[i].t().contiguous() for i in range(groups)]
    try:
        npu_ms = _time(lambda: torch_npu.npu_grouped_matmul(xs, ws, group_type=-1))
        npu_error = None
    except Exception as exc:  # noqa: BLE001 - report, do not fail the whole bench
        npu_ms = None
        npu_error = f"{type(exc).__name__}: {exc}"
    return {
        "groups": groups,
        "per_group": per_group,
        "n": n,
        "k": k,
        "real_tokens": groups * per_group,
        "padded_rows": total_m,
        "padding_factor": round(total_m / max(groups * per_group, 1), 2),
        "deep_gemm_ms": round(dg_ms, 4),
        "npu_grouped_ms": round(npu_ms, 4) if npu_ms is not None else None,
        "ratio_dg_over_npu": round(dg_ms / npu_ms, 3) if npu_ms else None,
        "npu_error": npu_error,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--json-out", default=None)
    parser.add_argument("--grouped", action="store_true", help="also run routed-expert grouped GEMM")
    parser.add_argument("--skip-dense", action="store_true", help="run only the grouped cases")
    args = parser.parse_args()
    device = args.device

    print(f"deep_gemm={deep_gemm.__version__} device={torch.npu.get_device_name(0)}")

    # (name, N, K, M list).  M=decode batch, M=prefill tokens.
    # Exact Qwen3.6 shapes: full attention qkv includes the output gate
    # (16 heads * 256 dim * 2) + 2 KV heads; GDN qkvz is 2*key + 2*value.
    dense_specs = [
        ("full_qkv", 9216, 2048, (1, 16, 512, 1024, 4096)),
        ("full_o", 2048, 4096, (1, 16, 512, 1024, 4096)),
        ("gdn_in_qkvz", 12288, 2048, (1, 16, 512, 1024, 4096)),
        ("gdn_ba", 64, 2048, (1, 16, 512, 1024)),
        ("gdn_out", 2048, 4096, (1, 16, 512, 1024, 4096)),
        ("shared_gate_up", 1024, 2048, (1, 16, 512, 1024, 4096)),
        ("shared_down", 2048, 512, (1, 16, 512, 1024, 4096)),
        ("lm_head", 248320, 2048, (1, 16, 512, 1024)),
    ]
    report: dict = {"device": torch.npu.get_device_name(0), "dense": [], "grouped": []}
    for name, n, k, ms in ([] if args.skip_dense else dense_specs):
        for m in ms:
            row = _dense_case(m, n, k, device)
            row["name"] = name
            report["dense"].append(row)
            print(json.dumps(row), flush=True)

    if args.grouped:
        # Prefill-like (large M per expert) and decode-like (1 token per expert).
        for per_group, n, k in ((256, 1024, 2048), (256, 2048, 512), (1, 1024, 2048)):
            row = _grouped_case(256, per_group, n, k, device)
            report["grouped"].append(row)
            print(json.dumps(row), flush=True)

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2, ensure_ascii=False)
        print("SAVED", args.json_out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
