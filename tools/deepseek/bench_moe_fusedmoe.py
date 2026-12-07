"""Re-test grouped BF16 GEMM against the *real* Ascend FusedMoE MLP path.

The earlier benchmark compared DeepGEMM's m-grouped kernel against torch_npu's Python
list API, which is not what vLLM runs.  The real bf16 path is
``vllm_ascend.ops.fused_moe.moe_mlp.unquant_apply_mlp``:

    gate_up = npu_grouped_matmul(x=[x], weight=[w1], split_item=2,
                                 group_type=0, group_list=counts)[0]
    act     = npu_swiglu(gate_up)
    down    = npu_grouped_matmul(x=[act], weight=[w2], split_item=2,
                                 group_type=0, group_list=counts)[0]

This script reproduces that exact sequence and compares it with a DeepGEMM
``m_grouped_bf16_gemm_nt_contiguous`` sequence (psum layout, 256-row alignment).  The
DeepGEMM side includes the scatter into the psum layout, because that is part of adopting
it; the vendor side takes the compact activations the dispatcher already produced.

Run under ``scripts/env-deepseek950.sh``:

    python tools/deepseek/bench_moe_fusedmoe.py --device npu:0
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys

import torch
import torch_npu

import deep_gemm

HIDDEN = 2048
INTER = 512
EXPERTS = 256
ALIGN = 256
WARMUP = 5
ITERS = 20


def _time(fn, warmup: int = WARMUP, iters: int = ITERS) -> float:
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    times = []
    for _ in range(iters):
        start = torch.npu.Event(enable_timing=True)
        end = torch.npu.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.npu.synchronize()
        times.append(start.elapsed_time(end))
    return statistics.median(times)


def _counts(total_m: int, per_group: int | None) -> list[int]:
    if per_group is not None:
        return [per_group] * EXPERTS
    # Decode-like: 16 tokens x top-8 placed on 256 experts.
    base = total_m // EXPERTS
    extra = total_m % EXPERTS
    return [base + (1 if i < extra else 0) for i in range(EXPERTS)]


def _psum(counts: list[int]) -> tuple[int, list[int]]:
    psum = 0
    layout = []
    for count in counts:
        psum += count
        layout.append(psum)
        psum = (psum + ALIGN - 1) // ALIGN * ALIGN
    return psum, layout


def _vendor(x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
    gate_up = torch_npu.npu_grouped_matmul(
        x=[x], weight=[w1], split_item=2, group_list_type=1, group_type=0, group_list=counts
    )[0]
    act = torch_npu.npu_swiglu(gate_up)
    return torch_npu.npu_grouped_matmul(
        x=[act], weight=[w2], split_item=2, group_list_type=1, group_type=0, group_list=counts
    )[0]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args()
    device = args.device

    w1 = torch.randn(EXPERTS, 2 * INTER, HIDDEN, dtype=torch.bfloat16, device=device) * HIDDEN**-0.5
    w2 = torch.randn(EXPERTS, HIDDEN, INTER, dtype=torch.bfloat16, device=device) * INTER**-0.5
    w1_vendor = w1.transpose(1, 2)  # [E, H, 2I], exactly what unquant_apply_mlp builds
    w2_vendor = w2.transpose(1, 2)  # [E, I, H]
    w1_dg = w1  # DeepGEMM nt: b is [N, K] = [2I, H]
    w2_dg = w2  # [N, K] = [H, I]

    cases = [
        ("decode_b1", 8, None),
        ("decode_b16", 128, None),
        ("prefill_1024", 8192, 32),
        ("prefill_4096", 32768, 128),
        ("prefill_no_pad_65536", 65536, 256),
        ("prefill_pad2x_32768", 32768, 128),
        ("prefill_pad4x_16384", 16384, 64),
        ("decode_pad512x_128", 128, None),
    ]
    report = {
        "device": torch.npu.get_device_name(0),
        "hidden": HIDDEN,
        "inter": INTER,
        "experts": EXPERTS,
        "align": ALIGN,
        "note": "vendor = real unquant_apply_mlp sequence; DeepGEMM includes psum scatter",
        "cases": [],
    }
    for name, total_m, per_group in cases:
        counts = _counts(total_m, per_group)
        padded_m, layout = _psum(counts)
        counts_t = torch.tensor(counts, dtype=torch.int64, device=device)
        layout_t = torch.tensor(layout, dtype=torch.int32, device=device)

        x = torch.randn(total_m, HIDDEN, dtype=torch.bfloat16, device=device)
        x_pad = torch.zeros(padded_m, HIDDEN, dtype=torch.bfloat16, device=device)
        # Valid rows are a prefix per group; scatter once for correctness, then reuse a
        # pre-built buffer so "kernel-only" and "with scatter" can be separated.
        x_pad.zero_()
        x_pad[:total_m].copy_(x)
        out_pad = torch.empty(padded_m, 2 * INTER, dtype=torch.bfloat16, device=device)
        act_pad = torch.empty(padded_m, INTER, dtype=torch.bfloat16, device=device)
        down_pad = torch.empty(padded_m, HIDDEN, dtype=torch.bfloat16, device=device)

        def vendor_run() -> None:
            _vendor(x, w1_vendor, w2_vendor, counts_t)

        def dg_kernel() -> None:
            deep_gemm.m_grouped_bf16_gemm_nt_contiguous(
                x_pad, w1_dg, out_pad, layout_t, use_psum_layout=True, ensure_zero_padding=True
            )
            act = torch_npu.npu_swiglu(out_pad)
            deep_gemm.m_grouped_bf16_gemm_nt_contiguous(
                act, w2_dg, down_pad, layout_t, use_psum_layout=True, ensure_zero_padding=True
            )

        def dg_with_scatter() -> None:
            x_pad.zero_()
            x_pad[:total_m].copy_(x)
            dg_kernel()

        vendor_ms = _time(vendor_run)
        dg_ms = _time(dg_kernel)
        dg_scatter_ms = _time(dg_with_scatter)

        # Correctness only where the psum layout has no gaps (padding_factor == 1).
        diff = None
        if padded_m == total_m:
            vendor_out = _vendor(x, w1_vendor, w2_vendor, counts_t)
            dg_with_scatter()
            torch.npu.synchronize()
            d = (down_pad[:total_m].float() - vendor_out.float()).abs()
            diff = {
                "max_abs": d.max().item(),
                "max_rel": (d.max() / vendor_out.float().abs().max().clamp_min(1e-6)).item(),
            }

        row = {
            "case": name,
            "real_tokens": total_m,
            "padded_rows": padded_m,
            "padding_factor": round(padded_m / total_m, 2),
            "vendor_fusedmoe_ms": round(vendor_ms, 4),
            "dg_kernel_ms": round(dg_ms, 4),
            "dg_with_scatter_ms": round(dg_scatter_ms, 4),
            "dg_over_vendor": round(dg_ms / vendor_ms, 3),
            "dg_with_scatter_over_vendor": round(dg_scatter_ms / vendor_ms, 3),
            "correctness": diff,
        }
        report["cases"].append(row)
        print(json.dumps(row), flush=True)

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2, ensure_ascii=False)
        print("SAVED", args.json_out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
