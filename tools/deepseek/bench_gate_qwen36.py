"""Qwen3.6 router-gate microbenchmark: vendor fused softmax vs DeepGEMM Mega Gate.

Phase 1 item 3.  Qwen3.6's FusedMoE uses ``scoring_func="softmax"`` with
``renormalize`` (norm_topk_prob) and a separate sigmoid shared-expert gate.  DeepGEMM's
``bf16_mega_gate`` fuses hidden->logits + sqrtsoftplus + topk, which is *not* Qwen's
semantics, but its latency is the number to beat.

The script measures, for Qwen's real router shape (hidden 2048, 256 experts, top-8):

1. vendor: ACLNN logits GEMM + ``torch_npu.npu_moe_gating_top_k_softmax`` + renormalize;
2. DeepGEMM: ``bf16_mega_gate`` (fused, sqrtsoftplus) -- timing reference only;
3. torch: bf16 GEMM + fp32 softmax + topk + renormalize.

It then multiplies the per-layer cost by 40 to show the gate share of one decode step.

Run under ``scripts/env-deepseek950.sh``:

    python tools/deepseek/bench_gate_qwen36.py --device npu:0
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
ITERS = 50
HIDDEN = 2048
EXPERTS = 256
TOP_K = 8
LAYERS = 40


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


def _vendor_gate(x: torch.Tensor, weight: torch.Tensor, out_logits: torch.Tensor) -> None:
    logits = torch.mm(x, weight.t(), out=out_logits)
    y, idx, _ = torch_npu.npu_moe_gating_top_k_softmax(logits, None, TOP_K)
    # norm_topk_prob=True: renormalize the selected weights.
    y / y.sum(dim=-1, keepdim=True).clamp_min(1e-20)


def _torch_gate(x: torch.Tensor, weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    logits = torch.mm(x, weight.t())
    probs = torch.softmax(logits.float(), dim=-1)
    weights, indices = torch.topk(probs, TOP_K, dim=-1)
    weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-20)
    return weights.to(torch.bfloat16), indices


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args()
    device = args.device

    weight = torch.randn(EXPERTS, HIDDEN, dtype=torch.bfloat16, device=device) * HIDDEN**-0.5
    rows = []
    for m in (1, 16, 128, 1024):
        x = torch.randn(m, HIDDEN, dtype=torch.bfloat16, device=device)
        logits = torch.empty(m, EXPERTS, dtype=torch.bfloat16, device=device)

        vendor_ms = _time(lambda: _vendor_gate(x, weight, logits))
        dg_ms = _time(
            lambda: deep_gemm.bf16_mega_gate(
                x, weight, TOP_K, False, 0, 1.0, 0, scoring_func="sqrtsoftplus"
            )
        )
        torch_ms = _time(lambda: _torch_gate(x, weight))

        # correctness: vendor softmax top-k vs the fp32 torch reference
        ref_w, ref_i = _torch_gate(x, weight)
        y, idx, _ = torch_npu.npu_moe_gating_top_k_softmax(
            torch.mm(x, weight.t()), None, TOP_K
        )
        same_top1 = int((idx[:, 0] == ref_i[:, 0]).sum().item())
        row = {
            "m": m,
            "vendor_ms": round(vendor_ms, 4),
            "deep_gemm_mega_gate_ms": round(dg_ms, 4),
            "torch_ms": round(torch_ms, 4),
            "dg_over_vendor": round(dg_ms / vendor_ms, 3) if vendor_ms else None,
            "vendor_top1_matches_torch": f"{same_top1}/{m}",
            "layers": LAYERS,
            "vendor_40_layers_ms": round(vendor_ms * LAYERS, 4),
            "dg_40_layers_ms": round(dg_ms * LAYERS, 4),
        }
        rows.append(row)
        print(json.dumps(row), flush=True)

    report = {
        "device": torch.npu.get_device_name(0),
        "hidden": HIDDEN,
        "experts": EXPERTS,
        "top_k": TOP_K,
        "note": (
            "vendor is softmax+renorm (Qwen semantics); DeepGEMM Mega Gate is sqrtsoftplus "
            "(timing reference only, not numerically comparable)"
        ),
        "rows": rows,
    }
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2, ensure_ascii=False)
        print("SAVED", args.json_out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
