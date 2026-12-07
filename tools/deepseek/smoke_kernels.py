"""Phase 0 smoke: can the 2026.11 DeepGEMM-Ascend kernels run on this 950PR?

This is deliberately a *capability* check, not a model check.  It answers three questions
before any Qwen3.6 integration work:

1. does the built DeepGEMM import and execute a BF16 GEMM on the device;
2. does ``bf16_mega_gate`` accept Qwen3.6's router shape (hidden 2048, 256 experts, top-8);
3. which routing functions does it support?  DeepGEMM's Mega Gate only accepts
   ``sqrtsoftplus`` today, while Qwen3.6's ``FusedMoE`` default is ``softmax`` -- the script
   reports that mismatch instead of hiding it.

Run it under ``scripts/env-deepseek950.sh``.
"""

from __future__ import annotations

import argparse
import sys

import torch
import torch_npu

import deep_gemm


def _bf16_gemm(device: str) -> None:
    m, n, k = 16, 256, 2048
    a = torch.randn(m, k, dtype=torch.bfloat16, device=device)
    b = torch.randn(n, k, dtype=torch.bfloat16, device=device)
    out = torch.empty(m, n, dtype=torch.bfloat16, device=device)
    deep_gemm.bf16_gemm_nt(a, b, out)
    torch.npu.synchronize()
    ref = (a.float() @ b.float().T).to(torch.bfloat16)
    diff = (out.float() - ref.float()).abs().max().item()
    print(f"[ok] bf16_gemm_nt {tuple(out.shape)} max|diff|={diff:.3g}")


def _mega_gate(device: str, scoring: str, use_shared: bool, num_shared: int) -> bool:
    m, hidden, experts, topk = 16, 2048, 256, 8
    x = torch.randn(m, hidden, dtype=torch.bfloat16, device=device)
    weight = torch.randn(experts, hidden, dtype=torch.bfloat16, device=device) * hidden**-0.5
    try:
        idx, weights = deep_gemm.bf16_mega_gate(
            x,
            weight,
            topk,
            use_shared,
            num_shared,
            1.0,
            0,
            scoring_func=scoring,
        )
        torch.npu.synchronize()
    except Exception as exc:  # noqa: BLE001 - the message is the result
        print(
            f"[no] bf16_mega_gate scoring={scoring} shared={use_shared}: "
            f"{type(exc).__name__}: {exc}"
        )
        return False
    print(
        f"[ok] bf16_mega_gate scoring={scoring} shared={use_shared} "
        f"idx{tuple(idx.shape)} weights{tuple(weights.shape)}"
    )
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--require-softmax-gate", action="store_true", help="fail if softmax is rejected")
    args = parser.parse_args()

    device = args.device
    print(f"deep_gemm={deep_gemm.__version__} device={torch.npu.get_device_name(0)}")
    _bf16_gemm(device)

    sqrt_ok = _mega_gate(device, "sqrtsoftplus", False, 0)
    shared_ok = _mega_gate(device, "sqrtsoftplus", True, 1)
    softmax_ok = _mega_gate(device, "softmax", False, 0)

    if not (sqrt_ok and shared_ok):
        print("RESULT: FAILED (a required kernel did not run)")
        return 1
    if not softmax_ok:
        print(
            "RESULT: OK for sqrtsoftplus; softmax routing is NOT supported by Mega Gate "
            "(Qwen3.6 FusedMoE uses softmax) -> Mega Gate is not a drop-in for Qwen3.6."
        )
        return 0 if not args.require_softmax_gate else 2
    print("RESULT: OK (both sqrtsoftplus and softmax routing accepted)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
