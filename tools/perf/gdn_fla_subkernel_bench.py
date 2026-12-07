"""GDN FLA sub-kernel microbenchmark (vLLM native FLA, Triton).

Breaks chunk_gated_delta_rule_fwd into its stages and times each one:
  chunk_local_cumsum -> chunk_scaled_dot_kkt_fwd -> solve_tril -> recompute_w_u_fwd
  -> chunk_gated_delta_rule_fwd_h -> chunk_fwd_o

Also times the full chunk_gated_delta_rule for comparison with the CANN chunk op.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys

import torch
import torch_npu

_ = torch.ones(1, device="npu")
torch.npu.synchronize()
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton

init_device_properties_triton()

from vllm.model_executor.layers.fla.ops.chunk import chunk_gated_delta_rule, chunk_gated_delta_rule_fwd
from vllm.model_executor.layers.fla.ops.chunk_delta_h import chunk_gated_delta_rule_fwd_h
from vllm.model_executor.layers.fla.ops.chunk_o import chunk_fwd_o
from vllm.model_executor.layers.fla.ops.chunk_scaled_dot_kkt import chunk_scaled_dot_kkt_fwd
from vllm.model_executor.layers.fla.ops.cumsum import chunk_local_cumsum
from vllm.model_executor.layers.fla.ops.solve_tril import solve_tril
from vllm.model_executor.layers.fla.ops.wy_fast import recompute_w_u_fwd

WARMUP = 5
ITERS = 20
_FLUSH = None


def _flush_l2() -> None:
    global _FLUSH
    if _FLUSH is None:
        _FLUSH = torch.empty(512 * 1024 * 1024, dtype=torch.float32, device="npu")
    return torch.sum(_FLUSH)


def _time(fn, iters: int = ITERS) -> float:
    for _ in range(WARMUP):
        _flush_l2()
        fn()
    torch.npu.synchronize()
    samples = []
    for _ in range(iters):
        _flush_l2()
        start = torch.npu.Event(enable_timing=True)
        end = torch.npu.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.npu.synchronize()
        samples.append(start.elapsed_time(end))
    return statistics.median(samples)


def run(seq: int) -> dict:
    NK, NV, DK, DV = 16, 32, 128, 128
    q = torch.randn(1, seq, NK, DK, dtype=torch.bfloat16, device="npu")
    k = torch.randn(1, seq, NK, DK, dtype=torch.bfloat16, device="npu")
    v = torch.randn(1, seq, NV, DV, dtype=torch.bfloat16, device="npu")
    g = torch.randn(1, seq, NV, dtype=torch.float32, device="npu")
    beta = torch.randn(1, seq, NV, dtype=torch.bfloat16, device="npu")
    state = torch.randn(1, NV, DK, DV, dtype=torch.bfloat16, device="npu")

    # build stage inputs once
    g_cumsum = chunk_local_cumsum(g, chunk_size=64, cu_seqlens=None)
    A = chunk_scaled_dot_kkt_fwd(k=k, beta=beta, g=g_cumsum, cu_seqlens=None, output_dtype=torch.float32)
    A_solved = solve_tril(A=A, cu_seqlens=None, output_dtype=k.dtype)
    w, u = recompute_w_u_fwd(k=k, v=v, beta=beta, A=A_solved, g_cumsum=g_cumsum, cu_seqlens=None)
    h, v_new, final_state = chunk_gated_delta_rule_fwd_h(
        k=k, w=w, u=u, g=g_cumsum, initial_state=state,
        output_final_state=True, cu_seqlens=None,
    )

    timings = {
        "cumsum": _time(lambda: chunk_local_cumsum(g, chunk_size=64, cu_seqlens=None)),
        "kkt": _time(lambda: chunk_scaled_dot_kkt_fwd(k=k, beta=beta, g=g_cumsum, cu_seqlens=None, output_dtype=torch.float32)),
        "solve_tril": _time(lambda: solve_tril(A=A, cu_seqlens=None, output_dtype=k.dtype)),
        "recompute_w_u": _time(lambda: recompute_w_u_fwd(k=k, v=v, beta=beta, A=A_solved, g_cumsum=g_cumsum, cu_seqlens=None)),
        "fwd_h": _time(lambda: chunk_gated_delta_rule_fwd_h(
            k=k, w=w, u=u, g=g_cumsum, initial_state=state,
            output_final_state=True, cu_seqlens=None,
        )),
        "fwd_o": _time(lambda: chunk_fwd_o(
            q=q, k=k, v=v_new, h=h, g=g_cumsum, scale=DK**-0.5, cu_seqlens=None,
        )),
    }
    timings["sum_stages"] = sum(timings.values())
    timings["full_fla"] = _time(lambda: chunk_gated_delta_rule(
        q, k, v, g, beta, scale=DK**-0.5, initial_state=state,
        output_final_state=True, cu_seqlens=None, use_qk_l2norm_in_kernel=True,
    ))
    return {"seq": seq, **{k: round(v, 4) for k, v in timings.items()}}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args()
    report = {"device": torch.npu.get_device_name(0), "cases": []}
    for seq in (1024, 4096, 8192):
        row = run(seq)
        report["cases"].append(row)
        print(json.dumps(row), flush=True)
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2, ensure_ascii=False)
        print("SAVED", args.json_out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
