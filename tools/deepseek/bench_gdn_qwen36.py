"""Qwen3.6 GDN microbenchmark: recurrent deltas + causal conv.

The CANN `npu_fused_causal_conv1d` rejects our conv_state layout on this CANN/device
(561002), and the vllm-ascend `_C_ascend.npu_causal_conv1d_custom` is not registered in
the baseline install, so the conv row uses a torch depthwise causal-conv proxy and is
labelled as such.  The recurrent delta rule uses the real CANN op:
`npu_recurrent_gated_delta_rule` (Qwen: 16 K heads / 32 V heads at 128/128).

Prefill GDN recurrence uses the Triton FLA chunk kernel in vLLM and is not isolated here.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys

import torch
import torch.nn.functional as F
import torch_npu

WARMUP = 5
ITERS = 20
NK, NV, DK, DV = 16, 32, 128, 128
CONV_DIM = 8192
CONV_K = 4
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


def _recurrent(batch: int) -> float:
    q = torch.randn(batch, NK, DK, dtype=torch.bfloat16, device="npu")
    k = torch.randn(batch, NK, DK, dtype=torch.bfloat16, device="npu")
    v = torch.randn(batch, NV, DV, dtype=torch.bfloat16, device="npu")
    g = torch.randn(batch, NV, dtype=torch.float32, device="npu")
    beta = torch.randn(batch, NV, dtype=torch.bfloat16, device="npu")
    state = torch.randn(batch, NV, DV, DK, dtype=torch.bfloat16, device="npu")
    lengths = torch.ones(batch, dtype=torch.int32, device="npu")
    indices = torch.arange(batch, dtype=torch.int32, device="npu")
    return _time(
        lambda: torch_npu.npu_recurrent_gated_delta_rule(
            q, k, v, state, beta=beta, scale=DK**-0.5,
            actual_seq_lengths=lengths, ssm_state_indices=indices, g=g,
        )
    )


def _conv_proxy(batch: int, seq: int) -> float:
    # state (K-1) prepended, depthwise causal conv, silu.  Torch proxy, not the vendor op.
    x = torch.randn(batch, CONV_DIM, CONV_K - 1 + seq, dtype=torch.bfloat16, device="npu")
    w = torch.randn(CONV_DIM, 1, CONV_K, dtype=torch.bfloat16, device="npu")
    return _time(lambda: F.silu(F.conv1d(x, w, groups=CONV_DIM)))


def _chunk_prefill(seq: int, iters: int = 5) -> float:
    """CANN chunked delta rule in one call for the whole sequence.

    The doc says L_i <= 8, but the op accepts 1024+ on this device; a single call avoids
    the 1024-launch artifact of the naive 8-token loop.  vLLM still uses the Triton FLA
    chunk kernel for prefill, so this is a reference implementation, not the exact path.
    """
    T = seq
    q = torch.randn(T, NK, DK, dtype=torch.bfloat16, device="npu")
    k = torch.randn(T, NK, DK, dtype=torch.bfloat16, device="npu")
    v = torch.randn(T, NV, DV, dtype=torch.bfloat16, device="npu")
    beta = torch.randn(T, NV, dtype=torch.bfloat16, device="npu")
    g = torch.randn(T, NV, dtype=torch.float32, device="npu")
    state = torch.randn(1, NV, DV, DK, dtype=torch.bfloat16, device="npu")
    lengths = torch.tensor([T], dtype=torch.int32, device="npu")

    def run() -> None:
        torch_npu.npu_chunk_gated_delta_rule(
            q, k, v, beta=beta, initial_state=state,
            actual_seq_lengths=lengths, scale=DK**-0.5, g=g,
        )

    return _time(run, iters=iters)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args()
    report = {
        "device": torch.npu.get_device_name(0),
        "k_heads": NK, "v_heads": NV, "head_dim": DK, "conv_dim": CONV_DIM,
        "recurrent": [], "conv_proxy": [], "chunk_prefill": [],
    }
    for batch in (1, 16):
        ms = _recurrent(batch)
        report["recurrent"].append({"batch": batch, "ms": round(ms, 4)})
        print(json.dumps({"op": "recurrent", "batch": batch, "ms": round(ms, 4)}), flush=True)
    for batch, seq in ((1, 1), (16, 1), (1, 1024), (1, 4096), (1, 8192)):
        ms = _conv_proxy(batch, seq)
        report["conv_proxy"].append({"batch": batch, "seq": seq, "ms": round(ms, 4)})
        print(json.dumps({"op": "conv_proxy", "batch": batch, "seq": seq, "ms": round(ms, 4)}), flush=True)
    for seq in (1024, 4096, 8192):
        ms = _chunk_prefill(seq)
        report["chunk_prefill"].append({"seq": seq, "ms": round(ms, 4)})
        print(json.dumps({"op": "chunk_prefill", "seq": seq, "ms": round(ms, 4)}), flush=True)
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2, ensure_ascii=False)
        print("SAVED", args.json_out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
