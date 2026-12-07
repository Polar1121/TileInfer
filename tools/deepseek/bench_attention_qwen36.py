"""Qwen3.6 attention microbenchmark on the vendor FIA op.

Full attention (sparse_mode=0) is what the CANN FIA op accepts on this device; Qwen is
causal, so for prefill the measured full time is a 2x upper bound and we also report a
causal estimate (full/2).  Decode is exact: every queued KV is visible.

Shapes: 16 Q heads / 2 KV heads, head_dim 256, bf16.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys

import torch
import torch_npu

WARMUP = 5
ITERS = 20
NQ, NKV, HD = 16, 2, 256
_FLUSH = None


def _flush_l2() -> None:
    global _FLUSH
    if _FLUSH is None:
        _FLUSH = torch.empty(512 * 1024 * 1024, dtype=torch.float32, device="npu")
    return torch.sum(_FLUSH)


def _time(fn) -> float:
    for _ in range(WARMUP):
        _flush_l2()
        fn()
    torch.npu.synchronize()
    samples = []
    for _ in range(ITERS):
        _flush_l2()
        start = torch.npu.Event(enable_timing=True)
        end = torch.npu.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.npu.synchronize()
        samples.append(start.elapsed_time(end))
    return statistics.median(samples)


def _fia(q, k, v):
    out = torch_npu.npu_fused_infer_attention_score(
        q, k, v,
        num_heads=NQ, num_key_value_heads=NKV,
        scale=1.0 / math.sqrt(HD), input_layout="BNSD",
    )
    return out[0] if isinstance(out, tuple) else out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args()
    report = {"device": torch.npu.get_device_name(0), "heads": NQ, "kv_heads": NKV, "head_dim": HD,
              "mode": "full (non-causal upper bound for prefill)", "prefill": [], "decode": []}

    for seq in (1024, 4096, 8192):
        q = torch.randn(1, NQ, seq, HD, dtype=torch.bfloat16, device="npu")
        k = torch.randn(1, NKV, seq, HD, dtype=torch.bfloat16, device="npu")
        v = torch.randn(1, NKV, seq, HD, dtype=torch.bfloat16, device="npu")
        ms = _time(lambda: _fia(q, k, v))
        row = {"seq": seq, "full_ms": round(ms, 4), "causal_estimate_ms": round(ms / 2, 4)}
        report["prefill"].append(row)
        print(json.dumps({"phase": "prefill", **row}), flush=True)
        del q, k, v
        torch.npu.empty_cache()

    for batch in (1, 16):
        for seq in (1024, 4096, 8192):
            q = torch.randn(batch, NQ, 1, HD, dtype=torch.bfloat16, device="npu")
            k = torch.randn(batch, NKV, seq, HD, dtype=torch.bfloat16, device="npu")
            v = torch.randn(batch, NKV, seq, HD, dtype=torch.bfloat16, device="npu")
            ms = _time(lambda: _fia(q, k, v))
            row = {"batch": batch, "seq": seq, "ms": round(ms, 4)}
            report["decode"].append(row)
            print(json.dumps({"phase": "decode", **row}), flush=True)
            del q, k, v
            torch.npu.empty_cache()

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2, ensure_ascii=False)
        print("SAVED", args.json_out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
