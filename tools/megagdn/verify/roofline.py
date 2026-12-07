"""Measure practical HBM bandwidth / FP16 compute on this NPU and classify GDN stages.

Traffic/FLOP models are analytic upper bounds (every tensor read+written once, no L2
reuse), so the classification is indicative; the measured peaks are the anchor.
"""
import json, os, sys, torch
import torch_npu  # noqa: F401

dev = torch.device("npu:0")


def ev(fn, n=5):
    for _ in range(2):
        fn()
    torch.npu.synchronize()
    a, b = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
    a.record()
    for _ in range(n):
        fn()
    b.record()
    torch.npu.synchronize()
    return a.elapsed_time(b) / n / 1e3  # seconds


# --- practical peaks ---
n = 128 * 1024 * 1024  # 128M fp16 = 256 MB per tensor
src = torch.empty(n, dtype=torch.float16, device=dev)
dst = torch.empty_like(src)
t = ev(lambda: dst.copy_(src))
bw = 2 * n * 2 / t
print(f"HBM copy: {bw/1e12:.2f} TB/s  ({t*1e3:.2f} ms for 512 MB traffic)")

m = 8192
A = torch.randn(m, m, dtype=torch.float16, device=dev)
B = torch.randn(m, m, dtype=torch.float16, device=dev)
t = ev(lambda: torch.matmul(A, B), n=3)
tflops = 2 * m**3 / t / 1e12
print(f"FP16 matmul {m}^3: {tflops:.1f} TFLOP/s  ({t*1e3:.2f} ms)")
ridge = tflops / (bw / 1e12)
print(f"roofline ridge = {ridge:.1f} FLOP/byte")

# --- per-stage analytic model ---
H = 32; Hg = 16; D = 128; C = 128
bench = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    "..", "..", "..", ".work", "deepseek", "megagdn-pto",
                                    "extra-info", "kernel_bench_1k.json")))["results"][0]
bench8 = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                     "..", "..", "..", ".work", "deepseek", "megagdn-pto",
                                     "extra-info", "kernel_bench_8k.json")))["results"][0]
print(f"\n{'stage':11s} {'T':>5s} {'ms':>8s} {'GFLOP':>7s} {'MB':>6s} {'AI':>6s} {'effTF':>7s} {'effGB/s':>8s}  bound")
for T, row in ((1024, bench), (8192, bench8)):
    nc = T // C
    mats = nc * H
    for st, flops, gbytes in (
        ("cumsum", 2 * T * H, (T * H * (4 + 4)) / 1e6),
        ("kkt", 2 * C * C * D * mats, (T * Hg * D * 2 + T * H * (2 + 4 + C * 2)) / 1e6),
        ("solve_tril", (2 / 3) * C**3 * mats, (2 * T * H * C * 2) / 1e6),
        ("wy_fast", 4 * C * C * D * mats, (T * (Hg * D * 2 + H * D * 2 * 3) + T * H * (2 + 4 + C * 2)) / 1e6),
        ("chunk_h", 4 * C * D * D * mats, (T * (Hg * D * 2 + H * D * 2 * 2) + mats * D * D * 2 / 1e6 * 1e6 + T * H * 4) / 1e6),
        ("chunk_o", 6 * C * C * D * mats // 2 + 2 * C * D * D * mats, (T * (Hg * D * 2 * 2 + H * D * 2 * 3) + mats * D * D * 2 / 1e6 * 1e6) / 1e6),
    ):
        ms = row.get(f"{st}_pto_ms")
        if ms is None:
            continue
        s = ms / 1e3
        ai = flops / (gbytes * 1e6)
        efftf = flops / s / 1e12
        effbw = gbytes * 1e6 / s / 1e9
        bound = "memory" if ai < ridge else "compute"
        print(f"{st:11s} {T:5d} {ms:8.3f} {flops/1e9:7.2f} {gbytes:6.1f} {ai:6.1f} {efftf:7.1f} {effbw:8.1f}  {bound}")
