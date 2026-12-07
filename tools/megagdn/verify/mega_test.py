"""Megakernel check: correctness vs float64 ref and steady per-layer cost.

The staged/hybrid PTO paths are host-launch-bound (~0.7 ms/layer of Python/ctypes
overhead), so the fused megakernel is the only configuration that can beat the vendor.
Run from the MegaGDN work tree with PTO_MEMORY_MODEL=REGISTER_BASE.
"""
import os, sys, time, torch
os.environ.setdefault("PTO_MEMORY_MODEL", "REGISTER_BASE")
_HERE = os.path.dirname(os.path.abspath(__file__))
_VD = os.path.join(_HERE, "..", "..", "..", ".work", "deepseek", "megagdn-pto", "extra-info")
sys.path.insert(0, os.path.join(_HERE, "..", "..", "..", ".work", "deepseek", "megagdn-pto", "vllm_patch"))
sys.path.insert(0, _HERE)
from megagdn_pto.mega_kernel import run_mega_kernel
from ref64 import ref64


def _data(name):
    p = os.path.join(_VD, name)
    return p if os.path.exists(p) else os.path.join("/tmp", name)


x = torch.load(_data("pto_debug_inputs.pt"), map_location="cpu")
dev = torch.device("npu:0"); D = 128; C = 128


def take(t, T):
    if T <= t.shape[1]:
        return t[:, :T]
    n = (T + t.shape[1] - 1) // t.shape[1]
    return torch.cat([t] * n, 1)[:, :T]


for T in (int(a) for a in (sys.argv[1].split(",") if len(sys.argv) > 1 else ["1024"])):
    xs = {k: take(x[k], T) for k in ("q", "k", "v", "g", "beta")}
    q = xs["q"].to(dev).half().contiguous(); k = xs["k"].to(dev).half().contiguous(); v = xs["v"].to(dev).half().contiguous()
    g = xs["g"].to(dev).float().contiguous(); beta = xs["beta"].to(dev).half().contiguous()
    cu = torch.tensor([0, T], dtype=torch.int32, device=dev)
    R = ref64(xs, C)
    t = time.time()
    o, fs = run_mega_kernel(q, k, v, g, beta, cu, chunk_size=C, scale=D ** -0.5,
                            key_heads=16, return_final_state=True)
    torch.npu.synchronize(); first = time.time() - t
    oc = o.float().cpu(); ref = R["o"][:, :T]; d = (oc - ref).abs()
    rel = float(d.pow(2).mean().sqrt()) / float(ref.pow(2).mean().sqrt())
    df = (fs.float().cpu().view(1, 32, D, D) - R["fs"]).abs()
    print(f"T={T}: first_call={first:.2f}s o_max={float(oc.abs().max()):.4g} "
          f"relRMSE={rel:.2e} maxdiff={float(d.max()):.3e} nan={int(torch.isnan(oc).sum())} "
          f"fs_maxdiff={float(df.max()):.3e}", flush=True)
    for _ in range(2):
        run_mega_kernel(q, k, v, g, beta, cu, chunk_size=C, scale=D ** -0.5, key_heads=16, return_final_state=True)
    torch.npu.synchronize(); t = time.time()
    for _ in range(5):
        run_mega_kernel(q, k, v, g, beta, cu, chunk_size=C, scale=D ** -0.5, key_heads=16, return_final_state=True)
    torch.npu.synchronize()
    print(f"   steady wall={(time.time()-t)/5*1e3:.3f} ms/layer", flush=True)
