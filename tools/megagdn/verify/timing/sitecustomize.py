"""One-shot per-layer timing of the vendor GDN prefill, for the MegaGDN A/B.

Enabled with MEGAGDN_TIME_GDN=1 and this directory on PYTHONPATH.  It wraps
``vllm_ascend.ops.triton.fla.chunk.chunk_gated_delta_rule`` before the engine
imports it, syncs after each call (so the number is device completion, not just
launch), and prints one line per request (30 GDN layers).
"""
import os

if os.environ.get("MEGAGDN_TIME_GDN", "").strip() in ("1", "true", "yes", "on"):
    import atexit
    import time

    _stats = []
    try:
        import vllm_ascend.ops.triton.fla.chunk as _chunk

        _orig = _chunk.chunk_gated_delta_rule

        def _wrapped(*args, **kwargs):
            import torch

            t0 = time.perf_counter()
            out = _orig(*args, **kwargs)
            torch.npu.synchronize()
            _stats.append(time.perf_counter() - t0)
            if len(_stats) % 30 == 0:
                print(
                    f"[GDN-TIME] per-layer avg={sum(_stats[-30:]) / 30 * 1e3:.3f}ms "
                    f"sum={sum(_stats[-30:]) * 1e3:.1f}ms calls={len(_stats)}",
                    flush=True,
                )
            return out

        _chunk.chunk_gated_delta_rule = _wrapped
    except Exception as exc:  # noqa: BLE001
        print(f"[GDN-TIME] patch skipped: {type(exc).__name__}: {exc}", flush=True)

    @atexit.register
    def _dump():
        if _stats:
            print(f"[GDN-TIME] final calls={len(_stats)} total={sum(_stats)*1e3:.1f}ms", flush=True)
