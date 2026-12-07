"""MegaGDN staged PTO hook for the vllm-ascend GDN prefill path (candidate).

What it patches
---------------
``apply_pto_patch()`` from the optional ``megagdn-pto`` package replaces
``vllm_ascend.ops.triton.fla.chunk.chunk_gated_delta_rule`` (the function
``AscendGatedDeltaNetAttention._forward_core`` calls) with the six-stage PTO pipeline,
and keeps the vendor implementation as the bound fallback only when ``cu_seqlens`` is
absent (fixed-length batch); a non-zero initial state stays on PTO so chunked-prefill
continuations do not pay the wrapper overhead.

Why the bridge wraps it
-----------------------
``apply_pto_patch()`` swallows every exception and only logs a warning, so an install
that silently did nothing used to report success.  The bridge therefore checks
``is_pto_patch_active()`` and fails closed.  It also defaults ``PTO_MEMORY_MODEL`` before
``megagdn_pto.compile`` is imported: the library default targets A2/A3 (MEMORY_BASE),
while the kernels built for this Ascend 950 tree are REGISTER_BASE.  The package is
vendored at ``vendor/megagdn-pto`` and installed explicitly; there is no dependency on
a local ``.work`` checkout.

Mandatory verification
----------------------
Every call increments a counter written to ``/tmp/megagdn_staged_calls.txt`` so a test
can assert the hook really ran on the prefill path.
"""

from __future__ import annotations

import importlib
import importlib.util
import os
import sys
from pathlib import Path

from .results import InstallResult

_REPO_ROOT = Path(__file__).resolve().parents[2]
_VENDOR_PATCH_DIR = (
    _REPO_ROOT / "vendor" / "megagdn-pto" / "megagdn_pto" / "vllm_patch"
)
_CALLS_PATH = "/tmp/megagdn_staged_calls.txt"
_CALLS = {"n": 0}
_STATE = {"installed": False}


def _count() -> None:
    _CALLS["n"] += 1
    if _CALLS["n"] in (1, 30, 31):
        print(f"[megagdn] PTO chunk_gated_delta_rule call #{_CALLS['n']}", flush=True)
    try:
        with open(_CALLS_PATH, "w", encoding="utf-8") as fh:
            fh.write(str(_CALLS["n"]))
    except OSError:
        pass


def _wrap_counter(fn):
    def _counted(*args, **kwargs):
        _count()
        return fn(*args, **kwargs)

    _counted._tileinfer_megagdn_staged = True  # type: ignore[attr-defined]
    return _counted


def _patch_dir() -> Path:
    """Where the PTO wrapper lives: env override, installed package, then checkout."""
    override = os.environ.get("TILEINFER_MEGAGDN_PATCH_DIR")
    if override:
        return Path(override)
    try:
        import megagdn_pto

        return Path(megagdn_pto.__file__).resolve().parent / "vllm_patch"
    except Exception:  # noqa: BLE001 - not installed yet; fall back to the vendored tree
        return _VENDOR_PATCH_DIR


def _load_apply(patch_dir: Path):
    spec = importlib.util.spec_from_file_location(
        "tileinfer_megagdn_apply", patch_dir / "apply.py"
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {patch_dir / 'apply.py'}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def install() -> InstallResult:
    if _STATE["installed"]:
        result = InstallResult(name="megagdn_staged")
        result.installed.append("megagdn.apply_pto_patch (already installed)")
        result.detail = "MegaGDN staged hook already installed in this process"
        return result

    result = InstallResult(name="megagdn_staged")
    patch_dir = _patch_dir()
    if not (patch_dir / "apply.py").is_file():
        result.ok = False
        result.failed["patch_dir"] = str(patch_dir)
        result.detail = "MegaGDN vllm_patch directory is missing"
        return result

    # Must be set before megagdn_pto.compile is imported (it reads the env at import).
    os.environ.setdefault("PTO_MEMORY_MODEL", "REGISTER_BASE")
    if importlib.util.find_spec("megagdn_pto") is None:
        result.ok = False
        result.failed["import"] = "megagdn_pto is not importable"
        result.detail = (
            "MegaGDN is an optional package; install it with "
            "`pip install -e vendor/megagdn-pto`"
        )
        return result

    try:
        apply = _load_apply(patch_dir)
        apply.apply_pto_patch()
    except Exception as exc:  # noqa: BLE001
        result.ok = False
        result.failed["apply"] = f"{type(exc).__name__}: {exc}"
        result.detail = "apply_pto_patch raised"
        return result

    # apply_pto_patch swallows its own exceptions; never report success on a silent no-op.
    if not apply.is_pto_patch_active():
        # impl_table keys success off ``result.ok``; ``failed`` alone is not enough.
        result.ok = False
        result.failed["apply"] = "apply_pto_patch returned without activating the PTO path"
        result.detail = "PTO patch inactive (see the EngineCore log for the skipped reason)"
        return result

    # Counting wrapper on the patched entry points so a test can assert the hook ran.
    import vllm.model_executor.layers.fla.ops as fla_ops
    import vllm_ascend.ops.triton.fla.chunk as ascend_chunk

    targets = [fla_ops, ascend_chunk]
    gdn_mod = sys.modules.get("vllm_ascend.ops.gdn")
    if gdn_mod is not None and hasattr(gdn_mod, "chunk_gated_delta_rule"):
        targets.append(gdn_mod)
    for module in targets:
        fn = getattr(module, "chunk_gated_delta_rule", None)
        if fn is not None and not getattr(fn, "_tileinfer_megagdn_staged", False):
            module.chunk_gated_delta_rule = _wrap_counter(fn)
            result.installed.append(f"{module.__name__}.chunk_gated_delta_rule")

    result.installed.append("megagdn.apply_pto_patch (6-stage PTO, C=128)")
    result.detail = (
        f"MegaGDN staged PTO on the AscendC GDN prefill path "
        f"(PTO_MEMORY_MODEL={os.environ.get('PTO_MEMORY_MODEL')})"
    )
    _STATE["installed"] = True
    print(f"[megagdn] staged hook installed: {result.detail}", flush=True)
    return result


__all__ = ["install"]
