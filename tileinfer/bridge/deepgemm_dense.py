"""DeepGEMM small-M dense GEMM hook (candidate, decode-only), graph-safe.

Why a custom op
---------------
The transformer block is torch.compile'd.  A plain Python ``if x.shape[0] <= 16`` inside
``AscendUnquantizedLinearMethod.apply`` is traced once at the prefill shape and the branch
is baked into the AOT graph, so decode replay never reaches DeepGEMM.  Wrapping the
runtime decision in an opaque ``torch.library`` custom op keeps the branch alive inside the
compiled graph: at decode (M<=16) it calls DeepGEMM, at prefill it falls back to the vendor
path.

Layout
-------
vllm-ascend converts weights to FRACTAL_NZ; DeepGEMM needs ND-contiguous [N, K].  An ND
clone (``layer.weight_nd``) is kept for the few decode-hot linears before the conversion.
The vendor path keeps using NZ, so prefill is unaffected.

Mandatory verification
----------------------
The op increments a counter and writes it to ``/tmp/deepgemm_dense_calls.txt`` so a test
can assert the hook actually ran (never a silent "not called" again).
"""

from __future__ import annotations

import os

import torch

from .results import InstallResult

_DECODE_MAX_M = 16
_FLAG = "_tileinfer_deepgemm_dense"
_DG = None
_CALLS = {"n": 0}
_CALLS_PATH = "/tmp/deepgemm_dense_calls.txt"
_WANTED_CACHE: dict[int, bool] = {}
_ALLOWED = (
    ".self_attn.o_proj",
    ".linear_attn.out_proj",
    ".linear_attn.in_proj_ba",
    ".mlp.shared_expert.",
)
_OP_REGISTERED = {"done": False}


def _wanted(prefix: str) -> bool:
    return any(token in prefix for token in _ALLOWED)


def _count_call() -> None:
    _CALLS["n"] += 1
    if _CALLS["n"] == 1:
        print(f"[PATCH] deepgemm_dense CALLED count={_CALLS['n']}", flush=True)
    # Write every call: cheap, and a test that deletes the file must see the next call.
    try:
        with open(_CALLS_PATH, "w", encoding="utf-8") as fh:
            fh.write(str(_CALLS["n"]))
    except OSError:
        pass


def _register_op() -> None:
    """Register an opaque custom op that decides DeepGEMM vs vendor at runtime."""
    if _OP_REGISTERED["done"]:
        return

    @torch.library.custom_op("tileinfer::gemm_or_vendor", mutates_args=())
    def gemm_or_vendor(
        x: torch.Tensor,
        weight: torch.Tensor,
        weight_nd: torch.Tensor,
        bias: torch.Tensor | None,
    ) -> torch.Tensor:
        if (
            x.dim() == 2
            and x.shape[0] <= _DECODE_MAX_M
            and x.dtype == torch.bfloat16
            and bias is None
            and weight_nd.is_contiguous()
            and weight_nd.shape[0] % 128 == 0
            and weight_nd.shape[1] % 128 == 0
        ):
            out = torch.empty(x.shape[0], weight_nd.shape[0], dtype=x.dtype, device=x.device)
            _DG.bf16_gemm_nt(x, weight_nd, out)
            _count_call()
            return out
        return torch.nn.functional.linear(x, weight, bias)

    @gemm_or_vendor.register_fake
    def _(x, weight, weight_nd, bias):
        return torch.empty(x.shape[0], weight.shape[0], dtype=x.dtype, device=x.device)

    _OP_REGISTERED["done"] = True


def _nd_weight(layer):
    nd = getattr(layer, "weight_nd", None)
    if nd is not None:
        return nd
    weight = getattr(layer, "weight", None)
    if weight is not None and weight.is_contiguous():
        return weight
    return None


def _wrap_apply(cls, original):
    def patched(self, layer, x, bias=None):
        key = id(layer)
        wanted = _WANTED_CACHE.get(key)
        if wanted is None:
            wanted = _wanted(str(getattr(layer, "prefix", "") or ""))
            _WANTED_CACHE[key] = wanted
        if not wanted:
            return original(self, layer, x, bias)
        nd = _nd_weight(layer)
        if nd is None:
            return original(self, layer, x, bias)
        return torch.ops.tileinfer.gemm_or_vendor(x, layer.weight, nd, bias)

    patched._tileinfer_deepgemm_dense = True  # type: ignore[attr-defined]
    cls.apply = patched


def install() -> InstallResult:
    global _DG
    result = InstallResult(name="deepgemm_dense_decode")
    try:
        import deep_gemm
        _DG = deep_gemm
    except Exception as exc:  # noqa: BLE001
        result.failed["import"] = f"{type(exc).__name__}: {exc}"
        result.detail = "deep_gemm unavailable; vendor path kept"
        return result

    try:
        import vllm.model_executor.layers.linear as vllm_linear
        import vllm_ascend.ops.linear as ascend_linear
    except Exception as exc:  # noqa: BLE001
        result.failed["target"] = f"{type(exc).__name__}: {exc}"
        result.detail = "linear modules unavailable"
        return result

    ascend_cls = getattr(ascend_linear, "AscendUnquantizedLinearMethod", None)
    base_cls = getattr(vllm_linear, "UnquantizedLinearMethod", None)
    if ascend_cls is None:
        result.failed["target"] = "AscendUnquantizedLinearMethod missing"
        result.detail = "vllm-ascend version drift"
        return result

    _register_op()
    result.installed.append("tileinfer::gemm_or_vendor")

    # Phase A: keep an ND clone for eligible layers before the NZ conversion.
    original_process = ascend_cls.process_weights_after_loading
    if not getattr(original_process, _FLAG + "_process", False):

        def patched_process(self, layer):
            if _wanted(str(getattr(layer, "prefix", "") or "")):
                try:
                    layer.weight_nd = layer.weight.data.clone()
                except Exception:  # noqa: BLE001
                    pass
            return original_process(self, layer)

        patched_process._tileinfer_deepgemm_dense_process = True  # type: ignore[attr-defined]
        ascend_cls.process_weights_after_loading = patched_process
        result.installed.append("AscendUnquantizedLinearMethod.process_weights_after_loading")

    if not getattr(ascend_cls.apply, _FLAG, False):
        _wrap_apply(ascend_cls, ascend_cls.apply)
        result.installed.append("AscendUnquantizedLinearMethod.apply")
    if base_cls is not None and not getattr(base_cls.apply, _FLAG, False):
        _wrap_apply(base_cls, base_cls.apply)
        result.installed.append("UnquantizedLinearMethod.apply")

    result.detail = f"graph-safe DeepGEMM for bf16 ND weights, M<={_DECODE_MAX_M}"
    return result


__all__ = ["install"]
