"""DeepGEMM small-M dense GEMM candidate for Qwen3.6 decode (data only).

Why this is a *candidate*, not a default
----------------------------------------
TileInfer's rule is that a provider exists only for a gap the vendor cannot serve.  The
vendor (vllm-ascend ACLNN) serves every dense linear correctly, so this is **not** a
default provider.  It exists because the direct kernel benchmark
(``docs/notes/deepseek-kernel-results-qwen36.md``) measured DeepGEMM ``bf16_gemm_nt``
10-22% faster than ACLNN on Qwen3.6's decode shapes (M <= 16), and slower on prefill
(M >= 1024).  The candidate is selected only through an explicit bring-up so the
end-to-end benefit can be measured against the vendor arm.

Scope of the hook
-----------------
The hook wraps ``RowParallelLinear`` / ``ColumnParallelLinear`` and routes only small-M
(``x.shape[0] <= 16``) bf16 calls to DeepGEMM; every other call keeps the vendor path.
It is therefore decode-only by construction.
"""

from __future__ import annotations

from ...contracts.capabilities import Capability, InstallAction, ProviderSpec

#: ``max_m`` is the decode cutoff.  Above it the kernel benchmark shows ACLNN wins, so the
#: hook must fall back to the vendor path rather than "always use DeepGEMM".
DECODE_MAX_M = 16

DEEPGEMM_DENSE_DECODE = ProviderSpec(
    capability=Capability.LINEAR_GEMM,
    name="tileinfer.deepgemm_dense_decode",
    impl="tileinfer.providers.capability.linear_gemm",
    source="vendored",
    graphable=True,
    # ``covers`` is symbolic and its keys are a closed vocabulary.  ``model_type`` is what
    # lets an explicit bring-up (``decide(allow_candidates=True)``) select this candidate
    # over the vendor entry; the M<=16 decode-only constraint is enforced by the hook.
    covers={
        "model_type": "qwen3_5_moe",
    },
    parallel=("single",),
    measured_ratio=None,
    evidence="deepseek-kernel-results-qwen36",
    delete_when=(
        "vendor ACLNN matches DeepGEMM at M<=16 on Ascend 950, or the candidate is "
        "rejected by the end-to-end A/B"
    ),
    notes=(
        "candidate, not a default: direct kernel timing shows 10-22% at M<=16; "
        "end-to-end C1-C4 and graph capture are still pending"
    ),
    status="candidate",
    scope="global",
    install="vendor_hook",
    install_actions=(
        InstallAction("vendor_patch", hook="deepgemm_dense_decode"),
    ),
    graph_safe=False,
    evidence_level="declared",
)

__all__ = ["DECODE_MAX_M", "DEEPGEMM_DENSE_DECODE"]
