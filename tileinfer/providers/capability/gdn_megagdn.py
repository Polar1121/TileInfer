"""MegaGDN staged PTO prefill candidate for Qwen3.6 GDN (data only).

Why this is a *candidate*, not a default
----------------------------------------
vllm-ascend serves GDN prefill with its AscendC chunk kernel.  MegaGDN replaces the
whole ``chunk_gated_delta_rule`` prefill call with a six-stage PTO pipeline
(cumsum -> KKT -> tri-inverse -> WY -> chunk_h -> chunk_o, C=128).  It is selected only
through an explicit bring-up plan so its output and prefill latency can be compared
against the vendor arm.

What the kernel requires on real Qwen3.6 gates
----------------------------------------------
Real GDN ``A`` measures ~0.97, far above the 0.243 the upstream tri-inverse was tuned
for.  With the upstream ``TRI_INV_DOUBLING_BLOCK=128`` the fp16 Phase-1 powers overflow
and ``solve_tril`` returns NaN; the bring-up tree therefore builds the tri-inverse with
a doubling block of 16, which matches a float64 reference to relRMSE ~3.5e-4.
"""

from __future__ import annotations

from ...contracts.capabilities import Capability, InstallAction, ProviderSpec

#: The PTO pipeline is chunk-size 128 and single-card.  A non-zero initial state stays
#: on PTO (chunked-prefill / prefix-cache continuations); only a fixed-length batch
#: without ``cu_seqlens`` falls back to the vendor implementation.
MEGAGDN_CHUNK = 128

MEGAGDN_STAGED = ProviderSpec(
    capability=Capability.ATTENTION_LINEAR,
    name="tileinfer.megagdn_staged",
    impl="megagdn_pto:chunk_gated_delta_rule_pto (vllm_patch, 6-stage PTO)",
    source="vendored",
    graphable=False,
    # ``covers`` is a closed vocabulary: only routing facts the manifest carries.
    # dtype/kernel/layout are implementation details, not manifest routing facts.
    covers={
        "model_type": "qwen3_5_moe",
        "mixer": "gdn",
        "linear_head_k_dim": 128,
        "linear_head_v_dim": 128,
        "linear_num_v_heads": 32,
    },
    parallel=("single", "tp"),
    measured_ratio=None,
    evidence="megagdn-qwen36",
    delete_when=(
        "vendor AscendC GDN prefill matches PTO at C=128 on Ascend 950, or the candidate "
        "is rejected by the end-to-end A/B"
    ),
    notes=(
        "candidate, not a default: prefill-only; supports a non-zero initial_state so long "
        "chunked prefills stay on PTO.  Wins 2.1-3.7% prefill TTFT at 2K/4K/8K (same-card, "
        "non-repetitive prompts); 1K is length-gated to vendor.  TP2 is validated: 2K "
        "first token matches and full GSM8K 1319 5-shot exact-match is unchanged (0.5239 vs 0.5231).  KKT is the "
        "remaining kernel gap (~0.8% of e2e).  Requires PTO_MEMORY_MODEL=REGISTER_BASE "
        "and the tri-inverse doubling block of 16.  Install the optional package with "
        "`pip install -e vendor/megagdn-pto`."
    ),
    status="candidate",
    scope="global",
    install="vendor_hook",
    install_actions=(
        InstallAction("vendor_patch", hook="megagdn_staged"),
    ),
    graph_safe=False,
    evidence_level="declared",
)

__all__ = ["MEGAGDN_CHUNK", "MEGAGDN_STAGED"]
