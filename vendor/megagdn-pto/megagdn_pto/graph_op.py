"""Graph-safe wrapper for the fused MegaGDN prefill kernel.

torch.compile cannot trace the Python launcher (ctypes, data-dependent branches),
so the GDN call used to graph-break the compiled model.  Registering it as an
opaque custom op keeps the surrounding graph intact; the Python impl still runs
once per layer at replay time.

Enabled from the vLLM patch with VLLM_PTO_GRAPH_OP=1.
"""
from __future__ import annotations

from typing import Optional

import torch
from torch.library import custom_op

from .mega_kernel import run_mega_kernel


@custom_op("tileinfer_megagdn::prefill", mutates_args=())
def megagdn_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    cu_seqlens: torch.Tensor,
    scale: float,
    key_heads: int,
    initial_state: Optional[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    o, fs = run_mega_kernel(
        q, k, v, g, beta, cu_seqlens,
        chunk_size=128, scale=scale, key_heads=key_heads,
        initial_state=initial_state, return_final_state=True,
    )
    return o, fs


@megagdn_prefill.register_fake
def _megagdn_prefill_fake(
    q, k, v, g, beta, cu_seqlens, scale, key_heads, initial_state
):
    o = torch.empty_like(q)
    n_seq = int(cu_seqlens.shape[0]) - 1
    d = int(q.shape[3])
    fs = torch.empty((n_seq, int(v.shape[2]), d, d), dtype=torch.float16, device=q.device)
    return o, fs


__all__ = ["megagdn_prefill"]
