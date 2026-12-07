# Vendored MegaGDN-PTO

Upstream: https://github.com/huawei-csl/megagdn-pto
Pinned commit: `bd0c112e712f34c0c2f24a038d44866138b798c4` (2026-10-19)
Vendored path: `vendor/megagdn-pto`

This tree is an optional, pinned copy used only by the `tileinfer.megagdn_staged`
candidate.  It is not part of the production `tileinfer` wheel.  The upstream
repository at the pinned commit did not contain a `LICENSE` file; confirm the
upstream licensing terms before redistributing a wheel built from this tree.

Local modifications relative to the pinned upstream commit:

- `TRI_INV_DOUBLING_BLOCK=16` for Qwen3.6's measured `A≈0.97` (upstream default 128).
- `_pick_block_dim` so cumsum work items divide evenly across AI cores.
- `stream=` arguments accepted by the host wrappers.
- length gating (`TILEINFER_MEGAGDN_MIN_TOKENS`, default 2048) back to the vendor path.
- non-zero `initial_state` stays on PTO; per-layer host sync removed.
- `wy_fast` KTail / `gemm_v0` tile-type fixes for C=64.
- O2/`A_inv_f32`/`empty` workspace fixes and the graph-op wrapper used by the
  megakernel path.

`third_party/pto-isa/include` is vendored from the same upstream commit's
submodule so the package does not depend on a second checkout.  The full
upstream tests/benchmarks/blog are intentionally not vendored.
