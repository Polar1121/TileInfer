# MegaGDN-PTO (vendored, optional)

Pinned copy of [huawei-csl/megagdn-pto](https://github.com/huawei-csl/megagdn-pto)
used by TileInfer's `tileinfer.megagdn_staged` candidate.  It is **not** part of
the production `tileinfer` wheel and is not a default provider.

## Install

```bash
python -m pip install -e vendor/megagdn-pto
```

`ASCEND_TOOLKIT_HOME` (or `ASCEND_HOME_PATH`) must point at a CANN toolkit with
`bisheng`.  The C++ kernels compile lazily on first use into
`~/.cache/tileinfer/megagdn/compiled` (override with `GDN_COMPILED_DIR`).

The bridge selects `PTO_MEMORY_MODEL=REGISTER_BASE` by default for Ascend 950.
For A2/A3 use `PTO_MEMORY_MODEL=MEMORY_BASE`.

## Use

The bridge locates `megagdn_pto/vllm_patch/apply.py` from the installed package.
`TILEINFER_MEGAGDN_PATCH_DIR` can override the patch directory for development.
The candidate still has to be selected through an explicit bring-up plan; see
`docs/notes/megagdn-qwen36.md`.

## Layout

- `megagdn_pto/` — Python host wrappers, JIT compilation, kernel dispatch.
- `megagdn_pto/kernels/pto/` — C++ PTO kernel sources.
- `megagdn_pto/third_party/pto-isa/include/` — pinned PTO-ISA headers.
- `megagdn_pto/vllm_patch/` — vLLM-Ascend replacement entry points.
