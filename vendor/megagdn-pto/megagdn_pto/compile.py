"""Bisheng JIT compilation for PTO GDN kernels on Ascend NPU.

All kernels compile to shared libraries (.so) cached under ``kernels/pto/compiled_lib/``.
Re-compilation is triggered automatically when the C++ source is modified (mtime key in lru_cache).

Environment variables:
    PTO_LIB_PATH            Path to pto-isa header directory (contains ``include/``).
                            Auto-detected from ``third_party/pto-isa`` submodule or
                            ``/sources/pto-isa`` if not set.
    ASCEND_TOOLKIT_HOME     Ascend toolkit root (required).
    GDN_NPU_DEVICE          NPU device used to query ``cube_core_num`` (default ``npu:0``).
    VERBOSE_COMPILE         Set to ``1`` to print the full bisheng command.
    PTO_DYNAMIC_EXTRA_FLAGS Extra flags appended to every bisheng invocation.
    PTO_MEMORY_MODEL        pto-isa backend macro defined for every kernel, either
                            ``MEMORY_BASE`` (default) or ``REGISTER_BASE``. Also
                            selects the AI Core arch and SoC version:
                            ``dav-2201``/``Ascend910B4`` for ``MEMORY_BASE``,
                            ``dav-3510``/``Ascend910_9599`` otherwise.
"""

from __future__ import annotations

import fcntl
import os
import subprocess
from contextlib import contextmanager
from functools import lru_cache

import torch

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_PACKAGE_DIR)
# Vendored layout: the C++ kernels live inside the Python package so a wheel
# install is self-contained.  ``MEGAGDN_KERNELS_DIR`` keeps the old checkout
# override working for development against an upstream tree.
_KERNELS_PTO = os.environ.get(
    "MEGAGDN_KERNELS_DIR", os.path.join(_PACKAGE_DIR, "kernels", "pto")
)
_KERNEL_INCLUDE = os.path.join(_KERNELS_PTO, "include")
_COMPILED_DIR = os.environ.get(
    "GDN_COMPILED_DIR",
    os.path.join(os.path.expanduser("~"), ".cache", "tileinfer", "megagdn", "compiled"),
)
_DRIVER_INC = "/usr/local/Ascend/driver/kernel/inc"

ASCEND_TOOLKIT_HOME: str = (
    os.environ.get("ASCEND_TOOLKIT_HOME") or os.environ.get("ASCEND_HOME_PATH", "")
)
if not ASCEND_TOOLKIT_HOME:
    raise RuntimeError(
        "ASCEND_TOOLKIT_HOME (or ASCEND_HOME_PATH) must be set to the Ascend toolkit root."
    )


def _resolve_pto_lib_path() -> str:
    """Return the pto-isa header root, with fallback priority order."""
    if "PTO_LIB_PATH" in os.environ:
        return os.environ["PTO_LIB_PATH"]
    # Vendored headers shipped inside the package (wheel / editable install).
    bundled = os.path.join(_PACKAGE_DIR, "third_party", "pto-isa")
    if os.path.isdir(os.path.join(bundled, "include")):
        os.environ["PTO_LIB_PATH"] = bundled
        return bundled
    # Upstream checkout layout, kept for development against a plain clone.
    submodule = os.path.join(_REPO_ROOT, "third_party", "pto-isa")
    if os.path.isdir(os.path.join(submodule, "include")):
        os.environ["PTO_LIB_PATH"] = submodule
        return submodule
    # Pre-installed path used inside the reference Docker image
    fallback = "/sources/pto-isa"
    if os.path.isdir(os.path.join(fallback, "include")):
        os.environ["PTO_LIB_PATH"] = fallback
        return fallback
    return ASCEND_TOOLKIT_HOME


PTO_LIB_PATH: str = _resolve_pto_lib_path()

# ---------------------------------------------------------------------------
# Memory model
# ---------------------------------------------------------------------------
_MEMORY_MODELS = ("MEMORY_BASE", "REGISTER_BASE")

MEMORY_MODEL: str = os.environ.get("PTO_MEMORY_MODEL", "MEMORY_BASE").strip()
if MEMORY_MODEL not in _MEMORY_MODELS:
    raise RuntimeError(
        f"PTO_MEMORY_MODEL={MEMORY_MODEL!r} is not a valid pto-isa backend; "
        f"expected one of {', '.join(_MEMORY_MODELS)}."
    )

# The memory-base backend targets dav-2201 (A2/A3); every other backend targets
# dav-3510 (A5), matching the SOC_VERSION → arch mapping used by the pto-isa tests.
# These are the driver-level ``--npu-arch`` names; bisheng expands them to the
# AI Core archs pto-isa names directly (dav-c220 / dav-c310), keeping mix mode
# so both __DAV_*_CUBE__ and __DAV_*_VEC__ are defined.
_IS_MEMORY_BASE = MEMORY_MODEL == "MEMORY_BASE"
AICORE_ARCH: str = "dav-2201" if _IS_MEMORY_BASE else "dav-3510"

# ---------------------------------------------------------------------------
# Hardware info
# ---------------------------------------------------------------------------
_npu_dev = os.environ.get("GDN_NPU_DEVICE", "npu:0")
try:
    BLOCK_DIM: int = int(
        getattr(torch.npu.get_device_properties(_npu_dev), "cube_core_num", 20)
    )
except (RuntimeError, AssertionError, AttributeError):
    BLOCK_DIM = 24


# ---------------------------------------------------------------------------
# Compilation helpers
# ---------------------------------------------------------------------------

# The triangular-inverse kernel's doubling block. Its default is 16, matching
# the fp16 fractal size. At 128 the doubling covers a whole chunk and the
# unrolled recursion drops out entirely, taking solve_tril from 516.9 to
# 422.6 us.
#
# It costs dynamic range, because phase 1 holds the powers A^(2^j) of each
# block in fp16, and that is why the kernel does not default to it: a strictly
# triangular matrix of ones reaches 6.0e36 at a block of 128 against fp16's
# 65504. GDN's A is not that shape -- a decayed, beta-scaled K K^T whose
# largest entry measures 0.243, and whose powers shrink rather than grow, so
# the largest intermediate stays 0.243 at every block size.
#
# Accuracy on real A improves as well, 3.6e-06 at 16 to 2.3e-07 at 128, since
# fewer levels mean fewer fp16 round trips between them. That is the opposite
# of what a badly scaled input does, so the margin is worth re-checking if the
# beta scaling or the gate distribution ever changes materially.
#
# Re-checked on real Qwen3.6 GDN prefill (H=32, Hg=16, 1K tokens): A measures
# 0.97, not 0.243. At 128 the Phase-1 powers overflow fp16 and solve_tril
# returns 344064 NaNs; at 16 it matches a float64 reference to 6.5e-3
# (relRMSE 3.5e-4). Correctness wins: default to 16.
TRI_INV_DOUBLING_BLOCK = 16


def _common_flags(*, hidden_size: int, chunk_size: int) -> list[str]:
    """Return bisheng flags shared by all chunk-GDN kernels."""
    flags = [
        "-fPIC", "-shared", "-xcce", f"-D{MEMORY_MODEL}", "-O2", "-std=gnu++17",
        f"--npu-arch={AICORE_ARCH}",
        "-mllvm", "-cce-aicore-stack-size=0x8000",
        "-mllvm", "-cce-aicore-function-stack-size=0x8000",
        "-mllvm", "-cce-aicore-record-overflow=true",
        "-mllvm", "-cce-aicore-dcci-insert-for-scalar=false",
        "-Wno-macro-redefined", "-Wno-ignored-attributes",
        f"-I{_KERNEL_INCLUDE}",
        f"-I{os.path.join(PTO_LIB_PATH, 'include')}",
        f"-I{ASCEND_TOOLKIT_HOME}/include",
        f"-I{ASCEND_TOOLKIT_HOME}/pkg_inc",
        f"-I{ASCEND_TOOLKIT_HOME}/pkg_inc/runtime",
        f"-I{ASCEND_TOOLKIT_HOME}/pkg_inc/profiling",
        f"-DGDN_D={hidden_size}",
        f"-DGDN_C={chunk_size}",
        f"-DTRI_INV_DOUBLING_BLOCK={TRI_INV_DOUBLING_BLOCK}",
    ]
    if os.path.isdir(_DRIVER_INC):
        flags.append(f"-I{_DRIVER_INC}")
    extra = os.environ.get("PTO_DYNAMIC_EXTRA_FLAGS", "").split()
    flags.extend(extra)
    return flags


def _run_bisheng(cmd: list[str], timeout: int) -> None:
    if os.environ.get("VERBOSE_COMPILE"):
        print("compile:", " ".join(cmd))
    subprocess.run(cmd, check=True, timeout=timeout)


def _fresh(lib_path: str, cpp_path: str) -> bool:
    """True when an existing .so is at least as new as its C++ source."""
    return (
        os.path.exists(lib_path)
        and os.path.getmtime(lib_path) >= os.path.getmtime(cpp_path)
    )


@contextmanager
def _build_lock(lib_path: str):
    """Serialize concurrent first-use compiles across worker processes."""
    os.makedirs(_COMPILED_DIR, exist_ok=True)
    lock_path = f"{lib_path}.lock"
    with open(lock_path, "w", encoding="utf-8") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


@lru_cache(maxsize=None)
def compile_chunk_kernel(
    cpp_basename: str,
    so_stem: str,
    *,
    hidden_size: int = 128,
    chunk_size: int = 128,
    cpp_mtime_ns: int = 0,
) -> str:
    """Compile a chunk-GDN kernel and return the path to the resulting ``.so``."""
    os.makedirs(_COMPILED_DIR, exist_ok=True)
    cpp_path = os.path.join(_KERNELS_PTO, cpp_basename)
    lib_path = os.path.join(
        _COMPILED_DIR,
        f"{so_stem}_D{hidden_size}_C{chunk_size}_{MEMORY_MODEL}.so",
    )
    if _fresh(lib_path, cpp_path):
        return lib_path
    flags = _common_flags(hidden_size=hidden_size, chunk_size=chunk_size)
    with _build_lock(lib_path):
        if _fresh(lib_path, cpp_path):
            return lib_path
        _run_bisheng(["bisheng", *flags, cpp_path, "-o", lib_path], timeout=300)
    return lib_path


@lru_cache(maxsize=None)
def compile_mega_kernel(
    *,
    hidden_size: int = 128,
    chunk_size: int = 128,
    cpp_mtime_ns: int = 0,
) -> str:
    """Compile the fused mega-kernel and return the path to the resulting ``.so``."""
    os.makedirs(_COMPILED_DIR, exist_ok=True)
    cpp_path = os.path.join(_KERNELS_PTO, "mega_kernel.cpp")
    lib_path = os.path.join(
        _COMPILED_DIR,
        f"mega_kernel_D{hidden_size}_C{chunk_size}_{MEMORY_MODEL}.so",
    )
    if _fresh(lib_path, cpp_path):
        return lib_path
    flags = _common_flags(hidden_size=hidden_size, chunk_size=chunk_size)
    with _build_lock(lib_path):
        if _fresh(lib_path, cpp_path):
            return lib_path
        print("[megagdn_pto] Compiling mega_kernel …")
        _run_bisheng(["bisheng", *flags, cpp_path, "-o", lib_path], timeout=600)
        print(f"[megagdn_pto] Compiled → {lib_path}")
    return lib_path


@lru_cache(maxsize=None)
def compile_mega_kernel_kda(
    *,
    hidden_size: int = 128,
    chunk_size: int = 128,
    cpp_mtime_ns: int = 0,
) -> str:
    """Compile the fused KDA mega-kernel and return the path to the resulting ``.so``.

    Compile-time template parameters:
        GDN_D = hidden_size (K == V, per-head dimension)
        GDN_C = chunk_size  (C, tokens per chunk)
    The head count (HV) is a runtime kernel argument, so a single .so serves all
    head counts (one binary per K/C).
    """
    os.makedirs(_COMPILED_DIR, exist_ok=True)
    cpp_path = os.path.join(_KERNELS_PTO, "mega_kernel_kda.cpp")
    lib_path = os.path.join(
        _COMPILED_DIR,
        f"mega_kernel_kda_D{hidden_size}_C{chunk_size}_{MEMORY_MODEL}.so",
    )
    if _fresh(lib_path, cpp_path):
        return lib_path
    flags = _common_flags(hidden_size=hidden_size, chunk_size=chunk_size)
    with _build_lock(lib_path):
        if _fresh(lib_path, cpp_path):
            return lib_path
        print(f"[megagdn_pto] Compiling mega_kernel_kda (K={hidden_size} C={chunk_size}) …")
        _run_bisheng(["bisheng", *flags, cpp_path, "-o", lib_path], timeout=600)
        print(f"[megagdn_pto] Compiled → {lib_path}")
    return lib_path


@lru_cache(maxsize=None)
def compile_tri_inverse(cpp_mtime_ns: int = 0, doubling_block: int | None = None) -> str:
    """Compile the triangular-inverse CubeCore kernel and return the ``.so`` path.

    ``doubling_block`` selects ``TRI_INV_DOUBLING_BLOCK``.  Phase 1 holds the
    powers A^(2^j) in fp16, so the block caps the largest same-sign entry that
    fits: 1.45 at 16, 0.62 at 32, 0.27 at 64, 0.13 at 128.  Real Qwen3.6 GDN
    measures ~0.97, so it needs 16; the block is part of the artifact name.
    """
    os.makedirs(_COMPILED_DIR, exist_ok=True)
    cpp_path = os.path.join(_KERNELS_PTO, "tri_inverse.cpp")
    db = int(doubling_block or TRI_INV_DOUBLING_BLOCK)
    suffix = "" if db == 128 else f"_B{db}"
    lib_path = os.path.join(_COMPILED_DIR, f"tri_inverse_jit{suffix}_{MEMORY_MODEL}.so")
    if _fresh(lib_path, cpp_path):
        return lib_path
    flags = [
        "-fPIC", "-shared", "-xcce", f"-D{MEMORY_MODEL}", "-O2", "-std=c++17",
        "-Wno-macro-redefined",
        f"-I{_KERNEL_INCLUDE}",
        f"-I{os.path.join(PTO_LIB_PATH, 'include')}",
        f"--npu-arch={AICORE_ARCH}",
        f"-DTRI_INV_DOUBLING_BLOCK={db}",
    ]
    # _common_flags() (used by the chunk/mega kernels that also compile
    # tri_inverse_impl.cpp) appends PTO_DYNAMIC_EXTRA_FLAGS after its own
    # -DTRI_INV_DOUBLING_BLOCK; this path skipped that, so overriding the
    # macro here -- e.g. for a caller whose input needs a different dynamic
    # range than GDN's -- silently left the standalone stage on the default
    # while the fused kernels picked up the override.
    flags.extend(os.environ.get("PTO_DYNAMIC_EXTRA_FLAGS", "").split())
    with _build_lock(lib_path):
        if _fresh(lib_path, cpp_path):
            return lib_path
        _run_bisheng(["bisheng", *flags, cpp_path, "-o", lib_path], timeout=180)
    return lib_path
