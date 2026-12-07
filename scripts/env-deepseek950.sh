#!/bin/bash
# DeepSeek Ascend 950 toolchain overlay (Phase 0 experiments).
#
# Source this before importing a freshly built DeepGEMM-Ascend; it does not modify the
# checkout or the baseline venv.  Defaults match this box; override any path via the
# TILEINFER_* variables before sourcing.
#
#   source scripts/env-deepseek950.sh
#   python tools/deepseek/smoke_kernels.py
#
# Components and why they are needed:
#   - CANN 9.3.0 : DeepGEMM-Ascend 2026.11 requires bin/bisheng, bin/ld.lld and aclnnGemmSyrk.
#   - libstdc++  : openEuler's system libstdc++ is 6.0.28; the kernels need GLIBCXX_3.4.31+.
#   - DeepGEMM   : the built tree is prepended to PYTHONPATH so it wins over site-packages,
#                  keeping the frozen .venv_baseline untouched.

_tileinfer_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)

export TILEINFER_CANN=${TILEINFER_CANN:-/home/dlb/Ascend/install/cann-9.3.0}
export TILEINFER_GCC13=${TILEINFER_GCC13:-/home/userlist/zxs/TileInfer/.work/gcc13}
export TILEINFER_DEEPGEMM_SRC=${TILEINFER_DEEPGEMM_SRC:-$_tileinfer_root/.work/deepseek/DeepGEMM-Ascend}
export TILEINFER_VENV=${TILEINFER_VENV:-/home/userlist/zxs/TileInfer/.venv_baseline}

if [ ! -f "$TILEINFER_CANN/set_env.sh" ]; then
  echo "[env-deepseek950] CANN set_env.sh not found under $TILEINFER_CANN" >&2
  return 1 2>/dev/null || exit 1
fi
# shellcheck disable=SC1090
source "$TILEINFER_CANN/set_env.sh" >/dev/null 2>&1

# CANN upgrades ACL_OP_INIT_MODE 1 -> 2 on this device; unset means silent wrong numbers.
export ACL_OP_INIT_MODE=1

export PATH="$TILEINFER_GCC13/bin:$PATH"
export LD_LIBRARY_PATH="$TILEINFER_GCC13/lib64:$TILEINFER_CANN/lib64:${LD_LIBRARY_PATH}"

_dg_build=$(ls -d "$TILEINFER_DEEPGEMM_SRC"/build/lib.* 2>/dev/null | head -1)
if [ -n "$_dg_build" ]; then
  export PYTHONPATH="$_dg_build:${PYTHONPATH}"
else
  echo "[env-deepseek950] no built DeepGEMM tree yet; run: cd $TILEINFER_DEEPGEMM_SRC && ./develop.sh" >&2
fi

if [ -x "$TILEINFER_VENV/bin/python" ]; then
  # shellcheck disable=SC1091
  source "$TILEINFER_VENV/bin/activate"
fi

echo "[env-deepseek950] CANN=$ASCEND_HOME_PATH GCC13=$TILEINFER_GCC13"
echo "[env-deepseek950] DeepGEMM overlay=${_dg_build:-<none>}"
