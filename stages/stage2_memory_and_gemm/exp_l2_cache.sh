#!/usr/bin/env bash
set -euo pipefail

BIN="./build/exp_l2_cache"

# ==============================================================================
# L2 Cache 带宽悬崖实验配置数组（单位: MB，RTX 3060 Ti L2 Cache = 3.00 MB）
# 直接增删或修改数组项即可调整测试点
# ==============================================================================
SIZES_MB=(0.5 1 2 2.5 3 4 8 16 64)
GRID_SIZE=228
BLOCK_SIZE=256

# 若未编译或源码有更新，自动编译
if [[ ! -x "$BIN" || "exp_l2_cache.cu" -nt "$BIN" ]]; then
  echo ">>> Building $BIN ..."
  make exp_l2_cache
fi

for sz in "${SIZES_MB[@]}"; do
  echo "========================================================================"
  echo ">>> [L2 EXP] size=${sz} MB (grid=${GRID_SIZE}, block=${BLOCK_SIZE})"
  echo "========================================================================"
  ${BIN} --size "${sz}" --grid_size "${GRID_SIZE}" --block_size "${BLOCK_SIZE}"
  echo ""
done
