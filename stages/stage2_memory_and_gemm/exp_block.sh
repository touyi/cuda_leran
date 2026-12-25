#!/usr/bin/env bash
set -euo pipefail

BIN="./build/v2_coalesced"

# ==============================================================================
# Stage 2 (V2) 实验配置数组：每项格式为 "实验名称|命令行参数"
# 直接增删或修改数组项即可批量运行对比实验
# ==============================================================================
EXPERIMENTS=(
  "V2 SoA + Global Query   (grid=38,   block=256)|--grid_size 38   --block_size 256 --iters 20"
  "V2 SoA + Constant Query (grid=38,   block=256)|--grid_size 38   --block_size 256 --iters 20 --use_constant 1"
  "V2 SoA + Global Query   (grid=76,   block=256)|--grid_size 76   --block_size 256 --iters 20"
  "V2 SoA + Constant Query (grid=76,   block=256)|--grid_size 76   --block_size 256 --iters 20 --use_constant 1"
  "V2 SoA + Global Query   (grid=228,  block=256)|--grid_size 228  --block_size 256 --iters 20"
  "V2 SoA + Constant Query (grid=228,  block=256)|--grid_size 228  --block_size 256 --iters 20 --use_constant 1"
  "V2 SoA + Global Query   (grid=608,  block=256)|--grid_size 608  --block_size 256 --iters 20"
  "V2 SoA + Constant Query (grid=608,  block=256)|--grid_size 608  --block_size 256 --iters 20 --use_constant 1"
  "V2 SoA + Global Query   (grid=3907, block=256)|--grid_size 3907 --block_size 256 --iters 20"
  "V2 SoA + Constant Query (grid=3907, block=256)|--grid_size 3907 --block_size 256 --iters 20 --use_constant 1"
  "V2 SoA + Constant Query (grid=3907, block=128)|--grid_size 3907 --block_size 128 --iters 20 --use_constant 1"
  "V2 SoA + Constant Query (grid=1954, block=512)|--grid_size 1954 --block_size 512 --iters 20 --use_constant 1"
)

if [[ ! -x "$BIN" ]]; then
  echo ">>> Building $BIN ..."
  make v2_coalesced
fi

for item in "${EXPERIMENTS[@]}"; do
  name="${item%%|*}"
  args="${item#*|}"
  echo "========================================================================"
  echo ">>> [EXP] ${name}"
  echo ">>> [CMD] ${BIN} ${args}"
  echo "========================================================================"
  # shellcheck disable=SC2086
  ${BIN} ${args}
  echo ""
done
