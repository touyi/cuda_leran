#!/usr/bin/env bash
set -euo pipefail

BIN="./build/v1_cuda_naive"

# ==============================================================================
# 实验配置数组：每项格式为 "实验名称|命令行参数"
# 直接增删或修改数组项即可批量运行对比实验
# ==============================================================================
EXPERIMENTS=(
  "V1 常驻显存 (grid=38,   block=256)|--grid_size 38   --block_size 256 --iters 20"
  "V1 常驻显存 (grid=228,  block=256)|--grid_size 228  --block_size 256 --iters 20"
  "V1 常驻显存 (grid=608,  block=256)|--grid_size 608  --block_size 256 --iters 20"
  "V1 常驻显存 (grid=76,  block=256)|--grid_size 76  --block_size 256 --iters 20"
  "V1 常驻显存 (grid=114,  block=256)|--grid_size 114  --block_size 256 --iters 20"
  "V1 常驻显存 (grid=152,  block=256)|--grid_size 152  --block_size 256 --iters 20"
#   "V1 常驻显存 (grid=3907, block=256)|--grid_size 3907 --block_size 256 --iters 20"
#   "V1 常驻显存 (grid=3907, block=128)|--grid_size 3907 --block_size 128 --iters 20"
#   "V1 常驻显存 (grid=1954, block=512)|--grid_size 1954 --block_size 512 --iters 20"
#   "实验: 每次拷贝488MB底库 (--copy_db)|--grid_size 3907 --block_size 256 --iters 5 --copy_db"
)

# 若尚未编译，先自动编译
if [[ ! -x "$BIN" ]]; then
  echo ">>> Building $BIN ..."
  make v1_cuda_naive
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
