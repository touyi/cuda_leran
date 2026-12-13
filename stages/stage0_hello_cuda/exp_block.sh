#!/usr/bin/env bash
set -euo pipefail

N=100000000
BLOCK_SIZES=(32 33 128 256 512 1024)

cd "$(dirname "$0")"

for bs in "${BLOCK_SIZES[@]}"; do
    blocks=$(( (N + bs - 1) / bs ))
    echo "block_size: ${bs}, grid_size: 0, n: ${N} block_count: ${blocks}:"
    ./build/vector_add --block_size "$bs" --grid_size 0 --n "$N"
done
