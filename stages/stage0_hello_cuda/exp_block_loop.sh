#!/usr/bin/env bash
set -euo pipefail

N=100000000
GRID_SIZE=(1 19 38 39 76 228 229 380)
bs=256

cd "$(dirname "$0")"

for gs in "${GRID_SIZE[@]}"; do
    echo "block_size: ${bs}, grid_size: ${gs}, n: ${N}:"
    ./build/vector_add --block_size "$bs" --grid_size "$gs" --n "$N" --loop 1
done
