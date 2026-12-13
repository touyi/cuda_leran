#!/usr/bin/env python3
"""生成 Mini-FAISS 确定性归一化二进制测试集及 NumPy 标准答案 (Ground Truth)。"""

import argparse
import time
from pathlib import Path
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate normalized FP32 vectors for Mini-FAISS")
    parser.add_argument("--n", type=int, default=1_000_000, help="Number of database vectors (default: 1000000)")
    parser.add_argument("--d", type=int, default=128, help="Vector dimension (default: 128)")
    parser.add_argument("--k", type=int, default=10, help="Top-K ground truth size (default: 10)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument("--out_dir", type=str, default="data", help="Output directory (default: data)")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Generating dataset: N={args.n}, d={args.d}, K={args.k}, seed={args.seed} ...")
    t0 = time.perf_counter()

    rng = np.random.default_rng(args.seed)
    # 生成标准正态分布的 float32 向量并做 L2 归一化（单位向量，内积即余弦相似度）
    db = rng.standard_normal((args.n, args.d), dtype=np.float32)
    db /= np.linalg.norm(db, axis=1, keepdims=True) + 1e-12

    query = rng.standard_normal((args.d,), dtype=np.float32)
    query /= np.linalg.norm(query) + 1e-12

    t_gen = time.perf_counter() - t0
    db_mb = db.nbytes / (1024 * 1024)
    print(f"Generated in {t_gen:.2f}s (db: {db_mb:.2f} MB, query: {query.nbytes} B)")

    # 裸写行优先 (Row-Major) 二进制 float32 文件，供 C++/CUDA 直接 ifstream::read
    db_path = out_dir / "db.bin"
    query_path = out_dir / "query.bin"
    db.tofile(db_path)
    query.tofile(query_path)

    # 用 NumPy (OpenBLAS) 算出 Ground Truth Top-K
    t1 = time.perf_counter()
    scores = db @ query  # shape: (N,)
    topk_idx = np.argpartition(-scores, args.k)[: args.k]
    topk_idx = topk_idx[np.argsort(-scores[topk_idx])]
    t_search_ms = (time.perf_counter() - t1) * 1e3

    gt_path = out_dir / "gt_topk.txt"
    with gt_path.open("w", encoding="utf-8") as f:
        for idx in topk_idx:
            f.write(f"{int(idx)} {scores[idx]:.6f}\n")

    meta_path = out_dir / "meta.txt"
    meta_path.write_text(f"N={args.n}\nD={args.d}\nK={args.k}\nSEED={args.seed}\n", encoding="utf-8")

    print(f"Saved: {db_path}, {query_path}, {gt_path}, {meta_path}")
    print(f"NumPy (OpenBLAS) search + top-{args.k}: {t_search_ms:.3f} ms")
    print(f"\nGround Truth Top-{args.k}:")
    for rank, idx in enumerate(topk_idx, start=1):
        print(f"  #{rank:2d}  idx={int(idx):8d}  score={scores[idx]:.6f}")


if __name__ == "__main__":
    main()
