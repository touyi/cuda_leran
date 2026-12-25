#!/usr/bin/env python3
"""复用 Stage 1 的 db.bin，生成 Batch Query (默认 B=64) 归一化测试集与 NumPy Top-K 标准答案。"""

import argparse
import time
from pathlib import Path
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Batch Query dataset & GT for Mini-FAISS V3")
    parser.add_argument(
        "--db_path",
        type=str,
        default="../stage1_baseline_and_naive/data/db.bin",
        help="Path to existing Stage 1 db.bin",
    )
    parser.add_argument("--n", type=int, default=1_000_000, help="Number of database vectors (default: 1000000)")
    parser.add_argument("--d", type=int, default=128, help="Vector dimension (default: 128)")
    parser.add_argument("--b", type=int, default=64, help="Batch query size (default: 64)")
    parser.add_argument("--k", type=int, default=10, help="Top-K ground truth size (default: 10)")
    parser.add_argument("--seed", type=int, default=123, help="Random seed (default: 123)")
    parser.add_argument("--out_dir", type=str, default="data", help="Output directory (default: data)")
    args = parser.parse_args()

    db_path = Path(args.db_path)
    if not db_path.is_file():
        raise FileNotFoundError(f"db.bin not found at {db_path}. Run stage1 gen_data.py first.")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading db from {db_path} ({args.n} x {args.d}) ...")
    db = np.fromfile(db_path, dtype=np.float32)
    expected = args.n * args.d
    if db.size != expected:
        raise ValueError(f"db.bin size mismatch: got {db.size}, expected {expected}")
    db = db.reshape(args.n, args.d)

    rng = np.random.default_rng(args.seed)
    queries = rng.standard_normal((args.b, args.d), dtype=np.float32)
    queries /= np.linalg.norm(queries, axis=1, keepdims=True) + 1e-12

    q_path = out_dir / f"queries_{args.b}.bin"
    queries.tofile(q_path)
    print(f"Saved queries: {q_path} ({args.b} x {args.d}, {queries.nbytes / 1024.0:.1f} KB)")

    # 使用 NumPy (OpenBLAS SGEMM) 计算标准相似度矩阵 S = Q @ D^T (shape: B x N)
    print(f"Computing Ground Truth with NumPy OpenBLAS: ({args.b}, {args.d}) @ ({args.d}, {args.n}) ...")
    t0 = time.perf_counter()
    scores = queries @ db.T  # shape: (B, N), float32 (~256 MB for B=64, N=1e6)
    t_gemm_ms = (time.perf_counter() - t0) * 1e3

    t1 = time.perf_counter()
    gt_path = out_dir / f"gt_batch{args.b}_topk.txt"
    with gt_path.open("w", encoding="utf-8") as f:
        for qi in range(args.b):
            row = scores[qi]
            topk_idx = np.argpartition(-row, args.k)[: args.k]
            topk_idx = topk_idx[np.argsort(-row[topk_idx])]
            for idx in topk_idx:
                f.write(f"{int(idx)} {row[idx]:.6f}\n")
    t_topk_ms = (time.perf_counter() - t1) * 1e3

    meta_path = out_dir / "meta.txt"
    meta_path.write_text(
        f"B={args.b}\nN={args.n}\nD={args.d}\nK={args.k}\nSEED={args.seed}\nDB={db_path}\n",
        encoding="utf-8",
    )

    flops = 2.0 * args.b * args.n * args.d
    tflops = flops / (t_gemm_ms * 1e9)
    print(f"Saved GT: {gt_path} ({args.b} queries x Top-{args.k} = {args.b * args.k} lines)")
    print(f"NumPy OpenBLAS GEMM : {t_gemm_ms:.3f} ms ({tflops:.3f} TFLOPS, {args.b / (t_gemm_ms / 1e3):.1f} QPS)")
    print(f"NumPy Top-{args.k} (64x)  : {t_topk_ms:.3f} ms")
    print(f"\nSample Query #0 Top-5:")
    row0 = scores[0]
    top5 = np.argpartition(-row0, 5)[:5]
    top5 = top5[np.argsort(-row0[top5])]
    for r, idx in enumerate(top5, start=1):
        print(f"  #{r}  idx={int(idx):8d}  score={row0[idx]:.6f}")


if __name__ == "__main__":
    main()
