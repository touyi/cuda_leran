# Mini-FAISS 性能打榜记录表（RTX 3060 Ti）

**基准配置**：底库 $N = 1{,}000{,}000$，维度 $d = 128$，FP32（V6 另测 FP16），Top-K $K = 10$。

## 1. 单条查询（Batch = 1）

| 版本 | 实现说明 | Kernel 耗时 (ms) | 端到端耗时 (ms) | 有效带宽 (GB/s) | 相对 V0 加速比 | Recall@10 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **V0-single** | CPU 单线程 Baseline (`dot 61.90 + topk 2.46`) | - | `64.36` | `8.3` | `1.0x` | 100% |
| **V0-omp** | CPU OpenMP 16 线程 (`dot 21.86 + topk 1.69`) | - | `23.55` | `23.4` | `2.73x` | 100% |
| **V1** | CUDA 朴素内积 (`grid=76, block=256`, 常驻显存) + CPU 排序 | `2.006` | `5.152` | `257.2` | `12.5x` (纯算 `30.9x`) | 100% |
| **V2** | 合并访存 (SoA / `float4`) | TBD | TBD | TBD | TBD | 100% |
| **V4** | 合并访存 + GPU 片上 Top-K | TBD | TBD | TBD | TBD | 100% |

## 2. 批量查询（Batch = 64）

| 版本 | 实现说明 | Kernel 耗时 (ms) | 端到端耗时 (ms) | 吞吐 (QPS) | 有效算力 (TFLOPS) | 相对 V0 加速比 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **V0-omp** | CPU OpenMP 多线程 | - | TBD | TBD | - | 1.0x |
| **V3** | 手写 Shared Memory Tiled GEMM | TBD | TBD | TBD | TBD | TBD |
| **V4** | Tiled GEMM + GPU 片上 Top-K | TBD | TBD | TBD | TBD | TBD |
| **V5** | Multi-Stream 异步流水线 | TBD | TBD | TBD | TBD | TBD |
| **V6-fp32** | cuBLAS SGEMM + GPU Top-K | TBD | TBD | TBD | TBD | TBD |
| **V6-fp16** | cuBLAS FP16 Tensor Core | TBD | TBD | TBD | TBD | TBD |

## 3. Profiling 关键发现日志

> 每完成一个阶段，在此记录 `nsys` / `ncu` 抓到的核心瓶颈与优化收益。

- **Stage 1 发现（2026-12-13）**：V1 常驻显存端到端 `5.15 ms` vs `--copy_db` 每次拷 488 MB `78.02 ms`（15x 差距）；行优先非合并访存下，`grid=76`（每 SM 2 Block / 64 KB L1 需求）达到 L1 甜点 `257.2 GB/s`，`grid>=228`（192 KB > 128 KB L1）触发严重缓存踩踏跌至 `151.6 GB/s`；同时 `d2h (0.59 ms) + cpu_topk (2.56 ms)` 已占端到端耗时 61%。
- **Stage 2 → Stage 3**：待记录
- **Stage 3 → Stage 4**：待记录
- **Stage 4 → Stage 5**：待记录
