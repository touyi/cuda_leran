# Mini-FAISS 性能打榜记录表（RTX 3060 Ti）

**基准配置**：底库 $N = 1{,}000{,}000$，维度 $d = 128$，FP32（V6 另测 FP16），Top-K $K = 10$。

## 1. 单条查询（Batch = 1）

| 版本 | 实现说明 | Kernel 耗时 (ms) | 端到端耗时 (ms) | 有效带宽 (GB/s) | 相对 V0 加速比 | Recall@10 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **V0-single** | CPU 单线程 Baseline | - | TBD | - | 1.0x | 100% |
| **V0-omp** | CPU OpenMP 多线程 | - | TBD | - | TBD | 100% |
| **V1** | CUDA 朴素内积 + CPU 排序 | TBD | TBD | TBD | TBD | 100% |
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

- **Stage 1 → Stage 2**：待记录
- **Stage 2 → Stage 3**：待记录
- **Stage 3 → Stage 4**：待记录
- **Stage 4 → Stage 5**：待记录
