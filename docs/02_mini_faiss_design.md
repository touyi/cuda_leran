# 实战项目设计：Mini-FAISS（迷你 GPU 向量检索引擎）

## 1. 问题定义

给定：
- **底库向量矩阵** $D \in \mathbb{R}^{N \times d}$：默认规模 $N = 1{,}000{,}000$（100 万条），维度 $d = 128$（FP32 下约占用 `1,000,000 × 128 × 4 B ≈ 488 MB`，在 RTX 3060 Ti 8GB 显存中游刃有余）。
- **查询向量矩阵** $Q \in \mathbb{R}^{B \times d}$：单条查询 $B = 1$，批量查询 $B \in \{16, 64, 128, 256\}$。
- **目标**：对每条 Query $q_i$，计算与所有底库向量 $d_j$ 的**余弦相似度**（预处理 L2 归一化后等价于**内积 $q_i \cdot d_j$**）或 **L2 欧氏距离平方**，返回得分最高的 **Top-K**（默认 $K = 10$ 或 $K = 100$）索引及分数。

> **工程小技巧**：底库向量在入库时预先做 L2 归一化（单位向量），查询时只需归一化 Query，余弦相似度就退化为纯内积 $S = Q \cdot D^T$，天然契合 GEMM（矩阵乘法）优化！

---

## 2. 版本演进路线（V0 → V6）

```text
V0 (CPU Baseline: C++ 单线程 / OpenMP)
 ↓  引入 CUDA 编程模型与显存管理
V1 (CUDA Naive: 1 Thread = 1 Vector 内积，Host 端排序)
 ↓  引入 GPU 硬件访存模型（Warp + Coalescing）
V2 (Memory Coalesced: 底库转置 D×N + float4 向量化读取)
 ↓  引入 Batch Query + Shared Memory 分块
V3 (Tiled GEMM: Shared Memory 分块计算 S = Q·D^T，消除 Bank Conflict)
 ↓  引入 Warp Shuffle 原语，消除大数组 D2H 拷贝
V4 (On-GPU Top-K: 片上两阶段并行归约 Top-K)
 ↓  引入异步并发流水线 + Nsight 剖析
V5 (Multi-Stream Pipeline: Pinned Memory + 多 Stream 重叠 H2D/Compute/D2H)
 ↓  引入官方库、半精度 Tensor Core 与 Python 服务化
V3.5 (进阶 GEMM 专项: 寄存器分块 + float4 向量化搬砖 + Double Buffering 追赶 cuBLAS)
 ↓  引入官方库、半精度 Tensor Core 与 Python 服务化
V6 (cuBLAS + FP16 Tensor Core + pybind11 + FastAPI 检索服务)
```

---

## 3. 统一数据与验证规范

为了保证每个版本的性能对比公平、结果绝对可信，所有阶段遵循同一套规范：

1. **确定性测试集**：用固定随机种子（如 `seed=42`）在 Python (`numpy`) 或 C++ 中生成标准测试集并落盘（二进制 `.bin`），包含：
   - 小规模单元测试集：$N = 10{,}000,\; d = 128,\; B = 8$（用于快速验证边界条件与非对齐维度，如 $N = 10{,}003,\; d = 130$）。
   - 标准性能压测集：$N = 1{,}000{,}000,\; d = 128,\; B \in \{1, 64, 128\}$。
2. **精度校验标准**：
   - FP32 版本：与 CPU Baseline（FP64 累加或 FP32 参照）相比，相似度绝对误差 `< 1e-4`，Top-K 召回率（Recall@10）为 **100%**（允许极少数浮点平局顺序差异）。
   - FP16 版本（V6）：Recall@10 ≥ **99.5%**。
3. **计时规范**：
   - 每次 Benchmark 先执行 **3~5 次 Warmup**（排除 CUDA Context 初始化与驱动冷启动抖动）。
   - 取 **20 次运行的平均耗时与中位数耗时**。
   - 分别记录 **Kernel 纯计算耗时**（`cudaEvent_t`）与 **端到端耗时**（含 H2D + Kernel + D2H，`std::chrono`）。
4. **核心观测指标**：
   - 端到端延迟（ms） & 吞吐量（QPS = Queries / sec）
   - 有效显存带宽（Effective Bandwidth, GB/s）：对比 RTX 3060 Ti 理论峰值 `448 GB/s`
   - 有效算力（Effective TFLOPS，针对 Batch GEMM）：对比理论峰值 `16.2 TFLOPS` (FP32)
