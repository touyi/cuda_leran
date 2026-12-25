# CUDA Learn — 面向 C++/Python 服务端工程师的实战教程

本项目记录从零开始系统学习 **CUDA 编程** 的完整路线与实战代码。围绕一个端到端的实战项目——**迷你 GPU 向量检索引擎（Mini-FAISS）**，从 CPU Baseline 出发，逐阶段引入 GPU 并行计算、内存优化、矩阵分块、Warp 原语、多流异步流水线、cuBLAS 与 Python (pybind11) 绑定，最终打造成一个可压测的高性能向量检索服务。

## 1. 开发与实验环境

基于本机 WSL2 实测环境定制：

| 项目 | 配置详情 |
| :--- | :--- |
| 操作系统 | Ubuntu 22.04.5 LTS (WSL2, Kernel 6.18) |
| GPU 硬件 | **NVIDIA GeForce RTX 3060 Ti (8GB GDDR6)** |
| GPU 架构 | Ampere (`sm_86`, Compute Capability 8.6，支持 Tensor Core / FP16 / TF32) |
| 宿主机驱动 | NVIDIA Driver 560.94（支持最高 CUDA 12.6） |
| 宿主机/容器工具链 | C++17 (`g++`) + `nvcc` (CUDA Toolkit 12.6) + `CMake` + `Python 3` (`numpy` / `pybind11`) |
| 性能剖析工具 | Nsight Systems (`nsys`) + Nsight Compute (`ncu`) |
| 工作目录 | `/home/touyi/cuda_learn` |

> **RTX 3060 Ti 关键硬件参数参考（调优用）**：
> - SM 数量：38 个（4864 个 CUDA Cores，152 个 Tensor Cores）
> - 显存带宽：448 GB/s（256-bit GDDR6）
> - FP32 理论峰值算力：~16.2 TFLOPS
> - 每个 SM 最大 Shared Memory：100 KB（单 Block 默认最大 48 KB，可扩展至 99 KB）

## 2. 文档导航

- **[WSL2 环境搭建指南](docs/00_wsl2_env_setup.md)**：Ubuntu 22.04 WSL2 安装 `cuda-toolkit-12-6`、`g++`、`cmake` 及避坑要点（**切勿在 WSL2 内安装 Linux GPU 驱动**）。
- **[6 阶段细化学习路径](docs/01_roadmap.md)**：结合 C++/Python 服务端工程思维，拆解每个阶段的理论重点、代码任务、验收标准与参考资料。
- **[实战项目设计：Mini-FAISS](docs/02_mini_faiss_design.md)**：从 V0 到 V6 的架构演进设计、数据规模约定与精度/性能验证规范。
- **[性能打榜记录表](benchmarks/README.md)**：记录 V0 → V6 在 RTX 3060 Ti 上的耗时、显存带宽利用率与加速比。

## 3. 仓库目录结构

```text
cuda_learn/
├── README.md                         # 项目总览与进度跟踪
├── .gitignore
├── docs/
│   ├── 00_wsl2_env_setup.md          # WSL2 + CUDA 12.6 环境搭建与验证
│   ├── 01_roadmap.md                 # 6 阶段学习路径与知识点清单
│   └── 02_mini_faiss_design.md       # Mini-FAISS 实战项目演进设计
├── stages/
│   ├── stage0_hello_cuda/            # 阶段 0：工具链验证、设备属性查询、vector_add
│   ├── stage1_baseline_and_naive/    # 阶段 1：V0 CPU Baseline + V1 CUDA 朴素 L2/点积计算
│   ├── stage2_memory_and_gemm/       # 阶段 2：V2 合并访存(SoA) + V3 Shared Memory Tiled GEMM
│   ├── stage3_reduction_and_topk/    # 阶段 3：V4 Warp Shuffle 原语 + 片上 Top-K 归约
│   ├── stage4_streams_and_profiling/ # 阶段 4：V5 Pinned Memory + Multi-Stream 异步流水线 + nsys/ncu
│   └── stage5_cublas_and_python/     # 阶段 5：V6 cuBLAS + FP16/Tensor Core + pybind11 + FastAPI 服务
└── benchmarks/
    └── README.md                     # 各版本 Benchmark 成绩单
```

## 4. 学习进度 Checklist

- [x] **阶段 0**：完成 WSL2 下 `g++`、`cmake`、`cuda-toolkit-12-6`（conda `cuda`）安装，跑通 `device_query`、`vector_add` 与 3 项硬件参数实验
- [x] **阶段 1**：完成 Mini-FAISS **V0 (CPU Baseline)** 与 **V1 (CUDA 朴素版)**，通过精度校验并完成常驻显存/L1 甜点实测
- [x] **阶段 2**：完成 **V2 (SoA 合并访存 `373.5 GB/s`)**、**V3 (Tiled GEMM `1.25 TFLOPS`)** 及 L2 / Warp Div / Bank Conflict 3 项硬件微实验
- [ ] **阶段 3**：完成 **V4 (Warp Shuffle + 片上 Top-K)**，消除大数组 D2H 拷贝瓶颈
- [ ] **阶段 4**：完成 **V5 (Pinned Memory + Multi-Stream 流水线)**，用 `nsys`/`ncu` 输出分析报告
- [ ] **阶段 5**：完成 **V6 (cuBLAS 对比 + FP16 Tensor Core + pybind11 封装)**，完成端到端服务压测
