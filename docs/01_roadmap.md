# CUDA 编程 6 阶段细化学习路径（C++/Python 服务端背景定制）

本学习路径以 **4~6 周** 为周期设计，每周围绕 **Mini-FAISS 向量检索引擎** 推进 1 个核心里程碑。每个阶段都遵循固定闭环：
**概念理解（类比服务端） → 编写独立微实验 → 迭代 Mini-FAISS → CPU 精度校验 → Benchmark/Profiling 记录数据**。

---

## 服务端开发 → CUDA 核心思维映射

| 服务端工程直觉 | CUDA 编程世界 | 为什么重要 |
| :--- | :--- | :--- |
| RPC 序列化 + 网络传输 | `cudaMemcpy` (Host ↔ Device) | PCIe 带宽 (~16~32 GB/s) 远低于 3060 Ti 显存带宽 (448 GB/s) |
| DB → Redis → 局部变量 | Global → Shared → Register | 算术指令极快，90% 的初学程序都是 **Memory-Bound（访存受限）** |
| 协程 / 线程池 / 集群 | Thread / Block / Grid | GPU 通过海量线程上下文零开销切换来掩盖访存延迟 |
| 锁 / Barrier | `__syncthreads()` / `__syncwarp()` | Block 内可同步；跨 Block 一般通过拆分 Kernel 同步 |
| 异步非阻塞 IO / Pipeline | CUDA Stream + Pinned Memory | 实现 H2D 拷贝、Kernel 执行、D2H 拷贝三路并行重叠 |
| `perf` / `pprof` | `nsys` (系统级) / `ncu` (Kernel 级) | 先看 Timeline 找空泡，再看 Roofline 找算力/带宽瓶颈 |

---

## 阶段 0：环境搭建与最小闭环（第 1~2 天）

**目标**：打通 WSL2 下 CMake + `nvcc` + C++17 编译调试闭环，建立“GPU 异步执行 + 显式错误检查”的工程习惯。

- **核心知识点**：
  - `nvcc` 编译流程（Host 代码与 Device 代码分离编译，PTX 与 SASS/cubin 概念）
  - `__global__`、`__device__`、`__host__` 函数修饰符
  - 错误检查宏 `CUDA_CHECK(call)` 与 `cudaGetLastError()`（Kernel 启动是异步的，不会直接抛异常）
  - 查询 GPU 硬件属性（`cudaGetDeviceProperties`）
- **代码任务**（`stages/stage0_hello_cuda/`）：
  1. 编写 `device_query.cu`，打印 RTX 3060 Ti 的 SM 数量、Shared Memory 大小、最大线程数、Warp 大小、显存带宽。
  2. 编写 `vector_add.cu`，使用 `std::vector` 准备数据，对比 CPU 与 GPU 结果，用 `cudaEvent_t` 精确测量 Kernel 耗时。
- **验收标准**：CMake 一键编译运行通过，能区分“端到端含拷贝耗时”与“纯 Kernel 耗时”。

---

## 阶段 1：CUDA 编程模型与内存基础（第 1 周）

**目标**：熟练掌握线程坐标映射、显存生命周期管理（利用 C++ RAII 封装 `DeviceBuffer<T>`），跑通 Mini-FAISS 首个 GPU 版本。

- **核心知识点**：
  - 1D / 2D 线程索引计算：`threadIdx`、`blockIdx`、`blockDim`、`gridDim`
  - **Grid-Stride Loop**（网格跨步循环）：写出不依赖固定数据规模的健壮 Kernel
  - C++ RAII 封装 CUDA 显存与 Event，避免裸 `cudaMalloc`/`cudaFree` 泄漏
  - Python (`numpy`) 生成统一二进制测试向量文件，供 C++/CUDA 加载与精度校验
- **代码任务**（`stages/stage1_baseline_and_naive/`）：
  1. **V0 (CPU Baseline)**：单线程 + OpenMP 多线程计算 100 万 × 128 维向量的 L2 距离 / 余弦相似度并取 Top-K。
  2. **V1 (CUDA Naive)**：1 个线程负责计算 1 条底库向量与单条 Query 的距离，结果拷回 Host 后用 `std::partial_sort` 取 Top-K。
- **验收标准**：V1 与 V0 的 Top-K 结果完全一致，浮点最大误差 `< 1e-4`，记录 V0 vs V1 加速比到 `benchmarks/README.md`。

---

## 阶段 2：GPU 硬件架构与内存优化（第 2 周）

**目标**：吃透 CUDA 性能优化最核心的两大抓手——**全局内存合并访问（Memory Coalescing）** 与 **共享内存分块（Shared Memory Tiling）**。

- **核心知识点**：
  - SM 调度与 **Warp（32 线程 SIMT 锁步执行）**、**分支发散（Warp Divergence）** 的代价
  - **合并访存（Coalesced Memory Access）**：同一 Warp 内相邻线程访问相邻 128B 缓存行，对比 AoS（行优先）与 SoA（列优先/转置）的带宽差异
  - **Shared Memory（片上高速缓存）**、静态/动态共享内存声明、`__syncthreads()`
  - **Bank Conflict（存储体冲突）**：32 个 Bank 的映射规则与 Padding 消除技巧
  - 向量化访存：`float4`（单指令 128-bit 读取）
- **代码任务**（`stages/stage2_memory_and_gemm/`）：
  1. **V2 (Coalesced Layout)**：将底库向量布局从 `N × D`（行优先）转为 `D × N`（列优先），或使用 `float4` 向量化读取，对比 V1 的有效显存带宽（GB/s）。
  2. **V3 (Batch Query + Shared Memory Tiled GEMM)**：将单条 Query 升级为 **Batch Query**（如一次查 64/128 条），将相似度计算转化为矩阵乘法 $S = Q \cdot D^T$，手写分块矩阵乘（Tiled GEMM），消除 Bank Conflict。
- **验收标准**：V2 有效显存带宽显著逼近 RTX 3060 Ti 理论峰值（448 GB/s 的 70%+）；V3 相比朴素矩阵乘有数倍以上算力提升。

---

## 阶段 3：并行算法原语与片上归约（第 3 周）

**目标**：掌握 GPU 上的经典并行算法模式（Reduction / Top-K），把“排序筛选”也留在 GPU 上完成，大幅削减 PCIe 回传数据量。

- **核心知识点**：
  - 树形并行归约（Parallel Reduction）的演进：交错寻址 → 连续寻址 → 消除空闲线程 → 展开最后一个 Warp
  - **Warp Shuffle 原语**（`__shfl_down_sync`、`__shfl_xor_sync`）：寄存器间直接通信，比 Shared Memory 更快且无需 `__syncthreads()`
  - 原子操作（`atomicAdd` / `atomicMax`）的性能开销与 Block 内局部聚合策略
  - 了解 Thrust / CUB 官方原语库的使用方式（工程中不重复造轮子）
- **代码任务**（`stages/stage3_reduction_and_topk/`）：
  1. 微实验：手写并 Benchmark 4 个版本的并行求和（Naive → Shared Mem → Warp Shuffle → `float4` 向量化）。
  2. **V4 (On-GPU Top-K)**：针对每个 Query 的 100 万个相似度分数，在 GPU 上分两阶段（Block 内局部 Top-K + 最终归并 Top-K，结合 Warp 原语）直接筛选出前 K 个 `(score, index)`，只将 K 条结果拷回 Host。
- **验收标准**：D2H 拷贝量从 MB 级降至 KB 级，端到端延迟大幅下降，与 CPU Top-K 100% 对齐。

---

## 阶段 4：并发流水线与深度性能剖析（第 4 周）

**目标**：掌握服务端最关心的“高吞吐并发调度”和“科学的性能调优方法论”，能够独立使用 `nsys` 与 `ncu` 定位瓶颈。

- **核心知识点**：
  - **Pinned Memory（锁页内存）** (`cudaMallocHost` / `cudaHostAlloc`) 与 Pageable Memory 的 DMA 拷贝差异
  - **CUDA Stream（流）** 与默认流隐式同步陷阱
  - **Compute & Copy Overlap**：将大 Batch 切片，使用多 Stream 实现 H2D / Kernel / D2H 流水线重叠
  - **Nsight Systems (`nsys`)**：分析 CPU 侧发射开销、同步气泡、流并发度
  - **Nsight Compute (`ncu`)**：读懂 Roofline 模型（Compute-Bound vs Memory-Bound）、Occupancy（占用率）、Warp Stall Reasons（停顿原因）
- **代码任务**（`stages/stage4_streams_and_profiling/`）：
  1. **V5 (Multi-Stream Pipeline)**：为连续到达的 Query Batch 实现双缓冲 / 多 Stream 异步流水线。
  2. 使用 `nsys profile` 导出时间线，验证多 Stream 真正重叠；使用 `ncu` 剖析 V3/V4 核心 Kernel，写出优化前后的指标对比笔记。
- **验收标准**：在 `nsys` 时间线上肉眼可见 H2D / Kernel / D2H 重叠；产出至少 1 份基于 `ncu` 数据的瓶颈分析与优化记录。

---

## 阶段 5：工业级生态集成与服务化（第 5~6 周）

**目标**：打通“手写 Kernel → 官方库/Tensor Core → Python 封装 → 服务端压测”的完整工业链路。

- **核心知识点**：
  - **cuBLAS**（`cublasSgemm` / `cublasGemmEx`）：对比自己手写的 Tiled GEMM 与官方极限性能的差距
  - **工业级手写 GEMM 三板斧（`V3.5` 专项）**：**2D 寄存器分块（Register Tiling / Thread Coarsening，1 线程算 `4×4`/`8×8` 输出格子）**、**`float4` 向量化搬砖**与 **Double Buffering（双缓冲预取 / `cp.async`）**，结合 Stage 4 学会的 `ncu` 逐级逼近 `cuBLAS`
  - **FP16 半精度与 Tensor Core**：在 RTX 3060 Ti (`sm_86`) 上体验混合精度计算（FP16 输入、FP32 累加）带来的算力翻倍
  - **pybind11 / nanobind**：将 C++/CUDA 编译成 `.so` 扩展模块，实现 NumPy 零拷贝传入
  - **服务端 GPU 推理架构模式**：Dynamic Batching（动态攒批）+ 独立 GPU Worker 线程，解决多请求并发下的 Context 争抢
- **代码任务**（`stages/stage5_cublas_and_python/`）：
  1. **V6 (cuBLAS + FP16)**：接入 `cuBLAS` 与 FP16 计算，拿到 RTX 3060 Ti 算力天花板。
  2. **V3.5 (手写 GEMM 冲刺 cuBLAS 专项)**：基于 V3 依次叠加 **寄存器分块 → `float4` 向量化搬砖 → Double Buffering 双缓冲**，配合 `ncu` 观察每一步的 Compute Throughput 跃升（目标逼近 `cuBLAS` FP32 算力的 70%~85%+）。
  3. 用 **pybind11** 封装 `mini_faiss` Python 包，写一个简版 **FastAPI** 向量检索服务 + Python 压测脚本，对比纯 NumPy / PyTorch / 自研 CUDA 引擎的 QPS 与 P99 延迟。
- **验收标准**：`import mini_faiss` 在 Python 中可直接调用 GPU 检索，完成端到端 QPS/P99 压测报告。

---

## 硬件参数验证实验对照表（结合 RTX 3060 Ti `device_query`）

每个阶段除了推进 Mini-FAISS，还会穿插 1~2 个 10~30 行即可跑通的**硬件参数微实验**，把抽象参数变成肉眼可见的耗时曲线或报错：

| 硬件参数（RTX 3060 Ti 实测值） | 对应阶段 | 动手验证实验 | 预期观察现象 |
| :--- | :---: | :--- | :--- |
| `Max Threads / Block = 1024` | Stage 0 | 故意将 `BLOCK_SIZE` 设为 `2048` | `CUDA_CHECK_LAST_ERROR()` 捕获 `invalid configuration argument` |
| `SM Count = 38` | Stage 0 | 用 Grid-Stride Loop 固定 `gridDim` 为 `1, 19, 38, 39, 380` 测速 | `38 → 39` 出现 **Wave Quantization（尾部效应）**，多 1 个 Block 耗时近似翻倍 |
| `Peak Memory BW = 448.1 GB/s` | Stage 0 | 计算 `vector_add` 有效带宽并对比 `BLOCK_SIZE = 32..1024` 及非 32 倍数（如 `33`） | 有效带宽逼近 `400+ GB/s`（85%+）；`1024` 因 `1536` 整除问题占用率受限 |
| `Global Memory = 8.00 GB` | Stage 1 | 对比“每次查询拷贝 488MB 底库” vs “底库常驻显存仅拷 Query” | 端到端延迟差出 1~2 个数量级，直观感受 PCIe 瓶颈 |
| `Warp Size = 32` | Stage 2 | 对比行优先跨步读 vs 列优先合并读；对比 Warp 内 `if (tid % 2 == 0)` 分支发散 | 合并访存带宽暴涨数倍；Warp 分支发散导致耗时近似翻倍 |
| `L2 Cache = 3.00 MB` | Stage 2 | 对 `1 MB`（< L2）与 `16 MB`（> L2）数组循环读写测有效带宽 | `1 MB` 命中 L2 带宽可突破 `1000+ GB/s`，`16 MB` 跌回 `~400 GB/s` 显存悬崖 |
| `Shared Mem / Block (48KB) & SM (100KB)` | Stage 2 | 调整 Tiled GEMM 块大小 / 动态共享内存占用，对比 Bank Conflict 加不加 `+1` Padding | 超 50 KB 限制每 SM 仅能驻留 1 个 Block；消除 Bank Conflict 显著提速 |
| `Max Threads / SM (1536)` & `Regs (65536)` | Stage 4 | 用 `--ptxas-options=-v` 看寄存器用量，配合 `--maxrregcount` 触发 Register Spilling 并用 `ncu` 剖析 | 亲眼看到 Theoretical/Achieved Occupancy 变化与 Local Memory Spill 开销 |
| `Compute Capability = 8.6 (sm_86)` | Stage 5 | 对比 cuBLAS FP32 (CUDA Core) vs FP16 (Tensor Core) 矩阵乘 | 实际 TFLOPS 突破 FP32 理论上限，验证 Tensor Core 威力 |

---

## 推荐参考资料（少而精）

1. **官方圣经**：[CUDA Programming Guide (最新)](https://docs.nvidia.com/cuda/cuda-programming-guide/index.html) / [CUDA 12.6 Programming Guide](https://docs.nvidia.com/cuda/archive/12.6.0/cuda-c-programming-guide/index.html) & [CUDA C++ Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html)（随查随用，不要从头背到尾）
2. **矩阵乘优化必读**：Simon Boehm 的经典长文 *How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance*（阶段 2/5 必看）
3. **刷题巩固**：[LeetGPU](https://leetgpu.com/)（类似 LeetCode，专门练 CUDA Kernel）
4. **源码参考**：[NVIDIA/cutlass](https://github.com/NVIDIA/cutlass) & [facebookresearch/faiss](https://github.com/facebookresearch/faiss)（阶段 5 进阶参考）
