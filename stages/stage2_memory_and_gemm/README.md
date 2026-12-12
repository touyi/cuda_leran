# Stage 2: 合并访存 (V2) & Shared Memory Tiled GEMM (V3)

## 学习目标
- 理解 Warp (32 线程 SIMT)、全局内存合并访问（Coalescing）与 `float4` 向量化读取。
- 掌握 Shared Memory 分块矩阵乘（Tiled GEMM）、`__syncthreads()` 与 Bank Conflict 消除。

## 待完成代码
1. `v2_coalesced.cu`：将底库布局从 `N × D` 转置为 `D × N`（SoA）并尝试 `float4` 访存，实测有效显存带宽。
2. `v3_tiled_gemm.cu`：升级为 Batch Query（$B=64$），手写 Shared Memory Tiled GEMM 计算 $S = Q \cdot D^T$。

## 验收标准
- [ ] V2 有效显存带宽明显超越 V1，向 RTX 3060 Ti 理论峰值 448 GB/s 靠拢
- [ ] V3 相比朴素矩阵乘实现数倍以上加速，且与 CPU/NumPy 矩阵乘误差 `< 1e-4`
- [ ] 更新 `benchmarks/README.md`
## 硬件参数验证实验
- [ ] **实验 A（`L2 Cache = 3.00 MB` 带宽悬崖）**：循环读写 `1 MB`（< 3 MB L2）与 `16 MB`（> 3 MB L2）数组，观察有效带宽从 L2 命中跌落到 Global Memory (`~400 GB/s`) 的突变。
- [ ] **实验 B（`Warp Size = 32` 分支发散）**：写微实验对比 `if (threadIdx.x % 2 == 0)`（Warp 内发散）与 `if ((threadIdx.x / 32) % 2 == 0)`（按 Warp 分支、无发散）的耗时差异。
- [ ] **实验 C（`Shared Mem = 48 KB/Block, 100 KB/SM` & Bank Conflict）**：对比 Shared Memory 矩阵转置/分块加不加 `[TILE][TILE + 1]` Padding 的耗时，以及单 Block 申请不同 Shared Memory 大小对并发度的影响。
