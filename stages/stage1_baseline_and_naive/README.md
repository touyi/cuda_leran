# Stage 1: CPU Baseline (V0) & CUDA Naive (V1)

## 学习目标
- 掌握 1D 线程索引映射与 Grid-Stride Loop。
- 用 C++ RAII 封装 `DeviceBuffer<T>` 管理显存生命周期。
- 建立 Python (`numpy`) 生成确定性测试集 + C++ 精度校验的工作流。

## 待完成代码
1. `gen_data.py`：生成 $N=1{,}000{,}000, d=128$ 的归一化测试底库与 Query。
2. `v0_cpu_baseline.cpp`：单线程 + OpenMP 多线程计算内积并取 Top-K。
3. `v1_cuda_naive.cu`：1 线程算 1 条底库向量内积，分数拷回 Host 排序。

## 验收标准
- [ ] V1 与 V0 的相似度最大误差 `< 1e-4`，Recall@10 = 100%
- [ ] 将 V0 与 V1 的耗时与加速比填入 `benchmarks/README.md`
## 硬件参数验证实验
- [ ] **实验（`Global Memory = 8 GB` vs PCIe 瓶颈）**：实测对比“每次查询 H2D 拷贝 488 MB 底库”与“底库常驻显存、单次仅拷 512 B Query”的端到端耗时差距。
