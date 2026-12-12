# Stage 4: 多流异步流水线 (V5) & Nsight 性能剖析

## 学习目标
- 掌握 Pinned Memory（锁页内存）与 `cudaMemcpyAsync`。
- 使用多 CUDA Stream 实现 H2D / Kernel / D2H 重叠执行（Overlap）。
- 熟练使用 `nsys` 看系统时间线、使用 `ncu` 分析 Roofline / Occupancy / Warp Stall。

## 待完成代码
1. `v5_multi_stream.cu`：将连续到达的 Batch 请求拆分到多个 Stream 中流水线执行。
2. `profile_notes.md`：记录 `nsys` 与 `ncu` 对 V3/V4/V5 的剖析结论与优化前后对比。

## 验收标准
- [ ] `nsys` 时间线清晰展示 H2D、Kernel、D2H 跨流重叠
- [ ] 产出至少 1 份基于 `ncu` 硬件指标的瓶颈诊断记录
- [ ] 更新 `benchmarks/README.md`
## 硬件参数验证实验
- [ ] **实验（`Max Threads / SM = 1536` & `Regs / Block = 65536`）**：编译时加 `-Xptxas -v` 查看每线程寄存器占用；通过增大局部数组或设置 `-maxrregcount=32` 触发 Register Spilling，并用 `ncu` 对比 Occupancy 与 Local Memory 流量变化。
