# Stage 3: 并行归约与片上 Top-K (V4)

## 学习目标
- 掌握并行归约（Parallel Reduction）与 Warp Shuffle 指令（`__shfl_down_sync`）。
- 理解原子操作的开销及 Block 内局部聚合技巧。
- 消除将百万级相似度数组全量 D2H 拷回 CPU 的 PCIe 瓶颈。

## 待完成代码
1. `reduce_bench.cu`：微实验，对比 4 个版本的并行求和（Naive → Shared Mem → Warp Shuffle → `float4`）。
2. `v4_gpu_topk.cu`：在 GPU 上分两阶段完成 Top-K 筛选，仅将最终 K 个 `(score, index)` 拷回 Host。

## 验收标准
- [ ] D2H 传输量从 MB 级降至 KB 级，端到端耗时显著下降
- [ ] GPU Top-K 结果与 CPU Baseline 的 Recall@10 = 100%
- [ ] 更新 `benchmarks/README.md`
## 硬件参数验证实验
- [ ] **实验（`Warp Size = 32` 寄存器通信）**：对比纯 Shared Memory 树形归约与 `__shfl_down_sync` Warp 级归约的纯 Kernel 耗时，体会绕过 Shared Memory 与 `__syncthreads()` 的收益。
