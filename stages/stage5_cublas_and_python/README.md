# Stage 5: cuBLAS + FP16 Tensor Core + Python 绑定与服务化 (V6)

## 学习目标
- 接入官方 `cuBLAS`（`cublasSgemm` / `cublasGemmEx`）对比自研 Tiled GEMM 性能。
- 在 RTX 3060 Ti (`sm_86`) 上体验 FP16 半精度与 Tensor Core 加速。
- 使用 `pybind11` 将 C++/CUDA 算子暴露为 Python 扩展模块，构建端到端向量检索微服务。

## 待完成代码
1. `v6_cublas_fp16.cu`：cuBLAS FP32 与 FP16 Tensor Core 版本实现（建立算力天花板标杆）。
2. `v3_5_gemm_opt.cu`（进阶专项）：在 V3 基础上依次实现 **2D 寄存器分块（Thread Coarsening）→ `float4` 向量化搬砖 → Double Buffering 双缓冲**，配合 `ncu` 逐级追赶 cuBLAS FP32。
3. `bindings.cpp`：通过 `pybind11` 实现 NumPy 数组零拷贝交互，编译生成 `mini_faiss` 模块。
4. `server.py` & `bench_client.py`：基于 FastAPI 的简版检索服务与并发压测脚本（对比 NumPy / PyTorch / Mini-FAISS）。

## 验收标准
- [ ] Python 中成功 `import mini_faiss` 并调用 GPU 完成百万向量检索
- [ ] 完成 `V3.5` 三级优化（寄存器分块 + `float4` + 双缓冲），用 `ncu` 记录每步相对 V3 与 cuBLAS 的 TFLOPS 变化
- [ ] FP16 版本 Recall@10 ≥ 99.5%，记录与 FP32/手写 GEMM 的性能差距
- [ ] 补全 `benchmarks/README.md` 最终成绩单
## 硬件参数验证实验
- [ ] **实验（`Compute Capability 8.6` Tensor Core）**：在同一规模矩阵乘下，对比 FP32 CUDA Core 与 FP16 Tensor Core 的实际 TFLOPS，验证 `sm_86` 半精度算力翻倍特性。
