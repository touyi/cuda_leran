# Stage 0: Hello CUDA & 环境闭环

## 学习目标
- 完成 WSL2 下 `g++`、`cmake`、`cuda-toolkit-12-6` 的安装与验证（见 `docs/00_wsl2_env_setup.md`）。
- 理解 Host/Device 分离编译、`CUDA_CHECK` 错误处理宏与 `cudaEvent_t` 计时。

## 待完成代码
1. `device_query.cu`：打印 RTX 3060 Ti (`sm_86`) 硬件属性（SM 数、Shared Memory、Warp 大小、显存带宽）。
2. `vector_add.cu`：实现百万级 float 数组相加，对比 CPU 耗时与精度。
3. `CMakeLists.txt`：配置 C++17 + CUDA 17 + `CMAKE_CUDA_ARCHITECTURES=86`。

## 验收标准
- [ ] `nvcc --version`、`nsys --version`、`ncu --version` 均正常
- [ ] `device_query` 正确识别 RTX 3060 Ti (SM = 38, Compute Capability = 8.6)
- [ ] `vector_add` 精度误差 `< 1e-6`，分别输出纯 Kernel 耗时与含拷贝端到端耗时
## 硬件参数验证实验（动手加深理解）
- [ ] **实验 A（`Max Threads / Block = 1024`）**：把 `vector_add` 的 `BLOCK_SIZE` 故意改成 `2048`，确认 `CUDA_CHECK_LAST_ERROR()` 能抓到启动失败错误。
- [ ] **实验 B（`Warp Size = 32` & `Max Threads / SM = 1536`）**：对比 `BLOCK_SIZE = 32, 33, 128, 256, 512, 1024` 的纯 Kernel 耗时与有效带宽（对标 `448.1 GB/s`）。
- [ ] **实验 C（`SM Count = 38` 波次调度）**：用固定 `gridDim = 1, 19, 38, 39, 380`（配合循环）测速，观察 `38 → 39` 的尾部效应（Tail Effect）。
