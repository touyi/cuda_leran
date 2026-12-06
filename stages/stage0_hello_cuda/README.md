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
