# 阶段 0 前置：WSL2 (Ubuntu 22.04) CUDA 环境搭建指南

本指南针对当前环境定制：
- **OS**：Ubuntu 22.04.5 LTS (WSL2)
- **GPU**：NVIDIA GeForce RTX 3060 Ti (8GB, `sm_86`)
- **Windows 宿主机驱动**：560.94（支持最高 CUDA 12.6）

> **核心避坑原则**：在 WSL2 中，GPU 驱动由 Windows 宿主机直接透传（`/usr/lib/wsl/lib`）。**绝对不要**在 WSL2 里安装 `cuda`、`cuda-drivers` 或 `nvidia-driver-*` 元包，否则会覆盖 WSL2 驱动并导致 GPU 不可用。**只安装 `cuda-toolkit-12-6`**！

---

## 1. 验证宿主机驱动透传

在 WSL 终端执行：

```bash
nvidia-smi
```

确认能看到 `NVIDIA GeForce RTX 3060 Ti` 且右上角显示 `CUDA Version: 12.6`。

## 2. 安装基础 C++ 构建工具链

当前 WSL 尚未安装 `g++` 和 `cmake`，先安装基础编译工具：

```bash
sudo apt update
sudo apt install -y build-essential cmake ninja-build gdb pkg-config python3-pip python3-venv
```

验证版本：

```bash
g++ --version
cmake --version
```

## 3. 安装 CUDA Toolkit 12.6 (WSL-Ubuntu 专属源)

严格按照 NVIDIA 官方 WSL-Ubuntu 仓库步骤安装：

```bash
wget https://developer.download.nvidia.com/compute/cuda/repos/wsl-ubuntu/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
rm cuda-keyring_1.1-1_all.deb

sudo apt update
# 注意：只装 cuda-toolkit-12-6，不要装 cuda！
sudo apt install -y cuda-toolkit-12-6
```

## 4. 配置环境变量

将 CUDA 路径追加到 `~/.bashrc`：

```bash
cat << 'EOF' >> ~/.bashrc

# CUDA Toolkit 12.6
export CUDA_HOME=/usr/local/cuda-12.6
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}
EOF

source ~/.bashrc
```

## 5. 验证工具链与性能剖析工具

```bash
nvcc --version
nsys --version
ncu --version
```

预期输出：
- `nvcc` 版本为 `release 12.6`
- `nsys`（Nsight Systems）与 `ncu`（Nsight Compute）均可正常打印版本。

> **关于 WSL2 使用 `ncu` 的权限说明**：
> 使用 `ncu` 采集硬件性能计数器时，如果遇到 `ERR_NVGPUCTRPERM` 权限错误，需要在 **Windows 宿主机的 NVIDIA 控制面板** 中开启：
> `Desktop` → `Developer` → `Manage GPU Performance Counters` → 选择 `Allow access to the GPU performance counters to all users`。

## 6. CMake 针对 RTX 3060 Ti 的推荐配置

后续所有阶段的 `CMakeLists.txt` 统一指定 Ampere 架构 `86`（避免编译无关架构拖慢速度）：

```cmake
cmake_minimum_required(VERSION 3.22)
project(cuda_learn LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_ARCHITECTURES 86) # RTX 3060 Ti (Ampere sm_86)
```
