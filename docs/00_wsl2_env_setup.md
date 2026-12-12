# 阶段 0 前置：WSL2 (Ubuntu 22.04) CUDA 环境搭建指南

本指南针对当前环境定制：
- **OS**：Ubuntu 22.04.5 LTS (WSL2)
- **GPU**：NVIDIA GeForce RTX 3060 Ti (8GB, `sm_86`)
- **Windows 宿主机驱动**：560.94（支持最高 CUDA 12.6）

> **核心避坑原则**：在 WSL2 中，GPU 驱动由 Windows 宿主机直接透传（`/usr/lib/wsl/lib`）。**绝对不要**在 WSL2 里安装 `cuda`、`cuda-drivers` 或 `nvidia-driver-*` 驱动包，否则会覆盖 WSL2 驱动并导致 GPU 不可用。

---

## 方式一（当前已采用，推荐）：Conda 独立 `cuda` 环境

使用 Miniconda 创建完全隔离的 `cuda` 环境，**无需 `sudo` 权限**，不污染系统路径，且自带 C++/CUDA/Python 全套工具链。

### 1. 创建环境并安装工具链

> **版本避坑**：CUDA 12.6 最高支持 GCC/G++ 13（不支持 GCC 14），因此显式锁定 `gcc_linux-64=13` 与 `gxx_linux-64=13`。

```bash
conda create -y -n cuda --override-channels -c nvidia -c conda-forge \
  python=3.11 \
  cuda-toolkit=12.6.3 \
  gcc_linux-64=13 \
  gxx_linux-64=13 \
  cmake \
  ninja \
  make \
  pkg-config \
  gdb \
  numpy \
  pybind11 \
  pytest

# 补充安装命令行版 Nsight Systems (nsys)
conda install -y -n cuda --override-channels -c conda-forge nsight-systems-cli
```

### 2. 环境内便捷配置（已完成）

在 `cuda` 环境内做了两项小优化（仅影响该环境）：
- 在 `$CONDA_PREFIX/bin` 下为 `gcc`/`g++`/`cc`/`c++` 创建软链接指向 conda 的 GCC 13；
- 在 `$CONDA_PREFIX/etc/conda/activate.d/cuda_learn_env.sh` 中自动导出 `CUDA_HOME=$CONDA_PREFIX`（退出环境时自动还原）。

### 3. 每次开发前激活环境并验证

```bash
conda activate cuda

nvidia-smi
nvcc --version       # release 12.6, V12.6.85
g++ --version        # 13.4.0
cmake --version      # 4.5.1
nsys --version       # Nsight Systems CLI
ncu --version        # Nsight Compute CLI
```

---

## 方式二（备选）：系统级 `apt` 安装

如果未来需要在系统全局使用 CUDA（需 `sudo` 权限）：

```bash
sudo apt update
sudo apt install -y build-essential cmake ninja-build gdb pkg-config python3-pip python3-venv

wget https://developer.download.nvidia.com/compute/cuda/repos/wsl-ubuntu/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
rm cuda-keyring_1.1-1_all.deb

sudo apt update
# 注意：只装 cuda-toolkit-12-6，不要装 cuda！
sudo apt install -y cuda-toolkit-12-6
```

---

## 附：WSL2 使用 `ncu` 的权限说明

使用 `ncu`（Nsight Compute）采集硬件性能计数器时，如果遇到 `ERR_NVGPUCTRPERM` 权限错误，需要在 **Windows 宿主机的 NVIDIA 控制面板** 中开启：
`Desktop` → `Developer` → `Manage GPU Performance Counters` → 选择 `Allow access to the GPU performance counters to all users`。

## CMake 针对 RTX 3060 Ti 的推荐配置

后续所有阶段的 `CMakeLists.txt` 统一指定 Ampere 架构 `86`：

```cmake
cmake_minimum_required(VERSION 3.22)
project(cuda_learn LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_ARCHITECTURES 86) # RTX 3060 Ti (Ampere sm_86)
```
