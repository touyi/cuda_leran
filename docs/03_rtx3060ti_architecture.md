# RTX 3060 Ti (Ampere `sm_86`) 芯片底层架构与 CUDA 映射速查

本文基于本机 `device_query` 实测参数（`sm_86`, 38 SMs, 8 GB GDDR6, 448.1 GB/s）绘制，用于在后续 Stage 2~5 调优时随时对照硬件天花板。


![RTX 3060 Ti (Ampere sm_86) Architecture](rtx3060ti_architecture.jpg)

## 1. 整卡到单 SM 的物理层次架构

```mermaid
flowchart TD
    subgraph HOST["Host (CPU + 系统主存 DDR)"]
        CPU["CPU (16 核 OpenMP, 内存带宽 ~23 GB/s)"]
    end

    CPU <-->|"PCIe 总线 (实测分页 ~7.8 GB/s / Pinned ~15-25 GB/s)"| GPU

    subgraph GPU["NVIDIA GeForce RTX 3060 Ti (Ampere sm_86)"]
        GIG["GigaThread Engine (全卡 Block 调度器)"]

        subgraph SMS["38 个独立 SM (流多处理器)"]
            SM0["SM #0 (详解见下图)"]
            SM1["SM #1"]
            SMN["... SM #37 (共 38 个 SM = 4,864 CUDA Cores)"]
        end

        L2["L2 Cache: 3.00 MB (全卡 38 个 SM 共享, 带宽 ~1000+ GB/s)"]
        GMEM["Global Memory: 8.00 GB GDDR6 (256-bit, 理论峰值 448.1 GB/s, 延迟 ~300-450 cycles)"]

        GIG --> SM0
        GIG --> SM1
        GIG --> SMN
        SM0 <--> L2
        SM1 <--> L2
        SMN <--> L2
        L2 <--> GMEM
    end
```

## 2. 单个 SM (`sm_86`) 内部解剖图

每个 SM 物理上由 **4 个完全独立的处理子分区（Sub-partition / SMSP）** 和 **1 块共享的 128 KB 片上 SRAM** 组成：

```mermaid
flowchart TD
    subgraph SM["单个 SM (Max 16 Blocks / Max 1536 Threads = 48 Warps / 65,536 Regs)"]
        subgraph P0["Sub-partition 0 (最多驻留 12 Warps)"]
            WS0["1x Warp Scheduler (每拍发射 1 个就绪 Warp)"]
            RF0["16,384 x 32-bit 寄存器 (64 KB, 零切换开销)"]
            CORE0["32x FP32 CUDA Cores (16 纯FP32 + 16 FP32/INT32)"]
            TC0["1x 第3代 Tensor Core (FP16/BF16/TF32)"]
            WS0 --> CORE0
            WS0 --> TC0
            RF0 --- CORE0
        end

        subgraph P1["Sub-partition 1 (12 Warps)"]
            WS1["1x Warp Scheduler + 16K Regs + 32 FP32 Cores + 1 Tensor Core"]
        end

        subgraph P2["Sub-partition 2 (12 Warps)"]
            WS2["1x Warp Scheduler + 16K Regs + 32 FP32 Cores + 1 Tensor Core"]
        end

        subgraph P3["Sub-partition 3 (12 Warps)"]
            WS3["1x Warp Scheduler + 16K Regs + 32 FP32 Cores + 1 Tensor Core"]
        end

        SRAM["128 KB 统一片上高速 SRAM (延迟 ~20-30 cycles)<br/>动态切分 = Shared Memory (0~100 KB, 单Block默认48KB) + L1 Cache (余下全归L1)"]

        P0 <--> SRAM
        P1 <--> SRAM
        P2 <--> SRAM
        P3 <--> SRAM
    end
```

## 3. 软件逻辑概念 ↔ 物理硬件一一对应

```mermaid
flowchart LR
    A["Grid (1次 Kernel 启动)"] -->|"派发给整卡"| H1["38 个 SM"]
    B["Block (单次 ≤ 1024 线程)"] -->|"死绑不拆散 (每SM最多16个)"| H2["单个 SM + 隔离的 Shared Memory"]
    C["Warp (固定 32 连续线程)"] -->|"硬件最小发射/访存单元"| H3["1 个 Warp Scheduler (128B 合并访存)"]
    D["Thread (单个逻辑线程)"] -->|"私有寄存器 + ALU 通道"| H4["Register File + 1 个 CUDA Core"]
```

## 4. 关键算术验算（调优随手查）

| 指标 | 计算公式 | RTX 3060 Ti (`sm_86`) 实测值 |
| :--- | :--- | :--- |
| 全卡 CUDA Cores | `38 SM × 4 分区 × 32 FP32 Core` | **4,864 Cores** |
| 全卡 Tensor Cores | `38 SM × 4 分区 × 1 Tensor Core` | **152 Tensor Cores** |
| 单 SM 最大线程数 | `4 分区 × 12 Warps × 32 线程` | **1,536 Threads (48 Warps)** |
| 全卡同时活跃线程上限 | `38 SM × 1,536 Threads` | **58,368 Threads** |
| `block=256` 全卡单波容量 | `38 SM × (1536 / 256)` | **228 Blocks**（实测 `228 → 229` 尾部效应 +6.9%） |
| 单 SM 寄存器总量 | `4 分区 × 16,384 × 4 B` | **65,536 Regs (256 KB)** |
| 单 SM 片上 SRAM 池 | `Shared Memory + L1 Cache` | **128 KB**（无 Shared Mem 时 L1 独享 128 KB） |
| FP32 理论峰值算力 | `4864 × 2 (FMA) × 1.665 GHz` | **~16.2 TFLOPS** |
| 显存理论峰值带宽 | `memClock × 2 × (256 / 8)` | **448.1 GB/s**（Stage 0 实测跑出 419.6 GB/s = 93.6%） |
