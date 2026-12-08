# CUDA-GEMM-Optimization

基于 NVIDIA Blackwell GPU 的 CUDA GEMM 深度优化项目。

从 GPU 硬件特性实验与 Roofline 性能建模出发，
逐步完成 FP32 GEMM 和 Tensor Core HGEMM 高性能实现，
深入研究数据复用、访存效率、异步流水线、
指令调度及硬件资源限制对矩阵乘法性能的影响。

累计完成 17 个 GEMM 实验版本。
FP32 GEMM 相比初始版本加速 10.38 倍，
HGEMM 最高达到 95.937 TFLOPS，
部分矩阵规模下性能超过 cuBLAS。

## 1. 实验环境

| 项目 | 配置 |
|---|---|
| GPU | NVIDIA GeForce RTX 5070 Ti |
| GPU 架构 | Blackwell（SM120） |
| SM 数量 | 70 |
| L2 Cache | 48 MiB |
| CUDA Toolkit | 13.0 |
| Nsight Compute | 2025.2.0 |
| 编程语言 | CUDA C++、C++17、Python |
| 性能基准 | NVIDIA cuBLAS |

## 2. 实验体系

| 任务 | 实验内容 | 核心目标 |
|---|---|---|
| [TASK0](operators/gemm/task0/) | GPU 理论性能分析 | 建立硬件性能基准 |
| [TASK1](operators/gemm/task1/) | GPU 硬件延迟实验 | 分析硬件访问延迟 |
| [TASK2](operators/gemm/task2/) | FP32 FMA 延迟与吞吐率 | 研究指令级并行与计算吞吐 |
| [TASK3](operators/gemm/task3/) | Roofline 性能建模 | 分析算术强度与分块参数 |
| [TASK4](operators/gemm/task4/) | FP32 GEMM 深度优化 | 提高 CUDA Core 计算效率 |
| [TASK5](operators/gemm/task5/) | Tensor Core HGEMM 深度优化 | 提高 Tensor Core 计算效率 |

## 3. FP32 GEMM 优化

采用 FP32 输入、FP32 累加及 FP32 输出，
通过共享内存分块、寄存器分块和异步流水线，
逐步提升 CUDA Core 矩阵乘法性能。

测试规模：M=N=K=4096。

| 版本 | 核心优化 | TFLOPS | 相对 cuBLAS | 加速比 |
|---|---|---:|---:|---:|
| V0 | Naive GEMM | 2.503 | 7.39% | 1.00× |
| V1 | Shared Memory Tiling | 2.436 | 7.14% | 0.97× |
| V2 | Register Blocking | 24.323 | 74.44% | 9.72× |
| V3 | cp.async Double Buffering | 25.974 | 79.65% | 10.38× |

详细实现与实验分析见
[TASK4 — FP32 GEMM](operators/gemm/task4/README.md)。

## 4. Tensor Core HGEMM 优化

采用 FP16 输入、FP32 累加及 FP32 输出。

从 WMMA 基础实现出发，
逐步深入 PTX 矩阵计算指令、共享内存布局、
异步数据搬运、寄存器流水线及模板化参数调优。

### 优化路线

测试规模：M=N=K=4096。

| 版本 | 核心优化 | TFLOPS | 相对 cuBLAS |
|---|---|---:|---:|
| V0 | WMMA 基础实现 | 56.594 | 57.69% |
| V1 | mma.sync 显式矩阵乘加 | 55.010 | 56.13% |
| V2 | ldmatrix 矩阵加载 | 56.525 | 57.63% |
| V3 | 增大分块与异步双缓冲 | 76.099 | 77.26% |
| V4 | 共享内存三缓冲 | 75.251 | 76.84% |
| V5 | Shared Memory XOR Swizzle | 91.833 | 93.76% |
| V6 | A 矩阵 Swizzle 优化 | 93.283 | 95.23% |
| V7-A | 双缓冲单同步 | 93.306 | 95.34% |
| V7-B | 三缓冲单同步 | 92.545 | 94.47% |
| V8-A | B 矩阵加载指令合并 | 93.867 | 96.13% |
| V8-B | B 寄存器双缓冲 | 94.269 | 96.51% |
| V9 | float2 向量化写回 | 95.551 | 97.60% |
| V10 | 模板化与分块参数调优 | 95.161 | 97.47% |

### 性能演进

![HGEMM Optimization Ladder](operators/gemm/task5/figures/hgemm_ladder.png)

经过 13 个实验版本的迭代，
4096³ 矩阵计算吞吐率由 56.594 TFLOPS
提升至 95.551 TFLOPS，性能提升 68.83%。

### 分块参数调优

固定 Warp Tile 为 64×32，
对六种 Block Tile 配置进行参数搜索。

| Config | BM×BN×BK |
|---|---|
| 0 | 128×128×32 |
| 1 | 128×256×32 |
| 2 | 256×128×32 |
| 3 | 128×64×64 |
| 4 | 64×128×64 |
| 5 | 128×128×64 |

完成 30 组参数搜索及 24 组稳定性复测。

Config 0 适用于中、大规模方阵。
1024³ 场景下，Config 4 三轮复测中位数达到
71.659 TFLOPS，相比 Config 0 提升 6.89%。

详细实现、参数搜索及实验分析见
[TASK5 — Tensor Core HGEMM](operators/gemm/task5/README.md)。

## 5. 综合性能成果

| 算子 | 矩阵规模 M×N×K | 吞吐率 | 相对 cuBLAS |
|---|---|---:|---:|
| FP32 GEMM | 4096³ | 25.974 TFLOPS | 79.65% |
| FP32 GEMM | 8192³ | 26.152 TFLOPS | 78.79% |
| HGEMM | 4096³ | 95.551 TFLOPS | 97.60% |
| HGEMM | 8192³ | 95.937 TFLOPS | 102.74% |
| HGEMM | 1024×2048×512 | 70.977 TFLOPS | 107.35% |

FP32 GEMM 采用 V3 实验结果，
HGEMM 采用 V9 正式对照实验结果。

Benchmark 使用 CUDA Event 计时，
预热 10 次、重复测试 20 次、执行 3 轮并取中位数。
测试期间不主动清理 L2 Cache。

## 6. 核心优化与技术结论

| 优化方向 | 技术实现与实验成果 |
|---|---|
| 数据复用 | Block、Warp、Thread 多级分块与寄存器外积计算 |
| 向量化访存 | float4、128-bit 异步复制及 float2 写回 |
| Tensor Core | 从 WMMA 深入 mma.sync 与 ldmatrix PTX 指令 |
| 异步流水线 | cp.async 双缓冲，实现数据搬运与计算重叠 |
| 共享内存布局 | XOR Swizzle 优化 Bank Conflict，性能提升 21.32% |
| 同步优化 | 每个 K 阶段的 Block 同步次数由 2 次减至 1 次 |
| 指令优化 | 每 Warp 每阶段 ldmatrix 指令由 16 条减至 12 条 |
| 寄存器优化 | B 寄存器双缓冲，寄存器数量由 126 降至 123 |
| 写回优化 | 静态 SASS 写回指令数量由 64 条减至 32 条 |
| 参数调优 | 综合分块大小、共享内存、寄存器压力与任务并行度 |

实验表明，GEMM 性能优化需要综合平衡
数据复用率、访存带宽、指令级并行度、
流水线效率及 SM 硬件资源利用率。

增大分块、增加缓冲级数或提高理论占用率
并不一定能够提升实际性能。
优化策略应通过硬件特性分析、
资源占用分析及同环境对照实验进行验证。
