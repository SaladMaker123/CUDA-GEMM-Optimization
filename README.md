# CUDA-GEMM-Optimization

基于 NVIDIA Blackwell GPU 的 CUDA GEMM 深度优化项目。

从 GPU 硬件特性实验与 Roofline 性能建模出发，
逐步完成 FP32 GEMM 和 Tensor Core HGEMM 高性能实现，
深入研究数据复用、访存效率、异步流水线、
指令调度及硬件资源限制对矩阵乘法性能的影响。

累计完成 17 个 GEMM 实验版本。

- FP32 GEMM 相比初始版本加速 10.38 倍。
- HGEMM 热缓存最高吞吐率：93.199 TFLOPS。
- HGEMM 冷缓存最高吞吐率：93.515 TFLOPS。
- 热缓存最高达到 cuBLAS 性能的 99.18%。
- 冷缓存最高达到 cuBLAS 性能的 98.86%。
- HGEMM 完成全版本冷热缓存 Benchmark 与 NCU 分析。

## 1. 实验环境

| 项目 | 配置 |
|---|---|
| GPU | NVIDIA GeForce RTX 5070 Ti |
| 架构 | Blackwell（SM120） |
| SM 数量 | 70 |
| L2 Cache | 48 MiB |
| 理论显存带宽 | 896 GB/s |
| CUDA Toolkit | 13.0 |
| Nsight Compute | 2025.2.0 |
| 编程语言 | CUDA C++、C++17、Python |
| 性能基准 | NVIDIA cuBLAS |

## 2. 实验体系

| 任务 | 实验内容 |
|---|---|
| [TASK0](operators/gemm/task0/) | GPU 理论性能分析 |
| [TASK1](operators/gemm/task1/) | GPU 硬件延迟与带宽实验 |
| [TASK2](operators/gemm/task2/) | FP32 FMA 延迟与吞吐率 |
| [TASK3](operators/gemm/task3/) | Roofline 性能建模 |
| [TASK4](operators/gemm/task4/) | FP32 GEMM 深度优化 |
| [TASK5](operators/gemm/task5/) | Tensor Core HGEMM 深度优化 |

## 3. FP32 GEMM 优化

采用 FP32 输入、FP32 累加及 FP32 输出。

测试规模：4096×4096×4096。

| 版本 | 核心优化 | TFLOPS | 相对 cuBLAS | 加速比 |
|---|---|---:|---:|---:|
| V0 | Naive GEMM | 2.503 | 7.39% | 1.00× |
| V1 | Shared Memory Tiling | 2.436 | 7.14% | 0.97× |
| V2 | Register Blocking | 24.323 | 74.44% | 9.72× |
| V3 | cp.async Double Buffering | 25.974 | 79.65% | 10.38× |

8192³ 矩阵吞吐率达到 26.152 TFLOPS。

详细实验见
[TASK4 — FP32 GEMM](operators/gemm/task4/README.md)。

## 4. Tensor Core HGEMM 优化

采用 FP16 输入、FP32 累加及 FP32 输出。

完成 13 个实验版本、18 种计算配置，
覆盖 5 种矩阵规模及冷热两种缓存模式。

- 180 组 Benchmark 全部通过正确性验证。
- 540 条计时轮次记录。
- 19 组统一 Nsight Compute 性能报告。

### 全版本性能演进

测试规模：4096×4096×4096。

| 版本 | 核心优化 | Warm TFLOPS | Cold TFLOPS |
|---|---|---:|---:|
| V0 | WMMA | 54.480 | 54.604 |
| V1 | mma.sync | 52.456 | 52.552 |
| V2 | ldmatrix | 53.855 | 53.903 |
| V3 | 增大分块与异步双缓冲 | 71.678 | 71.736 |
| V4 | 共享内存三缓冲 | 71.573 | 73.024 |
| V5 | XOR Swizzle | 85.314 | 87.154 |
| V6 | A 矩阵 Swizzle 优化 | 86.978 | 88.886 |
| V7-A | 双缓冲单同步 | 86.973 | 88.828 |
| V7-B | 三缓冲单同步 | 87.207 | 89.004 |
| V8-A | 矩阵加载指令合并 | 88.021 | 88.301 |
| V8-B | 寄存器双缓冲 | 87.769 | 89.598 |
| V9 | float2 向量化写回 | 89.067 | 91.303 |
| V10 | 模板化分块调优 | 90.489 | 90.688 |

V10 采用 Config 0 展示性能演进，
其余参数配置详见 TASK5 实验报告。

### 代表性性能

| 矩阵规模 | 版本 | 模式 | TFLOPS | 相对 cuBLAS |
|---|---|---|---:|---:|
| 1024³ | V10-C3 | Warm | 67.075 | 97.55% |
| 2048³ | V10-C3 | Cold | 80.672 | 92.32% |
| 4096³ | V9 | Cold | 91.303 | 98.03% |
| 8192³ | V9 | Cold | 93.515 | 98.86% |
| 8192³ | V9 | Warm | 93.085 | 99.18% |
| 1024×2048×512 | V10-C4 | Warm | 66.875 | 97.31% |

4096³ 冷缓存测试中，
相比初始 WMMA 实现加速 1.672 倍。

Cold Event 在每次计时前访问 192 MiB 独立缓冲区
驱逐 L2 Cache，自研 Kernel 与 cuBLAS
采用相同的缓存控制及计时条件。

详细实验见
[TASK5 — Tensor Core HGEMM](operators/gemm/task5/README.md)。

## 5. 核心优化与硬件分析

| 优化方向 | 技术实现与成果 |
|---|---|
| 数据复用 | Block、Warp、Thread 多级分块与寄存器外积计算 |
| 向量化访存 | float4、128-bit 异步复制及 float2 写回 |
| Tensor Core | WMMA、mma.sync、ldmatrix |
| 异步流水线 | cp.async 双缓冲，实现搬运与计算重叠 |
| 共享内存布局 | XOR Swizzle，显著降低存储体冲突 |
| 同步优化 | 减少主循环中的 Block 同步次数 |
| 矩阵加载优化 | LDSM 执行指令数量减少 25% |
| 全局写回优化 | Global Store 指令数量减少 50% |
| 参数调优 | 六种 Block Tile 配置及多矩阵规模对照 |

### Nsight Compute 代表性结果

测试规模：4096³。

| 硬件指标 | HGEMM V0 | HGEMM V9 |
|---|---:|---:|
| Duration（执行耗时） | 3.032 ms | 1.818 ms |
| Compute Throughput（计算吞吐率） | 27.60% | 45.99% |
| L1/TEX Throughput（L1/TEX 吞吐率） | 95.76% | 23.63% |
| Achieved Occupancy（实际占用率） | 48.74% | 32.15% |

共享内存布局优化使 Bank Conflict 数量
从 V3 的 218447149 降至 V6 的 33546。

最终 V9 的 NCU Kernel 性能
达到同等采集条件下 cuBLAS 的 95.91%。

## 6. 项目结论

GEMM 性能优化需要综合平衡数据复用、
访存效率、指令级并行、流水线调度及 SM 资源利用率。

寄存器分块与异步流水线显著改善计算效率，
共享内存 Swizzle 有效解决存储体冲突，
矩阵加载指令合并与向量化写回进一步降低指令开销。

实验同时验证了更高的理论占用率、
更大的分块或更深的流水线
并不必然带来更高的实际性能。