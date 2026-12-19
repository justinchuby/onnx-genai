---
title: CUDA Execution Provider
aliases:
  - CUDA EP
tags:
  - execution
  - cuda
  - ep
  - performance
status: maintained
lang: zh-CN
created: 2026-08-17
updated: 2026-12-18
---

# CUDA Execution Provider

> [!summary] 本文回答的问题
> 原生 CUDA EP 拥有哪些职责,以及 kernel、stream、graph capture、VMM 和权重驻留是如何组合在一起的?

CUDA EP 在 CUDA 驱动 API、cuBLASLt、适用处的 cuDNN 以及运行时编译的 kernel
之上,实现了原生 EP 契约。

## 主要组件

```mermaid
flowchart TD
    EP[CudaExecutionProvider]
    REG[OpRegistry]
    RT[CudaRuntime<br/>context + streams]
    K[cuBLASLt / cuDNN / NVRTC kernels]
    CAP[CUDA graph capture]
    MEM[allocator / VMM]
    WEIGHT[weight paging + residency]
    TRACE[trace + metrics]

    EP --> REG
    EP --> RT
    REG --> K
    RT --> CAP
    RT --> MEM
    EP --> WEIGHT
    EP --> TRACE
```

## Kernel 策略

EP 在合适之处优先使用经过验证的库,并针对实测出的差距或融合机会编写自定义
kernel:

- GEMM 系列通过 cuBLASLt 实现,包括受支持的 epilogue;
- 选定的 cuDNN 操作;
- NVRTC 的 elementwise、attention、O(update) 原地 `TensorScatter`（`past_ptr == output_ptr && update_ptr != output_ptr`）、窗口生成器（`HannWindow` / `BlackmanWindow` 与 `HammingWindow`，后者在 opset 17–28 使用固定系数 `25/46`、`21/46` 并拒绝 `alpha`/`beta`，在 opset 29+ 支持默认 `0.54`/`0.46` 与自定义 `alpha`/`beta`；对称 `size=1` 统一返回 `1.0`）、完整 `RNN`/`GRU`/`LSTM`（opset 14/22，支持 `f16`/`bf16`/`f32`/`f64`、双向、`sequence_lens`/`clip`/`linear_before_reset`/`peepholes`）、全 12 种 ONNX 数值类型的 `TopK`（含与 CPU 对齐的 NaN 及 `-0.0 == +0.0` 低索引平局规则）、opset 10–29 浮点 `Resize`（`f16`/`bf16`/`f32`/`f64`，不含整型与已弃用的 `tf_half_pixel_for_nn`；常见模式保留快速 N-D kernel，其余 `nearest`/`linear`/`cubic`/`tf_crop_and_resize`/`axes`/`exclude_outside`/`antialias` 组合走可分离 `f64` 逐轴规划器与最小化 `0`/`1`/`2` 块 scratch 工作区），以及全部 8 个 `pkg.torch.aten` opset 1 线性代数内核（`linalg_ops.cu` / `linalg_ops.rs`，覆盖实数 `f16`/`bf16`/`f32`/`f64` 与 `complex=1` 打包 `[..., 2]` `complex64`/`complex128`，无 host 状态回读的变体支持 CUDA graph capture）;
- 自定义的量化、索引、reduction 以及融合的 decode 路径；在标准 prefill 注意力路径（`standard_attention.rs`）中，针对符合条件的 prefill 形状（`q_seq >= 2`、无 QK 输出、`batch * q_heads <= 65535`，且 Q/K 与 V 头维均 `<= 256`，其中两者均 `<= 128` 时走 `d128`）新增零 `SCORES` 工作区的 FlashAttention-2 分块 prefill 内核（`attention_flash_prefill_d128` / `attention_flash_prefill_d256`，分别通过显式 `row_has_nan` 跟踪保持精确 NaN 传播与半缩放归一化运行输出保证多 tile `FLT_MAX` 数值稳定性，在 `Qwen3-1.7B` 上将 prefill 峰值 VRAM 进一步压降约 `110 MiB` 至距离 `llama.cpp` 仅约 `58 MiB`）；对于 `BlockQuantizedMatMul`，`arch.rs` 的 `BlockMatmulArchConfig` 根据 `CudaDeviceCapabilities`（SM 数量、L2 容量、架构代次，保持冻结的 Hopper `sm_90` profile 不变）自动配置单行解码的协同多 warp 并行度（`M == 1` 时选择 1/2/4 warps/column）与 L2 驻留分块：`block_quantized_matmul_fast.cu` 为 14 种快速格式内核变体（涵盖 `gguf:q4_k`/`gguf:q4_0`/`gguf:q4_1`/`gguf:q5_0`/`gguf:q5_1`/`gguf:mxfp4` 与 `q6_k`/`q5_k`/`q3_k`/`q2_k`/`iq4_xs`/`q8_0`/`iq4_nl`/`mxfp4` 等及其对应别名，并将 `mxfp4`/`iq4_nl`/`iq4_xs` 的 4-bit 查找表由 `__constant__` 迁至寄存器位打包 LUT 以消除常量缓存 warp 串行化）提供合并访存向量化小批解码（`M <= 8` 零工作区，模块预热后支持 CUDA graph capture）与 warp-per-block 反量化；在 `M >= 9`、非 capture 且具备足够 `StepScoped` 工作区时，通用与快速格式（含如 `iq2_xxs` 等通用格式）统一走 L2 分块反量化 + `cuBLASLt` `GemmEx` prefill（FP32 GEMM 分块命中时复用 `BlockQuantizedMatMulKernel` 缓存的 `blas::GemmExPlan`，描述符或工作区不匹配时回落到非缓存 `blas::gemm_ex`；不满足 prefill 门控的其余情况回落到直接 kernel；在锁定 `210 MHz` / `~8.5 W` 的 RTX 4060 Laptop GPU 上以配对 3 次中位数实测 `Qwen3-1.7B Q4_K_M` 时，`pp512` 提升 10.0x 至 `80.63 tok/s`，`tg128` 提升 4.15x 至 `6.73 tok/s`，达 `llama.cpp` `tg128` 的 `86.7%`，`Q8_0` `tg128` 达 `llama.cpp` 的 `96.1%`）；直接 GGUF 导入（`PreparedImport` + `nxrt-mobius`）已打通 Native CUDA **单图 decode capture**（`captures=1, fallbacks=0`，为 CUDA `Squeeze`/`Identity`/`Flatten`/`Unsqueeze` 补齐零拷贝 `view_outputs()`、消除 `movement.rs`/`standard_attention.rs` 的多余每算子主机同步、支持缺省 `attention_mask` 的 mask-optional 单步解码、按 batch 维度的 ragged `derive_len`/`dev_len` 设备侧有效长度注意力、混合全局/滑动窗口注意力的符号 KV 维度协调、设备端 argmax 派生读取的延迟校验回执与错误边界恢复，且设备不可用时 fail closed 绝不静默回退 CPU；详见 [[architecture/GGUF and Mobius Graph Construction]]）；在 `nxrt-session` 执行器中，EP 无关的 `streaming_free_pool` 在流式 prefill 阶段复用瞬态设备缓冲（同时在流式运行、分段回放失败或捕获计划缺失时主动退场已安装的设备图，并经 `capture_deferred_frees` 保障捕获期延迟释放清理；在 Windows RTX 4060 Laptop GPU 上以 `profile_native --ep cuda --steady` 运行 `Qwen3-1.7B-Q4_K_M` 时，整程峰值已提交 VMM VRAM 为 `1194 MiB`，较此前 `4530 MiB` 的 prefill 峰值大幅下降），外部绑定输出则自动跳过零拷贝视图直通以确保调用方缓冲始终获得物化字节。

核心 EP 路径在构建期没有 `nvcc` 依赖:CUDA 库是动态加载的,NVRTC 在运行时
编译相关源码。

Kernel 保持与模型无关。head 数量、维度、causal 行为和 scale 都来自图结构/
属性/运行时数据。

## Stream 与 fence

CUDA 操作是异步的。EP 负责管理:

- compute stream 的排序;
- copy-stream 的重叠;
- host-to-device/device-to-host/device-to-device 传输;
- compute/copy fence;
- 在不安全的复用或 unmap 之前进行同步。

这正是为什么裸的 allocator 访问不能替代 EP 执行上下文。当 GPU 上仍有挂起的
使用者时,一个指针可能仍然"有效"。

## CUDA 图捕获与回放

解码每生成一个 token 都要提交一组 GPU 操作。CUDA Graph 可以把满足条件的操作
录下来，后续只更新输入，再回放同一段工作。这样减少的是主机反复提交操作的开销。
原生 CUDA 解码默认会在条件允许时尝试捕获；不适合录制的操作可以留在图外，照常执行。

例如，KV 缓冲区可以预留固定容量，但注意力仍只读取掩码划出的有效历史。对支持这种
绑定的注意力内核，有效长度增加不必改变缓冲区的地址或物理形状，因此注意力也能留在
回放图里。依赖逐步变化的缓存形状的路径则可能需要单独执行。

排查时同时看 `captures`、`replays` 和 `fallbacks`：尝试捕获与实际回放是两回事。
[CUDA 图捕获指南](../../docs/execution/CUDA_GRAPH_CAPTURE.md#fixed-capacity-attention)
介绍了固定容量路径的条件和分段日志的读法。

## 内存与 VMM

EP 可以使用普通的 CUDA 分配,或使用已安装的 VMM arena。VMM 将稳定的虚拟地址
容量与已映射的物理字节分离开,并支持 KV 的增量增长与共享后备存储。

该机制被拆分到 `nxrt-cuda-memory` 中,并为兼容性而重新导出。治理、
映射与 EP 的 stream 排序仍是各自独立的职责。参见
[[memory/Memory Management for Beginners]]。

## 权重驻留

大模型可以根据驻留策略选择保留、streaming 或映射权重。EP 暴露:

- lazy/resident 权重的能力协商;
- 分页与预取;
- pinned staging 的复用;
- 按字节感知的驻留指标;
- 显式的策略与回退报告。

Governor 批准容量;驻留持有者选择淘汰对象。allocator 不决定哪个 tensor 是热的。

## 错误处理与可移植性纪律

- 不受支持的 op/dtype/rank/device 情况返回可操作的错误。
- NVRTC 失败会保留编译器日志。
- 构建期恰好选定一个受支持的 CUDA 绑定版本。
- 运行时 kernel 面向实际设备,而非某一款数据中心 GPU。
- 不得从 Linux/TCC 的测量结果推断消费级 WDDM 行为。

## 形式化来源

- [`nxrt-ep-cuda`](../../crates/nxrt-ep-cuda/src/lib.rs)
- [`CUDA_COVERAGE.md`](../../docs/execution/CUDA_COVERAGE.md)
- [`CUDA_EP_STATUS.md`](../../docs/execution/CUDA_EP_STATUS.md)
- [`CUDA_GRAPH_CAPTURE.md`](../../docs/execution/CUDA_GRAPH_CAPTURE.md)
- [`CUDA_STRATEGY.md`](../../docs/execution/CUDA_STRATEGY.md)
- [原生 CUDA 与 ORT CUDA 的构建选择](../../docs/build-features.md)

## 相关笔记

- [[execution/Execution Provider Contract]]
- [[performance/Performance Engineering Playbook]]
- [[observability/Tracing and Profiling]]
- [[memory/Memory Management for Beginners]]
