---
title: CPU Execution Provider
aliases:
  - CPU EP
tags:
  - execution
  - cpu
  - ep
  - performance
status: maintained
lang: zh-CN
created: 2026-08-17
updated: 2026-12-17
---

# CPU Execution Provider

> [!summary] 本文回答的问题
> 原生 CPU EP 如何在可移植性、正确性、SIMD 性能、线程与内存之间取得平衡?

CPU EP 既是一个可移植的执行后端,也是原生运行时最易获取的正确性基线。它实现
了共享的 [[execution/Execution Provider Contract]],并按 ONNX 的 domain/op
type 注册 kernel。

## 后端策略

```text
ONNX node
  ↓ registry + shape/dtype checks
CPU kernel
  ├── portable Generic/reference path
  ├── built-in SIMD paths (x86 AVX2/AVX-512 & AArch64 NEON/dot/i8mm)
  └── Apple Accelerate GEMM/GEMV path on macOS when available
```

`onnx-runtime-ep-cpu` 已完全移除历史上的 `mlas-sys` / vendored MLAS 依赖（并由
crate 单测硬性约束不允许重新引入），数值与矩阵计算路径均由仓库自研的
Rust/SIMD 微核与平台原生数学库提供（另有极少数非数值算子如 `RegexFullMatch`
通过 `build.rs` 静态链接内置 C++ RE2）。

即便存在优化路径,可移植路径依然重要:

- 它无需厂商 toolkit 即可运行;
- 它提供了一个正确性对照;
- 它避免了缺失某个 ISA 变成运行时失败;
- 它为测试提供了隔离优化路径 bug 的简单手段。

## 运行时能力,而非构建机器身份

快速路径应当依据运行时的 CPU 能力和 tensor 需求来选择。AVX-512/AVX2/NEON/SVE
是否可用改变的是速度,而非语义。不受支持的指令必须降级到一条正确的路径。

Kernel 由 shape 和 dtype 驱动。模型名称和固定的 hidden 维度不应出现在 EP 中。

## 热路径架构

CPU EP 包含:

- 分块/寄存器分片(register-tiled)的 GEMM 与 SIMD 后端;
- 量化 matmul 与 MoE kernel;
- attention、normalization、索引与数据搬移 kernel;
- 全量超越激活、归约与归一化 SIMD 微核（按算子与布局选择快速路径）：
  - `simd_activations` / `simd_activations_neon` 与 `activations.rs` 在 x86_64 AVX2+FMA 与 AArch64 NEON 上均覆盖 `erf`、`erf_gelu`、`erf_gelu_bias`、`tanh`、`tanh_gelu`、`tanh_gelu_bias`（`FastGelu`）、`sigmoid`、`exp`、`quick_gelu`、`log`、`mish`、`selu`、`elu`、`celu`、`softplus`（无抵消 Sterbenz/Kahan `log1p`）、`sin`、`cos`（4-part Cody-Waite `pi/2` 归约）与 `silu`（x86_64 按 AVX-512F+FMA -> AVX2+FMA -> scalar 分级）；其中经 `prepare_mapped_reading` 的一元算子在连续 16-bit 输出上支持 L1 分块融合窄化（x86 `Float16` 另需 F16C），而 `BiasGelu`/带偏置 `FastGelu` 按行广播偏置并在满足直写条件的 `Float32` 输出上走按行暂存、16-bit 输出先写入稠密 `f32` 缓冲再窄化；其余三角与双曲一元算子（`Tan`/`Sinh`/`Cosh`/`Asin`/`Acos`/`Atan`/`Asinh`/`Acosh`/`Atanh`）经 `run_chunked_fn` 接入 `task_runtime` 并行；
  - `where_op.rs`、`logical.rs`、`dense_elementwise.rs`、`elementwise.rs`、`unary_math.rs` 与 `cast.rs`：
    - `where_op.rs` 与 `logical.rs` 支持尾轴广播折叠、零拷贝 `Cow` 借用、`MaybeUninit<u8>` 直写、NEON/AVX2 向量化（`1/2/4` 字节 `Where`、`Not`、`And`/`Or`/`Xor`/`Eq`、`f32`/`i32` 比较）与 `task_runtime::chunk_runs_mut` 并行；
    - `strided.rs` 统一提供非单位轴步幅匹配（`strides_match_nonunit`）、2D 行步幅分解（`row_strided_layout`）与严格指针来源包装 `SyncConstPtr<T>` / `SyncMutPtr<T>`：对非规范单位轴的稠密视图，`activations.rs`、`elementwise.rs`、`unary_math.rs` 与 `dense_elementwise.rs`（`Relu`/`Clip`）均可零拷贝直通；对带行间空隙的 2D 行步幅 Float32 `Slice` 视图，`activations.rs`、`elementwise.rs`（`Add`/`Sub`/`Mul`/`Div`）与 `unary_math.rs` 走逐行零拷贝快速路径（非稠密视图在 `dense_elementwise.rs` 中回退常规物化路径）；
    - `dense_elementwise.rs`（`Relu`/`Clip`）在 x86_64 上具备 32-lane 展开的 AVX2 微核、在 AArch64 上具备 NaN 边界语义一致的 NEON 微核，内置算子经受控 `DirectUninitOp` 直接写入 `&mut [MaybeUninit<f32>]` 省去栈拷贝，`f16`/`bf16` 统一复用 `dtype.rs` 的 L1 分块编解码，并在大张量（`>= 64 Ki` 元素）上按 1024 元素对齐边界经 `task_runtime::chunk_runs_mut` 并行；
    - `cast.rs` 具备 L1 分块 SIMD `Float16 <-> BFloat16`（x86_64 F16C+AVX2 与小端 AArch64 NEON）、并行 `Cast` 与同类型定宽整数 `copy_to_uninit` 直写；对浮点舍入、亚正规或异常陷阱模式敏感的并行算子以 `task_runtime::caller_has_standard_fp_mode()`（校验 AArch64 `FPCR` 含 `AH` 位与异常陷阱位，以及 x86_64 `MXCSR` 模式与异常掩码位）作调用方门控，近期升级的并行算子还在 worker 回调内通过 RAII `StandardFpModeGuard::enter()` 临时规范外部 host 池线程的 FP 控制寄存器并在退出时原样恢复（标准线程零写入；`cast.rs` 仅做调用方门控，行步幅 Float32 `Add`/`Sub`/`Mul`/`Div` 仍直接分块不检 FP 模式）；部分非显式 Rayon 路径在进入 `task_runtime` 前以 `task_runtime::can_parallelize()`（兼顾 ORT host 池与实时原生亲和性）作快速预检，最终仍由 `task_runtime` 内部按所选池宽度与最小粒度决定是否扇出，显式 Rayon 池路径则按 Rayon 线程数调度；
  - `softmax` / `softmax_neon` 与 `log_softmax` 共享 `exp4`/`exp8` 多项式，其中 `LogSoftmax` 的连续 AVX2/NEON 行在 256 元素块内以 `f32` 累加再折入 `f64`（标量行与 `inner != 1` 保持 `f32`）、省去中间 `dst` 写回；`Softmax` 与 `LogSoftmax` 对非末轴（`inner > 1`）统一采用 `STRIDED_COL_TILE = 128` 栈分块顺序扫描与 `StandardFpModeGuard` 多线程派发；
  - 归一化、选择、扫描与空间视觉算子已广泛覆盖 `i128` / `checked_add` 轴与索引防溢出及 `task_runtime` + `StandardFpModeGuard` 多线程派发：包含 `layernorm`、`norm_ops`（`GroupNormalization`/`InstanceNormalization`/`PRelu`）、`LpNormalization`（经 workspace 快照写回）、`MeanVarianceNormalization`、`Hardmax`、全 10 个浮点归约（`ReduceMean` + 9 个 `Reduce*`，原生 `f64` 与溢出恢复）、`ArgMax`/`ArgMin`（4× 展开 AVX2/NEON 过滤 SIMD）、`TopK`（4 档分层选择与 65,536 元素有界精确 strided 输出重叠检测，超界保守拒绝）、`CumSum`/`CumProd`/`LogCumSumExp`（`SCAN_COL_TILE = 128` 分块与 `can_run_in_place`）、`GatherElements`/`GatherND`/`Scatter*`/`OneHot`、`Resize`（已脱离 `rayon`，涵盖 `nearest`/`linear`/`cubic`/`antialias`）、6 个池化算子与 `Col2Im`/`GridSample`/`RoiAlign`/`MaxRoiPool`（全线原生 `f64` 精度，消除静默 `f64 -> f32` 截断）以及 `Einsum` 通用 `execute_generic_native_typed` 路径；其中非 workspace 路径优先采用零拷贝 `to_dense_borrowed<T>` 借用与 `MaybeUninit<T>` 未初始化安全直写；
  - `linalg_ops/` 实现 8 个 `pkg.torch.aten` opset 1 线性代数算子（`linalg_inv`、`linalg_cholesky_ex`、`linalg_solve_triangular`、`linalg_lu_factor_ex`、`linalg_lu_solve`、`linalg_qr`、`linalg_svd`、`linalg_eigh`，覆盖 `f16`/`bf16`/`f32`/`f64`），底层共享分块 BLAS-3 原语（x86_64 上 `f32` 复用 `x86_sgemm` `6×16` SGEMM、`f64` 采用 `4×8` AVX2+FMA DGEMM，AArch64 上 `f32`/`f64` 均采用 `4×8` NEON+FMA GEMM，辅以分块 `SYRK` 与 8 模式分块 `TRSM`），直接认领而不内联模型附带的 `FunctionProto` 回退体；
  - 量化投影、注意力与运行时调度：
    - `block_quantized_matmul` 提供 `fused_fp32.rs`（AVX2+FMA `0 ULP` 比特精确微核，覆盖 `rows == 1/2/>=3` 与全块宽 `qk = 1/32/64/128/256`，直接写未初始化目标并保留无 bias `-0.0` 符号位）以及跨 x86_64 AVX2 与 AArch64 NEON 对称的 4-bit nibble LUT 解码器（`Mxfp4`、`Iq4Nl`、`Iq4Xs`，并在 `block[0] == 0xff` 时严格保留 `0.0 * NaN -> 0.0` 语义）；
    - `packed_bank/{avx2,neon}.rs` 对 `Format::Mxfp4` 提供直接 AVX-512F+BW+FMA、AVX2+FMA 与 AArch64 NEON `vqtbl1q_s8`+`vfmaq_f32`（8/4 行瓦片）投影微核，共享保守单行零溢出上界 `mxfp4_safe_max_exp` 与整行 `fallback_mask` + 行末有限性兜底；`packed_projection/{q8_0_rows8,q5_k_rows8,q6_k_rows8}.rs` 提供受 `DerivedWeightMemory` 治理的 8 行重排布局、零 `unsafe` `task_runtime::chunk_runs_mut` 并行 repack、AVX-512BW+VNNI `rows16`/`rows8`/GEMM 与非饱和 AVX2 `Q8_0` 点积（`Q8_0` 另提供融合 M=1 `SwiGLU` 分条），以及 `simd_quant.rs` 的位精确 NEON（`FRINTA`）/AVX2 `MatMulNBits` 激活量化器；`attention/storage.rs` 与 `sdpa/storage.rs` 支持标准 Float32 `ai.onnx::Attention` 原地 KV cache 绑定、单遍 `kv_head` 分区的 GQA F16 decode（`d=64`/`d=128`）、AVX-512 decode softmax 与直接 AVX-512+AVX2+FMA Float32 GQA decode（满足 `q_seq == 1`、K/V head 维相等且为 `<= 256` 的 16 倍数、`group 1..=8`、SDPA 核心配置 `NoBias` / `!cfg.causal` / 无 softcap / 无 QK capture 且 `SplitSqrt` 缩放时启用；ONNX `is_causal` 若可完全转化为 key bounds + `NoBias` 亦可命中）；对于 `q_seq == 1` 的单步请求，rank-3 输入 `[B, 1, H*D]`（概念逻辑布局 `[B, 1, H, D]`）与 rank-4 BHSD `[B, H, 1, D]` 内存布局等价（无跨平台转置开销），其中 Q/Y 零拷贝直读直写仍需满足连续、对齐、非别名主机 Float32 条件（`f16`/`bf16` 输出则经暂存缓冲再窄化写回）；
    - `pkg.gguf` 打包投影与 MoE 路径分工执行：对支持格式且绑定常量权重的 Float32 `pkg.gguf::MulMat`，`AffineMatMulFusion` 将其降级为 `BlockQuantizedMatMul` 并解锁稠密 packed 融合（`parameter_overlay` 的 GGUF LoRA 流式证明则独立准入经校验的 `Q8_0`/`Q4_K` `pkg.gguf::MulMat`）；半精度 `HalfWeightMatMul`（`packed_matmul.rs`）与 `half_gemv.rs` 已统一接入 `task_runtime::chunk_runs_mut`（AArch64 BF16 全宽度固定 8 行对齐以保证跨串行/Rayon/`task_runtime` 比特一致）；分组 MoE 则由 `SpecializeGgufFunctions` 直接特化为 `PackedGroupedSwiGLU` / `PackedExpertMlp`，通过零拷贝连续 `f32` 借用、每 worker 复用 scratch、SIMD SiLU 与 `task_runtime`（兼容显式 Rayon 池限流）执行；
    - `task_runtime` 作为统一的 CPU 并行调度层（覆盖 `BlockQuantized*`、`CausalConvWithState`、`LinearAttention`、`StorageAttention`、`elementwise`、`half_gemv`、`HalfWeightMatMul`、`Q8_0` NEON 与 `Gemm` decode GEMV，避免双自旋池核心争抢），并通过 `SeqCst` 休眠 worker 计数在自旋期间跳过不必要的唤醒系统调用；`onnx-runtime-session` 执行器在 `dispatch.rs` 中对落入 `64 KiB–16 MiB` 区间且非图输出、非私有 host arena 的内部 host 可访问输出按 `64 KiB` / `256 KiB` / `1 MiB` 粒度向上取整分桶，并在容量大于逻辑大小时通过 `buffer_logical_lens` 独立追踪精确逻辑长度；同时在 `materialize_initializers` 中对 host 可访问 EP 上非空、无生产者且不可覆盖的只读内联/外部初始化器按 `host_dtype_alignment` 直接借用，减少不必要的对齐拷贝。
- EP 专属的融合/优化 pass;
- host 并行、decode 亲和性与 NUMA 感知支持;
- 权重卸载(offload)放置与 host-cache 机制。

session 应当观察到一个 `Kernel`,而不是内部运行了哪一种 GEMM 实现。

## 线程方面的经验

线程数是算法的一部分:

- 每线程的 scratch 乘以 worker 数量,可能变成进程规模的内存占用;
- 嵌套并行可能导致核心超额订阅(oversubscribe);
- decode 通常受益于一个有界的 worker pool,而非所有可用的硬件线程;
- 对大权重而言,NUMA 放置可能压过算术层面的改进;
- 进程亲和性与运行时线程预算是不同的控制项。

任何随模型权重或线程数增长的、常驻的每线程或每 kernel 缓冲区,都必须以实际
字节数规划,并且可被拒绝(declinable)。

## 持久缓存

CPU 性能可能会使用:

- 转置后的权重缓存;
- 稠密/加宽的权重缓存;
- 量化的 packed-B 缓冲区;
- 常驻的反量化权重;
- 可复用的大块 host 分配;
- accumulator scratch 池。

> [!warning] 缓存就是一种内存策略
> 如果它的存活超过一次 kernel 调用,并且随权重或线程数增长,那么它必须在分配
> 之前声明、按实际占用记账,并在被拒绝时有正确的回退。

## 未初始化输出与直写健全性契约

`HostAllocator` 与 ORT 分配的输出缓冲区默认**未初始化**。CPU EP 所有直接写入
输出张量的快速路径（elementwise、activations、normalization、RoPE、softmax、
reduction、pooling、GEMM、MatMul、MatMulNBits、QLinearMatMul、Attention、
LinearAttention、CausalConv 与 PackedGroupedMatMul）共同遵守核心不变量——
**绝不在未初始化内存上构造 `&mut [T]`**，具体按路径采用三种机制实现：

1. **类型化未初始化直写**：elementwise、activations、normalization、RoPE、softmax、
   reduction、GEMM、QLinearMatMul、CausalConv、LinearAttention 等路径直接写入
   `&mut [MaybeUninit<T>]` 或通过原始指针 `copy_nonoverlapping` 写入；
2. **延迟初始化提交槽（`OutputSlot`）**：`MatMul`、`FusedMatMulBias`、`FusedGemm`
   与 `MatMulNBits` 通过 `matmul::operation::OutputSlot` 将 `DirectUninit` 零初始化
   延迟到全部可失败校验（操作数校验、Host 内存准入、`g_idx` 边界检查）成功之后，
   保证出错时不污染调用方输出；`PackedGroupedMatMul` 同样在路由校验全部完成后才通过
   原始指针零初始化直写目标；
3. **前置校验、保守别名与多输出隔离**：进入直写前先完成 `validate()`、非空/对齐与
   溢出安全字节区间检查；对可能带负步幅或填充步幅的输入，使用保守包围区间检查
   `view_may_overlap_output` 决定是否退回 staging，对多输出算子（如 `CausalConvWithState`
   的 `output` 与 `present_state`）额外检查输出间不重叠。

这些直写路径配套有针对性 Miri 回归测试，在本地均通过 Stacked Borrows 与 Tree Borrows
检查（CI 工作流 `miri.yml` 运行 workspace Miri 套件并在 `task_runtime` 嵌套测试上
显式启用 `-Zmiri-tree-borrows`）；跨平台 SIMD/内联汇编与平台加速库（Accelerate/BNNS）
通过 `not(miri)` 门控，使同一套内存契约可在 Miri 中直接验证。

## 正确性与性能门槛

一次优化应当保持:

- 输出值在有正当理由的容差范围内;
- 在预期确定性生成之处,token ID 逐字节一致;
- 受支持的 shape/dtype/opset;
- 显式的回退行为;
- 有界的持久内存;
- 对没有快速 ISA 的机器的可移植性。

kernel 对旧 kernel 的加速不足以作为证据。请以生产环境的 shape 对比相关的
ORT CPU EP 或另一个强基线。

## 形式化来源

- [`onnx-runtime-ep-cpu`](../../crates/onnx-runtime-ep-cpu/src/lib.rs)
- [`docs/performance/KERNEL_PERF.md`](../../docs/performance/KERNEL_PERF.md)
- [`docs/performance/CPU_MATMUL_ASSIGNMENT.md`](../../docs/performance/CPU_MATMUL_ASSIGNMENT.md)
- [`CPU EP vs ORT benchmark`](../../docs/benchmarks/2026-08-15-cpu-ep-vs-ort-attention-moe.md)
- [`docs/architecture/CROSS_PLATFORM.md`](../../docs/architecture/CROSS_PLATFORM.md)

## 相关笔记

- [[execution/Execution Provider Contract]]
- [[architecture/Quantization and Packed Formats]]
- [[performance/Performance Engineering Playbook]]
- [[memory/Memory Management for Beginners]]
