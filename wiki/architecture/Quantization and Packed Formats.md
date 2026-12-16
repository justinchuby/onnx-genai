---
title: Quantization and Packed Formats
aliases:
  - 量化与打包格式
  - DequantizePacked
  - MatMulNBits
  - Packed Quantization
tags:
  - architecture
  - quantization
  - formats
  - performance
status: maintained
lang: zh-CN
created: 2026-12-16
updated: 2026-12-16
---

# Quantization and Packed Formats

> [!summary] 本文回答的问题
> `onnx-genai` 如何在 ONNX IR、共享解码库与各执行提供者（EP）之间表示、校验并高效执行
> GGUF 打包块量化、`MatMulNBits` 与 `QLinearMatMul`？

大语言模型与多模态模型在推理期几乎总是受限于权重显存容量与访存带宽。
`onnx-genai` 将量化拆分为三个正交层次：**打包存储格式契约**（`onnx-runtime-ir`）、
**跨后端共享的参考解码与码本**（`onnx-runtime-quantization`），以及**由内存治理驱动的
EP 融合算子与派生缓存**（`onnx-runtime-ep-cpu` / `onnx-runtime-ep-cuda` / Drift）。

```mermaid
flowchart LR
    IR["onnx-runtime-ir<br/>dequantize_packed::Format (28 profiles)<br/>packed_arithmetic::ActivationArithmetic"]
    Q["onnx-runtime-quantization<br/>IQ 码本 + GGUF 块解码器<br/>(gguf_blocks / q8_0)"]
    OPT["onnx-runtime-optimizer / EP Passes<br/>AffineMatMulFusion → BlockQuantizedMatMul<br/>PackedMatMulFusion → TransposedHalfMatMul<br/>Grouped projection → PackedGroupedMatMul"]
    CPU["CPU EP<br/>MatMulNBits / QLinearMatMul / BlockQuantizedMatMul<br/>HalfWeightMatMul / PackedGroupedMatMul"]
    GPU["CUDA & Drift EP<br/>打包权重直读融合核"]

    IR --> OPT
    IR --> Q
    Q --> CPU
    Q --> GPU
    OPT --> CPU
    OPT --> GPU
```

## 1. `DequantizePacked-29`：28 种打包格式契约

在 `crates/onnx-runtime-ir/src/dequantize_packed.rs` 中，`Format` 枚举以 GGML
张量 ID 为底层判别值（`#[repr(u8)]`），统一描述 28 种固定块打包布局（每块包含固定
解码元素数 `width` 与压缩字节数 `bytes`），每个 profile 字符串均以 `gguf:` 为前缀：

| 格式家族 | profile 字符串 | 块宽（元素） | 每块字节数 | 典型用途 |
|---|---|---|---|---|
| 经典固定块 | `gguf:q4_0`、`gguf:q4_1`、`gguf:q5_0`、`gguf:q5_1`、`gguf:q8_0`、`gguf:q8_1` | 32 | 18–36 | 通用 4/5/8-bit 线性权重与校准基线 |
| K-quant 超级块 | `gguf:q2_k`、`gguf:q3_k`、`gguf:q4_k`、`gguf:q5_k`、`gguf:q6_k`、`gguf:q8_k` | 256 | 84–292 | 双层尺度压缩，主力 LLM decode 权重 |
| IQ 码本量化 | `gguf:iq1_s`、`gguf:iq1_m`、`gguf:iq2_xxs`、`gguf:iq2_xs`、`gguf:iq2_s`、`gguf:iq3_xxs`、`gguf:iq3_s`、`gguf:iq4_nl`、`gguf:iq4_xs` | 32 或 256 | 18–136 | 极低比特（1.5625–4.5 bpw）非线性码本 |
| 三值 / 1-2 bit | `gguf:tq1_0`、`gguf:tq2_0`、`gguf:q1_0`、`gguf:q2_0` | 64–256 | 18–66 | BitNet / 极低比特压缩权重 |
| 微缩放浮点与 FP8 | `gguf:mxfp4`、`gguf:nvfp4`、`gguf:f8_e4m3` | 1 / 32 / 64 | 1 / 17 / 36 | OCP MXFP4、NVFP4 与 FP8 权重 |

契约校验分三层逐级收敛：

- **属性解析（`Metadata::from_node`）**：校验大小写敏感的 `format` profile、目标
  `shape` 与输出浮点 `dtype`（`Float32`/`Float16`/`BFloat16`/`Float64`），并计算期望的
  打包字节数与逻辑元素数；
- **放置期静态校验（`validate_claim`）**：在已知静态形状/类型时提前校验输入为 1-D
  `Uint8` 且字节数精确匹配，并拒绝未被融合的非 `float32` 激活算术声明；
- **执行期张量校验（如 `crates/onnx-runtime-ep-cpu/src/kernels/dequantize_packed.rs`）**：
  对实际绑定的输入/输出张量执行最终存储、对齐与主机可访问性检查。

## 2. 激活算术与存储格式解耦（`ActivationArithmetic`）

打包权重**存储格式**（例如 `gguf:q4_k`）与**激活计算算术**是两个独立维度，
由 `crates/onnx-runtime-ir/src/packed_arithmetic.rs` 中的 `ActivationArithmetic`
显式声明：

- `float32`（`block_layout_version = 1`，默认）：反量化为浮点后执行浮点乘加；
- `q8_0`（`block_layout_version = 2`）：激活按 32 元素分块量化（`amax/127`、f16 尺度），与权重做整数点积；
- `q8_k`（`block_layout_version = 3`）：激活按 256 元素分块采用 ggml `Q8_K` 量化（f32 尺度、ties-to-even、每 16 码求和），与超级块权重做精确 `i32` 点积。

> [!important] 显式 ABI 版本标签，拒绝静默降级
> `ActivationArithmetic` 是语义契约而非性能 hint：
> 1. 任何非 `float32` 的 `activation_arithmetic` 必须携带对应的 `block_layout_version`
>    （`2` 或 `3`），避免旧版算子工厂忽略未知属性而静默退回浮点计算；
> 2. 独立的 `DequantizePacked` 节点没有激活操作数，若其声明了非 `float32` 算术却未被
>    融合进支持该模式的打包投影算子，`validate_claim` 会直接报错拒绝。

## 3. 共享解码与码本层（`onnx-runtime-quantization`）

`crates/onnx-runtime-quantization` 集中维护所有跨 EP 共用的量化数学原语：

- **经审计的 IQ 码本**：`IQ1S_GRID`、`IQ4_NL_CODEBOOK` 等常量表逐字节对齐
  `llama.cpp` 上游定义（并保留 `GGML_LICENSE`），供 CPU 与 GPU 解码器共享；
- **块级参考解码器**：`gguf_blocks.rs` 与 `q8_0.rs` 实现完整的边界校验与块解码，
  作为融合内核数值一致性（conformance）的真值基线；其中 `gguf_blocks.rs` 对经典
  `Q4_0`/`Q4_1`/`Q5_0`/`Q5_1` 解码在 `cfg!(miri)` 下通过 `f16_le_to_f32` 使用
  `half::f16::to_f32_const()` 规避 AArch64 `fcvt` 内联汇编，使对应打包路径可直接通过
  Miri 检查。

## 4. CPU EP 的四条量化矩阵乘路径

CPU EP 按算子语义与输入形态分别提供四条零拷贝 / 内存受控的执行路径：

1. **`MatMulNBits`**（`crates/onnx-runtime-ep-cpu/src/kernels/matmul_nbits.rs`）：
   - `accuracy_level = 0`（精确 f32 激活）：当无 `g_idx` 且操作数满足可借用连续约束
     （`BorrowedInt4::new`）时，4-bit 对称与非对称权重均走零拷贝 `borrowed_affine_int4_matmul`
     在线解码路径，**不建立**常驻 f32 膨胀缓存；`x86_64` 在足够多行时切换到融合反量化
     GEBP prefill。
   - `accuracy_level = 4`（CompInt8 / 降精度激活）：按宿主机 ISA 独立分派——ARM64 支持
     `kai_sdot` / `n16_sdot`，x86 VNNI 走 `int4_matmul_m1` 直算路径，无 VNNI 的 AVX2
     在少行 decode 走 `int4_nibble`，其余走 `int8_matmul`（AMX/VNNI）。
   - **受治理的派生缓存与拒绝语义**：常驻派生权重通过 `DerivedWeightMemory` 向 governor
     申请实际字节额度。原生整数重排包（`load_native_weight`）被拒绝时直接返回
     `EpError::Memory`；而稠密 f32 回退路径（`load_dense_weight`）被拒绝时，可无缝退回
     按块解码的 `decoder_workspace`，并借助 `OutputSlot` 保证任何 `g_idx` 校验或内存
     准入失败都不会污染调用方输出缓冲区。
2. **`QLinearMatMul`**（`crates/onnx-runtime-ep-cpu/src/kernels/qlinear_matmul.rs`）：
   - 以 `qgemm_native` 整数微核累加到 `i32`，再通过 `requantize_typed_rows` 保持
     `a_scale * b_scale / y_scale` 的精确结合顺序与 ties-to-even 舍入；
   - 输出直接写入 `&mut [MaybeUninit<u8>]`，既支持连续输出的零拷贝直写，也消除
     非连续 staging 工作区的冗余零填充。
3. **融合打包与半精度投影**（`BlockQuantizedMatMul` / `TransposedHalfMatMul` / `PackedMatMul`）：
   - `AffineMatMulFusion`（`crates/onnx-runtime-optimizer/src/quantized_matmul.rs`）将
     符合条件的 GGUF 反量化投影融合为 `BlockQuantizedMatMul`；
   - CPU EP 的 `PackedMatMulFusion` 识别转置 RHS 或 `Gemm(transB=1)` 上把 F16/BF16
     权重加宽为 F32 的模式，发射图算子 `TransposedHalfMatMul`（由 `packed_matmul.rs`
     中的 `HalfWeightMatMul` kernel 执行，跳过整张 f32 权重的物化）。
4. **`PackedGroupedMatMul`**（`crates/onnx-runtime-ep-cpu/src/kernels/grouped_matmul/packed.rs`）：
   - 替换路由 MoE 中的分组专家投影子图，支持跨步/反转的激活与路由索引输入，通过
     保守包围区间检查 `view_may_overlap_output` 判定是否需要 staging，并在多 token
     命中重复专家时按专家聚类执行以提升权重 L1/L2 复用。

## 5. 与内存治理的关系

> [!warning] 派生权重必须记账且可拒绝
> 任何将压缩权重展开为 f32 或重排为原生打包布局的缓存，都不是“免费缓存”。
> 参见 [[memory/Memory Management for Beginners]] 与 [[execution/CPU Execution Provider]]：
> `planned_nbits_retained_bytes` 仅用于规划估算；真实分配必须经由 `MemoryGovernor`
> 获批，并支持在空闲时回收（trim）与拒绝后回退。

## 形式化来源

- [`crates/onnx-runtime-ir/src/dequantize_packed.rs`](../../crates/onnx-runtime-ir/src/dequantize_packed.rs)
- [`crates/onnx-runtime-ir/src/packed_arithmetic.rs`](../../crates/onnx-runtime-ir/src/packed_arithmetic.rs)
- [`crates/onnx-runtime-quantization/src/gguf_blocks.rs`](../../crates/onnx-runtime-quantization/src/gguf_blocks.rs)
- [`crates/onnx-runtime-ep-cpu/src/kernels/matmul_nbits.rs`](../../crates/onnx-runtime-ep-cpu/src/kernels/matmul_nbits.rs)
- [`crates/onnx-runtime-ep-cpu/src/kernels/qlinear_matmul.rs`](../../crates/onnx-runtime-ep-cpu/src/kernels/qlinear_matmul.rs)
- [`crates/onnx-runtime-ep-cpu/src/kernels/grouped_matmul/packed.rs`](../../crates/onnx-runtime-ep-cpu/src/kernels/grouped_matmul/packed.rs)

## 相关笔记

- [[architecture/Crate Architecture]]
- [[architecture/Graph IR and Pattern Rewriter]]
- [[execution/CPU Execution Provider]]
- [[execution/Drift Execution Provider]]
- [[memory/Memory Management for Beginners]]
- [[memory/MoE Router Skew and Always-On Experts]]
