---
title: PyTorch PT2 Pure-Rust Importer
aliases:
  - PT2 Importer
  - onnx-torch-importer
  - PyTorch Export Importer
tags:
  - architecture
  - importer
  - pytorch
  - onnx
  - ir
status: maintained
lang: zh-CN
created: 2026-12-16
updated: 2026-12-16
---

# PyTorch PT2 Pure-Rust Importer

> [!summary] 本篇回答的问题
> `onnx-torch-importer` 如何在不依赖 Python 与 `libtorch` 的纯 Rust 环境（`#![forbid(unsafe_code)]`）下，把 PyTorch 2.15 `.pt2` 归档直接导入为 ONNX IR 14 / opset 29 原生图、可覆盖状态初始化器与规范的 `InferenceMetadata`？

## 一、设计边界：单一目标 IR 14 / Opset 29 与纯 Rust 零外部运行时

传统把 PyTorch 模型送入 ONNX 运行时的路径，必须在导出侧挂载 Python 进程与庞大的 PyTorch 运行时依赖，并在导出器内部维护跨多个历史 opset 的分支逻辑。`crates/onnx-torch-importer` 采取了更紧凑的工程边界：

- **纯 Rust、零 `unsafe`、无 Python/`libtorch`**：整个 crate 声明 `#![forbid(unsafe_code)]`，禁用默认 `session` feature（`default-features = false`）时可去掉 `onnx-runtime-session` 与 `clap`，仅保留 5 个工作区依赖（`onnx-runtime-ir`、`onnx-runtime-loader`、`onnx-runtime-shape-inference`、`onnx-runtime-optimizer` 与 `onnx-genai-metadata`）及 `half`/`serde`/`serde_json`/`thiserror`/`flate2` 等基础纯 Rust 依赖；启用默认 `session` feature 则额外提供 `ImportedProgram::into_session_builder()` 与独立 CLI（`inspect` / `convert` / `run`）。
- **单一目标 ONNX IR 14 / Opset 29**：每张导入图固定打标 `ir_version = 14` 与 `ai.onnx` opset 29（与 `onnx-genai-mobius` 共享 opset 29 目标；后者当前打标 IR 11）。导入器内部不维护多 opset 兼容分支，仓库也不提供向旧版 opset 降级的转换路径（`onnx-std::version::VersionConverter` 遇到更低目标 opset 会返回 `DowngradeUnsupported`）。
- **确定性与 fail-closed**：拒绝包含 pickle（`use_pickle: true`）、`custom_obj_*` 或 `opaque_obj_*` 的不安全载荷，拒绝未函数化的原地修改算子（`aten.*_`）；顶层图在单次导入中按 `(target, input summary)` 汇总所有不支持算子一次性报错（高阶子图在遇到首个不支持算子时立即返回单条 `UnsupportedOps`）。

## 二、六阶段导入管线

```mermaid
flowchart TB
    PT2[".pt2 ZIP32/ZIP64 归档"]
    S1["Stage 1: archive.rs<br/>纯 Rust ZIP32/ZIP64 解析 · 全量 CRC32 校验 · 大端/步幅/offset 权重解码 · 可选 zero_copy_mmap"]
    S2["Stage 2: schema.rs<br/>torch/_export/serde/schema.py (v8.x) 类型化反序列化"]
    S3["Stage 3: signature.rs<br/>输入/常量/状态签名分析 · SymInt 约束 · 复数拆分为 [..., 2]"]
    S4["Stage 4: builder.rs · promotion.rs · ops/<br/>PyTorch dtype 提升 · ATen/Prims/HOP/Complex/FFT/Special/Linalg → Opset 29 + pkg.torch.aten"]
    S5["Stage 5: lib.rs<br/>可选形状推断 · 可选优化 + StandardOpFusion · Graph::validate"]
    S6["Stage 6: metadata.rs<br/>状态端口 → 统一 v1 InferenceMetadata 合成与校验"]

    PT2 --> S1 --> S2 --> S3 --> S4 --> S5 --> S6
```

### 为什么需要自研 ZIP32/ZIP64 读取器（`archive.rs`）

PyTorch 的 `PyTorchFileWriter`（基于 `miniz`）写出的归档在 Central Directory 中常带 `version_needed = 0`、对 `STORED` 条目设置 data-descriptor 标志（`0x0808`），并在 Local File Header 中插入 `'FB'` 64 字节对齐填充字段。通用 Rust `zip` crate 会直接拒绝 `version_needed == 0`。

`archive.rs` 直接实现了纯 Rust ZIP32/ZIP64 Central Directory 与 Local File Header 读取器，同时支持 `STORED`（0）与有界 `DEFLATE`（8，经 `flate2`）解压、溢出检查字节范围计算以及对导入器读取的每个条目的完整 CRC32 校验（即使条目声明 CRC 为 `0` 亦严格比对，发现篡改或损坏立即拒绝），兼容 `torch.export.save()`、`package_pt2()`、标准 `zip` 工具以及超过 4 GiB 的 ZIP64 大模型归档。对于磁盘上未压缩（`STORED`）、小端、连续且零偏移的不可变权重/常量条目，调用方还可通过显式 opt-in 的 `ImportOptions::zero_copy_mmap = true`（默认为 `false` 以保留自包含内联权重）经 `WeightStore::map_external` 在同一份只读内存映射上完成解析、CRC32 校验并绑定为 `WeightRef::External`（避免打开两次文件导致的路径 TOCTOU 竞态；发生 `BufferMutation`/`ParameterMutation` 的可变状态初值始终保持 `WeightRef::Inline`）；启用该模式后，该映射并非文件快照，调用方必须在导入后的 `WeightStore` 及所有基于其构建的 session 存活期间保持磁盘上的 `.pt2` 文件不被删除或修改。

## 三、有状态模型：IR >= 4 可覆盖初始化器与 `InferenceMetadata` 合成

PyTorch `ExportedProgram` 通过 `OutputSpec::BufferMutation` 与 `OutputSpec::ParameterMutation` 表达跨步演化状态（例如滑窗缓冲、递归隐状态或可更新计数）。导入器将其无缝映射到两层原生契约：

1. **图层面（ONNX IR >= 4 可覆盖初始化器）**：
   - 为每个被修改的 buffer/parameter 经清洗与去重后生成一对唯一状态端口（记录在 `StatePortPair` 的 `input_name` / `output_name` 中，默认形态为 `state_in_*` / `state_out_*`），调用方应以 `StatePortPair` 暴露的实际名称为准；导入器同时将该输入注册为图输入（`graph.add_input`）并挂载初始权重（`graph.set_initializer`）。
   - 由于 `ir_version = 14 >= 4`，`Graph::is_constant_initializer` 对该值返回 `false`，保证 `ConstantFolding` 绝不内联或抹除状态输入。
   - 在 `onnx-runtime-session` 执行时（`executor/initializer_defaults.rs`），第 0 步省略状态输入会自动回填初始张量，第 1..N 步则由调用方把上一步的状态输出传回覆盖。
2. **元数据层面（`metadata.rs` → 统一 `v1` `InferenceMetadata`）**：
   - 当图包含有状态 I/O（或启用 `MetadataPolicy::Always`）时，自动合成单组件 `WorkflowSpec`、`WorkflowStateCell`（`Semantic` / `Session` / `Runtime` / `Exclusive` 租约）以及针对 rank `>= 1` 状态单元的 `serving.state_service.groups`。
   - 初始状态编码方面，均匀初值压缩为 `LiteralValue::Scalar`，非均匀初值仅在不超过 65,536 元素且数据类型/值可无损表示为元数据字面量时内联为 `LiteralValue::Elements`（超出上限或不可无损表达时会拒绝合成；若仅需在图中保留 IR >= 4 初始化器而跳过元数据合成，可设置 `ImportOptions::metadata_policy = MetadataPolicy::Never`）。
   - 合成文档统一写入 `onnx_genai_metadata::SCHEMA_VERSION`（`"v1"`，读取方规范化为 `v1.0`），并立即经过 `parse_metadata_json` 校验，确保产物与运行时消费方完全同源。

> [!important] 精确类型提升与数值语义保持
> `promotion.rs` 复现 PyTorch 的三层提升优先级（高维张量 > 0-D 标量张量 > Python 标量，以及 `float16 + bfloat16 -> float32`）。对于 `int64` 标量与有符号/无符号地板除（floor division），降级代码避免经由浮点往返，防止大整数精度丢失。

## 四、支持的算子降级范围与自动标准算子融合

`crates/onnx-torch-importer/src/ops/` 按算子域组织，所有内置降级路径均落在 `ai.onnx` opset 29（与 8 个 `pkg.torch.aten` opset 1 线性代数算子），**绝不主动发射 `com.microsoft` 算子**（由源码字面量守卫测试 `importer_source_emits_zero_com_microsoft_ops` 持续检查；调用方通过 `onnx_symbolic._symbolic*` 显式透传的外部自定义域节点除外）：

| 模块 | 支持范围 | 典型目标算子 |
|---|---|---|
| `symops` / `prims` / `factories` | 符号算术、`prims.*` 广播与归约、张量构造 | `Shape`、`Range`、`ConstantOfShape`、`EyeLike` |
| `core` / `embedding` / `nn` / `normalization` | 算术/位运算/比较、索引/scatter、线性/卷积/归一化/池化、4-D MHA/GQA SDPA | `Attention`（4-D）、`RMSNormalization`、`Swish`、`Celu`、`Mish`、`Trilu`、`Einsum`、`ScatterElements(mean)` |
| `hop` | `cond`、`while_loop`、`scan`（正/反向）、`invoke_subgraph`、`auto_functionalized(_v2)` | `If`、`Loop`、`Scan`（使用 `Graph::set_subgraph` 与词法捕获） |
| `sequences` | 列表/序列拆分与拼接、静态已知元数快路径 | `SequenceConstruct`/`At`/`Insert`/`Erase`/`Length`、`SplitToSequence`、`ConcatFromSequence`、`Split` |
| `quantized` | `quantized_decomposed`、伪量化、`torchao` affine/FP8/int4 weight-only（含单组 packed zero points 与非整除 `K` 切片） | 纯 opset 29 nibble 解包 + 分块 `QuantizeLinear`/`DequantizeLinear`（`axis` + `block_size` + `output_dtype`）+ `MatMul`（零 `com.microsoft::MatMulNBits`） |
| `vision` | 采样网格、`im2col`/`col2im` 折叠展开、可变形卷积、上采样（抗锯齿 `exclude_outside=1`/`cubic_coeff_a=-0.5`，拒绝抗锯齿 `align_corners=true`）、ROI、NMS、pixel shuffle/unshuffle | `GridSample`、`AffineGrid`、`Col2Im`、`Resize`（`axes`/`antialias`/`exclude_outside`/`cubic_coeff_a`）、`DeformConv`、`RoiAlign`、`MaxRoiPool`、`NonMaxSuppression`、`DepthToSpace`/`SpaceToDepth(CRD)` |
| `recurrent` | 多层/双向 `lstm`/`gru`/`rnn_tanh`/`rnn_relu`（含门控顺序重排，原生 CPU EP 全量执行） | `LSTM`、`GRU`（`linear_before_reset=1`）、`RNN` |
| `residual` | 按位类型重解释、对数累积和、距离矩阵（全 `p` 与 Gram `MatMul` 路径，零 `com.microsoft::CDist`）、精确整数/浮点 `TopK`、去重、分桶、统计与行列式 | `BitCast`、`LogCumSumExp`、`TopK`、`Unique`、`Compress`、`CenterCropPad`、`Det` |
| `complex` / `fft` | 打包 `[..., 2]` 复数算术/视图/矩阵乘/归约（含复数标量字面量）、1-D/2-D/N-D FFT、STFT 与窗函数 | `DFT`、`STFT`、`HannWindow`、`BlackmanWindow`、opset 29 原生 `HammingWindow`（默认 `0.54/0.46` 与自定义 `alpha`/`beta`） |
| `special` / `symbolic` / `linalg_std` | 特殊函数（Bessel、`lgamma`/`digamma`/`polygamma`/`zeta`/`igamma`、`ndtr`/`ndtri` 等）、`onnx_symbolic._symbolic*` 直通、标准范数/`multi_dot`/`tensordot`/`kron`/`gradient`/`trapezoid` | 标准 `ai.onnx` opset 29 组合与 `Einsum`、`BitCast` |
| `linalg` & `linalg_functions` | 矩阵求逆、Cholesky、三角/LU 求解、QR、SVD、Eigh 及派生算子（`slogdet`、谱/核范数、`pinv`、`matrix_rank`、`cond`、`lstsq` 的默认/`gelsy`/`gelsd`/`gelss` driver，拒绝 `gels`） | 8 个 **`pkg.torch.aten` opset 1** 算子（原生 CPU EP 分块 BLAS-3 与 CUDA EP NVRTC 双端直认），并为其中 5 个（`linalg_inv`、`linalg_solve_triangular`、`linalg_cholesky_ex`、`linalg_lu_factor_ex`、`linalg_lu_solve`）自动附加无捕获、多态的标准 opset 29 `graph.model_functions` 回退体 |

- **原生双端直认 + 5 算子可移植回退**：原生 CPU EP（分块 BLAS-3 SIMD/FMA）与 CUDA EP（运行时 NVRTC 内核）均直接认领全部 8 个 `pkg.torch.aten` 线性代数节点而不内联；对于附带 `FunctionProto` 的 5 个算子（`linalg_inv`、`linalg_solve_triangular`、`linalg_cholesky_ex`、`linalg_lu_factor_ex`、`linalg_lu_solve`），支持 model-local `FunctionProto` 及对应 opset 29 算子的通用 ONNX 运行时可内联执行（`linalg_qr`、`linalg_svd`、`linalg_eigh` 不附带回退函数体，需由支持该自定义算子的 EP 执行）。
- **导入期自动标准融合（`ImportOptions::optimize` + `fuse_standard_ops` + `run_shape_inference`，三者默认均为 `true`）**：当 `optimize` 与 `fuse_standard_ops` 同时开启时，Stage 5 运行 `onnx_runtime_optimizer::standard_fusion_passes()`（`GroupedMatMulTransposeFusion -> ConstantFolding -> DeadNodeElimination -> StandardOpFusion -> ConstantFolding -> DeadNodeElimination`），并在 `run_shape_inference` 为 `true` 时重跑形状推断。满足准入条件的分解模式会被融合为标准 `ai.onnx` 算子（`RotaryEmbedding`、`LinearAttention`、`RMSNormalization`、`LayerNormalization`、`Attention`、`Gelu`、`Swish`），整张导入图及 `convert` 导出的 `.onnx` 仍统一声明 `ai.onnx` opset 29（详见 [[architecture/Graph IR and Pattern Rewriter]]）。
- **未覆盖算子报错**：顶层图若仍遇到未实现的 ATen 算子，`ImportError::UnsupportedOps` 会按唯一 `(target, input summary)` 汇总并一次性明确报告（高阶子图在遇到首个不支持算子时立即返回）。

## 形式化来源

- [`docs/architecture/TORCH_IMPORTER.md`](../../docs/architecture/TORCH_IMPORTER.md)
- [`crates/onnx-torch-importer/src/lib.rs`](../../crates/onnx-torch-importer/src/lib.rs)
- [`crates/onnx-torch-importer/src/archive.rs`](../../crates/onnx-torch-importer/src/archive.rs)
- [`crates/onnx-torch-importer/src/signature.rs`](../../crates/onnx-torch-importer/src/signature.rs)
- [`crates/onnx-torch-importer/src/metadata.rs`](../../crates/onnx-torch-importer/src/metadata.rs)

## 相关笔记

- [[architecture/Crate Architecture]]
- [[architecture/Graph IR and Pattern Rewriter]]
- [[metadata/Metadata Driven Runtime]]
- [[architecture/Workflow Orchestration and Zero-Copy Loops]]
