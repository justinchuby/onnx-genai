---
title: GGUF and Mobius Graph Construction
aliases:
  - GGUF Importer
  - Mobius Graph Construction
  - GGUF 与 Mobius 图构建
tags:
  - architecture
  - gguf
  - mobius
  - importer
  - tokenizer
status: maintained
lang: zh-CN
created: 2026-12-16
updated: 2026-12-16
---

# GGUF and Mobius Graph Construction

本篇解释单个或多个 `.gguf` 分片如何在不解包权重、不在引擎层硬编码模型族名的前提下，经由 `onnx-runtime-loader`、`onnx-genai-mobius` 与 `onnx-genai-model-io` 直接降级为标准 ONNX opset 29 + `pkg.gguf` 可执行图、统一 `v1` 元数据与精确分词器资产。

## 一、设计原则与端到端链路

```mermaid
flowchart TB
    GGUF[".gguf 分片组<br/>AdmittedGgufGroup (零拷贝 mmap / 字节跨度)"]
    GGUF --> RES["onnx-genai-mobius::gguf::resolve<br/>按 general.architecture 类型化分派 (无盲目 LLAMA 回退)"]
    RES --> VAL["source_values::admit<br/>从同一已准入分片组校验原位 F32 旋转因子"]
    VAL --> BUILD["ResolvedDecoder::build_with_hybrid_extras<br/>生成 BuiltModel (opset 29 IR · DecoderAbi · Vec&lt;TensorBinding&gt;)"]
    BUILD --> PKG["package_gguf_functions<br/>将打包/半精度消费链就地重写为 pkg.gguf model-local FunctionProto"]
    PKG --> META["onnx-genai-engine::prepared_import<br/>合成统一 v1 InferenceMetadata + 产物/状态 SHA-256 身份指纹"]
    GGUF --> VOCAB["onnx-genai-model-io::gguf_vocabulary<br/>显式算法契约 (byte-BPE / SPM-BPE / SentencePiece / WordPiece / Unigram)"]
    META --> EXEC["直接导入执行: 原生 CPU / HybridExperts / Plugin EP<br/>(导出图另可由支持 opset 29 FunctionProto 的运行时展开)"]
    VOCAB --> EXEC
```

核心不变量：

1. **架构选择完全归属 `onnx-genai-mobius::gguf`**（`crates/onnx-genai-mobius/src/gguf/mod.rs`）：引擎与 EP 层绝不按模型族名做分支判断；未实现的 `general.architecture`（如需要专属 AltUp/Laurel/PLE 构建器的 `gemma3n`）会立即以可操作错误拒绝，绝不悄悄按 `llama` 模板凑合构建。
2. **源权重绑定零拷贝**：Mobius 在导入阶段只生成逻辑图与 `BuiltModel.source_bindings: Vec<TensorBinding>`（记录存储 dtype、逻辑形状与打包格式），不复制或反量化原始权重字节，实际数据仍由 `AdmittedGgufGroup` 持有并直接绑定到运行时外部权重槽（执行阶段是否保持压缩或物化则取决于所选 EP 的能力与融合决策，详见 [[architecture/Quantization and Packed Formats]]）。
3. **无 `unsafe` 与有界资源**：`onnx-genai-mobius` 声明 `#![forbid(unsafe_code)]`，并在构建入口强制执行 `BuildOptions` 粗粒度上限（`max_layers`、`max_tensors`、`max_nodes`、`max_inline_bytes`）。
4. **结构审查与可执行准入分离**：仅做离线图结构检查时调用 `inspect_headers(&GgufIndex, ...)`，返回 `HeaderInspection` 及显式 `unvalidated_source_values` 列表；引擎实际执行必须调用 `resolve(&AdmittedGgufGroup, ...)`，确保参与图构造的数值事实（如 RoPE 频率缩放因子）与执行期承载权重的分片组同源。

## 二、六大 `ResolvedKind` 拓扑构建器与架构矩阵

`resolve_header_topology()` 将 `general.architecture` 映射到六类共享的强类型构建器（另提供独立的多模态、推测解码侧车与决策/向量嵌入入口）：

| `ResolvedKind` / 入口 | 对应源码模块 | 覆盖的典型架构与拓扑特征 |
|---|---|---|
| `Dense` (`DenseDecoder`) | `gguf/{dense,modern_dense,modern_moe,...}.rs` + `models/dense.rs` | 经典与现代稠密/MoE 解码器：27 种经典/专用前端（`llama`、`qwen`/`qwen2`/`qwen3`/`qwen3moe`、`gemma`/`gemma2`、`phi2`/`phi3`、`gpt2`/`gptneox`、`olmo`/`olmo2`/`olmoe`、`starcoder`/`starcoder2`、`stablelm`、`command-r`、`mpt`、`internlm2`、`orion`、`exaone`、`minicpm`、`granite`、`jais2`、`arcee`、`deci`）、`modern_dense.rs` 38 种现代稠密/VLM 文本架构（`gemma3`、`cohere2`、`mistral3`、`smollm3`、`exaone4`、`olmo3`、`glm4`/`chatglm`、`apertus`、`nanbeige`、`qwen2vl`/`qwen3vl`、`spark2_5`、`domynedge` 等）以及 `modern_moe.rs` 30 种 MoE 架构（`llama4`、`gpt-oss`、`glm4moe`、`minimax-m2`、`bailingmoe`/`bailingmoe2`、`dbrx`、`arctic`、`grok`、`afmoe`、`cohere2moe`、`exaone-moe`、`qwen3vlmoe`、`step35`、`smallthinker` 等） |
| `Sequential` (`SequentialHybrid`) | `gguf/{deepseek2,modern_hybrid,qwen35,qwen2moe,minicpm5_moe}.rs` + `models/sequential_hybrid.rs` | 逐层异构与低秩/状态空间混合架构：`deepseek2.rs` 4 种 MLA 架构（`deepseek2`、`mistral4`、`minicpm3`、`plm`）、`modern_hybrid.rs` 10 种混合 SSM/注意力架构（`mamba`、`jamba`、`mamba2`、`lfm2`/`lfm2moe`、`nemotron_h`/`nemotron_h_moe`、`granitehybrid`、`falcon-h1`、`bamba`），以及 `qwen35`/`qwen35moe`/`qwen3next`、`qwen2moe`、`minicpm5_moe` |
| `Encoder` (`NonCausalEncoder`) | `gguf/encoder.rs` + `models/encoder.rs` + `engine/prepared_embedding.rs` | Mobius 图构建器覆盖 13 种非因果双向编码器与 T5（`bert`、`modern-bert`、`nomic-bert`、`nomic-bert-moe`、`neo-bert`、`jina-bert-v2`、`jina-bert-v3`、`eurobert`、`gemma-embedding`、`gemma-embedding2`、`llama-embed`、`t5encoder`、`t5` 含编码器与交叉注意力因果解码器构建）及 4 种掩码扩散模型（`dream`、`llada`、`llada-moe`、`rnd1`，输出全序列 logits），支持后/前/双归一化、独立 Q/K 归一化、对称 ALiBi、独立 SWA RoPE 缩放、T5 相对位置偏置桶、PLE 与路由 MoE。引擎直接导入路径中，`prepared_embedding.rs` 调用 `build_encoder` 为池化编码器合成 `profiles.embedding` 直连 `Engine::embed` / `/v1/embeddings`（显式拒绝 `pooling_type=RANK`/`NONE`），不含掩码扩散与 T5 解码器工作流 |
| `Gemma4` | `gguf/gemma4.rs` + `models/gemma4.rs` | Google Gemma 4 全系列：Dense（31B/12B）、MoE（26B-A4B）与 Edge（E2B/E4B，含 Per-Layer Embeddings、滑动窗口与跨层 KV 共享） |
| `Lfm3` | `gguf/lfm3.rs` + `models/lfm3.rs` | LFM3 专用混合架构拓扑与状态端口契约 |
| `Hybrid` (`HybridBackbone`) | `gguf/{qwen4exp,qwen4exp_facts}.rs` + `models/{hybrid,hybrid_causal,hybrid_mtp}.rs` | `qwen4exp` 混合稀疏/递归解码器，支持固定容量 QSA / 稀疏 QSA、`valid_tokens` 右填充掩码以及 MTP 推测解码导出 |
| 侧车与多模态入口 | `gguf/{eagle3,dflash,clip,mmproj,audio_codec,causal_audio,depthformer,omni}.rs` | `build_eagle3_sidecar` 与 `build_dflash2_sidecar`（可接收 `trunk_group` 零拷贝复用缺省的 `token_embd.weight`/`output.weight`）；`build_qwen4_mtp_sidecar`（仅接收所选分片组，缺省 `output.weight` 时绑定该组词表嵌入）；以及视觉/音频前端 |
| 决策模型入口（`/v1/systemone`） | `gguf/decision.rs` + `models/decision.rs` + `engine/prepared_decision.rs` | 裸 GGUF 仅 prefill 非生成式决策模型（`Kev-4B`、`vllm-d3-*`、`pplx-decider`、统一温度 `openjev`）：通过 `ResolvedDecoder::build_decision` 生成无 KV 输出的仅 prefill 图（`input_ids` 与 `option_count` 仍为动态维度；`DecisionHeadSpec::KevPointer` 通过 `CumSum + Where + ScatterElements(add) + Slice` 规避数据相关 `NonZero` 标记压缩，`LogitLabels` 仅投影末 token），合成 `profiles.decision` 统一 `v1` 元数据并直连 `Engine::decide` 与 `POST /v1/systemone` |

> [!note] 模型级元属性回写与可选输出端口
> `ResolvedDecoder::build_with_hybrid_extras()` 会把可格式化的 GGUF `general.*` 键值（跳过滤除超长数组或非有限浮点，并对已识别的 `general.file_type` ID 写入规范 `llama_ftype` 名称 `ai.ggml.gguf.general.file_type_name`）连同可用时的 `n_ctx_train`、`n_embd`、`n_vocab`、`n_params`、`size` 写入 `graph.model_metadata_props`，并支持按 `logits_indices_input` 仅计算选中查询行的词表投影，避免全序列 logits 展开开销。

## 三、`pkg.gguf` 可移植函数打包与双轨执行

Mobius 构造模型时严格使用标准 ONNX opset 29 算子（`DequantizePacked`、`Transpose`、`MatMul`、`Gemm`、`Gather`、`GroupedMatMul`、`Cast`），绝不发射任何 EP 私有算子（`pkg.nxrt._private.*`）。在 `build_with_hybrid_extras()` 末尾调用 `package_gguf_functions(&mut built.graph)`，就地完成可移植打包：

- **识别并封装高频权重消费链**：将打包权重及半精度权重上的 `DequantizePacked -> Transpose -> MatMul/Gemm`、`DequantizePacked -> Gather`、`DequantizePacked -> GroupedMatMul` 等组合重写为 `pkg.gguf` 域调用节点，并经 `onnx_runtime_ir::gguf_functions` 把对应的标准 opset 29 `FunctionProto` 函数体写入 `graph.model_functions`。
- **直接导入 vs 导出图回退**：`PreparedImport::prepare()` 的直接 GGUF 导入路径明确拒绝 ORT，仅准入原生 CPU、HybridExperts 或 Plugin 放置；支持对应 `pkg.gguf` 算子的 EP 可直接认领融合执行（即便设置为 `OptimizationLevel::None`），未被 EP 认领的调用可回退展开标准函数体（而独立的 `pkg.gguf::Dequantize` 节点仍按语义物化反量化输出）。导出后的 `.onnx` 图在同时支持 model-local `FunctionProto` 与对应 opset 29 算子（含 `DequantizePacked`）的通用运行时上亦具备完整语义定义。

## 四、准备产物与可移植状态身份指纹

引擎在内存中完成直接 GGUF 导入后，由 `prepared_import.rs`、`prepared_decision.rs` 与 `prepared_embedding.rs` 共用 `hash_gguf_shared_compiler_sources` 计算 32 字节 SHA-256 身份摘要（`imported.identity`，用于准备产物识别与可移植状态一致性校验，而非磁盘图缓存查表键），将以下输入全部纳入 framed digest：

1. **Mobius 编译器与 `pkg.gguf` 函数目录源码**：`gguf::compiler_source_inputs()`、`onnx_genai_mobius::compiler_source_inputs()` 以及 `onnx-runtime-ir/src/gguf_functions.rs`（`include_bytes!` 覆盖全部 text-decoder 前端、`nn/` 积木与打包逻辑，并由单元测试 `compiler_source_inputs_covers_all_gguf_decoder_sources` 逐字节校验嵌入内容与磁盘源码一致、无新增文件遗漏）。
2. **GGUF 分词器源码**：无论采用原始 GGUF 词表还是嵌入式 Hugging Face JSON，均哈希 `gguf_vocabulary.rs`、`gguf_byte_bpe.rs`、`gguf_token_attributes.rs`、`gguf_sentencepiece_asset.rs`、`gguf_sentencepiece.rs` 与 `tokenizer_model.rs`（因各路径均依赖其中的 Byte-BPE、token 属性与 SentencePiece 解析/切分逻辑）。
3. **源分片、伴随配置、Adapter 声明与规范化元数据**：按 `source_order` 哈希全部 GGUF 分片摘要、伴随配置（如 `gemma2` companion config）、启动期 LoRA adapter 的服务声明与合格源角色摘要（`product.identity()` + `engine/gguf_adapters.rs`，非 adapter 权重因子字节）以及规范化 `InferenceMetadata` 文档。

只要上述任意源码、分片或元数据契约发生变化，准备产物与可移植状态的身份指纹即同步变更，防止跨版本状态误复用。

## 五、GGUF 分词器导入（`gguf_vocabulary.rs`）

`crates/onnx-genai-model-io/src/gguf_vocabulary.rs` 依据显式 `tokenizer.ggml.model` 与 `tokenizer.ggml.pre` 元数据契约构建原生分词器（遵循 `llama.cpp` `llama-vocab.cpp` 正则与标志语义，绝不靠文件名或模型名猜测）：

- **Byte-BPE 体系**：覆盖数十种 `tokenizer.ggml.pre` 配置文件（`gpt-2`、`llama3`/`llama4`、`qwen2`、`gpt-4o`/`o200k_base`、`tekken`/`tekken-num3`/`pixtral`、`deepseek-v3`/`deepseek-llm`、`glm4`/`glm5`/`chatglm-bpe`、`bailingmoe`/`bailingmoe2`、`minimax-m2`、`cohere2moe`/`tiny_aya`、`spark2_5`、`domyn-edge` 等），显式区分 `ignore_merges`、`add_bos`、`clean_spaces` 与 `clear_default_bos`（避免 `glm4`/`glm5`/`chatglm-bpe`/`inkling2` 在缺省 BOS 元数据时错误补入 token）。
- **Raw-UTF-8 SPM-BPE 与 SentencePiece**：对 `gemma4`、`sarvam-moe`、`domyn-small`、`mmbert` 启用 `spm_metaspace`（`byte_encode = false`）并结合 `<0x00>` byte-fallback 与 `gguf_token_attributes.rs` 的逐 token 属性解析；原生 SentencePiece 词表则经 `gguf_sentencepiece_asset.rs` 装配。
- **WordPiece（`bert`）与 Unigram（`t5`）**：针对非因果编码器与 T5 系列支持 GGUF `▁`/续词前缀映射、`[CLS]`/`[SEP]` 与 EOS 后处理以及预编译 charsmap / 空白归一化。

## 形式化来源

- `crates/onnx-genai-mobius/src/gguf/mod.rs` — 架构分派、`ResolvedDecoder`、侧车入口与 `compiler_source_inputs()` 完整性测试
- `crates/onnx-genai-mobius/src/gguf/package_functions.rs` — `pkg.gguf` model-local `FunctionProto` 就地打包
- `crates/onnx-genai-mobius/src/gguf/{modern_dense,modern_moe,modern_hybrid,deepseek2,gemma4}.rs` — 各类 GGUF 架构前端定义
- `crates/onnx-genai-engine/src/engine/prepared_import.rs` — GGUF 直接导入与编译器身份指纹计算
- `crates/onnx-genai-model-io/src/{gguf_vocabulary,gguf_token_attributes,gguf_sentencepiece_asset}.rs` — GGUF 分词器导入契约
- 相关笔记：[[architecture/Quantization and Packed Formats]] · [[architecture/PyTorch PT2 Pure-Rust Importer]] · [[architecture/Graph IR and Pattern Rewriter]] · [[execution/CPU Execution Provider]]
