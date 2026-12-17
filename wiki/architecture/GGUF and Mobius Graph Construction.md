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
updated: 2026-12-17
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
    META --> EXEC["直接导入执行: 原生 CPU / Native CUDA / HybridExperts / Plugin EP<br/>(导出图另可由支持 opset 29 FunctionProto 的运行时展开)"]
    VOCAB --> EXEC
```

核心不变量：

1. **架构选择完全归属 `onnx-genai-mobius::gguf`**（`crates/onnx-genai-mobius/src/gguf/mod.rs`）：引擎与 EP 层绝不按模型族名做分支判断；未实现的 `general.architecture`（如需要专属 AltUp/Laurel/PLE 构建器的 `gemma3n`）会立即以可操作错误拒绝，绝不悄悄按 `llama` 模板凑合构建。
2. **源权重绑定零拷贝**：Mobius 在导入阶段只生成逻辑图与 `BuiltModel.source_bindings: Vec<TensorBinding>`（记录存储 dtype、逻辑形状与打包格式），不复制或反量化原始权重字节，实际数据仍由 `AdmittedGgufGroup` 持有并直接绑定到运行时外部权重槽（执行阶段是否保持压缩或物化则取决于所选 EP 的能力与融合决策，详见 [[architecture/Quantization and Packed Formats]]）。
3. **无 `unsafe` 与有界资源**：`onnx-genai-mobius` 声明 `#![forbid(unsafe_code)]`，并在构建入口强制执行 `BuildOptions` 粗粒度上限（`max_layers`、`max_tensors`、`max_nodes`、`max_inline_bytes`）。
4. **结构审查与可执行准入分离**：仅做离线图结构检查时调用 `inspect_headers(&GgufIndex, ...)`，返回 `HeaderInspection` 及显式 `unvalidated_source_values` 列表；引擎实际执行必须调用 `resolve(&AdmittedGgufGroup, ...)`，确保参与图构造的数值事实（如 RoPE 频率缩放因子）与执行期承载权重的分片组同源。

## 二、九大 `ResolvedKind` 拓扑构建器与架构覆盖矩阵

`resolve_header_topology()` 将除显式拒绝的 `gemma3n`（需专属 AltUp/Laurel/PLE 构建器）之外的受支持 `llama.cpp` `general.architecture` 映射到九类共享的强类型构建器（另提供独立的多模态、推测解码侧车与决策/向量嵌入入口）：

| `ResolvedKind` / 入口 | 对应源码模块 | 覆盖的典型架构与拓扑特征 |
|---|---|---|
| `Dense` (`DenseDecoder`) | `gguf/{dense,modern_dense,modern_moe,...}.rs` + `models/dense.rs` | 经典与现代稠密/MoE 解码器：经典/专用前端（`llama`、`qwen`/`qwen2`/`qwen3`/`qwen3moe`、`gemma`/`gemma2`、`phi2`/`phi3`、`gpt2`/`gptneox`/`gptj`、`olmo`/`olmo2`/`olmoe`、`starcoder`/`starcoder2`、`stablelm`、`command-r`、`mpt`、`internlm2`、`orion`、`exaone`、`minicpm`、`granite`、`jais2`、`arcee`、`deci` 等）、`modern_dense.rs`（`gemma3`、`cohere2`、`mistral3`、`smollm3`、`exaone4`、`olmo3`、`glm4`/`chatglm`、`apertus`、`nanbeige`、`qwen2vl`/`qwen3vl`、`pockettts`/`qwen3tts`/`talkie`/`gemma4-assistant` 等）以及 `modern_moe.rs`（`llama4`、`gpt-oss`、`glm4moe`、`minimax-m2`/`minimax-01`/`minimax-m3`、`bailingmoe`/`bailingmoe2`、`dbrx`、`arctic`、`grok`、`afmoe`、`cohere2moe`、`exaone-moe`、`qwen3vlmoe`、`step35`、`smallthinker`、`grovemoe` 等） |
| `Sequential` (`SequentialHybrid`) | `gguf/{deepseek2,modern_hybrid,qwen35,qwen2moe,minicpm5_moe}.rs` + `models/sequential_hybrid.rs` | 逐层异构与低秩/状态空间混合架构：`deepseek2.rs`（`deepseek2`、`mistral4`、`minicpm3`、`plm`）、`modern_hybrid.rs`（`mamba`、`jamba`、`mamba2`、`lfm2`/`lfm2moe`、`nemotron_h`/`nemotron_h_moe`、`granitehybrid`、`falcon-h1`、`bamba`、`plamo2`、`zaya1`、`clover_moe`、`zonos3` 等），以及 `qwen35`/`qwen35moe`/`qwen3next`、`qwen2moe`、`minicpm5_moe` |
| `Encoder` (`NonCausalEncoder`) | `gguf/encoder.rs` + `models/encoder.rs` + `engine/prepared_embedding.rs` | Mobius 图构建器覆盖非因果双向编码器、T5 与 TTS/ASR 变体（`bert`、`modern-bert`、`nomic-bert`、`nomic-bert-moe`、`neo-bert`、`jina-bert-v2`、`jina-bert-v3`、`eurobert`、`gemma-embedding`、`gemma-embedding2`、`llama-embed`、`t5encoder`、`t5`、`kokoro` ALBERT 共享层音素编码器、`tiny-voca` 7-tap 深度可分离卷积 TTS 编码器、`cohere_asr_v2` 融合 QKV/部分 RoPE 交叉注意力 ASR 解码器）及 4 种掩码扩散模型（`dream`、`llada`、`llada-moe`、`rnd1`，输出全序列 logits），支持 `TokenIds`/`InputsEmbeds` 双输入源、后/前/双归一化、独立 Q/K 归一化、对称 ALiBi、独立 SWA RoPE 缩放、T5 相对位置偏置桶、PLE 与路由 MoE。引擎直接导入路径中，`prepared_embedding.rs` 调用 `build_encoder` 为池化编码器合成 `profiles.embedding` 直连 `Engine::embed` / `/v1/embeddings`（显式拒绝 `pooling_type=RANK`/`NONE`），不含掩码扩散与 T5/ASR 解码器工作流 |
| `Rwkv` (`RwkvDecoder`) | `gguf/rwkv.rs` + `models/rwkv.rs` | RWKV-6 与 RWKV-7 递归解码器（`rwkv6`、`rwkv6qwen2`、`rwkv7`、`arwkv7`），经 `ai.ggml::{RwkvWkv6, GatedLinearAttn, RwkvWkv7}` 发射定容递归状态端口（`past_state.{i}.rwkv_shift` / `rwkv_wkv`），对齐上游 `v_first` 残差混合与 `Max(Sqrt(sum(k^2)), 1e-12)` L2 归一化 |
| `DsaMhc` (`DsaMhcDecoder`) | `gguf/dsa_mhc.rs` + `models/dsa_mhc.rs` + `ir/ai_ggml/sparse_attention.rs` | 17 种 DSA（DeepSeek 稀疏注意力）、流形约束超连接（mHC）与 KDA（Kimi Delta Attention）架构（`deepseek32`、`glm-dsa`、`mistral-large4`、`dots3note`、`kimi-linear`/`kimi-k3`/`kimi-k31`、`bailingmoe3`、`deepseek4`/`deepseek41`、`glm5-next`、`hy_v4`/`hy_v4_flash`、`xing4_0`、`raon1`、`metis16`、`clef2`），经 `ai.ggml::{LightningIndexer, Dsv4HcComb, Dsv4HcPre, Dsv4HcPost}` 与 opset 29 `LinearAttention(gated_delta)` + `CausalConvWithState` 构建，独立管理有界 `idx_k` 索引状态组 |
| `WavTokenizer` (`WavTokenizerDecoder`) | `gguf/wavtokenizer.rs` + `models/wavtokenizer.rs` | `wavtokenizer-dec` 音频编解码器解码网络（Conv1D stem + PosNet ResNet/Attention 块 + ConvNeXt 块 + `conv_post`） |
| `Gemma4` | `gguf/gemma4.rs` + `models/gemma4.rs` | Google Gemma 4 全系列：Dense（31B/12B）、MoE（26B-A4B）与 Edge（E2B/E4B，含 Per-Layer Embeddings、滑动窗口与跨层 KV 共享） |
| `Lfm3` | `gguf/lfm3.rs` + `models/lfm3.rs` | LFM3 专用混合架构拓扑与状态端口契约；当启用 `prefer_fixed_qsa` 且有效上下文长度落在 `1..=131_072` 时，经 `Lfm3::build_with_fixed_kv` 发射 opset 24 `TensorScatter`（`mode="linear"`, `axis=2`, `StateAliasing::Permitted`）定容 KV 与精确因果/滑动窗口掩码，否则回退为 append 或有界窗口 KV |
| `Hybrid` (`HybridBackbone`) | `gguf/{qwen4exp,qwen4exp_facts}.rs` + `models/{hybrid,hybrid_causal,hybrid_mtp}.rs` | `qwen4exp` 混合稀疏/递归解码器，支持固定容量 QSA / 稀疏 QSA、`valid_tokens` 右填充掩码以及 MTP 推测解码导出 |
| 侧车与全多模态 `mmproj` 入口 | `gguf/{eagle3,dflash,mmproj,clip,audio_mmproj,audio_codec,causal_audio,depthformer,omni}.rs` + `engine/prepared_image.rs` | `build_eagle3_sidecar`、`build_dflash2_sidecar`（可零拷贝复用 `trunk_group` 词表权重）与 `build_qwen4_mtp_sidecar`；多模态 `MmprojFrontend` 统一路由四类伴随器——`Vision`（`clip.rs`：CLIP/LLaVA、SigLIP、Gemma 3/4V、Qwen2/2.5/3-VL 2D RoPE 与 2×2 空间合并、Pixtral/Mistral3、InternVL、Llama4、Idefics3/SmolVLM、MiniCPMV 等，支持 `pkg.gguf` 量化权重、多图批处理与 `OpBuilder::check_inline_budget` 预检，对未实现的正 `n_wa_pattern` 窗口注意力（含相关 Qwen2.5-VL 侧车）及 DeepStack fail closed）、`Audio`（`audio_mmproj.rs`：Whisper/Ultravox、Qwen2A、Qwen3A 100 帧分块 Conv2D、Conformer/Parakeet、Gemma4A、Higgs-Audio、Voxtral 等，按 `AudioPreprocessKind` 驱动 log-mel 预处理并在配对工作流中显式拒绝 `RawWaveform`）、`VisionAndAudio` 与独立挂载的 `RealtimeAudio`；配对视觉/音频伴随工作流（`prepared_image.rs`）共用同一份零拷贝 mmap 伴随文件，通过 `Loop.setup` 内 `WorkflowStep::Branch`（按 `image.present`/`audio.present`）跳过缺省模态，以模态作用域 `allowed_extra_prefixes` 对未消费权重 fail closed，并暴露 `Engine::{image_request, audio_request, multimodal_request}` |
| 决策模型入口（`/v1/systemone`） | `gguf/decision.rs` + `models/decision.rs` + `engine/prepared_decision.rs` | 裸 GGUF 仅 prefill 非生成式决策模型（`Kev-4B`、`vllm-d3-*`、`pplx-decider`、统一温度 `openjev`）：通过 `ResolvedDecoder::build_decision` 生成无 KV 输出的仅 prefill 图（`input_ids` 与 `option_count` 仍为动态维度；`DecisionHeadSpec::KevPointer` 通过 `CumSum + Where + ScatterElements(add) + Slice` 规避数据相关 `NonZero` 标记压缩，`LogitLabels` 仅投影末 token），合成 `profiles.decision` 统一 `v1` 元数据并直连 `Engine::decide` 与 `POST /v1/systemone` |

> [!note] 模型级元属性回写与可选输出端口
> `ResolvedDecoder::build_with_hybrid_extras()` 会把可格式化的 GGUF `general.*` 键值（跳过滤除超长数组或非有限浮点，并对已识别的 `general.file_type` ID 写入规范 `llama_ftype` 名称 `ai.ggml.gguf.general.file_type_name`）连同可用时的 `n_ctx_train`、`n_embd`、`n_vocab`、`n_params`、`size` 写入 `graph.model_metadata_props`，并支持按 `logits_indices_input` 仅计算选中查询行的词表投影，避免全序列 logits 展开开销。

## 三、`pkg.gguf` 可移植函数打包与双轨执行

Mobius 构造模型时严格使用标准 ONNX opset 29 算子（`DequantizePacked`、`Transpose`、`MatMul`、`Gemm`、`Gather`、`GroupedMatMul`、`Cast`），绝不发射任何 EP 私有算子（`pkg.nxrt._private.*`）。在 `build_with_hybrid_extras()` 末尾调用 `package_gguf_functions(&mut built.graph)`，就地完成可移植打包：

- **识别并封装高频权重消费链**：将打包权重及半精度权重上的 `DequantizePacked -> Transpose -> MatMul/Gemm`、`DequantizePacked -> Gather`、`DequantizePacked -> GroupedMatMul` 等组合重写为 `pkg.gguf` 域调用节点，并经 `onnx_runtime_ir::gguf_functions` 把对应的标准 opset 29 `FunctionProto` 函数体写入 `graph.model_functions`。
- **直接导入 vs 导出图回退**：`PreparedImport::prepare()` 的直接 GGUF 导入路径明确拒绝 ORT，经 `NativeDecodeDevice::supports_bare_gguf_import()` 准入原生 CPU、Native CUDA（`native-cuda` 特性启用时，且在源准入前先验证 CUDA 设备可用性、保留底层驱动初始化错误且不做静默 CPU 回退）、HybridExperts 或 Plugin 放置（暂不包含 `TrustedDevicePlugin`）；在 Native CUDA 上，裸 GGUF 已支持**单图 decode capture**（`captures=1, fallbacks=0`，结合 CUDA `Squeeze`/`Identity`/`Flatten`/`Unsqueeze` 零拷贝 `view_outputs()`、标准 `attention_mask` + `logits_indices` EP 无关绑定、按 batch ragged `derive_len`/`dev_len` 注意力与 `onnx-runtime-session` 的 `streaming_free_pool` 流式瞬态缓冲复用，在 Windows RTX 4060 Laptop GPU 上以 `profile_native --ep cuda --steady` 运行 `Qwen3-1.7B-Q4_K_M` 时整程峰值已提交 VMM VRAM 为 `1194 MiB`，较此前 `4530 MiB` 的 prefill 峰值大幅下降），并对缺省 `attention_mask` 与混合全局/滑动窗口注意力图（如 Gemma 3）支持 mask-optional 单步解码与符号 KV 维度协调（无 mask 模型允许无 fixed-state 绑定的单行事务，显式拒绝 ragged 多行批处理与多行独立事务）；在 EP 无关的 Mobius 图构建层，`modern_hybrid.rs` 在 `LFM2`/`LFM2-MoE` 缺省 `output_norm.weight` 且存在 `token_embd_norm.weight` 时条件回落到后者。支持对应 `pkg.gguf` 算子的 EP 可直接认领融合执行（即便设置为 `OptimizationLevel::None`），未被 EP 认领的调用可回退展开标准函数体（而独立的 `pkg.gguf::Dequantize` 节点仍按语义物化反量化输出）。导出后的 `.onnx` 图在同时支持 model-local `FunctionProto` 与对应 opset 29 算子（含 `DequantizePacked`）的通用运行时上亦具备完整语义定义。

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
- 相关笔记：[[architecture/Quantization and Packed Formats]] · [[architecture/PyTorch PT2 Pure-Rust Importer]] · [[architecture/Graph IR and Pattern Rewriter]] · [[prompting/Tool-Call Protocols and Dialects]] · [[execution/CPU Execution Provider]]
