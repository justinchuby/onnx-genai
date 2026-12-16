---
title: Constrained Decoding and Sampling
aliases:
  - 约束解码与采样管线
  - Structured Output and Sampling
tags:
  - architecture
  - sampling
  - constrained-decoding
  - gbnf
  - llguidance
status: maintained
lang: zh-CN
created: 2026-12-16
updated: 2026-12-16
---

# Constrained Decoding and Sampling

> [!summary] 本文回答的问题
> 一条生成请求的原始 logits 如何经过强制安全/语法约束、可重排采样阶段与设备端快速采样，在保证确定性、通道投影与资源有界的前提下选出下一个 token？

在 `onnx-genai-engine` 中，从模型前向得到的词表维度 logits 到最终提交的 `TokenId`，并不是一段随意的后处理脚本，而是由**强制契约段**、**可配置采样管线**与**有界语法状态机**共同组成的一条严格分层流水线。

## 一、处理器链的两段式结构与执行时序

`processors.rs::build_processor_chain` 将所有 logits 处理器按“不可绕过的强制段”与“可重排的采样段”清晰切分，分界点是 `ProcessorChain::begin_optional_stages()`。需要注意的是，**处理器注册顺序**与**单步解码执行时序**并不完全等同：设备端快速采样在进入主机 logits 处理器之前按等价证明直接分流；而在主机路径上，稀疏词表掩码包裹整条处理器链，停止/时间/缩进观测器则在 token 提交并解码后检查已提交输出：

```mermaid
flowchart LR
  L[Raw Logits] --> D{Device SampleLogits<br/>route & params admitted?}
  D -->|Yes| DS[Plugin EP SampleLogits]
  D -->|No: Host path| VM1[Defined-Token<br/>Vocab Mask]
  VM1 --> B[LogitBiasProcessor]
  B --> C[ConstraintProcessor<br/>Grammar / Channel XML]
  C --> R[Reasoning Budget<br/>Forced Closer]
  R --> SEP{begin_optional_stages}
  SEP -->|Mirostat| M[Temperature -> Mirostat]
  SEP -->|Ordered Pipeline| S[SamplerSequence<br/>Penalties / Dry / Warpers]
  S --> AP[AdaptiveP terminal?]
  M --> VM2[Post-Chain<br/>Vocab Mask]
  AP --> VM2
  VM2 --> T[Greedy / Categorical Sampler]
  DS --> COM[Commit & Decode Token]
  T --> COM
  COM --> OBS[Post-Commit Observers<br/>Time / Indent / StopSequence]
```

1. **强制契约段（不可通过自定义 `sampler_order` 省略或重排）**：
   - 稀疏定义词表掩码（`logits.rs`）：当模型输出词表为稀疏集合时，在处理器链前后屏蔽未定义 token ID；
   - `LogitBiasProcessor`：施加显式 token 偏置或硬禁用（`LogitBias::Ban`），且在启用 `reasoning_budget` 时前置校验不得禁用任何强制闭合 token；
   - `ConstraintProcessor`：执行语法掩码与通道协议校验（若启用 `channel_xml` 响应投影且未声明外部约束，仍会自动附加 `(?s:.*)` 通道状态机约束以保证工具/通道封包合法；若与原始字节流语法共存，还会追加独立的协议帧约束）；
   - `reasoning_budget` 处理器：在推理预算耗尽时强制注入闭合序列；
   - 提交后输出观测器（`append_output_observers`）：虽然在链构造阶段注册，但实际在 `decode_loop.rs` 提交并解码 token 之后按统一优先级检查 `PredictionTimeLimit`、`IndentationLimit` 与 `StopSequenceProcessor`，通过 `ProcessorSignal` 发出停止信号（因此停止词与长度上限可以合法截断未闭合的 JSON，只有语法 EOS 才要求完整值）。
2. **可选采样段（`begin_optional_stages()` 之后）**：
   - **Mirostat 模式**（非 greedy 或有自定义采样器时）：与 llama.cpp 对齐，替换有序 warper 列表，固定执行 `Temperature`（当 `temperature != 1.0`）后接 `MirostatProcessor`；
   - **有序采样管线（`SamplerSequence`）**：最多允许 64 个阶段，默认顺序 `SamplerSequence::DEFAULT` 为 10 个阶段：
     `Penalties` → `Dry` → `TopNSigma` → `TopK` → `TypicalP` → `TopP` → `MinP` → `TopA` → `Xtc` → `Temperature`；
   - **Greedy 例外规则**：当请求显式指定 `greedy = true` 且无自定义采样器时，引擎跳过随机 warper（如 `TopK`/`TopP`/`MinP`/`Xtc` 等），但仍保留 `Penalties` 与 `Dry` 惩罚阶段（它们会影响最终最高分 token）；而在非 greedy 管线中，若 `SamplerStage::Temperature` 结合动态温度算出的**有效温度**为 `0`，它会在声明位置将分布折叠为点质量；
   - 若非 greedy 管线声明了 `AdaptiveP` 且 `target >= 0.0`，无论它在列表中的书写位置如何，都统一作为终段选择器追加到末尾。

> [!important] 硬契约与软采样的隔离
> 用户自定义的 `samplers` 顺序只能重排可选采样阶段，**无法**绕过定义词表掩码、`logit_bias`、语法约束、通道帧状态机、推理闭合预算或提交后的停止词检查。

## 二、两类约束路径：投影内容约束与原始字节流约束

`config/request_response.rs::GenerateConstraint` 暴露了 8 种约束形态，按是否经过响应通道投影（`response_projection`）以及前缀归属分为两条架构路径：

- **前缀归属规则**：未启用 `response_projection` 时，内容类约束直接消费各自的 `prefix`；一旦同时启用 `response_projection`，再传入非空约束 `prefix` 会被 `processors.rs` 显式报错拒绝——此时由响应投影统一拥有并消费既有 assistant prefill。原始流约束（`Gbnf`、`RawLark`、`LazyJsonSchema`）均不消费 assistant prefill。

| 约束变体 | 作用域与前缀语义 | 底层编译/识别路径 | 典型用途 |
|---|---|---|---|
| `Json` | 投影后内容（无投影时为文本）；按上述规则处理前缀 | `byte_grammar` + `response_constraint`（`llguidance`） | 通用 JSON 输出 |
| `JsonSchema` | 投影后内容；按上述规则处理前缀 | `byte_grammar` + `response_constraint`（`llguidance`） | 结构化响应（`response_format`） |
| `Regex` | 投影后内容；按上述规则处理前缀 | `byte_grammar` + `response_constraint`（`llguidance`） | 正则格式输出 / 通道帧守卫 |
| `Lark` | 投影后内容（无投影时为原始文本）；按上述规则处理前缀 | 默认走 `byte_grammar`；无投影且含模型 token 指令（`ModelTokenDirectives`）时，若 tokenizer 满足字节契约则回退 `LlguidanceConstraint` | 自定义 Lark 文法 |
| `LarkCatalog` | 投影后内容；引用独立 `@parameter_N` JSON 根 | `byte_grammar::LinkedGrammarCatalog` | 工具目录与强制工具参数校验 |
| `Gbnf` | 原始新生成字节流（含通道标记与模型 token 引用）；不消费 prefill | 立即模式（`activation: None`）：`gbnf.rs` 译为 Lark → `LlguidanceConstraint`；惰性模式（`activation: Some(..)`）：`LazyGrammarConstraint` + `GbnfReplay` | llama.cpp 兼容 GBNF |
| `RawLark` | 原始新生成字节流（保留 `%llguidance` 头）；不消费 prefill | 直接 token-aware `LlguidanceConstraint` | 高级原生 Lark 约束 |
| `LazyJsonSchema` | 原始新生成字节流；触发前无约束，不消费 prefill | `gbnf/lazy.rs::LazyGrammarConstraint` + `EcmaBytePattern` | 工具调用触发后再激活 JSON Schema |

### 1. 响应投影与字节语法（`byte_grammar.rs` & `response_constraint.rs`）

当模型使用带思考/通道标签的对话模板时，用户请求的 JSON Schema 约束的是**投影后的最终正文**，而非包含思考标签与转义外壳的原始 token 流：

- `GrammarByteCursor`（`byte_grammar.rs`）构建与模型 token ID 解耦的可逆字节级识别器，显式拒绝包含模型 token 指令的语法（`ModelTokenDirectives`），并给出 `GrammarCandidate::Viable { complete }` 或精确的 `Rejected { byte_offset }`；
- `LinkedGrammarCatalog` 在初始化字节解析器前就能检查每个工具参数文档的独立根状态（`GrammarRootStatus`），且 `json_schema_is_satisfiable` 区分**语义不可满足**（`UnsatisfiableSchemaError` 返回 `Ok(false)`）与**语法/能力/资源错误**（保持 `Err`，绝不静默丢弃分支）；
- `response_constraint.rs` 通过 `Codec`（`Bytes` / `Canonical` / `Contextual`）将候选模型 token 映射到投影字节流：
  - 对字节流 `Replace` 与尾部 `Strip` 延续搜索，由 `FrontierLimits` 施加 4 维显式资源上限：默认 `states = 4096`、`transitions = 262,144`、`retained_bytes = clamp(output_bytes * 4, 4 KiB, 16 MiB)`、`byte_work = 256 MiB`；配置 `GenerateOptions::admission.max_decoder_workspace_bytes` 会替换 `retained_bytes`，并按 `retained_bytes.div_ceil(default_bytes).max(1)` 等比放大其余 3 项上限；超限时返回 `FrontierResourceExceeded`，明确区分资源超限与语言拒绝，绝不伪造全 `false` 掩码；
  - 对 `Contextual` 路径，则通过独立记账的 `ProcessorExternalAdmission` arena 与匹配器预算控制内存占用。

### 2. GBNF 翻译与惰性触发（`gbnf.rs`、`gbnf/lazy.rs`、`gbnf/trigger.rs`）

- `gbnf.rs` 在严格语法复杂度上限（嵌套深度 `MAX_DEPTH = 256`、重复下界与展开复杂度上限 `MAX_REPETITION = 2000`——显式上界超过 `2000` 时按无上界处理而非截断输出长度、规则数 `MAX_RULES = 4096`、项数 `MAX_ITEMS = 65536`）内，将 llama.cpp GBNF 翻译为模型 token 感知的 `llguidance` Lark，并把 `<[token]>` / 否定 token 引用解析到真实词表 ID；
- `gbnf/lazy.rs::LazyGrammarConstraint` 支持 3 类惰性触发器：
  1. `Token(id)`：直接按 token ID 匹配（不要求出现在 `preserved_tokens` 中），命中后从该触发 token 起重放并激活约束；
  2. `Word(word)`：若经模型 tokenizer 编成单个 token，要求其属于 `preserved_tokens` 并按单 token 触发；若编成多 token，则自动转义为字节模式触发器；
  3. `Pattern` / `PatternFull`：由 `gbnf/trigger.rs::EcmaBytePattern` 编译并在字节流上匹配，命中后从**首个非空捕获组起点**（无捕获组时从完整匹配起点）回放历史字节并进入 `GbnfReplay` 或 `ContentConstraint`；
- `EcmaBytePattern` 与 `trigger_vm.rs` 实现受限字节原生 ECMAScript 语义（最大深度 128、程序字节上限 1 MiB、C-locale 命名排序元素，每次重复重置捕获且未设置反向引用失败），并对回溯步数与状态施加显式有界预算——耗尽预算时返回错误而非无限回溯。

## 三、事务化 `Constraint` 契约

`logits.rs::Constraint` 将“准备状态替换”与“提交已选 token”严格解耦，使约束机与 [[architecture/Turn Transaction Lifecycle]] 保持一致：

1. `prepare` / `prepare_advance`：在不修改当前语义状态与旧容量的前提下，在 `ProcessorAllocationScope` 内预分配下一步所需的工作区或推进缓冲（`PreparedConstraint`）；
2. `allowed_next_tokens` / `apply_to_logits`：当约束支持直接原位掩码（`supports_direct_logit_mask() == true`）时，`ConstraintProcessor` 直接把非法词表项置为 `-inf`，避免每步分配全词表 `bool` 掩码数组；任何解析器或历史同步失败都返回 `Err`，绝不以全屏蔽掩码掩盖故障；
3. `on_selected`：对 `needs_selection_feedback() == true` 的约束（如惰性语法激活），在 token 正式提交前校验并推进状态，出错即中止本次提交。

## 四、CPU 与设备端快速采样及确定性

- **CPU 采样与确定性（`sampling.rs`）**：
  - `sample_greedy` 采用两遍无分支扫描（水平最大值 + 首次命中位置），在 ~150K 词表上可被编译器自动向量化，并在并列时确定性地保留最小 `TokenId`；全 `NaN` 或全 `-inf` 回退到 token `0`；
  - `SamplingRng::for_row` 按请求种子独立初始化 `StdRng`，刻意忽略连续批处理物理槽位编号（`_row_index`），保证同一请求与种子无论调度到哪个批处理槽位都产生完全一致的随机流。
- **插件 EP 设备端采样（`native_decode/device_sampler.rs`）**：
  - 设备端采样是一条独立于主机处理器链的直通路径：先由引擎侧路由门控（`processors.rs`）排除自定义采样器与 `top_logprobs`，并验证当前处理器链保持 argmax 或可精确映射为设备端变换序列，再由 `DeviceLogitsSampler::params_admitted` 校验插件能力（`Float32` 单行，且为 greedy 或满足 `1 <= top_k <= 64 && (temperature_last || temperature == 1.0)`，保证 TopK 对未缩放原始 logits 的排序及并列决策与 CPU 一致）；
  - 准入通过后，按单行 logits 形状惰性编译单节点 `pkg.nxrt._private::SampleLogits` 会话，直接消费加速器上的共享 logits 缓冲；若超出契约或插件 EP 未认领该算子，则回退主机采样路径（连续对齐 `Float32` 直接零拷贝借用，而 `Float16`/`BFloat16` 或未对齐 `Float32` 在分类采样前会加宽到自有行缓冲）；遇到非有限 logits 则直接报错。

## 形式化来源

- [`logits.rs`](../../crates/onnx-genai-engine/src/logits.rs)
- [`processors.rs`](../../crates/onnx-genai-engine/src/processors.rs)
- [`decode_loop.rs`](../../crates/onnx-genai-engine/src/decode_loop.rs)
- [`sampling.rs`](../../crates/onnx-genai-engine/src/sampling.rs)
- [`byte_grammar.rs`](../../crates/onnx-genai-engine/src/byte_grammar.rs)
- [`response_constraint.rs`](../../crates/onnx-genai-engine/src/response_constraint.rs)
- [`gbnf.rs`](../../crates/onnx-genai-engine/src/gbnf.rs)
- [`gbnf/lazy.rs`](../../crates/onnx-genai-engine/src/gbnf/lazy.rs)
- [`gbnf/trigger.rs`](../../crates/onnx-genai-engine/src/gbnf/trigger.rs)
- [`gbnf/trigger_vm.rs`](../../crates/onnx-genai-engine/src/gbnf/trigger_vm.rs)
- [`native_decode/device_sampler.rs`](../../crates/onnx-genai-engine/src/native_decode/device_sampler.rs)
- [`native_decode/tensor.rs`](../../crates/onnx-genai-engine/src/native_decode/tensor.rs)
- [`config/request_response.rs`](../../crates/onnx-genai-engine/src/config/request_response.rs)

## 相关笔记

- [[architecture/Inference Request Lifecycle]]
- [[architecture/Turn Transaction Lifecycle]]
- [[prompting/Chat Templates]]
- [[performance/Continuous Batching]]
- [[performance/Speculative Decoding and MTP]]
