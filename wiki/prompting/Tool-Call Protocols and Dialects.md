---
title: Tool-Call Protocols and Dialects
aliases:
  - Tool Calling
  - Tool Protocols
  - 工具调用协议与方言
tags:
  - prompting
  - tool-calling
  - metadata
  - server
  - gguf
status: maintained
lang: zh-CN
created: 2026-12-16
updated: 2026-12-16
---

# Tool-Call Protocols and Dialects

> [!summary] 回答的问题
> `onnx-genai` 如何在不按模型族名做硬编码猜测、不引入多解析器试探回退的前提下，通过版本化元数据扩展覆盖 13 种工具调用线协议，并保证流式输出、约束解码与多轮历史回喂的严格一致？

## 一、核心原则：零试探的精确协议选择

在开放模型生态中，不同模型在训练时使用了截然不同的工具调用文本信封（JSON 标签、XML 参数标签、通道帧、Python 表达式等）。如果服务端在解码后再用多个正则或解析器轮流试探，会带来两类问题：普通回答中偶然出现的示例文本可能被误判成工具调用；而真正畸形的调用信封会被下一个解析器吞掉，导致静默丢失或难以排障。

`onnx-genai` 将工具调用协议建模为**版本化、与传输层无关的元数据契约**（`crates/onnx-genai-metadata/src/tool_protocol.rs` 与 `extensions.rs`）：

```mermaid
flowchart LR
    PKG["模型包 package.tool_protocol<br/>或 GGUF chat_template 自动探测"]
    PKG -->|"精确 identity@version"| PROTO["ToolProtocol 枚举 (13 种)<br/>零回退 · 唯一解析器"]
    PROTO --> REQ["Server 请求渲染与语法选择<br/>onnx-genai-server/src/tool_protocol.rs"]
    PROTO --> STREAM["Engine 增量流式分类<br/>ToolParseOutcome + content_prefix_before_envelope"]
    PROTO --> HIST["多轮历史 tool_calls 回喂<br/>对象视图 vs JSON 字符串"]
```

- **显式声明优先**：标准模型包在 `metadata.json` 中通过 `package.tool_protocol` 声明唯一的 `(identity, version)`（全部登记在 `ExtensionSurface::ToolProtocol`，属于 `FallbackClass::SemanticRequired`）。运行时在读取任何生成文本之前即选定唯一解析器。
- **自包含 GGUF 模板推导**：对于不带外部 `metadata.json` 的裸 `.gguf` 模型，`prepared_import.rs` 同时读取 `tokenizer.chat_template` 与 `tokenizer.chat_template.tool_use`（经 `ChatTemplate::with_tool_source` 附加工具专用模板）。推导协议时，`ToolProtocol::from_chat_template_source()` 若检测到 `tokenizer.chat_template.tool_use` 存在则**仅以该工具模板作为唯一探测输入**（未匹配时不回退到基础模板）；仅在缺少 `tool_use` 模板时才检查基础 `tokenizer.chat_template`。

## 二、13 种已注册 `ToolProtocol` 与线格式总览

| 枚举变体 | 扩展声明 (`identity@version`) | 典型线格式信封 | 是否允许伴随正文 (`surrounding_content_parts`) |
|---|---|---|---|
| `TaggedJsonV1` | `tagged-json@v1` | `<tool_call>{"name":...,"arguments":{...}}</tool_call>` | 否（工具专属信封） |
| `TaggedFunctionXmlV1` | `tagged-function-xml@v1` | `<tool_call><function=fn><parameter=k>v</parameter></function></tool_call>` | 是 |
| `SeedFunctionXmlV1` | `seed-function-xml@v1` | `<seed:tool_call><function=fn>...</function></seed:tool_call>` | 是 |
| `GlmArgXmlV1` | `glm-arg-xml@v1` | `<tool_call>fn<arg_key>k</arg_key><arg_value>v</arg_value></tool_call>` | 是 |
| `Gemma4CallV1` | `gemma4-call@v1` | `<|tool_call>call:fn{k:<|"|>v<|"|>}<tool_call|>` | 是 |
| `HarmonyCallV1` | `harmony-call@v1` | `<|channel|>commentary to=functions.fn ... <|message|>{...}<|call|>` | 是 |
| `MistralToolCallsV1` | `mistral-tool-calls@v1` | `[TOOL_CALLS][{...}]` 或 Mistral 3/4 `[TOOL_CALLS]fn[ARGS]{...}` | 是 |
| `DeepSeekToolCallsV1` | `deepseek-tool-calls@v1` | `<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>...<｜tool▁call▁end｜><｜tool▁calls▁end｜>`（亦支持单调用形式） | 是 |
| `GraniteToolCallV1` | `granite-tool-call@v1` | `<|tool_call|>[{...}]` 或 `<|tool_call|>{...}` | 是 |
| `PythonicCallV1` | `pythonic-call@v1` | `<|tool_call_start|>[fn(k="v")]<|tool_call_end|>`、`<|python_tag|>...` 或 `[fn(...)]` | 是 |
| `AtemXmlV1` | `atem-xml@v1` | `<atem:invoke ...><atem:parameter ...>...</atem:parameter></atem:invoke>` | 否 |
| `FunctionKeyJsonV1` | `function-key-json@v1` | `<|tools_prefix|>[{"fn":{...}}]`（可选尾标 `<|tools_suffix|>`，裸 JSON 与非数组顶层对象均拒绝） | 是 |
| `ChannelXmlV1` | `channel-xml@v1` | `<|channel_start|>tools<|content|><toolcalls>...</toolcalls>`（需显式 `ChannelXmlCursor`） | 经 `ChannelXmlCursor` 分通道消费 |

> [!important] 特殊 token 保留契约 (`syntax_markers`)
> 每种协议都通过 `ToolProtocol::syntax_markers()` 显式列出必须穿透分词器解码的分隔符（如 `<|tool_call>`、`<|call|>`、`[TOOL_CALLS]`、`<｜tool▁call▁begin｜>`）。这些标记若在 `decode` 阶段被 `skip_special_tokens` 剥离，解析器将永远无法识别信封。

## 三、模板自动探测顺序与消歧逻辑

多个模型家族共用 `<tool_call>...</tool_call>` 外层标签，因此 `ToolProtocol::from_chat_template_source()` 的判定顺序是**结构特化优先于通用前缀**，并要求成对或伴随标记同时出现（其中 `AtemXmlV1` 与 `FunctionKeyJsonV1` 仅通过显式 `package.tool_protocol` 声明启用，不参与模板自动探测）：

1. 先匹配具名专用协议：`ChannelXmlV1`（`<|channel_start|>tools<|content|>` 且 `<toolcalls>`）→ `Gemma4CallV1`（`<|tool_call>call:` 且 `<tool_call|>`）→ `HarmonyCallV1`（`<|call|>` 且（`to=functions.` 或 `<|channel|>`+`<|message|>`））→ `SeedFunctionXmlV1`（`<seed:tool_call>`、`</seed:tool_call>`、`<function=` 与 `</function>` 齐备）。
2. 再细分共用 `<tool_call>`/`</tool_call>` 标签的三类格式：同时含 `<function=`、`</function>`、`<parameter=` 与 `</parameter>` 时判定为 `TaggedFunctionXmlV1`；同时含 `<arg_key>`、`</arg_key>`、`<arg_value>` 与 `</arg_value>` 时判定为 `GlmArgXmlV1`（避免把 GLM-4.5/4.6/4.7 误判为 JSON）；其余同时含 `<tool_call>` 与 `</tool_call>` 的才落入 `TaggedJsonV1`。
3. 最后匹配其余独立触发标记：`DeepSeekToolCallsV1`（同时含 `<｜tool▁call▁begin｜>` 与 `<｜tool▁call▁end｜>`）→ `MistralToolCallsV1`（`[TOOL_CALLS]`）→ `GraniteToolCallV1`（`<|tool_call|>`）→ `PythonicCallV1`（`<|tool_call_start|>`+`<|tool_call_end|>`、`<|tool_list_start|>`+`<|tool_response_start|>`、`<|python_tag|>`，或 `tool_call.name + '('` / `tool_call.name + "("` 拼接模板特征）。

## 四、流式解析、安全有界限与畸形隔离

### 1. 五态增量机与分传输层发布策略

`ToolProtocol::parse_with_schemas()` 返回五态枚举 `ToolParseOutcome`：`NoCall`、`Incomplete`、`CompleteSoFar(Vec<ToolCall>)`、`TerminalComplete(Vec<ToolCall>)` 与 `Malformed(String)`。增量分类结果在不同传输层有不同的发布时机：

- **Chat Completions SSE（非 `ChannelXmlV1`）**：在启用工具协议的轮次中，服务端于回合内缓冲普通正文并在终态解析完成后统一发布（`completions.rs`），确保工具调用与伴随正文顺序一致且不泄露半截信封。
- **Chat Completions SSE（`ChannelXmlV1`）**：通过带种子的 `ChannelXmlCursor` 按类型化通道增量透传。
- **Realtime WebSocket**：通过 `content_prefix_before_envelope()`（内部借助 `trailing_prefix_len` 扣留可能构成触发器的尾部前缀）增量透传确定位于信封之前的安全正文；对于 `HarmonyCallV1`，触发器扫描严格限定在消息头（`header-only`），忽略 `final`/`analysis` 自由散文中偶然出现的 `to=functions.` 文本。

生成结束时，再经 `parse_terminal_with_schemas()` 与 `output_error()` 对未闭合的 `Incomplete` 或 `Malformed` 信封给出带协议身份和边界名的可操作错误。

### 2. 协议级硬性边界

为防止恶意或失控输出造成递归栈溢出或内存膨胀，常规 `ToolCallStream` 与协议解析器在入口和嵌套结构处强制执行统一常数上限（注意 `MAX_TOOL_PAYLOAD_BYTES` 统计的是传入解析器的**整轮累计输出字节数**，包含伴随正文；而 Chat Completions 使用的 `ChannelXmlCursor` 则受服务端配置的响应缓冲上限约束）：

| 常数 | 默认上限 | 保护目标 |
|---|---:|---|
| `MAX_TOOL_PAYLOAD_BYTES` | `64 KiB` (`65,536`) | 常规工具协议单轮累计解析输入字节长度（含伴随正文） |
| `MAX_TOOL_CALLS` | `32` | 单轮工具调用序列的调用条数 |
| `MAX_TOOL_NAME_BYTES` | `256` | 工具名 UTF-8 字节数 |
| `MAX_TOOL_CALL_ID_BYTES` | `256` | 调用 ID UTF-8 字节数 |
| `MAX_NESTING_DEPTH` | `64` | `Gemma4CallV1` 与 `PythonicCallV1` 容器解析最大嵌套深度 |

此外，`MistralToolCallsV1` 支持批量 ID 合成以保证多调用唯一性；`DeepSeekToolCallsV1` 强制校验外层 batch 闭合标记（`<｜tool▁calls▁end｜>`）；`PythonicCallV1` 采用引号感知的流式边界识别，避免字符串字面量内的括号提前闭合。

## 五、约束解码交互与多轮历史回喂

### 1. 强制 `tool_choice` 与 `response_format` 的协调

在 `crates/onnx-genai-server/src/tool_protocol.rs` 与 `routes/completions.rs` 中，工具调用与结构化输出语法的协调需区分“采样器约束”与“解析器是否允许工具调用”两个层面（参见 [[architecture/Constrained Decoding and Sampling]]）：

- **`TaggedJsonV1` 与 `AtemXmlV1`**：当 `tool_choice` 强制指定工具调用时，动态合成协议对应的 Lark/JSON 语法约束（如 `<tool_call>\n{...}\n</tool_call>`）交由引擎采样器强制执行。
- **`FunctionKeyJsonV1`**：当请求同时携带结构化 `response_format` schema 时，优先保留该响应约束并**禁用工具调用**（即使 `tool_choice = "required"` 也不切换为工具语法）；未带冲突响应 schema 时才施加自身的工具语法约束。
- **`ChannelXmlV1`**：当 `tool_choice` 强制工具调用时可返回 `ToolOutputConstraint::Set(None)` 清除采样器侧冲突语法，但若请求同时进入结构化 `final` 通道模式，其 `ChannelXmlCursor` 在解析器层仍显式禁止工具调用。
- **其余非 JSON 根信封协议**（`TaggedFunctionXmlV1`、`SeedFunctionXmlV1`、`GlmArgXmlV1`、`Gemma4CallV1`、`HarmonyCallV1`、`MistralToolCallsV1`、`DeepSeekToolCallsV1`、`GraniteToolCallV1`、`PythonicCallV1`）：当 `tool_choice` 强制要求工具调用时，返回 `ToolOutputConstraint::Set(None)` 清除可能冲突的 JSON `response_format` 采样器语法，防止采样器被互不相容的根语法锁死，同时保留引擎阶段化解析与参数 Schema 校验。

### 2. 多轮对话历史中的 `function.arguments` 表示

OpenAI 兼容请求中的历史 `assistant.tool_calls[].function.arguments` 是 JSON 字符串，但不同模型的 Jinja 模板对 `arguments` 的期望类型不同（`crates/onnx-genai-server/src/routes/completions.rs`）：

- **`FunctionKeyJsonV1` 与 `DeepSeekToolCallsV1`**：直接保留序列化后的 JSON 字符串形式传入模板，匹配其原生模板对字符串化参数的拼接假设；
- **其余协议**：经 `template_tool_calls()` 解析为 JSON 对象视图，供常规 Hugging Face / GGUF Jinja 模板按字典遍历渲染。

## 形式化来源

- `crates/onnx-genai-metadata/src/tool_protocol.rs` — `ToolProtocol` 枚举、边界常数、模板自动探测与流式/终态解析入口
- `crates/onnx-genai-metadata/src/tool_protocol/{gguf_dialects,tagged_function_xml,channel_xml,function_key}.rs` — 各类线协议解析器与安全前缀实现
- `crates/onnx-genai-metadata/src/extensions.rs` & `docs/genai/METADATA_EXTENSION_REGISTRY.md` — 13 项 `ToolProtocol` 扩展注册表
- `crates/onnx-genai-server/src/{tool_protocol.rs,routes/completions.rs}` — 请求渲染、`ToolOutputConstraint` 约束协调与多轮历史回喂
- 相关笔记：[[prompting/Chat Templates]] · [[architecture/Constrained Decoding and Sampling]] · [[architecture/GGUF and Mobius Graph Construction]] · [[architecture/Turn Transaction Lifecycle]]
