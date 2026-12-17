---
title: Workflow Orchestration and Zero-Copy Loops
aliases:
  - Workflow Interpreter
  - Zero-Copy Loop Carries
  - 多组件工作流编排与零拷贝循环
tags:
  - architecture
  - workflow
  - pipeline
  - kv-cache
  - performance
status: maintained
lang: zh-CN
created: 2026-12-15
updated: 2026-12-17
---

# Workflow Orchestration and Zero-Copy Loops

> [!summary] 本篇回答的问题
> `onnx-genai-engine` 的通用类型化 workflow 解释器如何在不硬编码模型拓扑的前提下编排多组件生成（自回归解码、扩散去噪、多模态条件分支与后处理），并确保跨循环迭代传递的大体量状态张量（如定容 KV cache）保持唯一所有权、实现零拷贝原地更新？

## 一、为什么需要统一的声明式 Workflow 解释器

现代生成模型早已超越“单个解码器 ONNX 文件”的形态：一个多模态或世界模型包可能包含文本/视觉编码器、自回归 Reasoner、扩散 Denoiser、时空 VAE、音频解码器与条件路由子图。如果运行时为每种模型家族编写专用控制流，每新增一种架构就必须修改引擎代码，违背 [[metadata/Metadata Driven Runtime]] 的核心原则。

`onnx-genai-engine/src/pipeline/workflow/` 实现了一套通用的类型化 workflow 解释器（`WorkflowRuntime` 与 `WorkflowExecutionPlan`），它只消费 `onnx-genai-metadata` 声明并校验通过的 `WorkflowSpec` / 编译后 `WorkflowNode` 图：

```mermaid
flowchart TB
    META[onnx-genai-metadata<br/>WorkflowSpec · TensorContract · WorkflowStateCell]
    PLAN[WorkflowExecutionPlan<br/>请求/字面量绑定 · 符号解析 · 组件校验]
    EXEC[WorkflowRuntime 解释执行<br/>Sequence · Invoke · Loop · Branch · Emit + 内部 Transfer · ExecutionIsland]
    BRIDGE[Device Bridge & StableComponentBinding<br/>ORT CUDA IoBinding · GraphCaptureId · 设备缓冲复用]
    LOOP[Zero-Copy Loop Carry<br/>避免额外别名 · try_alias_clone 钉扎 · 为原地 KV 保留唯一所有权]

    META --> PLAN --> EXEC
    EXEC --> BRIDGE
    EXEC --> LOOP
```

编译后的内部执行节点（`WorkflowNode`）分为两类——前五种对应元数据中可声明的 `WorkflowStep`，后两种仅由运行时内部规划/生成：
- **`Sequence`**：按顺序执行子节点列表。
- **`Invoke`**：调用一个已声明的 `WorkflowComponent`，绑定命名输入并产出命名 SSA 输出。
- **`Loop`**：包含 `setup`、`body`、存活谓词 `continue_when`、最大迭代上界 `max_iterations`、终止策略 `termination`、可选迭代计数 `iteration` 与状态结转表 `carried`。
- **`Branch`**：按运行时标量分支条件选择 `cases` 或 `default` 子图（进入分支克隆作用域前，会将作用域内所有设备驻留值物化至宿主）。
- **`Emit`**：针对某个已声明的输出**名称**（该输出声明带有对应的 `WorkflowOutputRole`，如 `Tokens`、媒体帧或音频流）发布增量结果，并支持无载荷的回撤（retract）与定稿（finalize）操作，与 [[architecture/Turn Transaction Lifecycle]] 下的 `OutputPublicationJournal` 对接。
- **`Transfer`**（内部节点，不可在元数据 `WorkflowStep` 中直接编写）：当前处理器仅接受 CPU 目标并调用 `clone_value`（拒绝非 CPU 目标，不负责布局转换或显式设备物化）。
- **`ExecutionIsland`**（内部节点，不可在元数据 `WorkflowStep` 中直接编写）：仅由 ORT 后端规划器生成的融合执行单元（原生后端刻意不规划 execution island），在 CUDA 上可按需捕获为 graph；当存在组件覆盖（override）时仍会退回常规逐步执行。

## 二、编译期准备与热路径复用：`WorkflowExecutionPlan` 与 `StableComponentBinding`

为了避免每次请求重复解析元数据、校验形状符号或重建设备绑定，workflow 运行时把执行拆成“准备一次、多次运行”两层（见 `crates/onnx-genai-engine/src/pipeline/workflow/device_bridge.rs`）：

1. **加载期共享索引（`WorkflowFastIndex`，`fast_index.rs`）与请求期计划（`WorkflowExecutionPlan`）分层**：
   - 模型加载冻结共享 `Arc<WorkflowPlan>` 时，一次性构建只读 `WorkflowFastIndex`：为每个 `WorkflowNode::Loop` 预计算 `CompiledLoopAnalysis`（`emits_generation_tokens` 以及每个 carry 单元的 `CompiledCarryFlags`：`unique_next_when_all_active`、`input_shared_in_body`、`drop_stale_body_output_when_all_active`、`can_move_output_when_all_active`、`drop_body_input_before_move`、`has_service_group`），消除每步 token 的整图 AST 遍历；同时为每个组件预计算 `CompiledComponentMeta`（`stage_key`、`shared_aliased_ports`、`shared_aliased_inputs`、`output_ownership_companions`）以及全局 `final_state_writer_bindings` / `indexed_scatter_components`，并用 `upsert_tensor_value` 复用已有 `String` 键分配，避免每步 `Invoke` 重复格式化字符串或线性扫描 `state_plan`。
   - 每次请求进入 `WorkflowExecutionPlan::new_hosted` 时，再结合该次请求完成组件覆盖校验、请求/字面量输入绑定、输入合约校验、动态符号解析与输入槽位初始化；随后每次 `execute()` 仅保留持久化输入，执行结束后清理瞬态 SSA 与 emit 值。
2. **输入角色绑定、模型自定义提示模板与采样投影（`values.rs` & server 路由）**：`bind_workflow_inputs` 优先采用调用方显式传入的张量（包括媒体、尺寸、帧率、动作输入，以及显式覆盖的采样张量），仅在未显式提供时才通过 `workflow_request_value` 从 `GenerateRequest` 投影控制类 `RuntimeInputRole`（如 `PromptTokens`、`EosTokenIds`、`EosTokenLengths`、`MaxIterations`、`Seed` 与采样参数；对于 `VideoMedia`、`Width`、`Height`、`Fps`、`ActionInput` 等角色，`workflow_request_value` 返回 `None`）。对于多模态扩散与世界模型工作流（`generate_image`、`generate_video`、`generate_video_audio`、`generate_action`），元数据可在 `prompt_tokens` / `negative_prompt_tokens` 角色对应的 `WorkflowInput` 上声明非空的模型自定义 Jinja `prompt_template`；`onnx-genai-server` 在分词前通过 `ChatTemplate::render_with_limited_kwargs` 注入路由对应的请求上下文，避免服务器侧硬编码模型族逻辑：专用图像管线（`/v1/images/generations` 对应纯图像模型及 `/sdapi/v1/txt2img`、`/sdapi/v1/img2img`）提供 `prompt`、`negative_prompt`、`steps`、`guidance_scale` 及可选解析后的 `width`/`height`；世界模型管线（`/v1/videos`、`/v1/videos/sync`、`/v1/actions/generations`、`/v1/infer`，以及加载世界模型时的 `/v1/images/generations`）提供 `prompt`、`negative_prompt`、`steps` 及条件键 `width`/`height`、`num_frames`、`fps`、`seconds`（仅当解析后的 `num_frames > 0 && fps > 0` 时注入）、`enable_audio` 与 `guidance_scale`。当采样输入由请求投影提供且 `GenerateOptions::greedy` 为真时，由于图内采样器无法直接看到该布尔开关，`effective_sampling()` 会将其投影为 `temperature = 0.0`、`top_k = 1`、`top_p = 1.0`、`min_p = 0.0`，确保合规采样图严格执行 argmax。
3. **设备桥接与稳定绑定（`compile_device_bridge_components` / `StableComponentBinding`）**：
   - `compile_device_bridge_components` 采用启发式两跳上游追踪，查找 `ExecutionIsland` 前方在循环内复用的前置组件（当某输入生产者未解析时可回退选中前一条调用），以尽量在设备端衔接张量；
   - `StableComponentBinding` 仅面向符合条件的 ORT CUDA session 且命中 `(component, input_shapes)` 绑定键时启用：它通过 `Arc<Session>` 与 `Arc<Allocator>` 共同持有组件会话及持久 `IoBinding`，记录 `service_generation`（`PassId`）与 `graph_id`（`GraphCaptureId`），用于复用稳定的设备输出缓冲；若输出形状无法预先解析则退回常规 `session.run`，即使命中绑定缓存也可能仍需拷贝输入，且 graph replay 额外取决于 `session.graph_capture()`；
   - 解释器执行 device → host 拷回有两条路径：`materialize_workflow_value_copy`（拷回副本，且在拷贝开始前递增 `host_staging_count`）与 `materialize_workflow_value`（原地把 `values` 中条目替换为宿主张量，**不**递增 `host_staging_count`，例如分支展开前的全表物化、循环 `max_iterations` / 谓词 / `ShapeRecurrence` 边界读取均走此路径）。因此 `Engine::host_staging_count()` 是一个独立的局部计数器，不能代表全部 device → host 传输总量。

## 三、循环执行的两阶段模型与零拷贝状态结转

循环在 workflow 中被抽象为 `WorkflowLoopPlan`（`crates/onnx-genai-engine/src/pipeline/workflow/native_publication.rs`），拆成 `begin_workflow_loop`、`advance_workflow_loop`、`end_workflow_loop` 三个阶段，使通用解释器与调度器按 token 驱动的步进循环共享同一套语义：

- **`begin_workflow_loop`**：先执行 `setup` 子图、将 `max_iterations` 物化为宿主标量，再按 `WorkflowLoopCarrySource`（`PriorState` / `Initializer` / `Explicit`）为每个 `carry` 单元装配初始状态并写入 `carry.next`。若某个状态单元的读者声明为服务组件端口（`StateReader::ComponentPort`）且尚无物化源，则跳过物化克隆，直接由底层服务在端口处供给。
- **`advance_workflow_loop`**：
  1. 检查宿主控制器与存活谓词 `continue_when`。当且仅当同时满足 `telemetry.max_iterations_only && host.is_none() && termination == GenerationEos` 时（注意只要外层挂接了 `GenerationControl` 等宿主对象，`host` 即为 `Some`，即使该宿主并未接管循环体内节点），跳过把 `continue_when` 从设备拷回并读取其字节值的开销，仅校验其 dtype/shape 并合成全活跃行掩码；此外，仅对发布 `WorkflowOutputRole::Tokens` 的生成循环记录 `loop_ended_by_predicate`，避免扩散去噪等辅助循环提前置位而误报文本生成结束原因。
  2. 为 `carried` 状态准备进入 `body` 所需的 `carry.body_input`，并在 `body` 执行后按 `ShapeRecurrence`（`Invariant` / `Growing` / `Bounded`）校验输出形状并更新 `carry.next`。

### 为什么朴素循环结转会破坏原地 KV 复用

> [!warning] 额外的 `Value` 别名会令底层原地 KV 更新丧失唯一所有权
> 原生后端中的定容原地 KV 更新（例如 `ScatterElements` 原地写回 KV cache；在 7.5B BF16 模型上单份定容 KV 可达约 604 MB）除了需要满足后端资格、缓冲几何与外部后备存储条件外，还要求传入张量保持**唯一外部所有权**（`is_exclusively_owned_external()`，对非外部后备存储恒为假；原生 host KV 路径还会独立检查分配标识与内部所有权，可能复用缓存分配但仍拷贝种子字节）。一旦解释器在 `values` 表中同时保留 `carry.next`、上一轮遗留的 `carry.body_output`，或经由 `clone_value` / `share_workflow_value` 增加句柄别名，外部引用计数就会超过 1，迫使原本具备唯一所有权的外部缓冲失去原地复用资格。

为此，`advance_workflow_loop` 在每次进入 `body` 前对图做静态读写分析，并在所有安全守卫均成立时通过**所有权转移（move）避免制造额外别名**：

1. **三组静态分析集合**：
   - `body_uses`：`body` 内各 SSA 名称被读取的次数；
   - `body_defines`：`body` 内**必然被重新定义**的输出名集合（`collect_workflow_always_defined`）；
   - `outside_uses`：除当前 `body` 外整个 workflow（含声明输出与后续节点）引用的名称集合（`collect_workflow_uses_outside_body`）；
   - 若遇到内部读写对解释器不透明的 `ExecutionIsland`，则置位 `has_opaque_island = true`，保守退回安全路径。
2. **输入侧零拷贝所有权转移（`unique_next`）**：
   仅当 `carry.body_input != carry.next`、所有 batch 行均活跃（`all_active`）、`!has_opaque_island`、`carry.next` 仅被单个 `carry` 引用且既不在 `body_uses` 也不在 `outside_uses` 中时，直接 `values.remove(&carry.next)` 移入 `carry.body_input`，避免制造多余别名或克隆；不满足时仍通过 `clone_value` 保留 `carry.next`。
3. **清理上一轮陈旧的 `body_output`**：
   仅当 `all_active && !has_opaque_island && body_defines.contains(carry.body_output)`、且 `carry.body_output` 与 `body_input` 及 `next` 均不同名、仅归单个 `carry` 产出（`output_counts == 1`）、且既不在 `body_uses` 也不在 `outside_uses` 中时，提前移除上一迭代遗留的旧 `body_output`，防止旧句柄继续钉住底层缓冲。
4. **共享读与多行部分活跃保护（`pinned_inputs` + `try_alias_clone()`）**：
   若存在多行且部分非活跃行、且状态不属于服务管理组（`!all_active && active_rows.len() > 1 && state.service_group.is_none()`，即 `body` 结束后需要调用 `merge_inactive_rows`），或者 `carry.body_input` 在 `body` 内存在潜在共享读（`has_opaque_island`、`input_reads > 1`、多个 `carry` 共用同一 `body_input`，或 `body_input != next` 时 `body` 仍读取 `carry.next`），则尝试调用 `val.try_alias_clone()`；若该值提供零拷贝别名，则将其存入 `pinned_inputs` 并在 `body` 执行完后再 `drop(pinned_inputs)`，使底层原地算子看到额外别名而自动走写时复制，保护其他读者与 `merge_inactive_rows` 所需的迭代前字节。
5. **输出侧写回 `carry.next`（三条分支）**：
   - **唯一可移动输出（`can_move_output`）**：当 `all_active && !has_opaque_island && body_defines.contains(carry.body_output)` 且 `output_counts == 1`、无 `outside_uses` 时，直接 `values.remove(&carry.body_output)` 移回 `carry.next`；此外，仅当 `body_input` 与 `next` 及 `body_output` 均不同名、仅归单个 `carry`（`input_counts == 1`）且无 `outside_uses` 时，才同步移除 `carry.body_input` 槽位。
   - **共享或服务托管路径**：其余 `all_active || state.service_group.is_some()` 情况通过 `share_workflow_value` 保留设备句柄（当服务托管状态未在 `values` 中产出新 `body_output` 时直接沿用原 `carry.next`）。
   - **多行部分活跃合并路径**：当 `!all_active && state.service_group.is_none()` 时，物化并调用 `merge_inactive_rows(current, next, &active_rows, state)` 合并活跃行与保留行。

```mermaid
flowchart LR
    NEXT["carry.next"]
    IN["carry.body_input<br/>(unique_next 时 move，不增别名)"]
    PIN["pinned_inputs<br/>try_alias_clone()<br/>仅在多读者或多行非活跃合并时钉扎"]
    BODY["Loop Body<br/>后端资格 + 外部存储唯一所有权检查"]
    INPLACE["满足条件<br/>原地更新定容 KV"]
    COW["别名钉扎或后端不满足<br/>写时复制 / 常规路径"]
    OUT["carry.body_output<br/>→ can_move_output 移回 carry.next<br/>或 share / merge_inactive_rows"]

    NEXT -- "unique_next (body_input != next)" --> IN
    IN --> BODY
    IN -. "shared / needs_inactive_merge" .-> PIN
    PIN -. "增加外部别名" .-> BODY
    BODY -- "eligible & exclusive" --> INPLACE --> OUT
    BODY -- "aliased / non-exclusive" --> COW --> OUT
```

## 四、可观测性与诊断指标

- **`WorkflowRuntime::workflow_performance_diagnostic()`**：暴露最近一次**已提交（committed）**运行的性能快照（`WorkflowPerformanceDiagnostic`），包含 `last_elapsed_ns`、`last_ttft_ns`、`last_emit_timestamps_ns`、`last_loop_iterations`、`last_component_invocations`、`last_stage_runs`、`last_stage_elapsed_ns`、`last_emit_events`、`last_emitted_elements`、`last_steps_per_second`、`last_elements_per_second` 与 `islands`（各执行岛诊断）。
- **`Engine::host_staging_count()`**：独立于 `WorkflowPerformanceDiagnostic` 的局部计数，仅统计经过 `materialize_workflow_value_copy` 的拷贝请求（不含 `materialize_workflow_value` 触发的原地物化），适合作为增量排查回归的辅助信号而非完整的传输账本。

## 形式化来源

- [`crates/onnx-genai-engine/src/pipeline/workflow/mod.rs`](../../crates/onnx-genai-engine/src/pipeline/workflow/mod.rs)
- [`crates/onnx-genai-engine/src/pipeline/workflow/fast_index.rs`](../../crates/onnx-genai-engine/src/pipeline/workflow/fast_index.rs)
- [`crates/onnx-genai-engine/src/pipeline/workflow/native_publication.rs`](../../crates/onnx-genai-engine/src/pipeline/workflow/native_publication.rs)
- [`crates/onnx-genai-engine/src/pipeline/workflow/device_bridge.rs`](../../crates/onnx-genai-engine/src/pipeline/workflow/device_bridge.rs)
- [`crates/onnx-genai-engine/src/pipeline/workflow/values.rs`](../../crates/onnx-genai-engine/src/pipeline/workflow/values.rs)
- [`crates/onnx-genai-metadata/src/validation/workflow.rs`](../../crates/onnx-genai-metadata/src/validation/workflow.rs)

## 相关笔记

- [[metadata/Metadata Driven Runtime]]
- [[architecture/Inference Request Lifecycle]]
- [[architecture/Turn Transaction Lifecycle]]
- [[execution/Drift Execution Provider]]
- [[memory/Virtual Memory for KV Cache]]
