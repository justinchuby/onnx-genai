---
title: Turn Transaction Lifecycle
aliases:
  - Turn Lifecycle
  - Atomic Turn Resolution
  - 单轮生成事务生命周期
tags:
  - architecture
  - generation
  - transaction
  - lifecycle
  - contracts
status: maintained
lang: zh-CN
created: 2026-12-15
updated: 2026-12-15
---

# Turn Transaction Lifecycle

> [!summary] 回答的问题
> 在多轮会话、流式输出、取消与推测解码并存的情况下，引擎如何保证每一轮生成（turn）的 KV/状态提交、回滚与输出发布严格满足原子性，而不让各后端各自维护一套互相分歧的协调逻辑？

## 一、为什么“单轮生成”必须是事务

一次看似简单的生成调用会同时触碰多类持久化或对外可见的状态：

- **物理执行状态**：Paged KV cache、recurrent/conv 状态、runner 绑定、以及可选的
  speculative draft / proposer 状态；
- **语义与工作流状态**：多组件 workflow 的 session state cells、effect 版本号与输出流游标；
- **调度与所有权状态**：session 独占归属、scheduler 活跃条目、CUDA physical owner 切换；
- **对外可见输出**：返回给调用方的 token 片段或 SSE 流式回调。

如果这些状态在失败、客户端断连取消或推测验证回退时只能“部分复原”，下一次请求就会读到
错位的 KV 长度、幽灵 token 或被污染的 recurrent 状态；反之，如果一个已经提交的状态因为
**提交后**的回调发送失败而被错误回滚，调用方与服务端状态也会永久失步。

## 二、共享生命周期契约与三条驱动路径

各个后端保留自己的物理 KV/图状态表示与 baseline 参与者（participant），并共享同一套
“准入快照 → 执行 → 提交/中止 → 结算/发布”契约，由三类驱动入口分别落地：

1. **外层解码与 prefill 裁决器（`resolve_turn` / `resolve_turn_without_publication`）**：
   位于 `crates/onnx-genai-engine/src/engine/turn_lifecycle/mod.rs`，覆盖 5 条生产路径——
   ORT 生成、Native 冷启动生成（含成对 Native workflow 派发的外层解码）、Native 命名/预热
   会话生成、ORT prompt-only prefill 与 Native prompt-only prefill（后两者经无发布的
   `resolve_turn_without_publication` 包装，Native 冷启动的部分准入前 setup 失败在进入该
   helper 之前单独处理）。
2. **Workflow 解释器**：`crates/onnx-genai-engine/src/pipeline/workflow/mod.rs` 直接驱动
   `TurnTransaction::commit` 与 `abort_workflow_turn`。
3. **显式 Native 流式提交片循环**：`crates/onnx-genai-engine/src/engine/runtime/native_stream.rs`
   通过 `StreamingGenerationControl` 按提交片（quantum）分别提交或中止。

```mermaid
flowchart TB
    ADMIT[Admit turn & capture baseline<br/>TurnTransaction + backend participant]
    WORK[Execute work<br/>prefill / decode / speculative / workflow]
    COMMIT[commit participant<br/>consume turn by value]
    FC[GenerationControl::finish_commit]
    AC[after_commit]
    ABORT_C1[GenerationControl::abort_commit]
    ABORT_C2[GenerationControl::abort_commit]
    ABORT[abort participant<br/>attempt baseline restoration]
    SETTLE[settle closure]
    PUBLISH[publish<br/>buffered token delivery after settle]

    ADMIT --> WORK
    WORK -- Ok --> COMMIT
    COMMIT -- Ok --> FC --> AC
    AC -- Ok --> SETTLE -- Ok --> PUBLISH
    AC -- Err --> SETTLE
    COMMIT -- Err --> ABORT_C1 --> SETTLE
    WORK -- Err --> ABORT_C2 --> ABORT --> SETTLE
```

在 `resolve_turn` 内部，按值消费 `turn` 防止同一个 participant 被同时传给 `commit` 与
`abort`，并明确区分三条返回错误分支（注意 `settle` 是普通闭包而非 unwind guard，
例如 `prefill_native` 传入空操作并在外层完成调度结算）：

1. **`work_result` 返回 `Err`**：调用可选 `control.abort_commit()`，执行 `abort` 尝试恢复
   准入 baseline，再运行 `settle` 并跳过 `publish`。若 `abort` 也失败，回滚详情会以
   `{rollback:#}` 文本上下文附加在原始执行错误之上，同时保留原始原因与回滚诊断。
2. **`commit` 返回 `Err`**：`turn` 已由 `commit` 消费；裁决器调用 `control.abort_commit()`
   与 `settle`，跳过 `publish`，不再调用 `abort`。
3. **`after_commit` 返回 `Err`**：已提交的 participant 不会被撤回；裁决器直接运行 `settle`
   并跳过 `publish`。
4. **正常提交与投递边界**：仅当 `commit` 与 `after_commit` 均成功并完成 `settle` 后，才执行
   `publish`。对 `resolve_turn` 的缓冲 token 回调而言，投递在事务之外进行，回调报错绝不
   回滚已提交状态；同时需注意逐 token 投递本身不是原子的（如 `publish_committed_tokens`
   遇到首个回调错误即停止，接收方可能只看到已提交轮次的一个前缀）。

> [!note] 持久提交与过程通知的区分
> `resolve_turn` 的 `publish` 约束针对缓冲 token 回调。以下三类通知刻意先于整轮结算发出，
> 不代表整轮已完成持久提交：workflow 的 `ProvisionalRevisions` 临时输出、
> `PromptProgress` 提示词评估进度回调，以及 Native streaming 按已提交 quantum 发出的流式片。

## 三、取消与提交的原子线性化（`GenerationControl`）

取消请求可能来自异步 HTTP 断连或外部取消探针，随时与提交竞争。整轮模式与流式模式分别
使用独立的提交门控：

- **整轮模式（`GenerationControl`，`crates/onnx-genai-engine/src/pipeline/mod.rs`）**：
  用单个原子状态机在 `GENERATION_ACTIVE`、`GENERATION_CANCELLED`、`GENERATION_COMMITTING`
  与 `GENERATION_COMMITTED` 之间流转，并配合 `GenerationBoundary` 检查点（如
  `BeforeWorkflowNode`、`AfterDecoderForward`、`BeforeProposer`、`AfterVerifier`、
  `BeforeSemanticCommit`、`BeforeOutputPublication`）：
  - 取消先赢时，检查点返回 `GenerationCancelled { boundary }`，`TurnAbortReason::from_error`
    将其归类为 `TurnAbortReason::Cancellation`（其他执行错误归为 `ExecutionFailure`；
    workflow 提交准备阶段的非取消错误经 `TurnAbortReason::from_commit_error` 归为
    `CommitFailure`）。
  - 提交拿到门控进入 `GENERATION_COMMITTING` 后，直接调用 `cancel()` 会被拒绝；但若提交本身
    失败，`abort_commit()` 仍可把状态从 `GENERATION_COMMITTING` 转为 `GENERATION_CANCELLED`。
  - 提交完成进入 `GENERATION_COMMITTED` 后，后续取消不再影响已提交的这一轮。
- **流式提交片模式（`StreamingGenerationControl`，`crates/onnx-genai-engine/src/pipeline/stream_control.rs`）**：
  `GenerationControl::into_streaming` 要求独占、非流式且处于 `Active` 或 `Cancelled` 状态的
  控制句柄。转换后不能再提交整轮，而是由 `StreamingQuantum::begin_commit` 消费单个提交片
  并在互斥锁下与取消仲裁；取消可以在某个提交片提交期间锁存（latch），不会撤回当前已胜出的
  提交片，但会阻止后续提交片继续提交。

## 四、三类参与者如何各自维护 Baseline

### 1. Workflow 事务：`TurnTransaction`

在 `crates/onnx-genai-engine/src/pipeline/turn_transaction.rs` 中，workflow 解释器把可变值
留在单次执行私有的 SSA 映射里，绝不直接改写持久会话表。

- **准入快照（`TurnCommittedBaseline`）**：为本轮分配 `TurnTransactionId` 与
  `TurnBaselineId`。绑定会话时，`TurnTransaction::admit` 快照所有事务必需（required）
  会话单元的状态（`TurnStateBaseline::Absent | Present`）、effect 版本与准入时已知输出流的
  游标（`OutputPublicationBaseline` / `OutputStreamBaseline`）；advisory 单元则在 workflow
  侧单独暂存并在提交时合入。回滚目标由不可变的流标识与游标决定，绝不依赖 payload 字节或
  map 遍历顺序。
- **动态流与两类发布模式（`TurnPublicationMode`）**：
  - `CommitOnly`（默认）：输出留在事务工作集，直到 `TurnTransaction::commit` 完成可失败的
    写集准备并原子替换提交映射后才对外可见。
  - `ProvisionalRevisions`：允许按带类型修订协议向宿主发送临时修订；中止时由输出日志
    （publication journal）把本轮实际触及的所有流（含运行期动态命名、带空 baseline 的流）
    交给 `abort_for_streams`，发出携带完整流清单的 `TurnTransactionOutcome::AbortToBaseline`
    供接收方确定性对账（终态结果投递失败记录日志而不覆盖事务终态）。
- **终态防重入**：一旦达成 `TurnTransactionResolution::Committed | Aborted`，再次操作会被
  拒绝（直接返回 `TurnTransactionResolutionError`，或在 `stage_state` / `commit` 中包装为
  `TurnTransactionCommitError::Resolved`）。

### 2. ORT 解码参与者：`DecoderTurnParticipant`

在 `crates/onnx-genai-engine/src/engine/turn_lifecycle/ort_participant.rs` 中，ORT decoder
会话的 KV 页与 runner 状态无法表示成 workflow `Value`，由 `DecoderTurnParticipant` 协同
`TurnTransaction` 维护两层保护：

- **常规回退基线（`admit`）**：记录 target（及可选 draft）的 token 历史、`kv_token_count`、
  `DecodeTurnBaseline`，并在外层保存 speculative/connector 统计与 `sampled_fastpath_failed`。
- **条件 Full-Prompt COW 保护（`protect_full_prompt`）**：只要可复用的已物化前缀 `keep`
  小于当前物化长度（包括因 `prompt.len() - 1` 上限触发的回退）或 draft 需要回退，便在修改
  之前通过 `clone_for_session_fork` 克隆候选 decoder，并用 `kv_cache.fork` 保留原 KV 页的
  COW 引用（`FullPromptUndo`）。提交时释放备份序列；中止时由 `restore_full_prompt_pages`
  把保留的页引用转回、重建序列元数据并用 `max` 恢复各页 `filled` 长度（先恢复 target，再
  尝试恢复 draft），避免在错误处理路径上重新分配页列表。
- **提交后发布**：`publish_committed_tokens` 运行在 `resolve_turn` 的 `publish` 阶段，
  回调报错不会倒灌进已提交的 KV 状态。

### 3. Native 解码参与者：`NativeDecoderTurnParticipant`

在 `crates/onnx-genai-engine/src/engine/turn_lifecycle/native_participant.rs` 中，原生 `nxrt`
解码器需要同时处理 CPU 序列状态、受限的 CUDA decoder 替换、proposer 状态与输出权威：

- **分档物理基线（`NativeTurnBaseline`）**：按会话状态形态记录最小且完备的恢复点，涵盖
  `Empty`、`Resident`、`ExactCpu(SequenceState)`、`CudaPrefix`（recurrent + conditioning
  checkpoint）、`PreservedPrefix`（host past + recurrent + conditioning）以及带 governor
  `MemoryLease` 的 `Complete(NativePastSnapshot)`。
- **输出权威与提交收据（`NativeTurnOutputAuthority` / `NativeCommittedTurn`）**：权威对象
  绑定具体物理 decoder（`physical_origin: Arc<()>`）、逻辑身份 `NativeLogicalStateIdentity`
  与阶段（`Open` → 可选 `Staged` → `Committed | Aborted`）。`NativeDecoderTurnParticipant::commit`
  接受 `Open` 或 `Staged` 并铸造 `NativeCommittedTurn` 收据；
  `PreparedNativeBufferedExecution::complete` 在两条分支接收该收据，并在 speculative 分支
  校验其与已暂存权威匹配。
- **受限 CUDA owner 切换回滚（`CudaOwnerSwapUndo`）**：在无辅助 workflow 参与者且无共享
  proposer 的受限场景下，切到新会话时会安装一个独立的候选 CUDA decoder，并把换出的
  `NativeDecodeSession` 暂存在原逻辑会话的 `parked_cuda_owner`（最多允许一个 parked owner）。
  无论递归准入失败还是本轮中止，`CudaOwnerSwapUndo::rollback` 都会把原逻辑会话与原物理
  decoder 切回。
- **Panic 隔离与失败降级（poison + best-effort reset）**：`native_state_boundary` 用
  `catch_unwind` 把被包裹的物理状态操作中的 unwinding panic 转为普通错误。在常规恢复路径上，
  `abort` 分别处理 `Resident` 与 owner-swap 后尝试还原物理基线；若还原失败，调用方先清空
  `engine.native_active_session = None`，仅当准入 baseline 具备已物化长度
  （`materialized_len.is_some()`，`Empty` 基线不会触发）时调用 `poison_native_generation`
  标记该匹配 generation 为 poisoned（后续复用该 poisoned owner 的请求被显式拒绝），随后
  尽力对共享物理 decoder 执行 `reset()`（best-effort 恢复，若 `reset()` 亦失败则合并报错）。

## 五、不变量速查

> [!important] 维护 Turn 事务时的五条底线
> 1. 所有可失败的准备步骤必须在发生**不可逆写操作**之前完成（包括 `TurnTransaction::commit` 内部的写集准备）。
> 2. 在 `resolve_turn` 的缓冲生成路径中，token 回调只能在 `commit` 与 `settle` 之后的 `publish` 阶段触发；过程通知（`ProvisionalRevisions`、`PromptProgress`、streaming quanta）必须与整轮持久提交严格区分。
> 3. 回滚失败不得覆盖原始执行错误，必须保留原始原因与回滚诊断。
> 4. Native 常规物理基线恢复失败且基线已物化时，必须分离活跃槽位、标记受损逻辑 generation 为 poisoned，并尽力 reset 共享物理 decoder 以保护兄弟会话。
> 5. 新增后端或生成模式应复用 `resolve_turn`（或遵循相同状态机的 participant/transaction 契约），而非复制私有 `try/catch/rollback` 胶水。

## 正式来源

- [`engine::turn_lifecycle`](../../crates/onnx-genai-engine/src/engine/turn_lifecycle/mod.rs)
- [`NativeDecoderTurnParticipant`](../../crates/onnx-genai-engine/src/engine/turn_lifecycle/native_participant.rs)
- [`DecoderTurnParticipant`](../../crates/onnx-genai-engine/src/engine/turn_lifecycle/ort_participant.rs)
- [`pipeline::turn_transaction`](../../crates/onnx-genai-engine/src/pipeline/turn_transaction.rs)
- [`GenerationControl` & `GenerationBoundary`](../../crates/onnx-genai-engine/src/pipeline/mod.rs)

## 相关笔记

- [[architecture/Inference Request Lifecycle]]
- [[contracts/Runtime Contracts]]
- [[execution/Execution Backends]]
- [[memory/Virtual Memory for KV Cache]]
