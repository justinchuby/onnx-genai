---
title: Continuous Batching
aliases:
  - Continuous Batching and Multi-Slot Interleaving
  - 连续批处理与多槽位调度
tags:
  - performance
  - batching
  - scheduler
  - prefill
  - decode
status: maintained
lang: zh-CN
created: 2026-12-15
updated: 2026-12-15
---

# Continuous Batching

> [!summary] 回答的问题
> 多条生成请求并发到达时，运行时如何判断解码后端是否支持连续批处理、在固定物理行上动态准入与回收序列、在 CPU/Metal/混合架构上以 `O(1)` 指针交换实现多槽位交错分块 prefill，并通过 decode-repay 节拍器保护在线 decode 延迟，以及独立的 `onnx-genai-scheduler` 如何提供公平共享与符号级批次准入？

## 一、能力声明与真实占用观测（`BatchingCapability` 与 `BatchOccupancy`）

在 `crates/onnx-genai-engine/src/batched.rs` 中，引擎不靠启发式猜测是否能批处理，而是用两类显式结构区分“能不能批”与“每轮推进了几行”：

- **`BatchingCapability`**：用 `max_concurrent_sequences: Option<usize>` 描述解码路径的结构性上限——`None` 表示无结构上限（仅受内存与 `--max-batch` 约束），`Some(1)` 表示该解码路径只能单序列推进；附带面向运维的 `reason` 字符串（可用于日志与 `/v1/resources`）。`effective_max_batch(requested)` 会把请求宽度钳制到合法区间（注意：具体适配器构造仍可能有更严格契约，例如 Native CUDA 的 `NativeBatchedDecodeSession` 要求 `max_batch` 精确等于已钉死的 CUDA 批宽，而非仅小于等于）。
- **`BatchOccupancy`**：记录每次调用批执行器推进的行数。在真正共享一次模型前向的 ORT 与 Native CUDA 路径上，它直接反映同一前向共解码的序列数；而在非 CUDA 的多槽位交错路径（`NativeSlotBatchedDecodeSession`）上，它统计的是本轮 `step_select` 调度的槽位数，而非单次模型调用合并的行数。

## 二、`ContinuousBatchManager` 与声明式循环驱动

`ContinuousBatchManager` 管理 FIFO 等待队列（`queue`）、固定宽度的物理行数组（`rows`）、准入通知（`admissions`）与输出事件（`events`），并把每轮步进纳入声明式工作流执行：

```mermaid
flowchart LR
    Q[FIFO Queue<br/>submit] --> ADMIT[admit_available_rows<br/>FIFO into fixed physical slots]
    ADMIT --> CURSOR[WorkflowGenerationCursor::advance<br/>onnx-genai.continuous-batch]
    CURSOR --> STEP[Optional prefix restore + 1 prefill_row_chunk<br/>+ decode step_select]
    STEP --> ROUTE[Per-row logits extraction<br/>HostRows / Ort / conditional DeviceToken]
    ROUTE --> CHECK[finish_pass<br/>pass-end emit vs committed+staged diagnostic]
```

关键边界设计：

- **固定物理行与声明式游标**：`ContinuousBatchManager` 通过 `WorkflowGenerationCursor` 驱动重著为 `onnx-genai.continuous-batch` 契约的循环，以“每行 1 token 占位 prompt”固定行轴宽度——某行结束后保持空位而不平移相邻行。等待队列到物理行的准入严格按 FIFO（`queue.pop_front()`）执行。`step()` 先执行 `admit_available_rows()`，推进一次 `cursor.advance(...)`，回放本步登记的 `pending_output_rollbacks`；当整个 pass 结束时，`finish_pass` 作为**pass 结束后的诊断校验**，逐行比对声明式 emit 流与“已提交 token + 仍在运行行的 staged token”，以便及时发现行复用导致的流不一致（行事件本身在行提交时已发布，而非等到 pass 结束才释放）。
- **多 EOS 停止策略**：构造管理器时一次性解析完整的 `EndTokenPolicy`，避免多 EOS 模型在批处理路径上因只读 tokenizer 首 EOS 而越界继续生成。
- **按行设备/宿主机 logits 路由（`RowPending` 与 `LogitsD2hStats`）**：提取层内置条件路由——当后端返回设备常驻 logits（`BatchStepLogits::Device`）时，仅需要宿主机 processor 链或 logprobs 的行才搬运完整 `[vocab]` logits（`RowPending::HostLogits`），可设备端采样的行只回传 4 字节 token ID（`RowPending::DeviceToken`），并由 `routed_stats` 核算实际 D2H 字节量。当前内建适配器中，Native CUDA 与 Native 多槽位适配器返回 `HostRows`，两个 ORT 适配器返回 `Ort`；4 字节直通路径目前仅在后端实现返回 `Device` 时激活。

## 三、后端适配器与非 CUDA 多槽位 `O(1)` 切换（`slot_batch.rs`）

所有连续批处理后端统一藏在 `BatchedDecodeSession` trait 后，分为两类物理执行模型：

- **共享单次前向**：ORT 静态/共享缓冲路径（`BatchedStaticCacheDecodeSession`、`BatchedSharedBufferDecodeSession`）与 Native CUDA 路径（`NativeBatchedDecodeSession`）在一次模型调用中共同推进多条序列。
- **多槽位顺序交错前向**：非 CUDA Native 路径（CPU、Drift Metal、混合 GDN/Conv/PLE/QSA）通过 `NativeSlotBatchedDecodeSession` 驱动多条并发序列；在 `step_select` 中逐槽切换状态并分别执行 `decode_next_logits(&[token], ...)`，通过分块 prefill 与槽位交错把短请求与在线 decode 穿插推进。

`crates/onnx-genai-engine/src/native_decode/slot_batch.rs` 定义了多槽位切换的零拷贝核心：

- **每槽位独立物理状态（`NativeSlotState`）**：为每个并发槽位持有独立的 `NativePastMap`（涵盖 KV cache 及 GDN/Conv/PLE/QSA 循环/压缩状态）、`current_len` 与 `kv_dirty_rows`。
- **`O(1)` 指针交换与异常安全守卫（`with_slot_state`）**：切换活跃槽位时直接用 `std::mem::swap` 互换 `past`/`current_len`/`kv_dirty_rows`，零张量拷贝、不重新导入 Metal UMA 共享缓冲。内嵌 `SlotSwapGuard` 在 `Drop` 中无条件换回状态；若前向过程中发生 panic unwind，会立即失活受损槽位并重置共享解码器，避免留下撕裂边界。
- **准入门槛（加载期 + `slot_continuous_batch_limit`）**：加载期（`native_decode/load.rs`）若检测到存在或无法排除可变语义节点状态，会先把 `requested_slot_batch` 压回 `1`；在此基础上，`slot_continuous_batch_limit` 仅在 `requested_slot_batch >= 2`、`cuda.is_none()`、`supports_past_snapshots()`、`cpu_kv.is_none()` 且 `conditioning_identity.is_none()` 时开放多槽位并发，否则返回 `1`。
- **分级前缀缓存集成**：`assign_row` 只初始化空槽位；在后续分块执行步中、进入 `DecodeRepayPacer` 债务检查之前，管理器会对符合条件的零长度非 `cold_start` 行尝试从 `TieredPrefixStore` 恢复前缀（要求已配置存储、prompt 长于 1 个 block 且解码器支持；恢复 I/O 不计入 prefill 债务预算）。若块导入失败，则记录告警并回退到普通分块 prefill（详见 [[memory/Tiered KV Prefix Cache]]）。

## 四、自适应分块 Prefill 与 Decode-Repay 节拍器（`DecodeRepayPacer`）

当长 prompt 在批次中途到达时，一次性跑完整个 prefill 会把正在 decode 的其他序列的 ITL（inter-token latency）拉出巨大毛刺。在支持 `prefill_row_chunk` 的批会话上，`ContinuousBatchManager` 与 `DecodeRepayPacer` 协同调度已准入行的 prefill 与 decode：

1. **已准入行内的最短剩余 prefill 优先（SJF）**：行准入本身是 FIFO，但进入物理槽位后，每步从剩余超过 1 个 prompt token 的待 prefill 行中挑选 `context_len - row_len` 最小的一行，让短 prompt 尽快进入活跃 decode，避免被长上下文 prompt 队头阻塞。
2. **按本轮可单步 `step_select` 的行数自适应缩块**：计入 `decode_rows.len()` 的包括所有已进入生成阶段的行以及只剩最后 1 个 prompt token 的行，块宽上限随之平滑收缩（实际块长按 `context_len` 截断）：
   - `0` 条 decode-ready 行：上限 `512`（`CHUNK_NO_DECODERS`）；
   - `1..=2` 条 decode-ready 行：上限 `256`（`CHUNK_LIGHT_DECODE`）；
   - `3+` 条 decode-ready 行：上限 `128`（`CHUNK_HEAVY_DECODE`）。
   当 `end == context_len`（末块）时置 `want_logits = true`，直接产出该行首个待采样 logits。
3. **债务记账与 decode 偿还**：
   - 每执行一块 prefill，按实测耗时乘以 `DEBT_RATIO = 0.25` 累加 `prefill_debt_ms`，并封顶于 `MAX_PREFILL_DEBT_MS = 80.0 ms`（防止单次大块导致后续 prefill 无限饥饿）；
   - 每执行一轮 `step_select`，从 `prefill_debt_ms` 中直接扣减该轮耗时（下限为 `0.0`）；
   - 只有当 `decode_rows.len() == 0` 或 `prefill_debt_ms <= 0.0` 时，`can_prefill` 才放行下一块 prefill。

单序列层面的分块 prefill 与查询轴补齐原理见 [[performance/Chunked Prefill]]。

## 五、独立的调度器策略与组件管线符号准入（`onnx-genai-scheduler`）

`ContinuousBatchManager` 本身按 FIFO 准入物理行；而 `crates/onnx-genai-scheduler` 为独立调度器与多组件管线提供两套与具体张量轴号解耦的通用原语：

- **优先级公平共享（`policy.rs::FairSharePolicy`）**：由独立的 `Scheduler` 在配置为 fair-share 模式时选用，面向 `(Low, Normal, High)` 三个优先级类实现赤字加权轮询（deficit-weighted round-robin）。所有权重必须非零以维持防饿死保证；空闲类不累积也不保留赤字信用，防止沉寂类苏醒后囤积突发流量。
- **符号级物化批次准入（`batch_admission.rs`）**：由组件管线批处理路径（`pipeline/batching.rs`）调用，不硬编码轴编号，而是由 `BatchPolicy` 声明每个形状符号的聚合规则（`BatchDimensionAggregation::Sum` 用于 packed/request 计数轴，`Maximum` 用于 padded/invariant 轴）、必须一致的维度集合（`uniform_dimensions`）以及物化后尺寸乘积上限（`MaterializedBudget`，天然把 padding 计入预算）。`group_batch_contributions` 在**不重排请求**的前提下贪心切分最大连续合法分组；若单条请求本身就超出预算，直接返回 `BatchAdmissionError::BudgetExceeded`。

## 六、行级事务基线与故障隔离边界

连续批处理中，每条序列各自携带事务基线（详见 [[architecture/Turn Transaction Lifecycle]]）：

- 进入轮次前通过 `ContinuousBatchRowBaseline::capture` 捕获该行的上下文、已生成 token/文本、步数、前缀缓存命中长度、logprobs 与 `SamplingRng`（并拒绝没有快照/恢复契约的 custom sampler），同时保存后端行快照 `BatchedRowSnapshot` 与工作流 emit 基线 `output_baseline`。
- **单行隔离范围**：当单行被取消或发生行本地 token 处理错误且状态恢复与槽位释放成功时，仅回滚该行的状态、后端快照与声明式 emit 游标并发出 `ContinuousBatchEvent::Aborted`，不影响同批次其余健康行。
- **步级 / 清理级故障**：若 `decode_next_pending_rows`（包括一次 decode 前向或某行的 `prefill_row_chunk`）返回后端错误，`run_batch_node` 会中止本步捕获的全部 `advancing_rows`（即使后端尚未触达其中部分行）；此外若 `abort_detached_row` 期间快照恢复或释放本身失败，或工作流发布阶段失败，错误会直接向上传播。

## 正式来源

- [`batched.rs`](../../crates/onnx-genai-engine/src/batched.rs)
- [`native_decode/slot_batch.rs`](../../crates/onnx-genai-engine/src/native_decode/slot_batch.rs)
- [`onnx-genai-scheduler/src/lib.rs`](../../crates/onnx-genai-scheduler/src/lib.rs)
- [`onnx-genai-scheduler/src/policy.rs`](../../crates/onnx-genai-scheduler/src/policy.rs)
- [`onnx-genai-scheduler/src/batch_admission.rs`](../../crates/onnx-genai-scheduler/src/batch_admission.rs)

## 相关笔记

- [[performance/Chunked Prefill]]
- [[performance/Performance Engineering Playbook]]
- [[performance/Speculative Decoding and MTP]]
- [[architecture/Turn Transaction Lifecycle]]
- [[memory/Tiered KV Prefix Cache]]
