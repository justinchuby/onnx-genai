---
title: Multi-Model Serving and Admission
aliases:
  - Multi-Model Registry
  - Model Admission and Eviction
  - 多模型服务与内存准入
tags:
  - architecture
  - server
  - registry
  - multi-model
  - admission
  - eviction
status: maintained
lang: zh-CN
created: 2026-12-15
updated: 2026-12-15
---

# Multi-Model Serving and Admission

> [!summary] 回答的问题
> 单台 `onnx-genai-server` 同时服务多个模型时，如何统一声明与发现模型、在不中断在途请求的前提下按数量上限与字节预算原子化准入和 LRU 驱逐、用路由层租约隔离跨模型会话，以及零中断热重载配置？

## 一、模型声明来源与配置模型（`models_config.rs`）

`crates/onnx-genai-server/src/models_config.rs` 用 `ModelSpec` 统一描述多模型注册项：

- `id`：API 请求 `"model"` 字段使用的路由键；
- `path`：模型目录或权重路径（`Arc<Path>`）；
- `package_variant`：可选的 model-package 显式命名变体；
- `eager`（默认 `true`）：启动时立即加载，或置为 `false` 仅注册为可用、待首次请求或管理接口按需懒加载；
- `warmup`（默认 `false`）：每次加载完成后执行一次轻量预热生成，提前初始化懒分配运行态；
- `pinned`（默认 `false`）：免受 LRU 数量上限与字节预算驱逐。

多模型配置支持两种来源，并由 `ModelReloadSource` 封装供后续热重载复用：

- **`--models-config`（`ModelReloadSource::ConfigFile`）**：支持 TOML 或 JSON 格式的 `models` 列表。
- **`--models-dir`（`ModelReloadSource::ModelsDir`）**：通过 `discover_model_directories` 扫描直接子目录，仅注册被 `ModelDirectory::load` 验证通过的子目录（如平铺 ONNX + tokenizer 目录或有效 model-package 目录，而非仅按文件名探测），以 `id = <目录名>`、`eager = true` 生成 `ModelSpec`；若扫描不到任何合法模型目录会直接报错（包括热重载期间）。

## 二、`ModelRegistry`、`ModelHandle` 与两层租约边界

`crates/onnx-genai-server/src/registry.rs` 的 `ModelRegistry` 管理“已声明可用（`available`）”与“当前常驻已加载（`models`）”两张视图。每个已加载模型封装为共享的 `Arc<ModelHandle>`，集中持有：

- 推理运行态：`EngineDriver`、`Tokenizer`、`ChatTemplate`、`ResponseTemplate`、`ToolProtocol`、声明的 `GenerationDefaults`、`FimConfig`、多模态/语音/图像/World Model 规格与 `PreparedModel`；
- 准入与生命周期原子状态：`last_request_at`（LRU 时间戳）、`pinned`、`resident_bytes`（构造期由磁盘体积估算初始化）、`active_requests` 与 `warmed`。

在 `ModelHandle::new` 构造期，注册表通过 `engine.bind_model(&id)` 把路由 ID 绑定到驱动上，确保所有会话键与租约键读取同一权威模型身份。

围绕 `ModelHandle` 存在两类正交保护边界，职责绝不混用：

1. **模型级防驱逐保护（`registry.rs`）**：`ModelHandle::is_eviction_protected` 综合判定 `pinned`、显式 RAII `ModelRequestLease`（按请求递增/递减 `active_requests`，如 embeddings 路径显式持有）、`Arc::strong_count > 1` 的在途句柄引用，以及底层 worker 活跃轮次计数，确保服务中的模型不会被驱逐中断。
2. **会话级独占轮次租约（`lease.rs`）**：不同模型的 worker 池各自独立分配 worker 与引擎会话 ID，`SessionPlacement` 本身附带模型实例 ID，但跨模型全局租约表仍需按模型键分区。`lease.rs` 使用 8 分片锁表（`DEFAULT_SHARDS = 8`）以复合键 `ModelSessionPlacement(ModelKey, SessionPlacement)` 在**路由层入队前**获取独占租约；若同一会话已有轮次在途，立即返回 `PackageExecutionError::ExclusiveLeaseConflict`（HTTP `409 Conflict`），避免第二轮被静默排队后覆盖对话状态。

## 三、字节预算严格准入（`--max-loaded-memory`）与数量上限尽力驱逐（`--max-loaded-models`）

两个容量控制参数的语义边界严格区分：

- **`--max-loaded-memory`（两阶段严格准入）**：在运行期按需加载前做预驱逐与字节预留，并在插入前再做一次基于磁盘估算的准入校验；若预算不足以容纳新模型，请求返回 HTTP `503 Service Unavailable`（`ModelMemoryBudgetExceeded`）。（启动期 eager 加载同步串行执行，不使用并发预留，准入失败直接作为启动错误返回。）
- **`--max-loaded-models`（加载后尽力驱逐）**：仅配置数量上限时，新模型先构造并插入 `models`，再通过 `enforce_eviction` 驱逐空闲未受保护的 LRU 模型；若其余已加载模型全部处于 pin 或在途保护状态，`enforce_eviction` 会提前退出，加载仍会成功（不返回 `503`）。

```mermaid
flowchart TD
    IN[Runtime Load under --max-loaded-memory<br/>estimate_model_path_bytes] --> PRUNE[prune_completed_retired_bytes<br/>sum loaded + in_flight_load + live_retired]
    PRUNE --> SIM{Phase 1: Simulate LRU victims<br/>skip loading_id / pinned / protected<br/>prefer non-default}
    SIM -->|Insufficient room| REJ[HTTP 503 ModelMemoryBudgetExceeded<br/>this simulation evicts 0 models + blocking summary]
    SIM -->|Fits budget| COMMIT[Phase 2: Remove victims + reserve in_flight_load_bytes<br/>release_handles outside lock]
    COMMIT --> LOAD[Construct ModelHandle]
    LOAD --> PUB[Pre-insert estimate re-check + publish<br/>post-insert best-effort enforce_eviction]
```

字节预算准入的关键细节：

- **磁盘体积估算（`estimate_model_path_bytes`）**：`ModelHandle::resident_bytes()` 始终采用构造期磁盘体积估算（而非运行期实测 RAM/VRAM）——常规单文件取文件大小；分片 GGUF（`*-00001-of-0000N.gguf`）合并同目录下全部匹配分片；目录按最大深度 2（不跟随符号链接）累计常规文件字节数，使驱逐发生在加载分配之前而非 OOM 之后。
- **三项完整会计口径（`total_accounted_bytes_excluding_load`）**：预算核算同时计入：
  1. 已加载常驻模型的估算字节数；
  2. 其他并发加载任务的预留字节数（`in_flight_load_bytes`），防止多个不同 ID 的并发加载联合击穿 `--max-loaded-memory`；
  3. 仍在排空中的已移除模型字节数（`live_retired_bytes`）：`remove_loaded` 会持续计费，直到该句柄全部 worker 的退出见证（exit witnesses）完成并通过 `prune_completed_retired_bytes` 清理，而不只是等待 `Arc` 计数归零。
- **两阶段仿真与边界（`evict_for_incoming_budget`）**：第一阶段只做只读仿真，按 `last_request_at` 从小到大挑选空闲未受保护牺牲者（优先非默认模型，仅在默认模型空闲、未受保护且为唯一候选时回退选择默认模型）。单次仿真若无法腾出足够空间，直接返回 `ModelMemoryBudgetExceeded` 并附带按状态分类的 `blocking` 摘要（`pinned`、`in-flight`、`loading`、`draining-workers`），该次被拒仿真不会驱逐任何模型（需注意：若预检阶段已驱逐牺牲者，随后构造或发布阶段才失败，先前已驱逐的模型不会被恢复）。
- **优雅释放（`release_handle`）**：被移除句柄在锁外通过 `Arc::into_inner` 判断：若无其他持有者则同步 `shutdown()` 并等待 worker 退出；若仍有在途请求持有 `Arc<ModelHandle>`，则由最后一个请求结束时自然关闭 worker，不中断活响应。

## 四、配置热重载（`reload_from_source` / `reload_specs`）

通过 `POST /v1/admin/reload` 触发热重载（未配置重载源时返回 HTTP `400`）。热重载分阶段执行：**先在锁外读取并校验配置源**，再获取 `reload_lock` 与 `policy_lock` 写锁执行注册表差异提交，随后释放 `policy_lock` 并逐个执行新/更新模型的 eager 加载：

1. **前置校验与状态码**：配置文件（TOML/JSON）自身的重复 ID 等格式错误在 `ModelsConfig::validate` 阶段以普通错误失败，端点映射为 HTTP `500`；进入 `reload_specs` 后与托管缓存或 preset 注册产生的 ID 冲突（或直接传入的重复 spec ID）返回 `ReloadConflictError`，映射为 HTTP `409 Conflict` 且不改动现有注册表。
2. **三类差异动作（返回 HTTP `200` 与 `ReloadReport`，含 `added`/`updated`/`removed`/`unchanged`/`loaded`/`failed`）**：
   - **已移除（`removed`）**：从 `available` 与 `pinned_overrides` 删除，已加载句柄移入 `to_drain` 在锁外优雅释放（在途请求持有的旧句柄继续完成）；
   - **与已存储 `path` 及 `package_variant` 完全一致（`unchanged`）**：已加载句柄保持热态持续服务；仅刷新有效 `pinned` 状态（若配置中 `pinned` 相对旧值变化则清除运行期 `pinned_overrides`），且仅在显式 `eager: false → true` 转换且当前未加载时才触发加载，不会拉起先前被驱逐的未变更 `eager` 模型。（注意：启用 `--model-cache-dir` 时启动期会把配置路径规范化为绝对路径，而重载会直接比对新读入路径与已存储路径，因此配置中写相对路径可能被判定为 `updated` 而触发替换。）
   - **新增或路径/`package_variant` 变更（`added` / `updated`）**：先提交新注册并移除旧句柄，再在 `policy_lock` 之外尝试 eager 加载；单个加载失败（包括字节预算不足）记入 `ReloadReport.failed` 而**不会回滚恢复旧句柄**，HTTP 仍返回 `200`。已绑定旧 worker 池的多轮对话会话不会自动迁移到替换后的新 worker 池。

## 五、HTTP 控制面与策略 Opt-In（`lib.rs`、`routes/admin.rs`）

- **`GET /v1/models`**（默认注册）：输出当前可见目录（被 preset 去重的缓存 ID 不会重复列出），展示生命周期状态（含下载中/未完成传输）、`executable`、缓存归属与 `source` 线缆标签（非缓存基模型统一标记为 `"models_dir"`，并不特指来自 `--models-dir`）。输入模态（`architecture.input_modalities`）与 `context_length` 仅在模型已加载且具备对应元数据时出现；启用 `--speculative-aliases` 时为已加载模型追加 `model@<alias>` 条目（详见 [[performance/Speculative Decoding and MTP]]）。
- **兼容模型管理端点**（路由器检查 `enable_admin_endpoints || enable_model_management_endpoints`；CLI 侧传入 `--model-cache-dir` 时会自动打开 `enable_model_management_endpoints`）：`POST /models/load`、`POST /models/unload` 与 `POST /v1/speculative`。相邻的 `/models` 下载与删除变更端点则独立注册，并在 handler 内以是否配置 model manager（托管缓存）为门控。
- **Admin 端点**（需显式开启 `enable_admin_endpoints`）：
  - `GET /v1/admin/models`
  - `POST /v1/admin/models/{id}/load`
  - `POST /v1/admin/models/{id}/warm`
  - `POST /v1/admin/models/{id}/pin` 与 `DELETE /v1/admin/models/{id}/pin`
  - `DELETE /v1/admin/models/{id}`
  - `POST /v1/admin/reload`
  - `POST /v1/admin/resources/vram-limit`

## 正式来源

- [`models_config.rs`](../../crates/onnx-genai-server/src/models_config.rs)
- [`registry.rs`](../../crates/onnx-genai-server/src/registry.rs)
- [`lease.rs`](../../crates/onnx-genai-server/src/lease.rs)
- [`lib.rs`](../../crates/onnx-genai-server/src/lib.rs)
- [`routes/admin.rs`](../../crates/onnx-genai-server/src/routes/admin.rs)
- [`routes/mod.rs`](../../crates/onnx-genai-server/src/routes/mod.rs)

## 相关笔记

- [[architecture/Inference Request Lifecycle]]
- [[architecture/Turn Transaction Lifecycle]]
- [[memory/Memory Management for Beginners]]
- [[performance/Speculative Decoding and MTP]]
