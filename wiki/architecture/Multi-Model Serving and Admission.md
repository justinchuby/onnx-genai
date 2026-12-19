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
updated: 2026-12-18
---

# Multi-Model Serving and Admission

> [!summary] 回答的问题
> 一套服务如何加载多个模型、为新模型腾出空间，并保护正在执行的请求？

内置 HTTP 服务和自定义 Rust 服务可以使用同一个 `nxrt-serving` 运行时。
它管理模型目录、加载、驱逐、worker 和会话租约；`nxrt-server` 处理 HTTP 协议、鉴权和
流式响应。单轮推理由 `nxrt-engine` 执行。接入自己的服务时，见
[Rust 服务 API](../../docs/RUST_SERVING.md)。

## 一、声明与发现模型

每个模型的声明（`ModelSpec`）把可路由的名字与模型来源对应起来：

- `id`：API 请求 `"model"` 字段使用的路由键；
- `path`：模型目录或权重路径；
- `package_variant`：可选的 model-package 显式命名变体；
- `eager`（默认 `true`）：启动时立即加载，或置为 `false` 仅注册为可用、待首次请求或管理接口按需懒加载；
- `warmup`（默认 `false`）：每次加载完成后执行一次轻量预热生成，提前初始化懒分配运行态；
- `pinned`（默认 `false`）：免受 LRU 数量上限与字节预算驱逐。

内置服务可以从两种来源读取配置，热重载时会重新读取启动时选定的来源：

- **`--models-config`**：读取 TOML 或 JSON 格式的 `models` 列表。
- **`--models-dir`**：检查直接子目录是否为有效的模型目录，以目录名为 ID 并默认立即加载。没有找到有效目录时，启动或重载会报错。

## 二、模型驻留与会话租约

目录会声明哪些模型可用，注册表则记录哪些模型已经加载。加载后的句柄持有该模型的
worker 池、分词器、聊天模板和其他推理配置。两个租约分别保护不同的资源：

1. **模型级保护**：请求持有模型租约或加载句柄时，LRU 不会驱逐该模型。已固定的模型和仍有活跃轮次的模型也不参与驱逐。
2. **会话级租约**：路由在入队前为会话取得独占租约，防止两轮同时更新同一段对话。第二轮若与在途轮次冲突，HTTP 返回 `409 Conflict`。租约同时区分模型、已加载实例和 worker，因此不同模型即便使用相同的本地会话编号，也不会互相阻塞。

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
- **先规划再驱逐**：注册表先从可驱逐的非默认模型中挑选最近最少使用的模型；如果还不够，才考虑空闲且未受保护的默认模型。预检拒绝时不会驱逐模型，并会说明哪些模型因固定、在途、加载中或排空中而不能释放空间。如果预检后已经驱逐了模型，后续加载失败不会恢复它们。
- **优雅释放（`release_handle`）**：被移除句柄在锁外通过 `Arc::into_inner` 判断：若无其他持有者则同步 `shutdown()` 并等待 worker 退出；若仍有在途请求持有 `Arc<ModelHandle>`，则由最后一个请求结束时自然关闭 worker，不中断活响应。

## 四、配置热重载

通过 `POST /v1/admin/reload` 触发热重载（未配置重载源时返回 HTTP `400`）。热重载分阶段执行：**先在锁外读取并校验配置源**，再获取 `reload_lock` 与 `policy_lock` 写锁执行注册表差异提交，随后释放 `policy_lock` 并逐个执行新/更新模型的 eager 加载：

1. **前置校验与状态码**：配置文件（TOML/JSON）自身的重复 ID 等格式错误在 `ModelsConfig::validate` 阶段以普通错误失败，端点映射为 HTTP `500`；进入 `reload_specs` 后与托管缓存或 preset 注册产生的 ID 冲突（或直接传入的重复 spec ID）返回 `ReloadConflictError`，映射为 HTTP `409 Conflict` 且不改动现有注册表。
2. **三类差异动作（返回 HTTP `200` 与 `ReloadReport`，含 `added`/`updated`/`removed`/`unchanged`/`loaded`/`failed`）**：
   - **已移除（`removed`）**：从 `available` 与 `pinned_overrides` 删除，已加载句柄移入 `to_drain` 在锁外优雅释放（在途请求持有的旧句柄继续完成）；
   - **与已存储 `path` 及 `package_variant` 完全一致（`unchanged`）**：已加载句柄保持热态持续服务；仅刷新有效 `pinned` 状态（若配置中 `pinned` 相对旧值变化则清除运行期 `pinned_overrides`），且仅在显式 `eager: false → true` 转换且当前未加载时才触发加载，不会拉起先前被驱逐的未变更 `eager` 模型。（注意：启用 `--model-cache-dir` 时启动期会把配置路径规范化为绝对路径，而重载会直接比对新读入路径与已存储路径，因此配置中写相对路径可能被判定为 `updated` 而触发替换。）
   - **新增或路径/`package_variant` 变更（`added` / `updated`）**：先提交新注册并移除旧句柄，再在 `policy_lock` 之外尝试 eager 加载；单个加载失败（包括字节预算不足）记入 `ReloadReport.failed` 而**不会回滚恢复旧句柄**，HTTP 仍返回 `200`。已绑定旧 worker 池的多轮对话会话不会自动迁移到替换后的新 worker 池。

## 五、HTTP 控制面与健康状态

`/health` 的 `ready` 和 `/v1/status` 的 `healthy` 都取自服务运行时的默认模型就绪状态。
例如，配置好的懒加载默认模型可以按需接单，而没有默认模型的空目录尚未就绪。
HTTP 检查成功不等于模型已就绪；状态含义见
[运行时健康与遥测](../../docs/RUST_SERVING.md#runtime-health-and-release-telemetry)。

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

- [Rust 服务 API](../../docs/RUST_SERVING.md)
- [并行服务](../../docs/PARALLEL_SERVING.md)
- [会话并发与租约](../../docs/architecture/SESSION_CONCURRENCY.md)

## 相关笔记

- [[architecture/Inference Request Lifecycle]]
- [[architecture/Turn Transaction Lifecycle]]
- [[memory/Memory Management for Beginners]]
- [[performance/Speculative Decoding and MTP]]
