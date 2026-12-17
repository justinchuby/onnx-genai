---
title: Dynamic CUDA Plugin Architecture
aliases:
  - Dynamic CUDA EP
  - CUDA Plugin ABI
  - CUDA 动态插件架构
tags:
  - execution
  - cuda
  - plugin
  - abi
  - memory
status: maintained
lang: zh-CN
created: 2026-12-15
updated: 2026-12-15
---

# Dynamic CUDA Plugin Architecture

> [!summary] 回答的问题
> 为什么将 `nxrt-ep-cuda` 封装为按需加载的动态插件 `nxrt-ep-cuda-plugin`，以及宿主与插件如何在不静态链接 CUDA 的前提下保证配置隔离、显存生命周期与 CUDA Graph 回放安全？

## 一、为什么要摆脱对 `nxrt-ep-cuda` 的静态链接

将 CUDA execution provider(执行提供者,EP) 直接静态链接进上层宿主（如 `nxrt-python`、
`nxrt-session` 或 `nxrt-engine`）会同时带来三类结构性耦合：

1. **构建与分发耦合**：CUDA 工具链版本（`cuda-12060`、`cuda-12080` 等）、NVRTC/cuBLAS/cuDNN
   wheel 搜索根和目标 GPU 架构会渗透进原本可移植的宿主二进制与 Python wheel。
2. **ABI 与宿主绑定冲突**：同一个进程里可能同时存在标准 ONNX Runtime 宿主与原生 `nxrt`
   会话；静态链接让运行时难以按需替换或隔离 EP 实现。
3. **编译膨胀**：上层产品层每做一次无关改动，都要为数十个 CUDA kernel 目标付出链接与
   feature 透传成本。

解法是把**纯数据策略与契约**留在轻量共享层 `nxrt-ep-api::offload`（零 CUDA 依赖），
将动态加载路径上的 CUDA 实现封装进单一动态库 `nxrt-ep-cuda-plugin`（`cdylib`），
由宿主按需 `dlopen` 发现并协商能力（`nxrt-python` 已彻底移除对 `nxrt-ep-cuda`
的静态依赖；`nxrt-session/cuda` 与 `nxrt-engine/native-cuda` 目前在显式开启时仍
静态链接 `nxrt-ep-cuda`，直至单 factory 设备常驻插件路径完成实机验证）。

```mermaid
flowchart TB
    HOST[Host crates<br/>nxrt-python · nxrt-session · nxrt-engine]
    API[nxrt-ep-api<br/>offload 纯数据类型 + abi::extensions + abi::cuda_plugin]
    PLUGIN[nxrt-ep-cuda-plugin cdylib<br/>CreateEpFactories · ReleaseEpFactory · nxrt_ep_query_extensions_v1]
    ADAPTER[nxrt-ep-plugin<br/>ORT C ABI 导出与 ExportedFactory 生命周期]
    CUDA[nxrt-ep-cuda<br/>CudaRuntime · kernels · weight_paging · CudaGraphLifecycle]

    HOST --> API
    API -. dlopen / C ABI .-> PLUGIN
    PLUGIN --> ADAPTER
    PLUGIN --> CUDA
```

## 二、发现策略与 Fail-Closed 语义

宿主通过 `nxrt_ep_api::abi::cuda_plugin::discover_cuda_plugin_library` 定位插件，
优先级严格固定：

1. **显式绝对路径覆盖（`ONNX_GENAI_CUDA_EP_LIB`）**：一旦设置，它具有唯一裁决权。
   在显式加载路径（如 `CudaPluginFactoryHandle::open`、`load_cuda_plugin_provider`）中，
   如果路径不存在或不可加载，会立即 fail closed 并返回明确诊断，绝不静默回退到其他目录，
   防止测到或跑错旧版本 `.so`/`.dll`。（相比之下，进程级缓存的可用性探测
   `load_cuda_plugin_extensions` / `probe_cuda_available` 在首次未加载成功时直接返回
   `None`/`false`，且成功后复用缓存实例。）
2. **已注册搜索根**：宿主在加载前通过 `set_cuda_plugin_search_paths` 替换进程级搜索根列表；
   对每个 `<root>` 依次检查 `<root>`、`<root>/nxrt_plugins`、`<root>/nxrt`、
   `<root>/nxrt_ep_cuda`。
3. **当前可执行文件目录及其父目录**：依次检查可执行文件同级目录与上一级目录，方便本地
   开发与打包部署。

## 三、在 ORT Plugin ABI 之上叠加版本化 V1 扩展

`nxrt-ep-cuda-plugin` 并不发明一套平行于 ORT 的基础插件协议，而是继续导出标准
ORT 入口（`CreateEpFactories` / `ReleaseEpFactory`），再以 `nxrt_ep_query_extensions_v1`
作为权威扩展发现入口返回 `NxrtEpExtensionsV1` 能力表（部分历史或直调符号如
`nxrt_ep_configure_v1`、`nxrt_ep_create_configured_factory_v1` 也单独导出）。

### 槽位对齐的前缀协商

`NxrtEpExtensionsV1` 随功能演进在尾部追加回调槽位，但保持 `version == EP_EXTENSIONS_VERSION`
与固定前缀布局（基础前缀 `EP_EXTENSIONS_V1_BASE_SIZE` 止于 `probe_device_available` 之前）：

- 插件侧 `respond_extensions_v1` 收到调用方的 `struct_size` 后，通过 `negotiated_v1_size`
  向下取整到最后一个**完整落入缓冲区**的回调槽位末尾，再通过
  `allowed_v1_capabilities_for_size` 屏蔽掉超出协商尺寸的能力位后拷贝，绝不写入半个函数指针。
- 宿主侧 `validate_extensions_table` 逐位校验：声明了某能力位但回调为 null，或出现未知能力位，
  均视为 ABI 违规直接拒绝；未声明能力位对应的回调在宿主端解析为 `None`。

### CUDA 插件按构建 feature 导出的扩展能力

- **未启用 `cuda` feature（stub 构建）**：仅声明 `CAP_CONFIGURE_V1`、`CAP_GOVERNED_FACTORY_V1`、
  `CAP_DEVICE_PROBE_V1` 与 `CAP_CREATE_CONFIGURED_FACTORY_V1`。
- **启用 `--features cuda`（完整 CUDA 插件）**：除上述 4 项外，还声明下表中的全部能力位：

| 能力位 | 回调 / 子表 | 用途 |
|---|---|---|
| `CAP_CONFIGURE_V1` | `configure` | 历史进程级预配置入口（向后兼容旧宿主） |
| `CAP_GOVERNED_FACTORY_V1` | `create_governed_factory` | 绑定外部 `ForeignDeviceGovernor` 的受管 factory 构造入口 |
| `CAP_CREATE_CONFIGURED_FACTORY_V1` | `create_configured_factory` | **首选**：单次原子传入配置键；其中 `cuda.device_ordinal` 与 `cuda.offload.*` 进入按 factory 隔离的不可变 `PluginPreFactoryConfig`，`cuda.wheel_search_paths` 则安装到镜像级 `WHEEL_SEARCH`（一次安装、冲突或探测后补装均拒绝） |
| `CAP_DEVICE_PROBE_V1` | `probe_device_available` | 在不创建完整 factory 的前提下探测指定 GPU ordinal 是否可用 |
| `CAP_OFFLOAD_TELEMETRY_V1` | `query_offload_telemetry` | 读取/重置全局 `GlobalOffloadStats`、权重驻留热集统计与 `WeightKeyTrace`（paging/offload/residency 遥测） |
| `CAP_DEVICE_ARGMAX_V1` | `device_argmax` | 在设备端直接执行 logits argmax，避免把整行词表回传主机 |
| `CAP_DEVICE_GRAPH_V1` | `query_device_graph_api` | 受管 CUDA Graph 捕获、分段/整图回放、reset 与 owner 退休 |
| `CAP_DEVICE_RUNTIME_V1` | `query_device_runtime_api` | 设备内存分配/释放、H2D/D2H/D2D 拷贝、stream sync 与权重驻留预算控制 |
| `CAP_CUDA_LEGACY_STREAM_FENCE_V1` | `cuda_legacy_stream_fence` | 无 factory 构造的独立 legacy-stream fence 传输辅助 |
| `CAP_VALIDATE_EXTERNAL_DEVICE_RANGE_V1` | `validate_external_device_range` | 校验来自同一插件镜像的外部设备地址范围元数据 |

`PluginRuntime::create_factory` 只要看到插件声明了 `CAP_CREATE_CONFIGURED_FACTORY_V1`，
就会自动优先走单次原子构造，把 ordinal 与 offload 策略隔离在 `PluginPreFactoryConfig` 中，
并严格拒绝未知的 `cuda.offload.*` 键。

## 四、跨越动态库边界的五条核心安全不变量

动态库 FFI 边界上最隐蔽的 bug 往往不是"指针传错"，而是并发状态机与释放归属错配。
当前 `ep-api`、`ep-plugin` 与 `ep-cuda-plugin` 联合守住五条硬不变量：

### 1. 宿主 `OrtApi` 与 `OrtStatus` 的单一归属

一个插件镜像原则上可能被不同宿主（如真实 ORT 进程与原生 `nxrt` 宿主）先后调用。
- `create_factories` 在调用 CUDA 构造前通过 `HOST_BINDING` + RAII `HostBindingReservation`
  原子预占当前活跃宿主 `OrtApi`；只要前一个宿主仍有存活 factory，不同宿主的并发构造立即被拒绝，
  消除 TOCTOU 竞态。
- 每个 factory 在 `RegisteredFactory.api` 中记录创建它的 `*const OrtApi`，所有扩展回调与
  构造失败路径都通过创建方宿主分配 `OrtStatus*`（`factory_fail_status` /
  `create_status_for_api_base`，必要时从 `ORT_API_VERSION` 回退到 `GetApi(1)`），绝不把 A 宿主
  分配的状态交给 B 宿主释放。
- `ExportedFactory` 在挂载自定义算子域时通过 `attach_custom_op_domain_with_releaser` 随域
  保存创建宿主的 `ReleaseCustomOpDomain`，确保析构绝不调用错宿主的释放函数。

### 2. 分配生命周期与所属 factory 强绑定

`DeviceBuffer` 本身记录了指针、设备、长度、对齐及所有权/退休元数据，但并不持有指向创建它的
plugin factory 的强引用，因此在类型系统上无法阻止"先销毁 factory 再用 buffer"或"把 factory A
的显存传给 factory B 的流"。

宿主封装 `CudaPluginFactoryHandle`（内部持有 `Arc<CudaPluginFactoryInner>`）在 `allocate` 时
返回 RAII 句柄 `CudaPluginBuffer`：
- 每个 `CudaPluginBuffer` 持有对 `Arc<CudaPluginFactoryInner>` 的强引用，因此在所有 buffer
  释放之前，factory 与 `LoadedCudaPlugin` 动态库都无法被提前卸载；
- 在宿主跨 FFI 之前：H2D/D2H/D2D 拷贝同时校验 `Arc::ptr_eq`（同 factory 归属）与偏移/长度
  边界；`device_argmax` 校验同 factory 归属并转发缓冲区长度，具体元素容量检查由插件完成；
- 在插件侧：`RegisteredFactory.live_buffers` 登记每个 `rt_allocate` 分配的真实 `DeviceBuffer`
  （含真实长度、对齐与 VMM generation），各拷贝回调（`rt_copy_from_host*`、`rt_copy_to_host`、
  `rt_copy_device_to_device`）均以 `live_buffers` 的真实长度二次校验范围，`device_argmax` 对
  落入 `live_buffers` 的指针亦做长度校验，杜绝外部 C 调用方传入伪造长度造成越界读写（无 buffer
  参数的回调如 `rt_sync` 则无需查表）。

### 3. 图捕获与精确 Generation 延迟释放（`GraphBufferPins`）

CUDA Graph 捕获会录下设备指针地址；如果某个参与捕获的 buffer 在图仍可回放时被释放，后续
`replay` 就会触发 GPU 端 use-after-free。同时，如果直接拒绝释放并丢弃错误，长生命周期
factory 在反复重建图后会泄漏显存。

`RegisteredFactory.graph_pins` 用三张表把这两个矛盾一次性解干净：
- `active_capture: Option<(DeviceGraphToken, HashSet<usize>)>`：仅记录当前正在捕获段引用到的
  临时端点；开始续段捕获时**不清空**之前已安装段的 pin 集合。
- `installed: HashMap<(owner, slot, generation), HashSet<usize>>`：只在 `end_capture` 成功后
  把临时集合并入对应精确 generation；只有后端确认 `reset`（`had == true`）或 `retire_owner`
  成功时，才移除该精确 generation 或对应 owner 的记录。
- `deferred_buffers: HashMap<usize, DeviceBuffer>`：当调用方对一个仍被图 pin 住的 buffer
  执行 `rt_deallocate` 时，插件把它从 `live_buffers` 移除（用户后续拷贝立即被拒，防止逻辑
  UAF），但把物理 `DeviceBuffer` 移入 `deferred_buffers` 保持显存有效；一旦最后一个引用该
  地址的图被 reset、abort 或 retire，`drain_unpinned_deferred` 把不再被 pin 的 buffer 提交给
  `ep.deallocate`（由 CUDA EP 在 compute/copy 完成事件之后异步回收物理显存）。

在 `ReleaseEpFactory` 拆除阶段，插件按序做 best-effort 清理：**先 abort 任何遗留的活跃捕获**
（避免把进程级 CUDA capture exclusion gate 永远锁死）→ **逐个 reset 所有已安装 generation 并
retire owners** → **`ep.sync()`** → **将 `deferred_buffers` 与 `live_buffers` 提交 `ep.deallocate`**。

### 4. 捕获期前置防死锁

`ep-cuda` 内部在执行同步 H2D/分配/同步时会等待进程级 capture gate 清空；如果另一个线程在
持有 `RegisteredFactory.ep` 互斥锁的情况下进入 capture gate 等待，而捕获线程又需要同一把
`ep` 互斥锁来 `end_capture` / `abort_capture`，两者就会死锁。

因此 `rt_allocate`、`rt_deallocate`、非空 `rt_copy_from_host` / `rt_copy_from_host_at` /
`rt_copy_to_host`、`rt_sync`、`rt_wait_for_deferred_releases` 以及
`rt_set_weight_residency_budget` 在获取 `reg.ep` 锁**之前**都先无锁检查本 factory 的原子标志
`owned_capture_active`（并在拿锁后复查一次），只要同一 factory 上有受管捕获进行中就立即
fail closed 返回可操作错误，绝不持锁阻塞。

### 5. 未初始化 C 输出缓冲区的安全回传

C 调用方完全可能把 `malloc` 出来的未初始化内存传给 `rt_copy_to_host`；在 Rust 中对未初始化
内存直接调用 `std::slice::from_raw_parts_mut` 属于未定义行为（UB）。因此 `rt_copy_to_host`
在 `len > 0` 时先回传到已初始化的 staging `Vec<u8>`，再通过 `ptr::copy_nonoverlapping`
写入调用方指针。

## 五、当前已落地状态与尚未完成的实机里程碑

> [!note] 区分已落地能力与后续实现 + 实机验证工作
> 下表严格区分当前 `main` 已合入代码与仍待完成的实现及物理 CUDA 验证（跟踪于 issue #3505）。

| 模块 / 路径 | 当前状态 |
|---|---|
| `nxrt-ep-api::offload` 纯数据策略与环境变量解析 | 已落地 |
| `nxrt-ep-api::abi::cuda_plugin` 动态发现、遥测与 `CudaPluginFactoryHandle` / `CudaPluginBuffer` | 已落地 |
| `nxrt-ep-cuda-plugin` 完整 V1 扩展（见上表） | 已落地 |
| `nxrt-python`（含 `--features cuda`）移除对 `nxrt-ep-cuda` 的静态链接 | 已落地 |
| `nxrt-session::load_cuda_plugin_provider`（host-staged 适配路径） | 已落地 |
| `CudaPluginFactoryHandle::compile_device_graph` | 复用已配置的 factory 和设备描述符执行完整、已声明无隐式状态的图。来自同一 factory 和分配器的已完成只读张量可在计划间直接传递；不同 factory 即使使用同一设备编号也不能共享。 |
| `CAP_DEVICE_BACKING_V1` | 已提供稳定虚拟地址的部分映射和成批扩容。初始映射及后续扩容使用同一 factory、分配记录和预算；不支持按需映射或预算授予时明确拒绝。 |
| `CAP_DEVICE_COMPUTE_CAPTURE_V1` | 固定形状的 Device 调用可复用预热后的输入、输出和工作区录制整步；回放在同一流更新小输入并检查设备错误。固定容量状态可扩容而不更换地址。 |
| 原生 Session / GenAI decode 使用 CUDA 插件设备执行 | `StrictDevicePluginSpec::from_cuda_factory` 可把现有 factory 接入 Session 和可信 Device 的命名会话。默认 CUDA 路径未切换（[#3505](https://github.com/justinchuby/nxrt/issues/3505)）：`nxrt-session/cuda` 和 `nxrt-engine/native-cuda` 仍静态链接 `nxrt-ep-cuda`。 |

CUDA 插件根据实际编译内核的节点状态绑定生成语义清单；持有隐式状态或无法确认状态的计划
不会通过严格 Device 的无状态检查。编译计划先释放其 `OrtEp`，最后一个持有者才释放
factory。计划共用提交事务，前一次提交无法确认完成时会隔离后续提交。共享 factory 不是
授权任意设备指针的凭证。严格 Device 调用可显式配对固定容量状态输入和输出：实际编译的
写入内核必须允许完整别名，且路由中不得有后续使用旧输入的内核。宿主消耗独占输入的所有权，
验证形状与类型一致，完成前不发布输出；失败后不得重用旧的逻辑状态。捕获计划退役时才能
交出设备输出所有权。Session 可为完整的已编译分区请求别名与捕获。Engine 的可信 Device
命名会话仍使用可回滚的替换式状态，不会把该路径误当成原生 CUDA 快速 decode 的替代品。

## 正式来源

- [`EP_PLUGIN_ABI.md`](../../docs/architecture/EP_PLUGIN_ABI.md)
- [`nxrt_ep_extensions.h`](../../crates/nxrt-ep-api/include/nxrt_ep_extensions.h)
- [`nxrt-ep-api::abi::extensions`](../../crates/nxrt-ep-api/src/abi/extensions.rs)
- [`nxrt-ep-api::abi::cuda_plugin`](../../crates/nxrt-ep-api/src/abi/cuda_plugin.rs)
- [`nxrt-ep-cuda-plugin`](../../crates/nxrt-ep-cuda-plugin/src/lib.rs)

## 相关笔记

- [[execution/Plugin Execution Providers]]
- [[execution/CUDA Execution Provider]]
- [[architecture/Crate Architecture]]
- [[memory/Memory Management for Beginners]]
