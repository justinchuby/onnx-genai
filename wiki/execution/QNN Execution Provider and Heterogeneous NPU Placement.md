---
title: QNN Execution Provider and Heterogeneous NPU Placement
aliases:
  - QNN Execution Provider
  - QAIRT EP
  - Heterogeneous NPU Placement
  - QNN 执行提供者与异构 NPU 调度
tags:
  - execution
  - qnn
  - npu
  - placement
  - epcontext
  - architecture
status: maintained
lang: zh-CN
created: 2026-12-17
updated: 2026-12-17
---

# QNN Execution Provider and Heterogeneous NPU Placement

> [!summary] 回答的问题
> 原生纯 Rust 的 Qualcomm QAIRT/QNN EP（Hexagon HTP NPU 与 Adreno GPU）是如何与 `PlacementPlanner`、`SharedWeightGroup`、组级 `EPContext` 磁盘缓存以及固定形状双图解码（`AR-N` / `AR-1`）协同工作的?

面向 NPU 与移动/边缘异构设备的推理面临三个与传统桌面 CPU/CUDA 不同的工程约束:

1. **固定形状编译代价高**:Hexagon HTP 等 NPU 加速器要求在图编译期确定静态张量形状，且首次图优化（如 `opt_mode=3`）与权重重排耗时可达数秒至数分钟。
2. **多图/多会话共享同一份大模型权重**:为了兼顾 prefill 吞吐与 decode 延迟，同一模型往往会编译出多个形状特化图（例如 `AR-64` prefill 与 `AR-1` decode，或 `AR-32`/`AR-64`/`AR-128` 桶），若各自独立拷贝常驻权重，DDR 与片上内存占用会成倍膨胀。
3. **跨设备异构放置与量化表达**:单个模型常需要按硬件能力、实测速率与实时内存预算在 NPU、GPU 与 CPU 之间切分，同时避免引入厂商私有算子（如 `com.microsoft::MatMulNBits` 或 `com.microsoft::GroupQueryAttention`）。

`nxrt` 用四层可组合、厂商无关的机制解决上述问题，而不是把 NPU 逻辑硬编码在生成引擎里。

## 一、各组件边界与执行路径

这些能力刻意拆分为可按需组合的独立路径，而不是强绑定成单一固定流水线:

```mermaid
flowchart TB
    G[标准 ONNX opset 21–29 图<br/>含标准 QDQ / Attention / RMSNorm]
    QDQ[可选 StandardBlockQuantizedQdqLowering<br/>q4_0/q8_0 → DequantizeLinear + MatMul]

    subgraph NativeQNN[路径 A: 原生 QNN EP 编译路径]
        QNN_PART[QnnExecutionProvider 编译期切分<br/>partition_graph + backendValidateOpConfig]
        QNN_CTX[QnnSharedContext<br/>WeightId 宿主去重 + 单 .bin 二进制保存/恢复]
    end

    subgraph GenericPlacement[路径 B: 通用按需异构放置路径]
        COST[nxrt-cost-model<br/>structure / rate = Option Cost]
        PLAN[PlacementPlanner<br/>supports_op + 可选预算/控制 + 节点溢出 → hetero 凸分区]
        SWG[SharedWeightGroup<br/>按 EpArtifactNamespace 登记驻留权重]
    end

    subgraph PluginDual[路径 C: 插件 EPContext 缓存与静态 KV 双图]
        CACHE[EpContextDiskCache<br/>仅面向符合条件的主 PluginExecutionProvider]
        DUAL[StaticKvDualGraph<br/>基于调用方传入的 provider 构建 AR-N + AR-1 会话]
    end

    G --> QDQ
    QDQ --> QNN_PART --> QNN_CTX
    G --> PLAN
    COST --> PLAN
    SWG --> PLAN
    G --> DUAL --> CACHE
```

每一层都有清晰边界:

| 层 | 所在 crate / 模块 | 核心职责 |
|---|---|---|
| 可选标准 QDQ 降级 | `nxrt-optimizer::qdq_lowering` | 按需将均匀块量化权重（`q4_0`/`q8_0`）无损重排为标准 ONNX opset 21 `DequantizeLinear(block_size=32) -> MatMul`（可选附加激活全 QDQ，会引入量化舍入误差） |
| 显式成本模型 | `nxrt-cost-model` | 用 `structure / rate` 公式给出成本或带宽下界，缺少关键速率时返回 `Option<Cost>::None` |
| 按需异构放置规划 | `nxrt-session::placement` | 基于节点级 `supports_op`、硬件画像、可选 `MemoryGovernor` 预算与调用方约束，先做节点级溢出再复用 `hetero` 生成凸分区 |
| 跨会话权重与插件上下文缓存 | `nxrt-ep-api::shared_weights`、`nxrt-session::epcontext_cache` | 按 SHA-256 `WeightId` 内容寻址管理跨会话共享工件；为符合条件的主 `PluginExecutionProvider` 提供组级 `EPContext` 磁盘缓存 |
| 原生 QAIRT/QNN EP | `nxrt-ep-qnn`、`nxrt-qnn-sys` | 纯 Rust 零 SDK 编译依赖动态加载 `QnnHtp`/`QnnGpu`/`QnnSystem`，在自身编译 pass 中完成子图发现、QDQ 融合、暂存缓冲注册与二进制上下文序列化 |
| 静态 KV 双图解码 | `nxrt-engine::native_decode::static_kv_dual` | 在调用方提供的单个 provider 上特化出共享固定 KV 状态的 `AR-N` prefill 与 `AR-1` decode 会话（不驱动 `PlacementPlanner`） |

## 二、原生纯 Rust QAIRT/QNN EP（`nxrt-ep-qnn`）

`nxrt-ep-qnn`（底层绑定在 `nxrt-qnn-sys`）同时实现两个原生 `ExecutionProvider`:

- **`QnnBackendKind::Htp`**（注册名 `qnn_htp_ep`，`EPContext` 源键 `QnnHtp`）:面向 Qualcomm Hexagon NPU，运行时通过 `libloading` 动态加载 `libQnnHtp.so` / `QnnHtp.dll`。
- **`QnnBackendKind::Gpu`**（注册名 `qnn_gpu_ep`，`EPContext` 源键 `QnnGpu`）:面向 Qualcomm Adreno GPU（OpenCL），动态加载 `libQnnGpu.so` / `QnnGpu.dll`。

整个编译链路不要求在构建主机上安装 C++/CMake 或 Qualcomm QAIRT SDK；运行主机缺少对应动态库时优雅降级并给出可操作错误（遵循 `RULES.md` Rule 9）。

### 1. 纯标准 ONNX 降级与 EP 内部融合

`crates/nxrt-ep-qnn/src/lowering/` 明确拒绝依赖 `com.microsoft::MatMulNBits` 或 `com.microsoft::GroupQueryAttention`，完全以标准 ONNX opset 21–29 算子作为输入契约，在 EP 内部降级至 `qti.aisw` 算子包:

- **QDQ 与 LPBQ 融合（`lowering/qdq_fusion.rs`）**:识别标准 `DequantizeLinear(INT4/UINT4/INT8, block_size=32) -> MatMul` 及其全 QDQ `uint16` 残差路径。在符合条件的 HTP 配置下会尝试映射为 QNN 低比特块量化（LPBQ，`QNN_QUANTIZATION_ENCODING_BLOCKWISE_EXPANSION`）并通过 `backendValidateOpConfig` 校验；当后端或配置不支持 LPBQ 时，会回退到其他支持的量化编码或显式反量化路径。
- **运行时 A16/W8 权重**:对逐张量全 QDQ，若 `[N,K]` 有符号 INT8 权重是无初始化值的图输入，且 `DQ -> Transpose(perm=[1,0]) -> MatMul -> Q` 的转置结果和浮点乘积均不对外可见，则可用一个经过后端校验的 `qti.aisw::MatMul(transpose_in1=true)`。权重保留为 `APP_WRITE` 输入，不做主机转置或静态缓存；此路径不启用运行时 INT4。
- **HTP 的有符号分块权重与 FP16 运算**:仅在显式选择 `HtpPrecision::Float16` 时，对图中已声明为 FP16 的静态 MatMul 尝试 `BW_FLOAT_BLOCK`。输入和输出须已有逐张量 INT16/UINT16 QDQ、FP16 scale 和有限的 FP16 反量化范围。权重必须沿收缩轴 K 整块量化，保留每个 INT8 或 INT4 系数、分块 scale 和 `offset = -zero_point`。INT4 优先使用通过验证的精确 LPBQ；否则按 ONNX 的低半字节优先顺序解包到有符号字节，不重新量化。HTP 将激活反量化后执行 FP16 MatMul，再按图中原有编码量化输出；不是 W4A16 或 W8A16 整数运算。只有 QAIRT 校验通过才使用该路径；默认精度、Adreno 和未通过验证时的回退路径不变。
- **Attention 与多模态降级（`lowering/attention.rs`、`lowering/multimodal.rs`）**:将标准 opset 23–29 `Attention` 与多模态视觉/音频子图分解为 QNN HTP/GPU 原生算子微计划（`LoweredTensor::OnnxValue` / `Internal` / `StaticConstant`）。
- **标量广播**:对于输出不是标量的逐元素运算，QNN 可将不可覆盖的标量常量绑定为单元素向量。ONNX 图中的原始形状和其他消费者不变。
- **子图发现与凸分区（`partition.rs`、`provider.rs`）**:原生 QNN EP 在自己的图编译 pass 中通过 `backendValidateOpConfig` 验证候选算子并执行无环凸（convex）子图切分（把整个子图折叠为 `QNN_FUSED_OP`）；在单节点 `supports_op` 查询中仅识别已折叠的 QNN 融合节点，其余节点交由 CPU 回退或拒绝。
- **混合放置**:`with_host_fallback` 允许按调用方指定的优先级串联 HTP、Adreno 和 CPU。已编译分区只由其创建者执行，后续 EP 只认领剩余算子；如果显式选择的后端无法初始化，不把它记作 CPU 上的成功。`native_checkpoint_probe --qnn htp|gpu|htp-gpu QAIRT_LIBRARY_DIRECTORY` 用完整已准入的 GGUF 与 Native 解码器验证这条路径，并输出各后端实际编译的分区数。

### 2. HTP 硬件调优与 `rpcmem` 注册暂存缓冲

`HtpConfig`（`config.rs`）把 Hexagon NPU 的关键性能与内存开关作为显式字段暴露:

- **DCVS v3 功耗投票（`HtpPerformanceMode`）**:支持 `Burst`（默认，配置激进 RPC 轮询 `rpc_polling_time_us = 9999` 与低控制延迟 `rpc_control_latency_us = 100`）、`SustainedHighPerformance`、`Balanced`、`PowerSaver` 与 `Disabled`（离线 prepare）。`native_checkpoint_probe` 先检查所选后端能否初始化，等 Host 侧完成模型准入后再应用所请求的功耗投票。
- **图优化与片上资源**:支持 `optimization_level`（默认 `opt_mode=3`）、`vtcm_size_mb`、`num_hvx_threads`、`enable_dlbc` / `enable_dlbc_weights`（DDR 带宽压缩）、`weights_packing`、`advanced_activation_fusion`、`enable_slc_allocator`、`enable_vtcm_retention`、`enable_cached_weights` 与 `hmx_timeout_interval_us`。
- **精度控制**:`HtpPrecision::Default` 不保证实际执行 FP32 运算；部分 QAIRT 版本会在 HTP 上使用 FP16。`HtpPrecision::PreserveFloat32` 不让 HTP 认领含 FP32 张量的算子；显式 FP16、量化与非浮点算子仍可参与放置。配置 Host 回退时，该策略也跳过额外的全图权重预计算，避免改变回退路径的权重表示和内核选择。可选的 `enable_high_precision_sigmoid` 请求驱动使用更高精度的 sigmoid；它不等于全图 FP32。
- **注册 HTP 共享暂存缓冲（`rpcmem.rs`、`kernel.rs`）**:开启 `enable_rpcmem_zero_copy` 时通过 `RpcMemLoader` 分配 ION/DMA-BUF 共享暂存缓冲并调用 `QnnMem_register` 注册给 HTP，减少 HTP 驱动侧的二次搬运；但每次图执行仍会把调用方输入拷贝进该暂存缓冲并在执行后把输出拷回调用方缓冲。Windows 优先从当前 MCDM 驱动包定位 `libcdsprpc.dll`，不需要修改 `PATH`。未量化以及逐张量仿射量化（`ScaleOffset`）的非空图输入和输出可使用 `QNN_TENSORMEMTYPE_MEMHANDLE`，描述符保留原始 scale 和 offset。任一图输入或输出使用其他量化编码、为空或无法注册，或 `rpcmem` 不可用时，整张图回退到 `QNN_TENSORMEMTYPE_RAW`。

### 3. `QnnSharedContext` 跨会话权重去重与二进制保存/恢复

在 `shared_context.rs` 中，每个常量权重张量按 `(Qnn_DataType_t, dims, QuantEncoding, raw_bytes)` 计算带域标签 `nxrt-qnn-weight-v1` 的 256 位 SHA-256 `WeightId`。需要区分三层不同语义:

1. **宿主侧去重与后端上下文张量复用**:同一 `QnnSharedContext` 按 `WeightId` 记录权重描述符，不额外保存权重数据，并尝试通过 `QnnTensor_createContextTensor` 注册为共享上下文张量（配合 `weight_sharing_enabled`）；若后端不支持，则从编译输入建立逐图静态张量，宿主暂存保留到图 finalize。
   `QnnExecutionProvider::with_shared_context(context, Some("ar1"))` 继承上下文的后端和调优配置，只为调用方覆盖图名前缀。
2. **单 `.bin` 序列化与恢复**:一个 `QnnSharedContext` 可通过原生二进制 save/load API 把其中所有已编译图和共享权重序列化为单个 `.bin` 文件。恢复时由单个 `QnnSharedContext` 加载该 `.bin`（此时应用 `share_resources` 配置），再按图名取出各会话的子图句柄；若由两个独立的上下文实例各自加载同一 `.bin` 文件，则不会在内存中共享活动上下文。
3. **测试隔离**:单元测试通过 `mock.rs` 中的纯 Rust QNN C API 模拟实现在无高通硬件的 CI 主机与 Miri 下验证 FFI 布局、指针生命周期与共享上下文契约。

Windows ARM64 上可显式调用 `QnnSharedContext::from_mapped_binary_file(runtime, path)`。它要求 HTP、支持只读 DMA 导入的 FastRPC、QNN 2.40 或更新版本的回调表、QnnSystem 只读元数据 API，以及 3.3.3 或更新版本的 HTP 上下文文件。该入口通过文件页导入权重，避免先把整份二进制拷进堆；它不限制设备总内存。只读文件租约由上下文持有，已加载图仍存活时不能覆盖文件。不支持时返回错误而不静默回退；普通 `from_binary_file` 的行为不变。

## 三、成本模型与 `PlacementPlanner` 异构放置

### 1. 诚实的成本模型（`nxrt-cost-model`）

`nxrt-cost-model` 的核心不变量是 **`cost = structure / rate`** 且**绝不编造未测量的速率**:

- **Structure（结构，可移植）**:由图分析（`analyze_graph` / `analyze_node`）与 EP 核匹配期上报的 `bytes_moved`、`estimated_flops`、launch 次数与工作负载类别（`WorkloadClass`、`RooflineRegime`）构成。
- **Rates（速率，机器相关且必须实测或显式提供）**:`DeviceProfile` 保存按线程数索引的 `MemoryBandwidth` 曲线（而非单一标量）与算力吞吐；`TransferCostMatrix` 保存宿主机与设备间的固定延迟与带宽。
- **不可用 vs 下界**:当带宽已测而算力或 launch 延迟缺失时，roofline 估算会返回基于已测带宽的**下界**（lower bound）；当得出该估算所必需的速率缺失时，明确返回 `Option<Cost>::None`。
- **离线规划**:`PlacementCostModel::save` / `load` 支持把在目标设备上标定好的 JSON 档案带到离线机器上做成本估算与放置规划。

### 2. 资源、能力与控制感知的 `PlacementPlanner`

`crates/nxrt-session/src/placement.rs` 是一个**按需接入**的通用异构放置规划器，聚合四个输入源为每个节点决定归属 EP（基于节点级 `supports_op` 资格判定），然后复用 `crate::hetero::plan_assigned` 生成凸分区与去重后的跨设备传输计划:

1. **硬件能力画像（`EpHardwareProfile`）**:静态/动态形状支持（`DynamicShapeSupport`）、量化格式偏好（`QuantizationFormat`）、内存拓扑（`MemoryTopology::UnifiedHost` vs `DiscreteDevice`）与设备容量上限。
2. **可选内存预算与节点级溢出（`MemoryGovernor`）**:调用方可通过 `EpCandidate::with_memory_governor` 主动采样 `Tier::Host` 或 `Tier::Device` 可用字节（默认 `SessionBuilder` 不会自动挂接 governor），与 `remaining_device_bytes`、`hardware_profile.memory_capacity_bytes`、`PlacementControl::max_device_bytes` 取最小值；超出预算时在**分区之前**按价值密度将较低收益的节点溢出（spill）到合法回退 EP，并记录可诊断原因。
3. **权重驻留抵扣（`SharedWeightGroup`）**:规划器仅对已在目标 EP 的 `EpArtifactNamespace` 下登记了共享工件或显式 owned weight 列表的 `WeightId` 给予零增量字节抵扣。需要注意 `QnnExecutionProvider` 目前挂载 `SharedWeightGroup` 时传入的是空 owned-weight 列表，因此单纯加入同一个组并不会自动让 QNN 节点在规划器里计为 0 增量字节。
4. **调用方动态控制（`PlacementControl`）**:通过结构选择器 `RegionSelector`（不按模型名或厂商字符串硬编码）表达硬约束（`pin_region`、`exclude_ep`、`require_exclusive`）、软偏好（`latency_vs_memory_bias`）与阶段差异（Prefill vs Decode 成本不对称）；`kv_placement` 在评分阶段通过调整 `HostDynamic`/`DeviceStatic` 偏置影响 `Attention` 节点的归属分配（同时记录于规划结果元数据中），但其本身不负责搬迁 KV 缓冲。

> [!important] 单一分区机制
> `PlacementPlanner` 不维护第二套图切分器:节点归属与预算溢出完成后，所有合法化与无环凸分区计算都汇聚到 `nxrt_session::hetero`，避免规划器边界与执行器边界分叉。

## 四、`SharedWeightGroup`、插件 `EPContext` 缓存与标准 QDQ

### 1. 内容寻址 `SharedWeightGroup`（`nxrt-ep-api::shared_weights`）

`SharedWeightGroup` 将跨会话权重共享抽象为 EP 无关契约:

- 权重以 `WeightId = SHA-256("nxrt-weight-v1" || dtype_onnx || rank || dims || len || bytes)` 寻址，与图内 `ValueId` 或张量名称解耦。
- 每个 EP 在独立的 `EpArtifactNamespace` 下挂载自己的编译权重或共享二进制上下文。
- 每个加入分组的会话持有 RAII `SharedWeightSessionGuard`；当最后一个引用会话销毁时，对应共享工件自动释放，避免进程级全局泄漏。

### 2. 插件专用 `EpContextDiskCache`（`nxrt-session::epcontext_cache`）

`SessionBuilder` 中的宿主侧 `EpContextDiskCache` **仅针对符合条件的主 `PluginExecutionProvider` 生效**（原生 `nxrt-ep-qnn` 走上文 `QnnSharedContext` 自身的二进制 save/load API，不经由该插件缓存路径）:

- 缓存键 `EpContextCacheKey` 是 `(图拓扑 + 解析后的静态形状 + initializer 摘要 + 插件身份与选项)` 的 64 位十六进制 SHA-256 指纹（带版本标签 `nxrt-epcontext-cache-v4`），构造与反序列化边界强制校验 64 字符十六进制格式，拒绝任何路径穿越字符。
- `EpContextGroupManifest`（版本 1）支持向同一模型权重组**增量追加**新的形状 profile（如已有 `ar64`、`ar1`，后续新增 `ar128` 时不会令既有缓存失效），记录 `*_ctx.onnx` 与可选的 `.compat` 兼容性侧车路径。
- 兼容性校验（`GetCompiledModelCompatibilityInfo` / `ValidateCompiledModelCompatibilityInfo`）由插件 EP 负责且按侧车存在性条件触发——当 `.compat` 侧车不存在或不可读时缓存仍可直接命中。

### 3. 可选标准 QDQ 降级与 ORT 1.32 插件宿主 ABI

除原生 `nxrt-ep-qnn` 外，运行时还补齐了两条生态互通能力:

- **`StandardBlockQuantizedQdqLowering`（`nxrt-optimizer::qdq_lowering`）**:这是一个按需启用的优化 pass，将符合条件的均匀块量化投影（`q4_0`/`q8_0`）**无损**改写为标准 ONNX opset 21 `DequantizeLinear(axis=0, block_size=32) -> MatMul`（默认预转置权重至 `[K, N]` 以省去运行期 `Transpose`）。若额外配置了 `ActivationQdqConfig`（如 `symmetric_uint16`）在 `MatMul` 两侧插入 `QuantizeLinear -> DequantizeLinear`，则激活与输出会经历量化舍入与截断（**有损**）。标准 QDQ 表达提升了跨 EP 可移植性，但具体消费或融合能力仍取决于各目标后端对 opset 21 块量化 QDQ 的实际支持与校验。
- **ORT 1.32 插件宿主 ABI（`nxrt-ep-api::abi::host`、`nxrt-session::plugin_provider`）**:在入站 ORT C ABI 宿主层扩展了版本化 `SessionOptions` 键值配置、设备能力与 `EPContext` 编译模型兼容性查询，使外部 ORT 风格 NPU 插件无需维护平行私有 ABI 即可接入原生会话。

### 4. ORT 参考后端的 QNN 插件配置

使用 ORT 后端时，QNN 插件的库路径、设备和 provider options 通过通用插件语法配置，替代原先逐项设置的 QNN 环境变量。例如在 PowerShell 中：

```powershell
$env:ONNX_GENAI_EP = 'plugin:C:\qnn\onnxruntime_providers_qnn.dll|device=NPU|opt.backend_path=C:\qnn\QnnHtp.dll|opt.htp_performance_mode=burst'
$env:ONNX_GENAI_ORT_SESSION_OPTIONS = 'session.disable_cpu_ep_fallback=1,ep.context_enable=1,ep.context_file_path=C:\qnn\model_ctx.onnx,ep.context_embed_mode=1'
```

使用 `opt.<key>` 传入 QNN provider options，比如 `backend_type`、`vtcm_mb`、`htp_arch`、`soc_model` 和 `device_id`；`backend_path` 和 `backend_type` 二选一。第二行仅在需要配置 ORT 的节点回退或 EPContext 导出时使用；禁止节点回退不会取消显式添加的整会话 CPU 备选项。Rust 调用方可以直接设置 `SessionOptions.session_config_entries`。`qnn` 简写仍尝试加载当前目录中的平台默认插件并选择 NPU/HTP；自定义路径请用 `plugin:`。原生 `nxrt-ep-qnn` 的 `QnnConfig` 不受影响。

## 五、静态 KV 双图解码（`StaticKvDualGraph`）

针对要求编译期固定输入形状的加速器，`crates/nxrt-engine/src/native_decode/static_kv_dual.rs` 在**调用方提供的单个 provider** 上把同一个静态 KV 模型图分别特化为配对的两个会话（不自动调用 `PlacementPlanner` 或创建 `SharedWeightGroup`）:

1. **`prefill_session`（`AR-N`）**:以固定块大小 `prefill_chunk = N` 批量处理 prompt 完整分块，释放 NPU/矩阵单元吞吐（当 `prefill_chunk = 1` 时退化为单会话）。
2. **`decode_session`（`AR-1`）**:处理不足 `N` 的 prompt 尾块（避免用 padding 污染固定容量 KV cache），随后驱动逐 token 自回归生成。

两个会话通过 `StaticKvDualGraphConfig` 共享固定容量 `max_kv_len` 的 `(past_*, present*)` KV 张量；当底层 provider 为支持 `EPContext` 的插件 EP 时，可共享同一个 `ep_context_cache_dir` 分别缓存 `AR-N` 与 `AR-1` 的编译结果。additive causal attention mask 默认使用有限值 `-1e4`，在 `Float16` 与 `Float32` 路径下都不会溢出。

## 相关笔记

- [[execution/Execution Backends]]
- [[execution/Execution Provider Contract]]
- [[execution/Plugin Execution Providers]]
- [[architecture/Crate Architecture]]
- [[architecture/Quantization and Packed Formats]]
- [[memory/Memory Management for Beginners]]
