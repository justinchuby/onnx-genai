---
title: Drift Execution Provider
aliases:
  - ML Drift EP
  - Drift EP
  - Drift 执行提供者
tags:
  - execution
  - drift
  - metal
  - webgpu
  - plugin
  - gpu
status: maintained
lang: zh-CN
created: 2026-12-15
updated: 2026-12-17
---

# Drift Execution Provider

> [!summary] 回答的问题
> `onnx-runtime-ep-drift-plugin` 如何通过双层动态插件架构把 ONNX 图下沉到 Metal、OpenCL、OpenGL ES 与 WebGPU 等可移植 GPU 后端，同时保持算子重写、shader 生成与共享张量绑定的边界清晰？

## 一、双层动态架构：Rust 负责语义与下沉，Native Bridge 负责设备原语

与直接静态调用 CUDA Driver API 的 `onnx-runtime-ep-cuda` 不同，ML Drift EP 采用**两层动态边界**，
将跨平台图编译与具体 GPU API 解耦：

```mermaid
flowchart TB
    SESSION[onnx-runtime-session<br/>PluginExecutionProvider]
    PLUGIN[onnx-runtime-ep-drift-plugin cdylib<br/>CreateEpFactories · ReleaseEpFactory · nxrt_ep_query_extensions_v1]
    LOWER[Rust 图重写 + 算子下沉 + Shader 生成<br/>src/drift/* · src/region/* · src/operators/*<br/>bindings via onnx-runtime-mldrift-sys]
    BACKEND[外部 Native Backend 库<br/>NXRT_ML_DRIFT_BACKEND_LIBRARY<br/>metal · opencl · opengl_es · webgpu]

    SESSION -. ORT Plugin C ABI + nxrt_ep_query_extensions_v1 .-> PLUGIN
    PLUGIN --> LOWER
    PLUGIN -. dlopen nxrt_drift_api_v5 .-> BACKEND
```

- **外层边界（Host ↔ `onnx-runtime-ep-drift-plugin`）**：导出标准 ORT 插件入口
  `CreateEpFactories` / `ReleaseEpFactory`（内部复用 `onnx-runtime-ep-plugin` 的共享
  `ExportedFactory`，向 ORT 报告固定工厂名 `"ml_drift"` 与 `DeviceSupport::cpu_only()`），
  并通过 `nxrt_ep_query_extensions_v1` 精确声明两项扩展能力：
  - `CAP_RETAIN_MODEL_FUNCTION_V1`（`nxrt_plugin_retain_model_function`）：有选择地保留
    opset 为 `1`、序列化长度非空且不超过 `16 KiB` 并通过 ONNAX 分类器验证的 model-local
    函数声明；
  - `CAP_SHARED_TENSOR_ALLOCATOR_V1`（`shared_tensor::nxrt_get_shared_tensor_allocator`）：
    在支持的后端上暴露共享张量分配器（另有独立原生导出如 `nxrt_get_semantic_state_api`、
    `nxrt_query_host_alias_v1`，不属于 `nxrt_ep_query_extensions_v1` 表内条目）。
- **内层边界（`onnx-runtime-ep-drift-plugin` ↔ Native Backend）**：在桌面/原生平台上，
  插件本身直接 `dlopen` 环境变量 `NXRT_ML_DRIFT_BACKEND_LIBRARY` 指定的动态库
  （`onnx-runtime-mldrift-sys` 仅提供 `mldrift.h` 的 Rust FFI 绑定，不负责加载）；当宿主
  传入带 `ml_drift:` 前缀的注册名（如 `ml_drift:metal`、`ml_drift:opengl_es`）时，后缀用于
  **校验**所加载后端的 `backend.name`（不匹配即拒绝，但不负责选择文件）。插件必须解析到
  `nxrt_drift_api_v5`，并可选解析 `nxrt_drift_borrow_host_buffer_v1`。（浏览器 WebGPU 场景
  则通过 Emscripten 预加载 Wasm side module，而非打开桌面动态库。）

支持的 Native Backend 源码位于 `crates/onnx-runtime-ep-drift-plugin/native/`：
- `metal_backend.mm`（`metal`，macOS / iOS）
- `opencl_backend.cc`（`opencl`，Linux / Windows / Android）
- `gl_backend.cc`（`opengl_es`，OpenGL ES）
- `webgpu_backend.cc` + `emscripten/`（`webgpu`，浏览器 WebGPU）

## 二、为什么把图重写、算子下沉与 Shader 生成留在 Rust

在 Drift 架构中，高层语义决策由 Rust 拥有，分为三个层次（其中 `pkg.nxrt._private.drift`
是 Drift 内部替换节点使用的 opset-1 私有算子域，刻意与跨 EP 共享的 `pkg.nxrt._private` 隔离）：

1. **Provider 级与整图 IR 重写 pass**：`src/drift/rewrite.rs` 提供共享的模式匹配与替换辅助
   （复用 `onnx-runtime-ir::pattern` 与 `onnx-runtime-optimizer::RecognitionRule`）。实际在
   IR 上执行的 rewrite pass 包括 `RankHistogramLookup`、`visibility::Fuse`（生成
   `IndexVisibility`）、`ShareIndexExpressions`、`HalfConvFusion`（将
   `Cast(BF16/FP16 -> FP32) -> Conv3d` 融合为 `pkg.nxrt._private.drift::HalfConv`，在支持
   subgroup 的 Metal 设备上避免将半精度 3D 卷积权重物化为 FP32；当权重具备映射后备且后端支持
   映射执行时进一步经 `run_mapped` 走条件零拷贝绑定，未满足对齐或尾页约束时则回落到
   `ImportAlignedCopy`）以及条件触发的 `stream_writeback` 系列 pass。
2. **Lowering 阶段模式识别**：`prologue_fusion`、`packed_rhs_matmul`、`rotary_layout`、
   `row_binding`、`tail_state` 等在图下沉期间识别融合与布局结构，并非独立的 IR pass。
3. **静态区域折叠与惰性编译（`src/region.rs` 及 `src/region/*`）**：把静态 FP32 计算区域
   （可经融合 cast 接收 `INT64` 输入）折叠为单个 `pkg.nxrt._private.drift::Region` 节点，
   并在**首次执行**时惰性编译为单个 ML Drift device graph。导出的三个计数符号
   `nxrt_drift_compiled_regions`、`nxrt_drift_region_operations`（按编码指令数累加）和
   `nxrt_drift_resident_initializers`（含非 `Region` 内核在内的累计已编译 initializer 绑定数，
   而非当前实时驻留权重数）均在编译成功时单调递增，用于测试诊断。
4. **机会式整分区编译与算子库**：
   - 整分区编译默认开启但属于**机会式（opportunistic）**：能力或图条件不满足时跳过，准备期
     错误可回落到常规下沉；设置 `NXRT_DRIFT_COMPILE_PARTITION=0` 可关闭，设为 `1` 则对已认领
     分区的准备错误 fail closed（并不强制让所有图都合规）。
   - `onnx-runtime-ep-plugin/src/compile_optimizer.rs` 中的 `rewritten_whole_graph_claim`
     会在调用 `provider.admits_whole_partition(...)` 前先经 `seed_metadata` 注入常量
     initializer 元数据；配合 `src/drift/graph.rs` 中可由 `ConstantFolding` 求值的 `INT64`
     形状/参数子图、`CastLike` 归一化、平铺半精度/整型 `Gather` 与零元素 `Concat` 裁剪，
     基于 initializer 存放形状参数的标准 ONNX Transformer/Diffusion 模型也可整图编译。
   - 常规 KV 推理应优先使用定容原地 KV；整图编译器与原生 workflow 原地 KV 发现同时支持
     `ScatterElements` 与 ONNX opset 24+ `TensorScatter`（`operators/scatter.rs`、`drift/graph.rs`：
     支持 `linear` 与 `circular` 模式并对非空更新在两种模式下均拒绝负 `write_indices` 以与 CPU EP
     一致、支持融合紧缩 `Float16`/`Float8E4M3FN` `Cast` 窄化并拒绝非饱和 `Cast(saturate=0)` 的
     `Float8E4M3FN` 融合、支持共享几何的配对 K+V 双输出 shader 融合，以及带词法捕获与唯一使用守卫的
     `MetalSharedTensor` 零拷贝原地别名）。`NXRT_DRIFT_ALLOW_DYNAMIC_KV=1` 仅用于放行遗留动态增长
     KV cache 的重新编译路径。
   - `src/operators/*` 与 `*_shader.rs` 覆盖标准 ONNX 算子与 GenAI 核心内核（`attention`、
     `group_query_attention`、`paged_attention`、`packed_attention`、`linear_attention`、
     `causal_conv`、`packed_ssm`、`matmul_nbits`、`packed_matmul`、`packed_grouped`、
     `qmoe`、`rotary`、`layer_normalization`、`sample_logits` 等），其中动态形状
     `Conv1d`/`Conv2d`/`Conv3d` 经 `operators/runtime_geometry.rs` 准备；5 维及以上规约算子
     经 `operators/reduction/mod.rs` 的 `collapse_reduction_axes` 合并相邻同标志（同规约或
     同保留）轴，并在合并后不超过 4 组时准入（超过 4 组则拒绝）；3D 卷积按整层几何选路——仅当
     水平方向全部有效 tap 均落在边界内且满足尺寸条件时选用 `simdgroup_float8x8` 隐式 GEMM
     shader，否则选用带边界检查/掩码的 shader 跳过越界填充 tap，避免无效填充位置参与计算引发
     `0 * Inf -> NaN`。
   - **微小标量算子的 Host 快速路径**：独立的单算子 `Select`（比较/布尔/条件算子，
     `operators/select.rs`）与 `INT64` 算术（`operators/bitwise.rs` / `operators/elementwise.rs`）
     在 `self.host` 提供对应 CPU 内核且输出元素数 `<= 64` 时直接于 host 求值，避免 workflow
     控制流循环条件与位置自增触发逐算子同步 GPU 往返。
   - **Metal 4 Direct-Device 半精度 GEMM、3D/1D 空间加速与 Apple Silicon 4B 零拷贝权重**：
     - 在支持 tensor ops 的 Metal 4 设备上，`operators/packed_matmul.rs` 通过 `Builder::pack_half_rowmajor`（在 `Builder` 内按输入张量与 dtype 缓存，跨 Q/K/V 与 Gate/Up 共享）将激活转为扁平行主序半精度缓冲，再经 `mpp::tensor_ops::matmul2d` 直接从设备内存计算 `32×32` / `64×32` / `64×64` 分块矩阵乘；当且仅当同时满足外层分块准入（`rows >= 4` 且设备支持 128 线程工作组）、`depth >= 8192`（且可被 `3072`/`4096`/`2048` 整除以获得 `split_k > 1`）、`rows <= 64`、`columns >= 32` 且 `columns % 32 == 0` 以及 `(ceil(rows / 64) * ceil(columns / 32)) <= 256` 时，启用 Split-K 归约路径。同时，在支持 subgroup 与 32 线程工作组的 Metal 设备上，`operators/packed_matmul.rs` 对单行解码（`rows == 1`）的 `Q4_K` 与 `Q6_K` 打包权重启用 32-lane 协作 Metal GEMV shader（列 slice 不少于 4 且设备支持 128 线程工作组时选用 4-simdgroup 配置，否则退回 1-simdgroup），整图编译器（`drift/graph.rs`）已泛化非 `Q8_0` 打包矩阵乘调度并支持经验证的 `pkg.gguf` 算子、无索引 `RotaryEmbedding`、`Gelu`（`none`/`tanh`）、`LayerNormalization`（FP32 stash）及分组 2D/3D `Conv`（同时对覆盖原语的非法 `model_functions` fail closed）。
     - 跨会话与工作流放置优化：`onnx-runtime-session/src/plugin_provider.rs` 在插件代价模型的 `boundary_bytes` 与 `all_boundary_inputs_on_plugin` 计算中经 `is_runtime_input` 剔除常量 initializer，避免含权重的静态形状分区被误判为每步 Host↔Device 搬运开销；`onnx-genai-engine` 的 `WorkflowRuntime::interpreted_prepared` 现支持 `Plugin` / `TrustedDevicePlugin` 放置，且 `WorkflowNode::Branch` 改为原地作用域执行（仅保存静态写入键、O(1) 钉住活跃 `External` 别名，不再整表克隆张量）并缓存静态定形 `>= 4 KiB` 标量字面量。
     - Apple Silicon（`MTLGPUFamilyApple1`）上 `metal_backend.mm` 将打包 `kInt32` 权重端口的 `ImportFlatInput` 对齐从 16 字节放宽至 4 字节，并配合 `operators/cast.rs` 的 1/2 字节标量解包消除 8 字节对齐 safetensors 权重分片的 `ImportAlignedCopy` 副本；同时 `onnx-runtime-session/src/executor/build.rs` 的 `fold_constant_weight_subgraphs` 在分区前于 CPU 上一次性折叠多算子纯常量权重派生子图（如 `weight_norm`），保留单算子半精度 `Cast` 融合。
     - 3D/1D 音视频解码与整图编译覆盖：`region/spatial.rs` 与 `drift/graph.rs` 共用 `build_conv3d_half_program` / `build_conv3d_fp32_program`，使 5D `[1, C, T, H, W]` `Conv2d`/`Conv3d`（含 `Cast(BF16|FP16->F32) -> Conv` 权重/偏置融合与水平/垂直 tap 边界守卫；在具备 subgroup 支持的设备上，`build_conv3d_half_program` 的通用分块 `simdgroup_float8x8` 路径已扩展至准入水平填充形状 `pl >= 0, pl <= i32::MAX - 32, ow <= i32::MAX - 31, sw == 1, dw == 1, 1 <= kw <= 12`，原生 `simdgroup_bfloat8x8` BF16 MMA 则额外要求设备支持 tensor ops、BF16 权重且 `kw <= 3`——两者均采用零钳位 `InRow` 加载配合 shader 内 `!isfinite` 边界修复，跳过越界填充 tap 重算非有限边界车道以与标量卷积一致并避免填充位 `0 * Inf -> NaN`，将 Cosmos3-Nano `vae/decoder` 在 Apple M5 Ultra Metal 4 上的总 GPU 耗时降低 41% 至 `3,574 ms`；`pair_rows` 保持仅在无水平/垂直填充时启用）、非分组 1D `Conv`/`ConvTranspose`、单遍合并 `Program::Swish` 与 `ReduceL2`（单条非通道轴走单遍合并 shader，通道轴或多轴走 `Mul -> Sum -> Sqrt`；标量输入在默认 `noop_with_empty_axes=0` 时计算 `Abs`，`noop_with_empty_axes=1` 时原样透传；rank-5+ 轴满足可折叠条件时一并准入）、rank-5+ `Pad`/`Clip`、多输出 `Split`、nearest `Resize` 以及超过 4 条非单位轴的折叠 N-D `Tile`/`Transpose` 均可在整图单分区内下沉到 Metal（例如 621 节点 3D 视频 VAE 可整图单分区编译）；同时 `operators/window.rs` 通过共享 `onnx_runtime_ep_api::window::parse_hamming_coeffs` 支持 `HammingWindow` opset 17–28 与 opset 29+（`alpha`/`beta` 属性及对称 `size = 1 -> 1.0`）。

## 三、设备对象生命周期与共享张量边界

- **RAII 句柄封装（`src/drift/mod.rs`）**：`Owned<T>` 将每个 C 句柄（`NxrtDriftDevice`、
  `NxrtDriftBuilder`、`NxrtDriftExecutable`、`NxrtDriftBuffer` 等）与对应释放回调绑定，
  `HostExecutable` 与 `Api` 持有 `Arc<libloading::Library>` 确保动态库绝不会在任何已编译
  可执行对象释放前卸载。
- **两套不同的设备能力门槛**：
  - **整图编译器（`src/drift/graph.rs`）**：仅要求 `NXRT_DRIFT_FFI_THREAD_TRANSFER` 与
    `NXRT_DRIFT_FFI_HOST_VISIBLE`，将 `NXRT_DRIFT_FFI_IMPORT_HOST` 视为可选。
  - **独占 `Send` 封装 `SessionGraph`（`src/drift/session_graph.rs`）**：当前用于
    `GatherElements`（缺任一能力位时回退到其他实现），要求同时具备 `THREAD_TRANSFER`、
    `HOST_VISIBLE` 与 `IMPORT_HOST` 三位，执行结束后将输出拷贝回调用方目标缓冲区。
- **共享张量分配与条件直绑（`src/shared_tensor.rs`）**：
  - 目前仅 **Metal** 后端通过发现接口提供共享张量分配器，非 Metal 后端返回不可用（尽管底层
    v5 回调槽位本身可能非空）。
  - Rust 辅助封装 `SharedBackend::allocate(shape)` 仅分配非空连续 FP32；而通过插件 ABI 发现
    的共享张量分配器支持 FP32、FP16 与 `Float8E4M3FN`。
  - 共享分配是**条件零拷贝直绑路径**而非绝对免拷贝保证：Metal 会直接绑定布局兼容的端口，
    不兼容端口仍可能触发 host 或 GPU packing 拷贝；`shared_tensor_transfers` 统计所有记录到的
    读写访问（包含直接绑定），不能直接当作拷贝次数。

## 四、严格放置与 Metal 调度/排查开关

**严格放置**与**严格整分区编译**是两个独立维度：
- Rust API 可在 `NativePluginSpec::host` 中传入 `HostPluginPlacement::Exclusive`（
  环境变量路径则配置 `ONNX_GENAI_EP="plugin:<path>|name=ml_drift:metal|device=GPU"` 与
  `ONNX_GENAI_ORT_SESSION_OPTIONS='session.disable_cpu_ep_fallback=1'`）；注意关闭 CPU EP
  fallback 不等于所有算子都在 GPU 执行，因为 Drift 插件自身会在 host 上直接求值 `Shape` 与
  `Size` 等元数据算子。
- 严格回归测试位于 `crates/onnx-runtime-ep-drift-plugin/tests/strict_session.rs`（测试内部
  自行选择 `Exclusive` 放置，需显式设置 `NXRT_ML_DRIFT_BACKEND_LIBRARY`、
  `NXRT_ML_DRIFT_TEST_PLUGIN` 与 `NXRT_ML_DRIFT_TEST_DEVICE=metal` 并携带 `--ignored` 运行）。

在 Metal 后端（`native/metal_backend.mm` 与 `native/metal-pipeline-cache.patch`）上，
设备层围绕统一内存实现了三项常驻与缓冲优化：
- **跨图 `NoCopy` slab 与 16 字节对齐拷贝去重**：`MetalDevice::shared_slabs` 按不可变映射地址与长度
  复用同一份 `NoCopy` `MTLBuffer`；无法直接 `NoCopy` 绑定（如仅 8 字节对齐的 `.safetensors` 分片或
  触及分片尾部非整页）的只读权重通过 `ImportAlignedCopy` 在 `MetalDevice` 级共享唯一一份 16 字节对齐
  拷贝，避免多组件 workflow 复制数 GB 权重；
- **按张量页范围预取**：`madvise(..., MADV_WILLNEED)` 仅覆盖实际请求的张量页区间，而非整块 4 GiB
  分片 slab，防止多组件分片把未使用的张量提前换入 RSS；
- **大块临时 staging 池**：`MetalDevice::staging_pool` 复用 `>= 4 MiB` 的共享 staging `MTLBuffer`
  （上限 4 个缓冲区 / 512 MiB，且直接存储裸 `id<MTLBuffer>` 句柄以避免与 `MetalDevice` 形成强引用环）。

除上述默认行为外，下列环境变量区分**日志观测**与**执行调度控制**。其中带“数值”标注的开关解析数值，
其余五个带“presence”标注的开关为**存在即生效（presence-based）**——设为 `0` 同样会启用，
恢复默认基线必须 `unset`；任何基准报告都应显式记录所用的调度开关：

| 环境变量 | 类别 | 作用与精确语义 |
|---|---|---|
| `NXRT_DRIFT_METAL_TIMING` | 日志观测（presence） | 输出编译期内存分配、buffer plan、常驻输入及执行期 GPU/encode/wait 耗时 |
| `NXRT_DRIFT_METAL_TRANSFER_TIMING` | 日志 + 额外 CB（presence） | 仅在同时设置 `NXRT_DRIFT_METAL_TIMING` 时生效；会额外拆分传输 command buffer 用于传输计时 |
| `NXRT_DRIFT_METAL_RANGE_TIMING` | 执行调度（数值） | 即使未开 timing 也会显式请求 command-buffer 分段大小：`1` 请求每段 256 个 dispatch，`2..=65536` 请求指定分段大小，`0` 无效（实际段长仍可能受队列容量放大，且末段按剩余 dispatch 截断）；未设置时，dispatch 数 ≥ 128 的图以初始请求值 `8` 自动分段，并交由下述自适应控制器动态调参 |
| `NXRT_DRIFT_METAL_TARGET_CB_MS` | 执行调度（数值，默认 `4.0`） | 闭环自适应 CB 时间片的目标 GPU 耗时（ms，`0` 禁用自适应或 `0.5..=100.0`），首轮仅当 CB 超过 `32 ms` 时触发提前适应，并将控制器**请求值**钳位在 `[2, 128]`（实际段长仍受队列容量与末段截断约束）；设为 `0` 仅停用自适应调参，不影响大图的初始 `8`-dispatch 自动分段；显式设置了 `NXRT_DRIFT_METAL_RANGE_TIMING` 时同样停用 |
| `NXRT_DRIFT_METAL_INTER_RUN_YIELD_MS` | 桌面响应（数值，默认 `1.5`） | 重负载前向（GPU 耗时 `>= 20 ms`，如长 prefill、多 token verify 或视频 VAE 解码）完成后，通过无锁 `next_submit_after_ns` 截止时间安排合成器冷却窗口（`0..=50.0` ms，`0` 禁用；对于 `>= 80 ms` 的超重突发，冷却时间会自动按比例放大至最高 `8 ms`，同时保留更高的显式覆盖值）；`< 20 ms` 的快速 LLM 解码前向保持 `0 ms` 不安排新的冷却（启用期间仍会读取 GPU 时间戳），但紧随重负载之后的下一次提交会在获取 `binding_mutex_` 之前等待未到期的遗留冷却窗口 |
| `NXRT_DRIFT_METAL_MAX_INFLIGHT` | 执行调度（数值，默认 `0`） | 分段图图内并发 CB 上限（`0` 不限或 `1..=64`）；默认关闭以避免 Apple Paravirtual Metal 下图内 `waitUntilCompleted` 导致大块 `NoCopy` 权重 slab 被驱逐重钉住 |
| `NXRT_DRIFT_METAL_CONCURRENT_GRAPH` | 执行调度（presence） | 对无子图模型启用并发图路径，并在使用 offset assignment 规划时尝试重定位符合条件的重叠输入 span |
| `NXRT_DRIFT_METAL_SERIAL_SHARED_COPY` | 执行调度（presence） | 禁用共享拷贝的批量 compute pipeline，强制串行拷贝用于对比定位 |
| `NXRT_DRIFT_METAL_DISABLE_TENSOR` | 兼容性控制（presence） | 跳过回退路径上的 Metal 4 编译器 Tensor 探测（不影响已直接检测到的 Metal 4 支持） |

在 macOS 上验证重负载推理期间的桌面合成器响应度时，可配合跨进程 120 Hz Metal 渲染探针
`scripts/check_metal_ui_responsiveness.py`（支持 `--max-p99-ms` / `--max-frame-ms` 门禁）。

## 正式来源

- [`crates/onnx-runtime-ep-drift-plugin/README.md`](../../crates/onnx-runtime-ep-drift-plugin/README.md)
- [`crates/onnx-runtime-ep-drift-plugin/src/lib.rs`](../../crates/onnx-runtime-ep-drift-plugin/src/lib.rs)
- [`crates/onnx-runtime-ep-drift-plugin/src/drift/mod.rs`](../../crates/onnx-runtime-ep-drift-plugin/src/drift/mod.rs)
- [`crates/onnx-runtime-ep-drift-plugin/src/shared_tensor.rs`](../../crates/onnx-runtime-ep-drift-plugin/src/shared_tensor.rs)
- [`crates/onnx-runtime-mldrift-sys/include/mldrift.h`](../../crates/onnx-runtime-mldrift-sys/include/mldrift.h)
- [`.github/workflows/drift-ep.yml`](../../.github/workflows/drift-ep.yml)

## 相关笔记

- [[execution/Plugin Execution Providers]]
- [[execution/Execution Backends]]
- [[execution/Dynamic CUDA Plugin Architecture]]
- [[performance/Performance Engineering Playbook]]
