---
title: Crate Architecture
aliases:
  - Workspace Crates
  - Crate Layers
tags:
  - architecture
  - rust
  - crates
status: maintained
lang: zh-CN
created: 2026-08-17
updated: 2026-12-17
---

# Crate Architecture

> [!summary] 本篇回答的问题
> 工作区中的 crate 是如何分组的?新代码应遵循哪个依赖方向?

工作区之所以有很多 crate,是因为它把产品策略(product policy)与运行时机制
(runtime mechanism)分离开,并隔离出可选的平台/ABI 表面。真正权威的是 Cargo
的依赖图;本篇提供的是一张概念地图。

## 分层地图

```mermaid
flowchart TB
    SURFACE[Product surfaces<br/>CLI · server · Python · C]
    FACADE[onnx-genai facade]
    ENGINE[Generation engine]
    POLICY[Metadata · scheduler · KV · preprocess]
    ADAPTER[onnx-genai-ort adapter]
    SESSION[nxrt session / executor]
    GRAPH[IR · loader · shape · optimizer · cost]
    EPAPI[EP API]
    EPS[CPU · CUDA · dynamic plugins]
    FOUND[Memory · tracing · comm · ABI foundations]

    SURFACE --> ENGINE
    FACADE --> ENGINE
    ENGINE --> POLICY
    ENGINE --> ADAPTER
    ENGINE --> SESSION
    SESSION --> GRAPH
    SESSION --> EPAPI
    EPS --> EPAPI
    SESSION --> FOUND
    EPS --> FOUND
```

## GenAI 层

### Facade 与公共表面

| Crate | 角色 |
|---|---|
| `onnx-genai` | 纯对外叶子 facade;re-export 引擎、KV、metadata、ORT 与预处理 API（供外部 Rust 消费方使用;仓库内 CLI/server 绕过该 facade，直接依赖 `onnx-genai-engine` 与相关策略 crate） |
| `onnx-genai-cli` | 统一的 CLI 与交互式 REPL |
| `onnx-genai-server` | 兼容 OpenAI 的 HTTP/SSE 服务器,含会话、指标、文件系统缓存与 admin/debug 路由 |
| `onnx-runtime-python` | 统一 `nxrt` Python API，生成入口为 `nxrt.genai`（默认与 `cuda` feature 均不静态链接 `onnx-runtime-ep-cuda`） |
| `onnx-genai-capi` | 面向 C 的 GenAI API |
| `onnx-genai-router` | 路由/模型选择支持 |

### 生成策略与状态

| Crate | 角色 |
|---|---|
| `onnx-genai-engine` | 主协调器:加载、生成、统一 turn 事务、decode 循环、采样、speculative decoding、pipeline、后端选择 |
| `onnx-genai-scheduler` | 准入、优先级、batching、字节预算、压力与抢占决策 |
| `onnx-genai-kv` | KV page、page table、prefix cache、fork/rewind、分层后备存储（RAM+SSD）与遥测 |
| `onnx-genai-metadata` | 推理 metadata 标准结构与校验 |
| `onnx-genai-model-io` | 模型目录发现、配置/tokenizer 解析、权重字节估算与共享多模态输入准备（实际权重张量加载归 `onnx-runtime-loader`） |
| `onnx-genai-runtime-config` | 运行时配置模型（首次读取时惰性初始化的进程级强类型配置快照） |
| `onnx-genai-preprocess` | 图像/音频及模型声明的预处理 |
| `onnx-genai-ort` | 生成引擎使用的 ONNX Runtime 集成 |

生成引擎有意成为连接层(joining layer):它理解生成语义,既能消费 ORT session,
也能消费原生的 nxrt session。

## 原生运行时层

### 图与模型表示

| Crate | 角色 |
|---|---|
| `onnx-runtime-ir` | 带类型的图、节点、值、形状、layout 与设备标注 |
| `onnx-runtime-loader` | ONNX/模型加载与 external-data 处理 |
| `onnx-model-package` | 模型包格式与包操作 |
| `onnx-torch-importer` | 纯 Rust（`#![forbid(unsafe_code)]`）PyTorch 2.15 `.pt2` 归档导入器，直接降级至 ONNX IR 14 / opset 29 并为有状态模型合成 `InferenceMetadata`（见 [[architecture/PyTorch PT2 Pure-Rust Importer]]） |
| `onnx-genai-mobius` | 原生 ONNX opset 29 模型图构建器与架构配方 |
| `onnx-runtime-shape-inference` | 形状推理 |
| `onnx-runtime-optimizer` | 图优化 pass |
| `onnx-runtime-quantization` | 运行时量化契约与支持 |
| `onnx-runtime-cost-model` | 基于 `structure / rate` 的显式成本模型（`Option<Cost>`、并发度带宽曲线、硬件能力画像与离线 JSON 标定） |
| `onnx-runtime-operator-selection` | 算子/kernel 选择支持 |

### 执行

| Crate | 角色 |
|---|---|
| `onnx-runtime-session` | 原生 session 构造、planning、`PlacementPlanner`、组级 `EpContextDiskCache`、executor、tensor 所有权与异构执行 |
| `onnx-runtime-eager` | Eager 执行表面 |
| `onnx-runtime-ep-api` | 原生 execution-provider、kernel 与 `SharedWeightGroup` 契约（`--no-default-features` 为纯 Rust 契约；可选 `ort-bridge` feature 提供入站 ORT 1.32 C ABI 宿主桥接） |
| `onnx-runtime-ep-cpu` | CPU EP 与 kernel（另有动态插件封装 `onnx-runtime-ep-cpu-plugin`） |
| `onnx-runtime-ep-cuda` | CUDA EP、kernel、graph capture 与设备执行（另有动态插件封装 `onnx-runtime-ep-cuda-plugin`） |
| `onnx-runtime-ep-qnn` | 纯 Rust 原生 Qualcomm QAIRT/QNN EP（支持 `QnnHtp` NPU 与 `QnnGpu`、LPBQ/QDQ 融合、`rpcmem` 注册暂存缓冲与 `QnnSharedContext` 跨会话权重共享，见 [[execution/QNN Execution Provider and Heterogeneous NPU Placement]]） |
| `onnx-runtime-ep-drift-plugin` | 基于 MLDrift 的图编译动态插件 EP（支持 `metal` / `opencl` / `opengl_es` / `webgpu` 后端；未认领节点按常规会话分区回退到 CPU EP） |
| `onnx-runtime-ep-plugin` | ORT 风格 plugin EP 的共享导出适配层（版本化 `nxrt_ep_query_extensions_v1` 契约由 `onnx-runtime-ep-api` 定义与解析，由各具体第一方插件导出） |

### 基础设施与互操作

| Crate 家族 | 角色 |
|---|---|
| `onnx-runtime-memory*` | 内存规划、虚拟内存、CUDA 内存（含 GPU 设备能力探测）与治理 |
| `onnx-runtime-ort-sys` | 底层 ORT C 头文件绑定（`bindgen`/`libclang`）与动态库加载（独占 `OrtSearchEnv`） |
| `onnx-runtime-qnn-sys` | Qualcomm QAIRT/QNN C API v2.x 底层绑定（供 `onnx-runtime-ep-qnn` 动态加载使用，零 SDK 编译依赖） |
| `onnx-runtime-mldrift-sys` | MLDrift C/C++ 编译运行时底层绑定（供 `onnx-runtime-ep-drift-plugin` 使用） |
| `onnx-runtime-cuda-version-guard` | CUDA 绑定版本选择守卫与共享库发现表 |
| `onnx-runtime-tracer` | 运行时追踪与兼容 Perfetto 的 event |
| `onnx-runtime-comm` | 分布式通信与 buffer 所有权 |
| `onnx-runtime-capi` / `python` / `dlpack` | 原生运行时的语言与 tensor 互操作 |
| `onnx-runtime-protocol-trace` | 协议一致性 trace |
| `onnx-runtime-cpuinfo` | CPU 能力探测 |

## 依赖的经验法则

> [!important] 优先向下依赖
> 机制(mechanism)crate 不应依赖产品策略(product-policy)crate。例如,
> allocator 原语不应依赖生成引擎,graph IR 也不应知道 HTTP 请求。
> `.github/scripts/workspace_test_packages.py verify` 在 CI 中硬性检查这一方向约束:
> 整个工作区从 `onnx-runtime-*` 指向 `onnx-genai-*` 的历史例外边已收口为唯一一条
> （`onnx-runtime-python -> onnx-genai-engine`）。

1. 公共表面可以依赖引擎 API,但不能依赖引擎内部实现。
2. 引擎可以连接 GenAI 策略与后端机制。
3. scheduler 与 KV crate 应保持可独立测试。
4. EP API 不应依赖某个具体的 CPU/CUDA provider。
5. 基础的 memory/ABI 类型不应依赖 session 或引擎策略。
6. 可选的平台/plugin crate 不应把它们的依赖强加到默认的可移植路径上。

## 为什么 `onnx-genai-*` 和 `onnx-runtime-*` 同时存在

原生运行时的用途不止于自回归生成:它能加载并执行 ONNX 图。GenAI 层在其之上加入
有状态的 token 生成语义、KV 生命周期、调度、prompt 处理与服务(serving)。

保持这条边界清晰使得:

- GenAI 策略可以对比 ORT 与原生执行;
- nxrt 可以作为一个通用运行时演进;
- EP 与 kernel 可以在不依赖 prompt/session 策略的情况下被复用;
- memory 与 ABI 契约可以在产品层之下被测试。

## 相关笔记

- [[start/Repository Map]]
- [[architecture/Inference Request Lifecycle]]
- [[execution/Execution Backends]]
- [[memory/Memory Management for Beginners]]
