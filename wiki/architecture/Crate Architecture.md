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
updated: 2026-12-18
---

# Crate Architecture

> [!summary] 本篇回答的问题
> 工作区如何划分职责？模型、生成策略和设备执行分别由哪一层负责？

nxrt 从模型导入一直覆盖到部署。单图推理可以直接使用原生 Session；需要预处理、
多组件编排或生成策略时，可以使用上层引擎。下面按职责介绍这两条路径如何共享图、张量
和设备执行的基础设施。

## 分层地图

```mermaid
flowchart TB
    SURFACE[Local surfaces<br/>CLI · Python · C]
    SERVER[HTTP server or Rust application]
    SERVING[nxrt-serving · transport-independent runtime]
    FACADE[Rust inference facade]
    DIRECT[Direct graph APIs]
    ENGINE[Generation engine]
    POLICY[Metadata · scheduler · KV · preprocess]
    INGRESS[Model I/O · loader · importers]
    ADAPTER[nxrt-ort adapter]
    SESSION[Session · placement and composition]
    EXEC[Executor · compile and run]
    TENSOR[Tensor storage and bindings]
    GRAPH[Graph IR · shape · optimizer]
    EPS[Execution providers]

    SURFACE --> ENGINE
    SERVER --> SERVING --> ENGINE
    FACADE --> ENGINE
    FACADE -->|serving feature| SERVING
    DIRECT --> SESSION
    ENGINE --> POLICY
    ENGINE --> INGRESS
    ENGINE --> ADAPTER
    ENGINE --> SESSION
    SESSION --> EXEC
    EXEC --> GRAPH
    EXEC --> TENSOR
    EXEC --> EPS
```

## GenAI 层

### Facade 与公共表面

| Crate | 角色 |
|---|---|
| `nxrt` | Rust 推理接口的入口，导出引擎和模型元数据等公共 API；`serving` feature 提供服务 API |
| `nxrt-cli` | 统一的 CLI 与交互式 REPL |
| `nxrt-server` | 提供 HTTP 路由、鉴权、响应格式和 SSE/WebSocket 传输 |
| `nxrt-serving` | 管理模型目录、加载与驱逐、worker、准入、会话租约和请求准备；可独立于 HTTP 使用 |
| `nxrt-python` | Python 接口，生成入口为 `nxrt.genai` |
| `nxrt-genai-capi` | 面向 C 的 GenAI API |
| `nxrt-router` | 路由/模型选择支持 |

### 生成策略与状态

| Crate | 角色 |
|---|---|
| `nxrt-engine` | 主协调器:加载、生成、统一 turn 事务、decode 循环、采样、speculative decoding、pipeline、后端选择 |
| `nxrt-scheduler` | 准入、优先级、batching、字节预算、压力与抢占决策 |
| `nxrt-kv` | KV page、page table、prefix cache、fork/rewind、分层后备存储（RAM+SSD）与遥测 |
| `nxrt-metadata` | 推理 metadata 标准结构与校验 |
| `nxrt-model-io` | 发现模型资产，解释模型配置、分词器与 GGUF/PEFT 权重，并核对模型包的文件清单 |
| `nxrt-runtime-config` | 读取并校验进程的运行时配置 |
| `nxrt-preprocess` | 共享媒体编解码，以及按模型声明处理图像和音频 |
| `nxrt-ort` | 适配 ONNX Runtime 会话、张量和设备接口 |

例如，HTTP 层接收一张图片，服务运行时把请求交给指定模型的 worker。共享预处理按模型
契约准备输入，引擎再按工作流调用视觉组件和解码器。Rust 应用可以复用同一套服务运行时，
自己决定如何接收请求、返回结果。参见 [Rust 服务 API](../../docs/RUST_SERVING.md)。

## 原生运行时层

### 图与模型表示

| Crate | 角色 |
|---|---|
| `nxrt-ir` | 带类型的图、节点、值、形状、layout 与设备标注 |
| `nxrt-loader` | 读取模型容器、张量与外部权重数据 |
| `onnx-model-package` | 模型包格式与包操作 |
| `onnx-torch-importer` | 把 PyTorch `.pt2` 归档转成图、权重和可选推理元数据；建立会话由调用方负责 |
| `nxrt-mobius` | 按模型结构构建 ONNX 图，包含 GGUF 导入使用的模型配方 |
| `nxrt-shape-inference` | 形状推理 |
| `nxrt-optimizer` | 图优化 pass |
| `nxrt-quantization` | 运行时量化契约与支持 |
| `nxrt-cost-model` | 用结构和实测速率估算放置成本；缺少必要数据时可以不给出估算 |
| `nxrt-operator-selection` | 算子/kernel 选择支持 |

### 执行

| Crate | 角色 |
|---|---|
| `nxrt-session` | 构造原生会话，选择 EP、安排异构分区，组织分区之间的传输与执行 |
| `nxrt-executor` | 为已选定的 EP 准备图和内核，绑定缓冲区并运行图，包括子图的控制流 |
| `nxrt-tensor` | 管理张量存储、设备绑定、别名和缓冲区的生命周期 |
| `nxrt-eager` | Eager 执行表面 |
| `nxrt-ep-api` | 定义 EP、内核和权重共享的公共契约 |
| `nxrt-ep-ops` | 供多个 EP 复用的可移植算子实现，例如读取张量形状的 Host 内核 |
| `nxrt-ep-cpu` | CPU EP 与 kernel（另有动态插件封装 `nxrt-ep-cpu-plugin`） |
| `nxrt-ep-cuda` | CUDA EP、kernel、graph capture 与设备执行（另有动态插件封装 `nxrt-ep-cuda-plugin`） |
| `nxrt-ep-amdgpu` | Linux 上的 AMD GPU 执行，通过 `nxrt-ep-amdgpu-plugin` 动态加载 |
| `nxrt-ep-qnn` | Qualcomm QAIRT/QNN 执行，覆盖 HTP NPU 和 Adreno GPU |
| `nxrt-ep-drift-plugin` | 把支持的图编译到 ML Drift 后端，包括 Metal、OpenCL、OpenGL ES 和 WebGPU |
| `nxrt-ep-plugin` | 多个动态插件共享的 ORT C ABI 导出适配层 |

CPU 和 Drift 插件也能复用 Executor 来运行由插件认领的子图。插件已经为这段图提供了
执行方，因此可以直接编译与执行；普通原生会话的设备选择和混合放置仍由 Session 处理。
见 [[execution/Plugin Execution Providers|插件执行提供方]]。

### 基础设施与互操作

| Crate 家族 | 角色 |
|---|---|
| `nxrt-memory*` | 内存规划、虚拟内存、CUDA 内存（含 GPU 设备能力探测）与治理 |
| `nxrt-ort-sys` | 底层 ORT C 头文件绑定（`bindgen`/`libclang`）与动态库加载（独占 `OrtSearchEnv`） |
| `nxrt-qnn-sys` | Qualcomm QAIRT/QNN C API v2.x 底层绑定（供 `nxrt-ep-qnn` 动态加载使用，零 SDK 编译依赖） |
| `nxrt-mldrift-sys` | MLDrift C/C++ 编译运行时底层绑定（供 `nxrt-ep-drift-plugin` 使用） |
| `nxrt-cuda-version-guard` | CUDA 绑定版本选择守卫与共享库发现表 |
| `nxrt-tracer` | 运行时追踪与兼容 Perfetto 的 event |
| `nxrt-comm` | 分布式通信与 buffer 所有权 |
| `nxrt-capi` / `python` / `dlpack` | 原生运行时的语言与 tensor 互操作 |
| `nxrt-protocol-trace` | 协议一致性 trace |
| `nxrt-cpuinfo` | CPU 能力探测 |

## 把共享逻辑放在哪里

让接口层使用引擎，引擎使用运行时和生成策略，运行时使用图、张量和设备契约。比如，
如果 CPU 与 Drift 都要计算一个张量的形状，把通用实现放到共享算子库，而不是让一个
EP 导入另一个 EP。模型容器的处理则留在导入层，执行器拿到的是已经解析好的图和权重。

更细的归属和边界见 [crate 职责边界](../../docs/architecture/CRATE_BOUNDARIES.md)。

## 相关笔记

- [[start/Repository Map]]
- [[architecture/Inference Request Lifecycle]]
- [[execution/Execution Backends]]
- [[memory/Memory Management for Beginners]]
