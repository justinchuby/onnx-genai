---
title: Repository Map
aliases:
  - Start Here
  - Codebase Map
tags:
  - wiki
  - architecture
  - onboarding
status: maintained
lang: zh-CN
created: 2026-08-17
updated: 2026-12-18
---

# Repository Map

> [!summary] 回答的问题
> nxrt 的主要部分如何协作？改某项功能时，从哪里入手？

## nxrt 要解决什么问题

nxrt 正在构建一套**端到端的推理栈**：从模型导入与准备，到图优化、设备放置和执行，
再到工作流、应用集成和部署。生成式 AI 是其中一类工作负载，同一套基础也能用于
向量提取、语音识别和其他 ONNX 推理任务。

## 两种常见入口

- **运行一张图。** 应用直接用 `InferenceSession` 加载 ONNX，传入张量并读取结果。
  Session 选择执行提供方（EP）和图的放置，Executor 负责编译和运行。
- **运行一个任务或工作流。** 引擎按模型声明安排预处理、组件调用和状态；对于文生文
  任务，还会管理采样和生成循环。需要部署服务时，HTTP 服务和自定义 Rust 服务都能
  复用 `nxrt-serving` 的模型目录、worker 和会话管理。

```mermaid
flowchart TD
    USER[Application]
    DIRECT[Direct ONNX graph API]
    SERVING[nxrt-serving · model catalog and workers]
    ENGINE[nxrt-engine · task and workflow orchestration]
    POLICY[Metadata · preprocessing · scheduling]
    ORT[ONNX Runtime backend]
    SESSION[Native session · placement]
    EXEC[nxrt-executor]
    EP[CPU / CUDA / plugin EPs]

    USER --> DIRECT
    USER --> ENGINE
    USER --> SERVING --> ENGINE
    DIRECT --> SESSION
    ENGINE --> POLICY
    ENGINE --> ORT
    ENGINE --> SESSION --> EXEC --> EP
```

## 顶层区域

| 路径 | 归属内容 |
|---|---|
| `crates/nxrt-*` | 生成引擎和产品接口，以及原生 ONNX 运行时、EP 和内存机制。见 [[architecture/Crate Architecture]] |
| `crates/onnx-torch-importer` | 纯 Rust PyTorch 2.15 `.pt2` 归档到 ONNX IR 14 / opset 29 导入库；独立 CLI 由 `nxrt-cli` 的 `pt2` feature 构建 |
| `crates/onnx-std*` | ONNX 标准库相关工作 |
| `docs/` | 正式设计、实测状态、调查与 benchmark 证据 |
| `wiki/` | 学习路径与概念说明 |
| `scripts/` | 模型构建、benchmark 与运维辅助脚本 |
| `models/` | 存在时为本地/生成的模型产物;不是运行时契约的来源 |
| `xtask/` | 仓库维护与开发者任务 |

## 按任务查找代码

| 你想修改 | 从这里入手 |
|---|---|
| 公开的 Rust 推理与服务 API | `crates/nxrt`；单轮执行由 `nxrt-engine` 提供，可复用的服务运行时由 `nxrt-serving` 提供 |
| prompt-to-token 生成行为 | `crates/nxrt-engine/src/engine` 与 `decode_loop` |
| 采样或约束 | `crates/nxrt-engine/src/sampling.rs`、`logits/`、`processors/` |
| Speculative decoding | `crates/nxrt-engine/src/speculative/` |
| KV page、prefix 复用、fork 或 rewind | `crates/nxrt-kv` |
| 准入、batching 或抢占 | `crates/nxrt-scheduler` 与 engine 的 `batched` 集成 |
| 推理元数据与模型 I/O（tokenizer、chat template） | `crates/nxrt-metadata`、`crates/nxrt-model-io` |
| 运行时环境变量配置 | `crates/nxrt-runtime-config` |
| 图像/音频预处理 | `crates/nxrt-preprocess` |
| HTTP/SSE 协议与集群路由 | `crates/nxrt-server`、`crates/nxrt-router` |
| 模型加载、驱逐、worker 和会话租约 | `crates/nxrt-serving`，见 [[architecture/Multi-Model Serving and Admission]] |
| CLI 与 REPL | `crates/nxrt-cli` |
| ONNX 图表示 | `crates/nxrt-ir` |
| PyTorch `.pt2` 归档导入（opset 29） | `crates/onnx-torch-importer`，再看 [[architecture/PyTorch PT2 Pure-Rust Importer]] |
| GGUF / Mobius 声明式图构建 | `crates/nxrt-mobius`，再看 [[architecture/GGUF and Mobius Graph Construction]] |
| 模型加载与外部权重 | `crates/nxrt-loader`、`crates/onnx-model-package` |
| 图优化、形状推断与算子裁剪 | `crates/nxrt-optimizer`、`crates/nxrt-shape-inference`、`crates/nxrt-operator-selection` |
| 选择 EP、分区与跨设备执行 | `crates/nxrt-session`；显式估算工具在 `crates/nxrt-cost-model` |
| 已放置的图如何编译和执行 | `crates/nxrt-executor` |
| 张量、设备绑定和缓冲区的生命周期 | `crates/nxrt-tensor` |
| execution-provider 契约 | `crates/nxrt-ep-api` |
| 设备内核与插件 | 按设备查找 `nxrt-ep-cpu`、`nxrt-ep-cuda`、`nxrt-ep-amdgpu`、`nxrt-ep-qnn` 或 `nxrt-ep-drift-plugin`。见 [[execution/Execution Backends]] |
| plugin EP 导出与互操作 | `crates/nxrt-ep-plugin`、`nxrt-ep-api::abi::extensions` |
| 内存治理或虚拟内存 | `crates/nxrt-memory-governor`、`crates/nxrt-virtual-memory`。见 [[memory/Memory Management for Beginners]] |
| 追踪与性能分析 | `crates/nxrt-tracer` 与 engine 的 `runtime_trace` |
| 分布式 collective | `crates/nxrt-comm` |
| Python/C/DLPack 绑定 | `nxrt-python`（含 `nxrt.genai`）、`*-capi`、`nxrt-dlpack` |

## 按问题查找文档

| 问题 | 从这里入手 |
|---|---|
| nxrt 的推理栈覆盖哪些环节？ | [推理架构概览](../../docs/architecture/DESIGN.md) |
| 各层现在如何分工？ | [crate 职责边界](../../docs/architecture/CRATE_BOUNDARIES.md) |
| 怎样用 Rust 搭建自己的推理服务？ | [Rust 服务 API](../../docs/RUST_SERVING.md) |
| 内存实际表现如何? | [`docs/memory/MEMORY_ARCHITECTURE.md`](../../docs/memory/MEMORY_ARCHITECTURE.md) |
| 提议中的内存契约是什么? | [`docs/memory/MEMORY_MANAGEMENT_MODEL_DESIGN.md`](../../docs/memory/MEMORY_MANAGEMENT_MODEL_DESIGN.md) |
| 怎样理解原生 CUDA 的执行路径？ | [[execution/CUDA Execution Provider]] |
| 模型应如何声明行为? | [`docs/genai/MODEL_METADATA.md`](../../docs/genai/MODEL_METADATA.md) |
| benchmark 结果在哪里? | [`docs/benchmarks/README.md`](../../docs/benchmarks/README.md) |

完整的、带来源优先级的索引,参见 [[start/Documentation Guide]]。

## 建议的第一个小时

1. 阅读根目录的 [`README.md`](../../README.md),了解产品能力与 CLI 形态。
2. 阅读 [[architecture/Crate Architecture]]。
3. 要了解模型怎样从文件进入运行时，可以先读 [[architecture/PyTorch PT2 Pure-Rust Importer|PT2 导入]]；要了解生成请求，则读 [[architecture/Inference Request Lifecycle|生成请求生命周期]]。
4. 在 [[execution/Execution Backends]] 中对比两条路径。
5. 用 [[start/Documentation Guide|文档指南]] 查找需要的契约和实测资料。
