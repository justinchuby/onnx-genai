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

## 从一次请求看仓库

CLI、HTTP 和语言绑定把请求交给生成引擎。引擎处理 prompt、调度和生成循环，
并选择执行模型的后端：原生 nxrt 或 ONNX Runtime（ORT）。原生路径由 Session
选择执行提供方（EP）并组织图的放置；Executor 在选定的 EP 上编译和运行图。
两个层次都使用 `nxrt-*` 命名，按职责比按包名前缀更容易找到入口。

```mermaid
flowchart TD
    USER[CLI / Rust / Python / C / HTTP]
    FACADE[nxrt facade]
    ENGINE[nxrt-engine]
    GENAI[Scheduler / KV / metadata / pipelines]
    ORT[ONNX Runtime backend]
    SESSION[Native session · placement]
    EXEC[nxrt-executor]
    EP[CPU / CUDA / plugin EPs]

    USER --> FACADE
    USER --> ENGINE
    FACADE --> ENGINE
    ENGINE --> GENAI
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
| 公开的 Rust 生成 API | `crates/nxrt` 与 `crates/nxrt-engine` |
| prompt-to-token 生成行为 | `crates/nxrt-engine/src/engine` 与 `decode_loop` |
| 采样或约束 | `crates/nxrt-engine/src/sampling.rs`、`logits/`、`processors/` |
| Speculative decoding | `crates/nxrt-engine/src/speculative/` |
| KV page、prefix 复用、fork 或 rewind | `crates/nxrt-kv` |
| 准入、batching 或抢占 | `crates/nxrt-scheduler` 与 engine 的 `batched` 集成 |
| 推理元数据与模型 I/O（tokenizer、chat template） | `crates/nxrt-metadata`、`crates/nxrt-model-io` |
| 运行时环境变量配置 | `crates/nxrt-runtime-config` |
| 图像/音频预处理 | `crates/nxrt-preprocess` |
| OpenAI 兼容的 HTTP 服务与集群路由 | `crates/nxrt-server`、`crates/nxrt-router` |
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
| 这个项目想成为什么? | [`docs/architecture/DESIGN.md`](../../docs/architecture/DESIGN.md) |
| 各层现在如何分工？ | [crate 职责边界](../../docs/architecture/CRATE_BOUNDARIES.md) |
| 内存实际表现如何? | [`docs/memory/MEMORY_ARCHITECTURE.md`](../../docs/memory/MEMORY_ARCHITECTURE.md) |
| 提议中的内存契约是什么? | [`docs/memory/MEMORY_MANAGEMENT_MODEL_DESIGN.md`](../../docs/memory/MEMORY_MANAGEMENT_MODEL_DESIGN.md) |
| 原生 CUDA 路径是什么? | [`docs/execution/NATIVE_CUDA_DECODE.md`](../../docs/execution/NATIVE_CUDA_DECODE.md) |
| 模型应如何声明行为? | [`docs/genai/MODEL_METADATA.md`](../../docs/genai/MODEL_METADATA.md) |
| benchmark 结果在哪里? | [`docs/benchmarks/README.md`](../../docs/benchmarks/README.md) |

完整的、带来源优先级的索引,参见 [[start/Documentation Guide]]。

## 建议的第一个小时

1. 阅读根目录的 [`README.md`](../../README.md),了解产品能力与 CLI 形态。
2. 阅读 [[architecture/Crate Architecture]]。
3. 用 [[architecture/Inference Request Lifecycle]] 追踪一次请求。
4. 在 [[execution/Execution Backends]] 中对比两条路径。
5. 用 [[start/Documentation Guide|文档指南]] 查找需要的契约和实测资料。
