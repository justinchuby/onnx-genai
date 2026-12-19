---
title: Execution Backends
aliases:
  - ORT and Native Backends
  - Backend Selection
tags:
  - execution
  - onnx-runtime
  - nxrt
  - architecture
status: maintained
lang: zh-CN
created: 2026-08-17
updated: 2026-12-18
---

# Execution Backends

> [!summary] 回答的问题
> 原生 nxrt 和 ONNX Runtime 有什么区别？选了后端以后，怎样选择设备？

## 三个容易混淆的概念

| 概念 | 含义 |
|---|---|
| 生成引擎 | 处理 prompt、调度、采样以及对话状态 |
| 执行后端 | 决定由原生 nxrt 还是 ONNX Runtime 来执行模型 |
| 执行提供方（execution provider，EP） | 为 CPU、GPU 或其他设备提供可执行的内核，并声明能执行哪些图节点或分区 |

“原生 CUDA”和“ORT CUDA”都可以用 NVIDIA GPU，但前者的图由 nxrt 执行，
后者由 ONNX Runtime 执行。比较这两条路径时，要同时说清后端和 EP。

## ORT 后端

选择 `--backend ort` 后，`nxrt-ort` 把图执行交给 ONNX Runtime。生成引擎仍负责
token 循环和采样。这个后端适合使用已有的 ORT provider，也常用于和原生执行比较结果。
运行时与相应 provider 需要单独安装，见 [CLI 使用说明](../../crates/nxrt-cli/README.md)。

## 原生 nxrt 后端

CLI 默认使用原生后端，典型本地配置从 CPU 开始：

```text
模型 → 加载、形状推断与图优化
     → Session 选择 EP、组织分区和传输
     → Executor 编译并运行选定的图
     → EP 提供设备内核
```

这条路径可以直接控制图优化、设备放置、缓冲区和 CUDA 图回放等机制。实际速度取决于
模型形状、内核覆盖、硬件和内存策略；使用同一块 GPU 也不意味着两条路径的执行计划相同。

## Execution provider

CPU、CUDA 和 QNN 是工作区内的原生 EP；Drift 和 Linux AMD GPU 也有可由原生
Session 加载的动态插件。插件还可以通过 ORT 的插件接口接入，不同入口能用到的功能
取决于各自的 ABI 和设备能力。

EP 负责能力判断、内核编译和设备工作提交。原生 Session 可以按指定的 EP 顺序挑选
执行方，也能在配置了异构放置时为不同分区选择不同 EP。调用方可以在构建会话时提供
放置约束和已标定的成本模型。比如，一个加速器能运行矩阵乘但不能运行某个形状算子；
如果配置允许混合放置，Session 可以把剩余工作交给 CPU，并安排跨分区的数据传输。

## 后端/设备选择

先选择图执行后端，再为它选择可用的设备和 provider。使用原生 CUDA 需要相应的
构建 feature、兼容硬件和运行库；使用动态插件需要匹配的插件库。会话在加载时绑定
执行策略，更换后端或 EP 要重新加载会话。要确认模型确实跑在目标设备上，可以查看
实际分区和回退报告，而不是只看启动参数。

## 正确地比较性能

比较原生与 ORT 时，先固定模型产物、精度、设备、批大小和上下文长度，再报告图回放、
线程和内存策略。这样读者才能判断差异来自哪里。

从这里开始:

- [`docs/benchmarks/README.md`](../../docs/benchmarks/README.md)
- [`docs/execution/NATIVE_CUDA_DECODE.md`](../../docs/execution/NATIVE_CUDA_DECODE.md)
- [`docs/execution/CUDA_EP_STATUS.md`](../../docs/execution/CUDA_EP_STATUS.md)
- [`docs/execution/EP_CONFORMANCE.md`](../../docs/execution/EP_CONFORMANCE.md)

## 相关笔记

- [[execution/Drift Execution Provider]]
- [[execution/QNN Execution Provider and Heterogeneous NPU Placement]]
- [[execution/Plugin Execution Providers]]
- [[architecture/Crate Architecture]]
- [[architecture/Inference Request Lifecycle]]
- [[memory/Memory Management for Beginners]]
