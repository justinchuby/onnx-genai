---
title: Plugin Execution Providers
aliases:
  - Plugin EPs
  - EP ABI
tags:
  - execution
  - ep
  - plugin
  - abi
  - ffi
status: maintained
lang: zh-CN
created: 2026-08-17
updated: 2026-12-18
---

# Plugin Execution Providers

> [!summary] 回答的问题
> nxrt 和 ONNX Runtime 如何加载执行插件？接手一段图以后，插件怎样运行它？

原生 nxrt 在进程内通过 Rust 的 EP 接口调用执行提供方。插件则是独立的动态库，
宿主通过稳定的 C ABI 查询设备、交付图分区并调用已编译的内核。

| 表面 | 用途 |
|---|---|
| Rust `ExecutionProvider` trait | 进程内的原生 nxrt EP 契约 |
| ORT plugin-EP C ABI + 版本化 `nxrt_ep_query_extensions_v1` 扩展 | 导出/加载树外(out-of-tree)与第一方动态库 EP，同时兼容标准 ORT plugin 协议与 nxrt 原生扩展能力 |

## 宿主决定放置，插件执行接手的图

以 ONNX Runtime 把一个 `Loop` 交给 nxrt 的 CPU 插件为例：宿主先询问插件能否
执行循环，再决定是否把它放到这个插件上。CPU 插件接手后，用 `nxrt-executor`
执行循环体，并继续用原来的 CPU 执行方。它可以复用张量绑定和控制流逻辑，无需
在内部再建一个 nxrt Session 来挑选设备。

原生 nxrt Session 加载插件时，也由外层 Session 决定放置。插件如果在认领阶段不
支持一段图，外层可以按配置交给其他 EP，或者报告这段图无法放置。对于插件已经接手的
`Loop` 等控制流，编译或执行错误会直接返回。Drift 也复用同一执行器处理需要 Host 执行的子图。

**放置和编译方式是两回事。** 一个已经放在 Drift 上的分区，可以用单个设备图执行，也
可以用 Drift 自己的普通内核执行。如果可选的整分区编译无法完成，Drift 默认继续使用
普通内核。这不等于宿主把分区转交给另一个 EP。严格编译设置见 [[execution/Drift Execution Provider]]。

## 动态库怎样协商能力

标准 ORT 入口负责建立和释放插件工厂。在此之上，`nxrt_ep_query_extensions_v1`
让宿主发现插件支持的可选能力，例如按设备配置工厂、共享张量、查询显存状态或捕获
设备图。宿主与插件协商各自都理解的表前缀，再使用插件声明并实现的回调。一个插件
在原生环境能执行某个算子，也需要在当前 ABI 入口拿到足够的形状、类型和权重信息，
才能认领它。

张量和句柄遵循各自的所有权约定：借用的回调指针只在回调期间有效；持久对象通过其
提供的释放接口销毁。插件库会保留到仍在使用它的内核、资源与回调完成为止。

## 按部署方式选择

工作区有 CPU、CUDA 和 Linux AMD GPU 的动态插件，也有提供多种设备后端的 Drift
插件。QNN 在工作区有原生 EP；ONNX Runtime 的 QNN provider 是另一条集成路径。
部署时以所用宿主、插件版本和设备的实际支持为准。

## 正式来源

- [`EP_PLUGIN_ABI.md`](../../docs/architecture/EP_PLUGIN_ABI.md)
- [`EP_PLUGIN_EXPORT_ABI_TRUTH.md`](../../docs/ep-plugin/EP_PLUGIN_EXPORT_ABI_TRUTH.md)
- [控制流子图如何交给 EP 执行](../../docs/architecture/EP_CONTROL_FLOW.md)

## 相关笔记

- [[execution/Dynamic CUDA Plugin Architecture]]
- [[execution/Execution Provider Contract]]
- [[contracts/Runtime Contracts]]
- [[api/API Design Principles]]
