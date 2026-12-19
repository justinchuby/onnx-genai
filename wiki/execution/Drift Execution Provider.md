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
updated: 2026-12-18
---

# Drift Execution Provider

Drift 把支持的 ONNX 图编译到 GPU。本文介绍它怎样接入 nxrt、什么时候能减少数据搬运，
以及如何确认模型实际使用了哪条路径。

## 两层插件，各自负责什么

```mermaid
flowchart LR
    HOST[宿主会话]
    PLUGIN[Drift EP · 图编译]
    DEVICE[ML Drift 设备后端]

    HOST -->|交付可执行的图分区| PLUGIN
    PLUGIN -->|创建缓冲区并提交 GPU 程序| DEVICE
```

`nxrt-ep-drift-plugin` 是宿主加载的执行插件。它判断哪些图可以接手，把合适的算子组合
编译起来，并生成设备程序。下面一层是 ML Drift 的设备后端，负责创建缓冲区、编译并提交
程序。不同平台使用不同后端，例如 Apple 平台上的 Metal 或浏览器中的 WebGPU；
项目也构建 OpenCL 和 OpenGL ES 后端。设备能力和可运行的图因平台而异。

在 macOS 上，运行时需要两份来自同一 nxrt 修订的库：Drift EP 插件和 Metal 后端。
`NXRT_ML_DRIFT_BACKEND_LIBRARY` 指向后端库；注册插件时用 `ml_drift:metal` 标明预期
后端。这个名字用来校验选择，而不是代替库路径。
[Drift 安装和运行说明](../../crates/nxrt-ep-drift-plugin/README.md) 提供完整命令。

## 为什么图的形状会影响 GPU 执行

Drift 可以为单个算子准备内核，也可以把适合的整个分区编译成设备图。后一种做法能
合并前后相连的计算，让中间结果少写回一次内存。例如，一组连续的打包权重投影
可以在 GPU 上直接读取权重块，而不是先把整份权重展开成浮点数。

同一个算子是否能这样执行，还取决于输入类型、形状、布局和设备能力。Drift 默认
尝试编译符合条件的整分区；如果不适用，或者准备设备图时出错，就继续使用自己的
普通内核。这和宿主决定如何放置未认领的区域是两回事。

排查时可以区分两件事：

| 要确认的问题 | 查看什么 |
|---|---|
| 图有没有被放到 Drift？ | 查看宿主的放置报告。需要验证覆盖时，使用独占放置来暴露未认领的区域。 |
| Drift 有没有把整个分区编成一个设备图？ | 查看 Drift 的编译和运行时间日志。`NXRT_DRIFT_COMPILE_PARTITION=0` 关闭整分区编译；`=1` 会报告已通过整分区准入的准备错误，而不是改用普通内核。 |

独占放置表示分区由 Drift 接手。读取张量形状的 `Shape` 和 `Size` 仍可以在插件的
Host 路径上完成，因为它们只需要描述信息，不需要把张量搬回 CPU。对于有依赖的
Host 子图，Drift 可以复用原生 Executor。见 [[execution/Plugin Execution Providers]]。

## 共享内存怎样减少复制

Metal 后端在支持时提供共享张量。调用方和设备可以绑定同一份内存，例如在连续的生成
步骤间保留固定容量的 KV 缓冲区。能否直接绑定取决于实际布局、对齐和写入权限；不兼容
的端口会使用合适的打包缓冲区。只读的模型权重也可在布局合适时直接借用文件映射。

排查 Metal 数据搬运时，可以热身后另开一轮启用 `NXRT_DRIFT_METAL_TIMING=1` 的诊断。
`mapped_fallback_bytes` 反映映射输入改走 Host 复制的字节数；共享张量的访问次数则
包含直接绑定，不能当作复制次数。性能比较用相同的模型、精度和设备，并把诊断开销
与正式计时分开。

## 相关阅读

- [Drift 构建、注册与严格放置示例](../../crates/nxrt-ep-drift-plugin/README.md)
- [[execution/Execution Backends]]
- [[performance/Performance Engineering Playbook]]
- [[memory/Virtual Memory for KV Cache]]
