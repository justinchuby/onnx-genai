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
updated: 2026-12-15
---

# Plugin Execution Providers

> [!summary] 回答的问题
> execution provider 如何跨越动态库边界,而不至于混淆进程内 Rust trait 与动态库 C ABI?

本仓库支持两个相关的表面:

| 表面 | 用途 |
|---|---|
| Rust `ExecutionProvider` trait | 进程内的原生 nxrt EP 契约 |
| ORT plugin-EP C ABI + 版本化 `nxrt_ep_query_extensions_v1` 扩展 | 导出/加载树外(out-of-tree)与第一方动态库 EP，同时兼容标准 ORT plugin 协议与 nxrt 原生扩展能力 |

它们应当表达相容的能力,但并不是同一个 ABI。

## 为什么需要一个 C ABI

Rust 的 trait-object 布局与 `Arc` 所有权都不是稳定的动态库契约。一个 plugin 边界
需要:

- `#[repr(C)]` 的 value/vtable 布局;
- 显式的版本与大小协商;
- 每个指针都有清晰的所有权;
- panic 的隔离;
- allocator/module 安全的状态传递;
- 显式的可选回调。

host 在验证之后,把这个 ABI 包装为安全的 Rust 类型。

## 单一事实来源

> [!important] 消费方依赖于 ABI crate
> host 与 plugin 必须导入同一份契约定义。重新声明一份私有副本可能照样编译成功,
> 而符号名、布局或所有权规则却互相不一致。

host 与第一方 plugin 共享 `onnx-runtime-ep-api::abi::extensions`（及 C 头文件
`crates/onnx-runtime-ep-api/include/nxrt_ep_extensions.h`）定义的 `NxrtEpExtensionsV1`
扩展发现表，叠加在标准 ORT Plugin EP C ABI（`CreateEpFactories` / `ReleaseEpFactory`）之上。

## 版本化扩展表（`nxrt_ep_query_extensions_v1`）

为了避免为每个后端维护平行的私有线协议，所有第一方动态插件（CPU、CUDA、Drift）
均在标准 ORT 入口之上提供可选的 `nxrt_ep_query_extensions_v1` 作为权威扩展发现机制
（部分插件同时保留单独导出的 C 符号如 `nxrt_ep_configure_v1`、
`nxrt_ep_create_configured_factory_v1` 以兼容直接加载路径）：

- **前缀兼容协商**：调用方在 `struct_size` 写入自身缓冲区字节数，插件侧
  `respond_extensions_v1` 通过 `negotiated_v1_size` 向下对齐到最大的完整回调槽位边界，
  并用 `allowed_v1_capabilities_for_size` 屏蔽掉超出协商前缀的能力位后再拷贝。这样新旧
  host 与 plugin 混配时绝不会发生半个指针的越界拷贝。
- **按能力位声明（fail-closed）**：宿主侧 `validate_extensions_table` 逐位校验——
  声明了能力位但对应函数指针为空，或声明了 host 不认识的能力位，都会在握手期直接拒绝
  加载；未声明能力位对应的回调指针会在宿主解析为 `None`，防止隐式调用。
- **典型能力位**：
  - `CAP_CONFIGURE_V1` / `CAP_CREATE_CONFIGURED_FACTORY_V1`：预配置与单次原子配置构造
    （后者把 `cuda.device_ordinal` 与 `cuda.offload.*` 隔离到按 factory 不可变配置，而
    `cuda.wheel_search_paths` 仍按插件镜像一次性安装）。
  - `CAP_DEVICE_PROBE_V1` / `CAP_OFFLOAD_TELEMETRY_V1`：无 factory 构造的设备可用性
    探测，以及权重 offload、paging 与驻留热集遥测。
  - `CAP_DEVICE_ARGMAX_V1` / `CAP_DEVICE_GRAPH_V1` / `CAP_DEVICE_RUNTIME_V1`：
    设备端 argmax、受管 CUDA Graph 捕获/回放，以及按 factory 追踪的设备内存分配、
    H2D/D2H/D2D 拷贝与流同步（另含 `CAP_GOVERNED_FACTORY_V1`、
    `CAP_CUDA_LEGACY_STREAM_FENCE_V1`、`CAP_VALIDATE_EXTERNAL_DEVICE_RANGE_V1`）。

关于 CUDA 动态插件的发现、按 factory 生命周期、图引脚延迟释放与宿主绑定隔离，
详见专题 [[execution/Dynamic CUDA Plugin Architecture]]。

## ORT plugin 导出

ORT 加载一组众所周知的导出符号,包括 `CreateEpFactories` 和 `ReleaseEpFactory`,
随后通过 C vtable 与 factory、device、allocator、transfer、claim 和 compute 交互。

关键规则:

- 从真实的 header/运行时行为解析名称,而不是靠 typedef 猜测;
- 协商 ORT API 版本;
- 为每个 `extern "C"` 回调设置针对 panic 的栅栏;
- 让 ORT 拥有的/回调帧内的指针保持在其文档规定的生命周期内;
- 对不支持的 transfer/capability 方向 fail closed;
- 保持 Rust-trait 与 C-ABI 的 claim 一致。

## 所有权教训

1. **唯一有文档记载的 owner。** 若 ORT 保留了某个指针,即便注册调用已返回,立即
   释放它也是一次 use-after-free。
2. **回调生命周期是一条硬边界。** kernel-context 指针不能被存留到 compute 之后。
3. **不跨模块的堆所有权。** 在某个 CRT/模块中分配的数据不应由另一个来释放。使用
   内联/固定的状态值,或同模块的 release 回调,可以避免这一点。
4. **卸载是一个生命周期事件。** 只要仍有 handle、回调、kernel、分配或延迟释放引用
   着某模块的代码,该模块就不能卸载。

## Trait/ABI 一致性

C ABI 掌握的信息可能少于原生 trait,尤其是在形状推断方面。一个 plugin 通过 C
声明的能力,不得超过它能安全编译的范围:

```text
C claims = native trait claims ∩ nodes resolvable through the ABI
```

parity 测试应同时覆盖肯定的情形与刻意拒绝(decline)的情形。

## 外部 provider

CPU 和 CUDA 有原生的树内(in-tree)实现。产品配置暴露的其他 provider 名称——例如
WebGPU、CoreML、QNN 或 OpenVINO——在没有对应代码存在时,不得被描述为原生的树内
实现。它们一般通过 ONNX Runtime 或 plugin 路径抵达,并继承那些路径的
host/版本/平台约束。

## 正式来源

- [`EP_PLUGIN_ABI.md`](../../docs/architecture/EP_PLUGIN_ABI.md)
- [`EP_PLUGIN_EXPORT_ABI_TRUTH.md`](../../docs/ep-plugin/EP_PLUGIN_EXPORT_ABI_TRUTH.md)
- [`onnx-runtime-ep-plugin`](../../crates/onnx-runtime-ep-plugin/src/lib.rs)
- [`onnx-runtime-ep-api::abi::extensions`](../../crates/onnx-runtime-ep-api/src/abi/extensions.rs)

## 相关笔记

- [[execution/Dynamic CUDA Plugin Architecture]]
- [[execution/Execution Provider Contract]]
- [[contracts/Runtime Contracts]]
- [[api/API Design Principles]]
