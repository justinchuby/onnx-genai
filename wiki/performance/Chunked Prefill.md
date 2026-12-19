---
title: Chunked Prefill
aliases:
  - 分块 Prefill
  - Chunked Prefill and Query Padding
  - Prefill 查询轴补齐
tags:
  - performance
  - prefill
  - attention
  - kv-cache
  - kernel-cache
status: maintained
lang: zh-CN
created: 2026-08-19
updated: 2026-12-18
---

# Chunked Prefill

Prefill 是处理提示词并建立初始模型状态的阶段。把长提示词分几次处理，
可以降低单次前向的临时内存峰值。代价是多运行几次图；合适的块宽取决于模型与设备。

## 每一块如何接上前一块

例如，一个 1,137 token 的提示词可以拆成 `512 + 512 + 113`。第一块算出自己的
键和值并存入 KV 缓存。第二块复用这些历史键值，只为自己的 512 个位置计算新键值。
在因果注意力中，一个位置能读到的历史由掩码决定，不因分块而变化。滑动窗口模型
继续按自己的窗口限制读取历史。

因此，分块保留的是同样的可见历史，而不是让每块只看自己。具体内核可能因形状不同
而采用不同的浮点运算顺序；要确认数值差异或生成结果，应该在同一模型和设备上比较。

一些注意力实现把缓存的**物理容量**和**实际有效长度**分开。每块处理完只推进有效长度，
缓存仍可保持原来的分配和形状。这有利于复用内核，但不是所有 KV 布局都这样工作；
按逻辑长度绑定的缓存仍会随历史增长。见 [[memory/Virtual Memory for KV Cache]]。

## 块越小越省内存吗

块越小，一次前向需要同时处理的查询行就越少。对会物化注意力分数的内核，这通常
减少临时缓冲区；缓存仍随已处理的有效位置增长。块过小也会增加启动次数，并让大
矩阵运算更难充分利用设备。支持分块的模型可以在推理元数据里声明块宽，例如：

```yaml
runtime_configurable:
  chunked_prefill:
    chunk_size: 512
```

## 为什么有些 CUDA 路径还会补齐最后一块

不同请求的最后一块可以是任意宽度。如果每个宽度都需要重新准备形状专用内核，
一个一直在服务新请求的进程就很难复用已经编译的内核。

在适合的原生 CUDA 注意力路径上，解码器把查询宽度向上取到少量常用档位。
以块宽 512 为例，113 行和 146 行都可按 171 行运行。填充行在真实行之后，真实
查询看不到它们；返回时只保留真实行的结果，KV 的有效长度也只推进实际输入的行数。
带递归或卷积状态的解码器，以及无法安全随查询轴补齐的输入，使用原宽度。

这个取舍是用有限的额外计算换取较稳定的形状集合。评估时同时看首次生成延迟、
峰值内存和热身后的内核重编译次数，才能知道哪种块宽适合当前负载。

## 相关阅读

- [Native CUDA 解码](../../docs/execution/NATIVE_CUDA_DECODE.md)
- [[performance/Continuous Batching]]
- [[performance/Performance Engineering Playbook]]
- [[execution/CUDA Execution Provider]]
- [[metadata/Metadata Driven Runtime]]
