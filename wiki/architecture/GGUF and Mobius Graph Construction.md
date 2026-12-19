---
title: GGUF and Mobius Graph Construction
aliases:
  - GGUF Importer
  - Mobius Graph Construction
  - GGUF 与 Mobius 图构建
tags:
  - architecture
  - gguf
  - mobius
  - importer
  - tokenizer
status: maintained
lang: zh-CN
created: 2026-12-16
updated: 2026-12-18
---

# GGUF and Mobius Graph Construction

GGUF 是模型交付格式。Mobius 根据文件里的结构与权重信息构建 ONNX 图，
引擎再用图、权重和推理元数据运行模型。本文介绍这三类信息怎样从同一份模型中产生。

## 从文件到模型

```mermaid
flowchart LR
    GGUF[GGUF 分片及伴随文件]
    IO[模型 I/O · 资产与分词器]
    BUILDER[Mobius · 构建 ONNX 图]
    RUNTIME[运行时 · 图、权重与推理元数据]

    GGUF --> IO --> BUILDER --> RUNTIME
    IO -->|分词器与资产描述| RUNTIME
```

1. **找到正确的文件。** 模型 I/O 识别主模型、分片和伴随文件；底层加载器读取头部、
   验证张量范围，并保留可供执行使用的权重数据。
2. **按模型声明构图。** Mobius 根据 `general.architecture`、各层配置和张量布局
   选用合适的构建器。稠密解码器、混合递归模型和编码器可以复用结构相同的部分；
   未支持的结构会在导入时说明原因。
3. **交给运行时。** 直接加载把准备后的图和现有权重映射交给原生执行，无需先写一个
   中间 `.onnx` 文件。模型 I/O 按 GGUF 声明还原词表、分词规则和特殊 token，推理
   元数据则描述输入输出、状态端口和组件的调用关系。

例如，一个图文模型可能有一份文本解码器和一份视觉伴随文件。图像输入先经预处理和
视觉组件变成特征，再交给解码器；文本请求可以使用同一份主模型。应按模型包声明
判断可用模态，不能只看文件名含不含 `mmproj`。

## 打包权重怎样参与执行

直接导入可以在文件映射中保留打包权重，让支持该格式的 EP 按块解码并完成计算。
以投影为例，ONNX 可以把解包和矩阵乘写成多个算子，EP 则可以识别这段图并用同一个
内核完成两步。使用映射并不规定设备怎样准备权重：实际执行仍可能按设备要求上传、
重排或展开。

Mobius 以 ONNX opset 29 为主要目标。`pkg.gguf` 用模型内置函数给常见的打包权重
投影、行查找和专家路径提供可识别的边界。能识别它们的 EP 可以融合执行；支持相应
ONNX 算子的运行时也可以展开其中的函数体。另一个域 `ai.ggml` 表示某些 ggml 操作
自身的语义，例如递归更新或稀疏索引。两者都不同于某个 EP 在编译阶段生成的私有节点。

## 直接加载与导出如何选择

直接加载适合在 nxrt 原生路径使用已有 GGUF 权重。所选设备必须有可用的原生执行路径，
并支持该模型实际使用的算子和量化布局。导出 ONNX 适合把图交给其他工具检查或执行。
使用导出图时，确认目标运行时支持图中的 opset、所用算子及随模型导出的局部函数。

生成状态与准备后的模型产物绑定。更换权重、分词规则或执行图后，应使用与新产物匹配
的状态；仅修改说明文档不改变模型身份。

## 下一步读什么

- [CLI 与模型加载用法](../../crates/nxrt-cli/README.md)
- [Mobius 支持的模型结构与验证记录](../../docs/genai/MOBIUS_ARCHITECTURE_COVERAGE.md)
- [原生 CPU 的 GGUF 加载和伴随模型示例](../../docs/BARE_GGUF_IMPORT.md)
- [打包函数与 `ai.ggml` 算子契约](../../docs/architecture/AI_GGML_OPSET.md)
- [[architecture/Quantization and Packed Formats]]
- [[metadata/Model Packages and Variants]]
