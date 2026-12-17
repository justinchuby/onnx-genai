---
title: Graph IR and Pattern Rewriter
aliases:
  - Graph IR
  - ONNX Runtime IR
  - IR Pattern Rewriter
  - 图 IR 与声明式模式重写器
tags:
  - architecture
  - ir
  - optimizer
  - pattern-matching
  - invariants
status: maintained
lang: zh-CN
created: 2026-12-15
updated: 2026-12-16
---

# Graph IR and Pattern Rewriter

> [!summary] 回答的问题
> `onnx-runtime-ir` 如何通过只读视图与受控变更原语在优化期保证 SSA 图不变量不被破坏，以及各 execution provider（执行提供者，EP）如何基于同一套声明式 `Pattern` 引擎完成算子识别、子图隔离与安全重写？

## 一、为什么 IR 必须把“图结构不变量”收口到类型系统

在 `onnx-genai` 的原生运行时中，`crates/onnx-runtime-ir` 是 loader、shape inference、optimizer、session 与所有 EP（CPU、CUDA、Drift 及插件 EP）共同依赖的纯安全 Rust（`#![forbid(unsafe_code)]`）稳定契约，参见 [[architecture/Crate Architecture]]。

图 IR 同时服务两个阶段：

1. **优化与切分期（可变）**：加载器构建图，shape inference 传播类型与形状事实，优化 pass 和 EP 融合规则重写局部拓扑、隔离编译区域；
2. **执行期（冻结）**：图经 `Arc<Graph>` 只读共享给执行器与各编译好的 kernel。

如果 `Graph`、`Node` 或 `Value` 把内部集合直接暴露成 `pub` 可变字段，任何一处重写代码只要改了 `node.inputs` 却忘了同步 `value.consumers`，或者覆写了 `value.dtype` 却忘了更新推断形状/类型已知标记，就会留下悬空边、重复 SSA 输出、孤立子图或前后矛盾的推断事实——而且这类破坏往往不会在重写当下报错，而是在下游切分或内核调度阶段才以隐蔽错误爆发。

因此，`onnx-runtime-ir` 采用**编译期窄句柄 + 运行期图自检**双层防护：所有跨对象拓扑变更收口到 `Graph` 的受控方法，活节点/活值只暴露无 `DerefMut` 的窄句柄以杜绝绕过 `Graph` 的字段篡改；同时由 `Graph::validate()` 在运行期兜底检测跨节点一致性（例如 `insert_node` 误用已被其他节点占用的输出 `ValueId` 时的 `DuplicateOutput`）。

## 二、核心对象模型与封装边界

```mermaid
flowchart TB
    G["Graph (唯一结构变更权威)<br/>private: nodes / values / inputs / outputs<br/>initializers / sparse_initializers / opset_imports / subgraphs"]
    NM["NodeMut&lt;'a&gt; (仅 Deref，无 DerefMut)<br/>仅允许改名、op_type、规范化 domain、attributes、device 等元数据"]
    VM["ValueMut&lt;'a&gt; (仅 Deref，无 DerefMut)<br/>仅允许改名、layout、device 与同步推断标记的 dtype/shape 变更"]
    EDGE["Graph 受控拓扑原语<br/>insert_node / remove_node / replace_node<br/>replace_input / push_input / set_node_inputs / set_node_outputs<br/>set_inputs / set_outputs / set_initializer / set_opset_import / set_subgraph"]
    VAL["Graph::validate()<br/>运行期校验 SSA 边双向一致、无 DuplicateOutput、无悬空子图宿主"]

    G -->|"node_mut()"| NM
    G -->|"value_mut()"| VM
    G --> EDGE
    EDGE --> VAL
```

### 1. `Graph`：只读访问 + 集中式拓扑维护

`Graph`（`crates/onnx-runtime-ir/src/graph.rs`）对所有结构字段提供只读访问器：

| 访问类别 | 只读方法 | 受控变更入口 |
|---|---|---|
| 节点与值存储 | `nodes()`, `values()`, `node(id)`, `try_node(id)`, `value(id)`, `try_value(id)` | `create_value`, `insert_node`, `remove_node`, `replace_node`, `node_mut`, `value_mut` |
| 图边界 | `inputs()`, `outputs()` | `set_inputs`, `set_outputs`, `add_input`, `add_output`（自动维护 `Value::is_graph_input()` / `is_graph_output()` 标记） |
| 权重与稀疏权重 | `initializers()`, `sparse_initializers()`, `initializer(id)` | `set_initializer`, `remove_initializer`, `set_sparse_initializer`, `remove_sparse_initializer` |
| Opset 与域 | `opset_imports()`, `opset_import(domain)` | `set_opset_import`, `remove_opset_import`, `set_opset_imports`（自动把 `"ai.onnx"` 规范化为 `""`） |
| 控制流子图 | `subgraphs()`, `subgraph(owner, attr)` | `set_subgraph`（断言宿主 `NodeId` 存活，防止写入悬空子图）, `remove_subgraph` |

> [!important] 关键不变量：无 `DerefMut` 的可变句柄
> `Graph::node_mut` 返回 `NodeMut<'_>`（`crates/onnx-runtime-ir/src/node.rs`），`Graph::value_mut` 返回 `ValueMut<'_>`（`crates/onnx-runtime-ir/src/value.rs`）。两者都只实现 `Deref` 而不实现 `DerefMut`：
> - 无法通过 `std::mem::swap` / `*handle = ...` 整体覆盖活节点或活值；
> - 无法绕过 `Graph` 修改 `Node::{id, inputs, outputs}` 或 `Value::{id, producer, consumers, is_graph_input, is_graph_output}`；
> - `Value::new` 限定为 `pub(crate)`，所有图内值必须经 `Graph::create_value*` 分配。

### 2. `Node` 与 `Value`：受控边操作与事实同步

- **边操作**：修改单个或多个输入输出槽位时，统一使用 `Graph::{replace_input, push_input, truncate_inputs, resize_inputs, set_node_inputs, push_output, set_node_outputs}`。其中 `set_node_inputs` 允许旧槽位已被前置步骤清理而不误报，`set_node_outputs` 会显式拒绝同一节点绑定重复 SSA 输出，保证单生产者语义。
- **Domain 规范化**：`Node::set_domain`、`NodeMut::set_domain` 与 `Graph::set_opset_import` 统一将 `"ai.onnx"` 折叠为 `""`，消除标准域双表示导致的匹配与版本查询分歧。
- **源声明与推断事实分离**：`Value` 的推断 `dtype` 与 `shape` 通过只读访问器 `dtype()`、`shape() -> &[Dim]` 与 `tensor_shape()`（配合 `Graph::value_shape_is_known(id)` 判断 rank/形状已知性）读取；写入必须走 `set_dtype`、`set_shape`、`set_dim`、`clear_dtype`、`clear_shape`、`set_tensor_facts` 或零分配原地 `map_shape_dims`，从而同步维护内部已知状态标记。上述方法只更新推断事实，刻意不改动模型源声明 `declared_type`（后者通过 `declared_type_mut` / `set_declared_type` 独立维护）。
- **显式自检**：`Graph::validate()` 校验生产者/消费者双向边、单生产者无重复输出（`DuplicateOutput`）、图输入输出标记、initializer 存活以及所有 `subgraphs` 的宿主节点存活，供优化 pass、单元测试与加载边界主动兜底。

## 三、闭合子图隔离：`Graph::isolate_region`

当编译器或 EP 需要把图中的一片区域单独抽出做 graph-backed compilation（图级编译）或算子融合验证时，不能靠“顺着 producer 递归猜测依赖”来凑子图——那样容易把不该卷入的外部权重、跨区复用值或控制流词法捕获悄悄拉进区域。

`Graph::isolate_region(nodes, boundary, outputs)`（`crates/onnx-runtime-ir/src/graph_extraction.rs`）实现了**源图只读、边界显式声明**的区域提取：

1. **显式边界完备性**：区域外的所有依赖——包括不可变 initializer 与嵌套控制流子图引用的 lexical captures（词法捕获）——都必须显式列入 `boundary`；遗漏任意一项或把区域内产生的值错填进 `boundary` 都会返回 `IrError::GraphExtraction`。
2. **严格保序与拷贝成本边界**：提取后的独立 `Graph` 按调用方给定的 `boundary` 和 `outputs` 顺序暴露端口，保留原始节点属性、符号与权重引用句柄，且不修改源图。对于稠密权重，底层 `WeightRef` 只复制引用句柄而**不拷贝**大张量 payload；但实现上会先克隆整图元数据再裁剪非选中项，因此自持 `Vec` 载荷的稀疏 protobuf 权重（`SparseTensorData`）即使位于区域之外也会在裁剪前被克隆一次。
3. **提取与删除解耦**：`isolate_region` 只负责构造闭合副本；决定原图节点能否安全删除或替换为融合节点，需要调用方另行检查区域中间值是否存在区域外消费者。

## 四、声明式模式匹配与融合重写

在 `onnx-runtime-ir` 中，图模式识别刻意设计为**纯只读匹配引擎**（`crates/onnx-runtime-ir/src/pattern/`），不包含常量折叠、重写突变、切分决策或任何 C++/Python 依赖；重写逻辑留在 `crates/onnx-runtime-optimizer` 与各 EP 中。

### 1. 两种前端，同一套不可变计划与执行器

按照 `docs/architecture/IR_PATTERNS.md` 的约定：

- **固定声明式模式用文本 DSL**（`Pattern::parse_ort` / `Pattern::parse_native`）：每个有意义的中间步骤写一条具名 SSA 赋值，拓扑与候选分支顺序一目了然，通过 `std::sync::LazyLock<Pattern>` 进程内只编译一次，不在每次匹配或每张图上重复解析；
- **程序化生成或组合的模式用类型化 Rust builder**（`Pattern::builder()`）：根据控制流或参数拼装同一套不可变 `Pattern` 计划，避免拼接或插值不可信文本。

两种前端经过完全相同的 SSA、连通性、arity、注解与嵌套子图校验，并产出同一个 `Pattern` 对象。

### 2. `MatchSession`、边界策略与预算控制

对一张不变的 `Graph`，调用方先构造一次 `MatchSession::new(&graph)` 建立索引，再反复调用 `session.match_at(&pattern, root, options)` 或 `find_matches`：

- **边界策略（`BoundaryPolicy`）**：`BoundaryPolicy::OrtBoundary` 会拒绝非返回中间值逃逸到图输出、区域外消费者或嵌套子图词法捕获，确保重写不会破坏外部读路径；`BoundaryPolicy::Structural` 则只做纯结构匹配，不施加该逃逸限制；
- **匹配预算（`MatchBudget` / `MatchBudgetScope`）**：`MatchBudgetScope::Search` 作用于单次查询（而非整个 `MatchSession` 生命周期），`MatchBudgetScope::Root` 则在 `find_matches` 遍历每个候选根节点时重置预算，避免深度对称 fan-in 图退化为指数级回溯；
- **借用生命周期纪律**：匹配结果与 `MatchSession` 借用 `&Graph`，因此在执行实际图重写前必须先释放它们，再通过 `Graph` 的受控拓扑原语完成替换，并在后续匹配前重建会话索引。

### 3. 从“识别”到“安全重写”的职责分层

| 层次 | 所在 crate | 职责 |
|---|---|---|
| 声明式识别 | `onnx-runtime-ir::pattern` | 编译不可变 `Pattern`，通过 `MatchSession` 校验拓扑、模式中声明的 dtype/shape/literal 约束与所选 `BoundaryPolicy`，并返回命名值/属性/子图捕获 |
| 规则绑定与遍历锚点 | `onnx-runtime-optimizer::recognition` | `RecognitionRule::parse` / `from_pattern` 绑定目标模式与遍历锚点，供共享和私有优化 pass 复用 |
| 可移植入口降级与标准融合（设备无关） | `onnx-runtime-optimizer::{microsoft_lowering,standard_fusion}` | `MicrosoftDomainLowering` 将 16 个等价的入口 `com.microsoft` opset-1 算子降级为标准 `ai.onnx`（opset 13–29）或 `pkg.torch.aten`（opset 1，`Inverse -> linalg_inv`）；随后 `StandardOpFusion` 将分解后的标准子图重写为标准 `ai.onnx` opset 17–29 融合算子，均由 `OptimizationLevel::All`（session 默认）与 `onnx-torch-importer` 默认启用 |
| 重写资格校验与私有融合 | 各 EP（如 `onnx-runtime-ep-cpu`、`onnx-runtime-ep-cuda`、`onnx-runtime-ep-drift-plugin`） | 检查模式未表达的数值语义、广播/对齐、设备放置与内核能力准入，再调用 `Graph` 受控变更原语替换为私有融合算子（如 `pkg.nxrt._private` / `pkg.nxrt._private.drift`） |

### 4. 标准 ONNX Opset 17–29 融合（`StandardOpFusion`）

与发射私有 `com.microsoft::*` contrib 算子的旧式 `OpFusion` 不同，`StandardOpFusion`（`crates/onnx-runtime-optimizer/src/standard_fusion.rs`）只发射跨 CPU / CUDA EP 原生支持的标准 `ai.onnx` 算子：

| 目标标准算子（`ai.onnx`） | 所需 opset | 识别模式与边界保证 |
|---|---:|---|
| `LinearAttention` | 29 | 单步及轴 1 正向 `Scan` 递归的 `linear`/`gated`/`delta`/`gated_delta` 状态更新（不含反向扫描） |
| `Attention` | 24 | 4-D MHA/MQA SDPA（`Softmax(MatMul(Q, Transpose(K)) * scale [+ const_mask]) @ V`），要求有限正 `scale` 且 mask 为可证安全的常量（拒绝运行时动态 mask 与一般 GQA 广播） |
| `RotaryEmbedding` | 23 | GPT-NeoX（`interleaved=0`）与 GPT-J（`interleaved=1`）全量及部分旋转，支持共享 `cos`/`sin` 与 `position_ids` |
| `RMSNormalization` | 23 | `x / sqrt(mean(x^2) + eps) * weight` 与 `rsqrt` 形式，精确保留混合精度 `Cast` 舍入边界 |
| `LayerNormalization` | 17 | 共享/拆分 `Sub` 的有偏与无偏 LayerNorm（FP32 stash 提升变体需带偏置） |
| `Gelu` | 20 | 精确 `Erf`（`approximate="none"`）与 `Tanh`（`approximate="tanh"`）近似 |
| `Swish` | 24 | `x * Sigmoid(x)` 与 `x * Sigmoid(alpha * x)` |

`standard_fusion_passes()` 按固定顺序执行 `GroupedMatMulTransposeFusion -> ConstantFolding -> DeadNodeElimination -> MicrosoftDomainLowering -> StandardOpFusion -> ConstantFolding -> DeadNodeElimination`。其中 `MicrosoftDomainLowering`（`crates/onnx-runtime-optimizer/src/microsoft_lowering.rs`，详见 `docs/architecture/MICROSOFT_DOMAIN_LOWERING.md`）贯彻“`com.microsoft` 仅作入口兼容域（除 `EPContext` 外不新增/不自发射）”契约，在 EP 认领之前把等价的 `Gelu`/`FastGelu`/`BiasGelu`/`Silu`/`ScaledSiLU`/`BiasAdd`/`LayerNormalization`/`SimplifiedLayerNormalization`/`SkipLayerNormalization`/`SkipSimplifiedLayerNormalization`/`RotaryEmbedding`/`LinearAttention`/`FusedMatMul`/`FusedMatMulBias`/`FusedGemm`/`Inverse` 降级为标准 `ai.onnx`（opset 13–29）或 `pkg.torch.aten`（opset 1），并严格按精度/布局/逃逸输出守卫跳过不等价情形（例如保留 `-inf -> 0` 语义不同的 `QuickGelu` 与窄精度 FP16/BF16 融合跳连/偏置 GELU）。两者共用 `apply_default_opset_bump`：当 `StandardOpFusionConfig::allow_opset_bump` 为 `true`（默认，且受 `max_opset = Some(29)` 上限约束）时，如果原图默认域 opset 低于新发射算子的要求，pass 会升级 `graph.opset_imports[""]` 并把既有默认域节点（含继承外层 opset 的子图节点）通过 `Node.version` 钉住到升级前的原始 opset，避免改变旧算子的修订语义；当导出单一 opset 产物（如 EPContext）需要禁止升版时，可设 `allow_opset_bump: false`。

> [!tip] 区分匹配器已保证的约束与重写器独有的资格校验
> `MatchSession::match_at` 会验证模式内声明的拓扑、dtype/shape/literal 谓词以及（在 `OrtBoundary` 下）非返回中间值不逃逸；但它**不**替代调用方的重写正确性校验——数值近似误差（如 epsilon、NaN 语义）、硬件布局/对齐与 EP 能力准入仍必须由重写 pass 的资格谓词独立把关，参见 [[execution/Execution Provider Contract]]。

## 五、相关笔记与源码证据

- [[architecture/Crate Architecture]] —— `onnx-runtime-ir` 在 workspace 依赖分层中的位置
- [[architecture/PyTorch PT2 Pure-Rust Importer]] —— 导入阶段默认调用 `standard_fusion_passes()` 融合标准 opset 17–29 算子
- [[execution/Execution Provider Contract]] —— EP 如何基于图 IR 声明能力并消费优化后的子图
- [[development/Testing and Verification]] —— 图验证与重写回归测试的组织方式
- `crates/onnx-runtime-ir/src/{graph.rs,node.rs,value.rs,graph_extraction.rs}` —— `Graph`、`NodeMut`/`ValueMut` 与 `isolate_region` 实现
- `crates/onnx-runtime-optimizer/src/{microsoft_lowering.rs,standard_fusion.rs}` —— `MicrosoftDomainLowering`、`StandardOpFusion` 与 `standard_fusion_passes()` 实现
- `docs/architecture/MICROSOFT_DOMAIN_LOWERING.md` —— `com.microsoft` 入口兼容域契约与预 EP 降级表
- `docs/architecture/IR_PATTERNS.md` —— `onnx_runtime_ir::pattern` 的完整语法、builder API 与可运行 `rustdoc` 示例
