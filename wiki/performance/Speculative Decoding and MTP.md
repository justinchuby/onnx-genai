---
title: Speculative Decoding and MTP
aliases:
  - Speculative Decoding
  - Multi-Token Prediction
  - 推测解码与多 Token 预测
tags:
  - performance
  - speculative
  - mtp
  - dflash2
  - eagle3
  - generation
status: maintained
lang: zh-CN
created: 2026-12-15
updated: 2026-12-15
---

# Speculative Decoding and MTP

> [!summary] 回答的问题
> 自回归解码受限于显存带宽时，引擎如何通过草稿提案（draft / n-gram / MTP / DFlash2 / EAGLE-3）、目标批量验证、自适应草稿宽度与零重载热切换提议池（`ProposerPool`）在严格保持目标分布的前提下加速生成？

## 一、为什么推测解码能绕开单步解码的带宽瓶颈

单步自回归解码（`S = 1`）每生成一个 token 都要把整套模型权重从显存/内存完整搬运一次，
算术强度极低。推测解码（speculative decoding）把生成推进拆成两阶段：

1. **轻量提案（Propose）**：由廉价提议器（模型无关的 n-gram 查找，或小规模侧车/MTP 头）
   一次性提出最多 `k` 个候选 token。
2. **目标验证（Verify）**：主干（target）模型验证候选并得出最长接受前缀，在未命中停止
   条件时再推进 1 个纠偏/续写 token，然后把多余的 KV/状态精确回退到已接受边界。具体验证
   路径依模式而定：
   - **单次前向批量验证（`S = 1 + k`）**：是经准入的 Native 快速路径，在满足前缀等价与
     状态投影条件时用一次批量前向同时验证全部候选。
   - **逐 token 顺序验证**：对未进入单次批量快速路径的独立提议器，主干逐个验证候选，
     绝不把被拒绝假设写入主干 KV 或循环状态。

核心不变量：推测解码只允许改变吞吐，**绝不把被拒绝的假设写入持久状态，也不偏离目标模型
语义**。其中参考推测路径（`speculative/mod.rs`）限定在贪婪（greedy）等价语义下运行；
保持目标分布的随机采样验证（stochastic verification）仅对符合条件的 Native 模式与采样
配置启用，其余采样请求不走推测。请求级显式关闭推测（`SpeculativeMode::None`）时走普通
单步解码循环，不引入额外开销。

## 二、内建推测策略全景（`SpeculativeMode`）

`crates/onnx-genai-engine/src/config/speculative.rs` 中的 `SpeculativeMode` 统一表示
模型无关、外部/声明式，以及零重载 GGUF 侧车三类策略：

| 策略族 | `SpeculativeMode` 变体 | 提案来源 |
|---|---|---|
| 关闭 / 默认解析 | `None` | 单请求显式传 `None` 时禁用推测；启动配置为 `None` 时仍可能按包契约解析为已配置的 `DraftModel` 或自动启用声明的 MTP 头 |
| 独立草稿模型 | `DraftModel` | 独立配置的较小草稿模型 |
| 无模型上下文查找 | `PromptLookup { ngram, max_tokens }`、`NgramSimple`、`NgramMap`、`NgramMod` | 在当前上下文或有状态 n-gram 表中匹配最近续写（后两者用于 Native 路径的有状态自推测） |
| 外部/声明式隐藏态头 | `Mtp(MtpConfig)`、`Eagle3(Eagle3Config)` | 从目标模型声明的隐藏态输出运行外部 MTP / EAGLE-3 提议 |
| 零重载热切换侧车池 | `GgufMtp { draft_max }`、`DFlash2 { draft_max }`、`Dmtp { draft_max }`、`GgufEagle3 { draft_max }` | 挂载在 `ProposerPool` 上的 GGUF 侧车（Qwen4 Native MTP、DFlash2 并行块扩散、协同 DMTP、GGUF EAGLE-3） |

对于一般分支候选，引擎也在 `crates/onnx-genai-engine/src/speculative/tree.rs` 中提供了
树形推测数据结构与验证原语（`SpecTree`、`ancestor_attention_mask`、`relative_position_ids`、
`verify_tree`、`verify_tree_sampling`）。

## 三、零重载热切换提议池（`ProposerPool`）与 HTTP 控制面

大参数主干模型（例如 22 GB 量级权重）每次切换推测策略都重新加载会带来数秒到数十秒的中断。
`crates/onnx-genai-engine/src/speculative/pool.rs` 的 `ProposerPool` 与单一常驻主干引擎
并存，集中持有三种可选侧车（`SpeculativeSidecarKind::{Mtp, Dflash2, Eagle3}`）及按策略
统计的实时接受率遥测（`SpeculativeStrategyStats`：请求数、验证步数、提案/接受 token 数、
`mean_accept_length`）。

```mermaid
flowchart LR
    REQ[Request / POST /v1/speculative<br/>qwen4@mtp · qwen4@dflash2 · qwen4@plain] --> POOL[ProposerPool<br/>MTP · DFlash2 · EAGLE-3 sidecars]
    TRUNK[Single Resident Trunk Engine<br/>exported hidden taps: mtp_hidden_state / hidden_tap_features] --> POOL
    POOL --> VERIFY[Target Verify: S = 1 + k fast path or sequential<br/>DynamicDraftWidth rungs]
    VERIFY --> REWIND[Longest-prefix accept + KV/sidecar sync]
```

零重载热挂载有两个前提边界：

- **主干隐藏态 tap 必须已在启动时导出且兼容**：`SpeculativePoolConfig::enable_hot_switch_taps`
  会在主干能力允许的前提下，于启动期提前导出并集隐藏态 tap（`mtp_hidden_state`、
  `hidden_tap_features` 及有界 `verify_*` trace）；未开启时，启动导出集合由主干能力、
  启动侧车、活跃模式及 verify-trace 配置共同决定。运行期 `attach` 无法为不具备相应 tap
  的主干补导出输出——例如 DFlash2 要求目标层列表精确匹配，EAGLE-3 要求所需层已导出，
  DMTP 要求同时挂载两类侧车并具备两族 tap。
- **零重载指权重不重载，而非复用 prompt KV**：在 Native 流式路径中，这些侧车模式会强制
  执行 fresh prefill，以保证侧车与主干的隐藏态历史严格对齐。

在 `onnx-genai-server`（`crates/onnx-genai-server/src/routes/speculative.rs`）中，HTTP
控制面与请求级选择如下：

- **`GET /v1/speculative[?model=<id>]`**（默认注册）：查询当前活跃策略、已加载侧车、
  可热切模式与实时接受率遥测（`SpeculativePoolStatus`）。
- **`POST /v1/speculative`**（需启用 admin 或 model-management 端点）：支持查询状态
  （`action="status"`），以及在不重载主干权重的前提下切换默认策略（`action="switch"`）、
  热挂载侧车 GGUF（`action="attach"`）或卸载侧车（`action="detach"`）。
- **单请求覆盖与 `@<alias>` 模型后缀**：请求体可携带 `"speculative": {"type": "...", "draft_max": N}`；
  当服务端启用 `--speculative-aliases` 时，也可直接在 `model` 字段使用后缀别名（如
  `qwen4@plain`、`qwen4@mtp`、`qwen4@dflash2`、`qwen4@dmtp`、`qwen4@eagle3`、`qwen4@ngram`、
  `qwen4@lookup`）。解析器约束 `mtp` / `dflash2` / `eagle3` 的 `draft_max` 在 `1..=11`，
  协同 `dmtp` 在 `2..=11`。

## 四、两类代表性 Native GGUF 侧车的工作机制

### 1. Qwen4 Native MTP（`native_speculative/qwen4_mtp.rs`）

`Qwen4MtpRunner` 将独立的 1 层非循环 QSA + MoE 侧车 GGUF（如 `mtp-Qwen4-*-Q8_0.gguf`）
加载到与主干相同的 `NativeDecodeDevice` 上，执行精确的隐藏态对齐协议：

- **Prefill**：按 `(prompt, [0, H_0, ..., H_{n-2}])` 喂入位置 `0..n-1` 并保留 `pending_h = H_{n-1}`。
- **Draft（Step 0 合并刷新 + `k - 1` 步单步续推）**：在草稿 **step 0** 中，将上一轮
  `accept()` 排队的精确目标隐藏态补刷行（`pending_refresh_tokens` / `pending_refresh_hidden`）
  与当前 `anchor` 合并为一次 `(m + 1)`-token 前向（仅计算末行 logits）产出首个候选
  `draft[0]`；随后再运行 `k - 1` 次单步前向链式续推其余候选。当存在非 KV 循环状态（如
  稀疏 QSA `ctx > 8192` 的 `pooled`/`tail`）时，在精确的 step 0 之后、进入推测续推之前
  截取 `RecurrentStateSnapshot`。
- **Accept 与回退**：接受后更新 `pending_h` 并把已接受候选的精确目标隐藏态排入下一轮
  step 0 补刷队列；稠密固定 QSA 直接原地回退 MTP KV 到 `base_pos + 1`，而稀疏带循环状态
  路径则通过恢复前述 `RecurrentStateSnapshot` 回退而非仅做原地 KV 截断。

### 2. DFlash2 并行块扩散与协同 DMTP（`native_speculative/dflash2.rs`）

`DFlash2Runner` 从侧车 GGUF 编译两个无状态 `InferenceSession`，在侧车未自带对应权重时可
零拷贝共享主干的 `token_embd.weight` 与 `output.weight`（也可使用侧车自有权重）：

- **`inject_session`**：把主干已提交的 `hidden_tap_features` 投影并注入按侧车元数据层数
  （典型示例为 5 层）预分配的固定容量 SWA 环形 KV 缓冲（硬上限
  `MAX_DFLASH2_KV_RING_BYTES = 512 MiB`，防止畸形 GGUF `sliding_window` 元数据触发 OOM）。
- **`draft_session`**：块宽 `B` 由侧车固定，有效上下文长度在 `swa` 上限内分桶（bucketed），
  一次性并行产出整块候选，按侧车元数据配置的 `TopK` 宽度（典型示例为 `TopK(16)`）在设备端
  筛选后回传小张量到 CPU，配合 mmap 零拷贝的 `SelectorTable` 执行贪婪双线性格点遍历
  （greedy bilinear lattice walk）。
- **协同 DMTP（`SpeculativeMode::Dmtp`）**：先由 MTP 产出第 1 个草稿 token，随后舍弃
  MTP 残差、将该 token 作为 DFlash2 CPU selector 的前驱种子（token-seeded selection）；
  DFlash2 图本身的噪声输入仍保持 `[anchor, MASK, ...]`，而主干已提交特征仍通过
  `inject_session` 写入环形 KV。

## 五、自适应草稿宽度与离散阶梯（`DynamicDraftWidth`）

固定大 `k` 在高熵自由对话下接受率低，会在 MoE 模型上放大 `S = 1 + k` 验证批的专家分散
开销；固定小 `k` 又浪费了代码补全、数学推导等高可预测段落的加速上限。

`crates/onnx-genai-engine/src/native_speculative/dynamic_k.rs` 的 `DynamicDraftWidth` 用
**离散阶梯（rungs）**将验证宽度收束到有限候选集，减少 Metal/插件后端的冷形状重编译：

- **离散阶梯与吸附**：对任意 `max_k` 生成排序去重的 `[1, min(3, max_k), max_k]`（例如
  `max_k = 7` 对应 `[1, 3, 7]`，初始从 `min(3, max_k)` 起步）。启动预热通过
  `warmup_verify_widths` 与运行期共用这份阶梯定义来选取预热候选（预热探测失败按告警处理），
  运行期在接近 `max_new_tokens` 预算尾部收缩时也向下吸附到已配置阶梯；需注意单请求动态指定
  不同于启动配置的新 `draft_max` 时，仍可能遇到未预热阶梯。
- **升降级与冷却（EMA + streak）**：以初始值 `0.65` 的指数移动平均
  （`ema = 0.7 * ema + 0.3 * rate`）跟踪接受率：
  - 全部接受（`accepted == proposed`）：清空零接受连击与冷却，立即上爬一级；
  - 零接受（`accepted == 0`）：`zero_streak` 跨阶梯累计，当前高于最低级时先降一级；若已在
    最低级 `k = 1` 且允许冷却（`allow_cooldown`）并满足 `zero_streak >= 3`，进入 2 步
    `k = 0` 冷却（执行普通 `S = 1` 解码并保持侧车同步），随后从 `k = 1` 重新探测；
  - 部分接受：重置 `zero_streak`，且当 `ema < 0.35` 降一级、`ema > 0.75` 升一级。
- **确定性消融与阶段剖析**：设置 `ONNX_GENAI_SPEC_DYNAMIC_K=0`（或 `false`）可固定使用
  `max_k`（剩余硬上限 `hard_cap == 0` 时返回 `0` 跳过草稿，`0 < hard_cap < max_k` 时退回
  `1`），方便固定宽度基准对照；设置 `ONNX_GENAI_PROFILE_SPEC_PHASES`（按存在性触发）可在
  Native 全量生成驱动（非流式 cursor 路径）结束时向 stderr 输出 `base / propose / verify / commit`
  阶段耗时汇总。

## 六、状态回滚与事务提交边界

- **拒绝不污染主干**：默认逐 token 路径绝不把被拒绝的假设写入目标 KV、recurrent 或语义
  状态；批量验证路径要求显式的前缀等价声明与能够投影已接受前缀的参与者。
- **有状态自推测的事务封口**：在 Native 缓冲生成路径中，有状态 n-gram 表的更新通过
  `PendingNativeBufferedGeneration::prepare_history` 在物理提交前完成可失败的
  `seal_ngram` 封装，仅在 `PreparedNativeBufferedGeneration::complete` 验证
  `NativeCommittedTurn` 匹配该轮物理权威后才提交生效（详见
  [[architecture/Turn Transaction Lifecycle]]）。

## 正式来源

- [`config/speculative.rs`](../../crates/onnx-genai-engine/src/config/speculative.rs)
- [`speculative/mod.rs`](../../crates/onnx-genai-engine/src/speculative/mod.rs)
- [`speculative/pool.rs`](../../crates/onnx-genai-engine/src/speculative/pool.rs)
- [`native_speculative.rs`](../../crates/onnx-genai-engine/src/native_speculative.rs)
- [`native_speculative/dynamic_k.rs`](../../crates/onnx-genai-engine/src/native_speculative/dynamic_k.rs)
- [`native_speculative/qwen4_mtp.rs`](../../crates/onnx-genai-engine/src/native_speculative/qwen4_mtp.rs)
- [`native_speculative/dflash2.rs`](../../crates/onnx-genai-engine/src/native_speculative/dflash2.rs)
- [`routes/speculative.rs`](../../crates/onnx-genai-server/src/routes/speculative.rs)

## 相关笔记

- [[performance/Performance Engineering Playbook]]
- [[performance/Chunked Prefill]]
- [[architecture/Turn Transaction Lifecycle]]
- [[architecture/Inference Request Lifecycle]]
