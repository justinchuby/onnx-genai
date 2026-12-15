---
title: Tiered KV Prefix Cache
aliases:
  - Prefix Cache
  - RAM and SSD KV Cache
  - 两层分块 KV 前缀缓存
tags:
  - memory
  - kv-cache
  - prefix-cache
  - security
  - storage
status: maintained
lang: zh-CN
created: 2026-12-15
updated: 2026-12-15
---

# Tiered KV Prefix Cache

> [!summary] 回答的问题
> 长系统提示词与多轮对话前缀如何跨请求、甚至跨进程重启复用 KV 与混合架构 recurrent 状态，同时通过异步后台落盘、帧完整性校验、有界读取与受限目录访问保障健壮性？

## 一、内存中两套互补的前缀缓存机制

`onnx-genai-kv` 提供两套定位不同、互不替代的前缀复用原语：

| 原语 | 源码位置 | 组织方式 | 适用场景 |
|---|---|---|---|
| `PrefixCache` | `crates/onnx-genai-kv/src/prefix_cache.rs` | 进程内 radix trie（节点独立保存 `PageTable` 物理 `PageId` 与不透明 snapshot，分别经 `lookup`/`lookup_shared` 与 `lookup_snapshot` 查询；后者选中最深 snapshot 后再尝试 downcast） | 同一进程内在线共享物理页（CoW `ref_count > 1`），或按任意 token 边界挂载与检索状态快照 |
| `TieredPrefixStore` | `crates/onnx-genai-kv/src/tiered_prefix_store.rs` | 内容寻址 SHA-256 分块链（RAM 热层 + SSD 冷层，附带精确边界 recurrent sidecar） | 大容量两层缓存、跨会话按序列化字节块复用、以及服务重启后的热前缀恢复 |

下文重点剖析 `TieredPrefixStore` 的设计、数据布局与落盘约束。

## 二、为什么采用“固定宽度 + 链式 SHA-256”分块

直接拿整段 token 序列做哈希只能命中完全相同的 prompt；逐 token 建盘上索引又会产生海量小文件。
`compute_prefix_block_chain` 采用固定块宽（默认 `DEFAULT_PREFIX_BLOCK_TOKENS = 256` tokens，
通过 `TieredPrefixConfig::block_tokens` 配置；`TieredPrefixStore::open` 以 `.max(1)` 下限保护，
直接调用 `compute_prefix_block_chain` 传入 `block_tokens == 0` 时返回空链）将 prompt 切分为若干整块：

1. **刻意保留至少 1 个尾部 token**：完整块数为 `(tokens.len() - 1) / block_tokens`
   （当 `tokens.len() <= block_tokens` 时返回空链），保证调用方在命中后仍至少留有 1 个后缀
   token 用于前向计算出最终 logits。
2. **链式哈希绑定完整上下文**：第 `i` 块的 `PrefixBlockHash`（32 字节）由以下字段顺序
   SHA-256 得到：
   ```text
   SHA-256(
       "nxrt-tiered-prefix-v1"
       || u64_le(namespace.len())
       || namespace
       || u64_le(block_tokens)
       || parent_hash          // 块 0 为 32 字节全 0；后续块为块 i-1 的摘要
       || token[i*B]..token[(i+1)*B]   // 每个 u32 按小端编码
   )
   ```
   `TieredPrefixStore` 本身不直接编码模型或精度信息，而是依赖调用方把模型、量化、KV dtype
   与 conditioning 身份编码进 `namespace`。在 SHA-256 抗碰撞前提下，不同 `namespace`、不同
   `block_tokens` 或在更早位置分叉的前缀都会得到不同摘要，无需单独维护盘上前缀树。
3. **最长前缀查找（`find_longest_prefix`）**：假定输入 `chain` 按浅 → 深排序，逆序从深到浅
   扫描，一旦遇到 `token_len <= min_tokens` 即停止（`break`）；对每个候选只调用一次 `get`，
   返回首个命中且 `block.token_len == token_len` 的最深块（若返回的块 `token_len` 不匹配，
   不会对同一 hash 继续回退查更冷层）。

## 三、两层读写路径与异步后台落盘

```mermaid
flowchart LR
    PUT[put hash, block] --> RAM[RAM hot tier<br/>bounded LRU map]
    PUT -- try_send non-blocking --> QUEUE[pending map + sync_channel<br/>cap=64 · max_pending_write_bytes]
    QUEUE --> BG[nxrt-kv-ssd-writer thread<br/>sidecar first, then .nxkv]
    BG --> SSD[SSD cold tier<br/>&lt;root&gt;/&lt;hex0..2&gt;/&lt;hash&gt;.nxkv<br/>_recurrent_sidecars/&lt;sig&gt;/&lt;hash&gt;.nxrec]

    GET[get hash] --> RAM
    GET -. miss .-> QUEUE
    GET -. miss .-> SSD
    SSD -- sync read, verify & promote --> RAM
```

- **写路径（`put`）**：获取内部状态互斥锁后立即更新受 `ram_max_bytes` 约束的 RAM LRU 热层
  （单块 `total_bytes`——即 KV 与可选 sidecar 的载荷字节之和，不含帧头——大于 `ram_max_bytes`
  或上限为 `0` 时不驻留 RAM；超出上限时按最小 `last_access` 淘汰并递增 `ram_evictions`）。
  - 当 SSD 已启用、载荷 `bytes <= ssd_max_bytes`、且该 `hash` 既不在 `ssd` 也不在 `pending` 中时，
    若加入后不超过 `max_pending_write_bytes`（默认 `1 GiB`），便记入 `pending` 并通过有界
    `sync_channel`（`WRITER_QUEUE_CAPACITY = 64`）以非阻塞 `try_send` 投递给后台线程
    `nxrt-kv-ssd-writer`；不满足入队前提（如未开 SSD、单块超限或已存在）则静默跳过，
    超过 pending 上限或通道已满/断开时回滚 `pending` 记账并递增 `ssd_writes_dropped`，
    **不在入队侧等待磁盘 I/O 或通道空位**。
- **读路径（`get`）**：加锁按 `RAM → pending → SSD` 依次查询：
  - 命中 `RAM` 或尚未落盘的 `pending`（在 `require_sidecar_sig = Some(sig)` 时要求存在
    `recurrent_sidecar` 且原始 `sidecar_sig == sig`）直接返回 `Ram` 或 `PendingWrite`（后一
    路径在满足 `ram_max_bytes` 约束时同步回填 RAM）。
  - 命中 `SSD` 索引时，调用方线程**同步**从受限目录句柄读取并校验完整帧；校验通过后按
    `ram_max_bytes` 策略尝试晋升到 RAM 并返回 `TieredPrefixHitTier::Ssd`。
- **异步页缓存预热（`prefetch`）**：仅对已在 `ssd` 索引且不在 `RAM`/`pending` 中的块以
  `try_send` 投递 best-effort 预热消息（发送失败忽略）；后台线程以 64 KiB 缓冲对每个文件
  顺序读取最多 `min(ssd_max_bytes, 4 GiB)`（含帧头）以预热 OS page cache，既不做帧校验
  也不晋升到 RAM。

## 四、混合架构 Recurrent Sidecar 与单文件原子发布 + 读时配对校验

纯 Transformer 只需恢复 KV tensor，而包含 Gated DeltaNet、CausalConv 或 PLE 等状态的混合
架构还必须在精确的块边界同时恢复 recurrent state。

`TieredPrefixBlock` 通过可选字段 `recurrent_sidecar: Option<Vec<u8>>` 与 `sidecar_sig: String`
承载该状态：

- **磁盘分片布局**：
  - 主 KV 块：`<root>/<hex[0..2]>/<hash>.nxkv`（根目录下单层 256 路十六进制分片目录，避免单目录条目过多）。
  - 配对 sidecar：`<root>/_recurrent_sidecars/<sanitized_sig>/<hash>.nxrec`（`sanitize_sig`
    仅保留 ASCII 字母、数字、`_`、`-`，最长 48 字符，空串退化为 `"default"`；清洗后的路径名
    不保证一对一唯一映射原始签名）。
- **两版本帧格式与完整性校验（信任缓存写入方）**：
  - Sidecar 帧（`SIDECAR_MAGIC = b"NXRECS02"`，56 字节头）：
    `magic(8) || u64_le(token_len) || u64_le(payload_len) || frame_sha256(32) || payload`，
    其中 `frame_sha256` 对 `magic || expected_block_hash || u64_le(token_len) || u64_le(payload_len) || payload`
    取 SHA-256。
  - 主 KV 帧（`BLOCK_MAGIC = b"NXKVBLK3"`，88 字节头）：
    `magic(8) || u64_le(token_len) || u64_le(payload_len) || frame_sha256(32) || paired_sidecar_sha256(32) || payload`，
    其中 `frame_sha256` 对 `magic || expected_block_hash || u64_le(token_len) || u64_le(payload_len) || paired_sidecar_sha256 || payload`
    取 SHA-256（无 sidecar 时 `paired_sidecar_sha256` 为 32 字节全 0）。
  - 这些摘要均为**无密钥 SHA-256 校验和**（面向可信缓存写入方）：可可靠检测磁盘位翻转、
    截断、头部字段损坏、未重算摘要的跨 hash 换文件以及 sidecar generation 错配；但无法防御
    拥有缓存目录写权限且重新计算整个帧摘要的恶意改写者（此类威胁依赖目录权限隔离）。
- **单文件原子发布（非双文件原子事务）**：`writer_loop` 先以 `write_framed_atomic` 发布
  `.nxrec`（若失败则跳过主块写入），再把该 sidecar 摘要写入 `.nxkv` 头部并单独发布 `.nxkv`。
  两个文件分别经 `temp -> sync_all -> rename` 发布（不做父目录 fsync；若 `.nxrec` 成功而
  `.nxkv` 失败，不会回滚已发布的 `.nxrec`，而是留待后续或重启时作为孤立文件清理）。无论成功
  还是失败，worker 都会清除 `pending` 记账；仅在发布成功后才更新 `ssd` 索引（按含帧头的实际
  磁盘字节记账）并按 `ssd_max_bytes` 触发 LRU 淘汰。
- **读时配对规则与签名分支**：
  - `require_sidecar_sig = None` 时，SSD 读取使用索引记录的 `entry.sidecar_rel`，返回块的
    `sidecar_sig` 为空字符串。
  - `require_sidecar_sig = Some(sig)` 时，SSD 按清洗后的 `sidecar_rel_path(sig, hash)` 定位
    sidecar（成功时返回调用方传入的原始 `sig`）：
    - 若目标路径不存在或不是普通文件，`get` 仅递增 `misses`；只有当该索引条目的自有
      `entry.sidecar_rel` 也已丢失时，才移除索引并尝试删除 `.nxkv`。
    - 若目标路径恰好存在一个普通文件但校验失败（例如旧 generation 或不匹配的 sidecar），
      `read_ssd_block` 返回错误，触发通用损坏处理路径——同时递增 `corrupt_rejections` 与
      `misses`，移除索引并尝试删除索引记录的 `.nxkv` 与 `sidecar_rel`。
  - `read_ssd_block` 严格校对承诺：`paired_sidecar_sha256` 全 0 时不得附带 sidecar；非 0 时
    必须存在 sidecar、二者 `token_len` 相等且 `.nxrec` 摘要精确等于 `paired_sidecar_sha256`。

## 五、落盘安全与健壮性边界

1. **受限目录句柄与平台差异**：
   - **跨平台公共基线**：所有 SSD 读写、扫描、预热与删除均通过 `cap_std::fs::Dir` 句柄上的
     相对路径执行；临时文件使用 `create_new(true)` 独占创建（`<name>.tmp.<pid>.<seq>`，
     失败时 best-effort 清理）；打开已有文件后在句柄上校验 `meta.file_type().is_file()`。
   - **Unix 额外加固**：`open_confined_cache_root` 以 `O_DIRECTORY | O_NOFOLLOW | O_NONBLOCK`
     打开根目录（末级路径组件不跟随符号链接；不存在时以 `0o700` 创建），并在已打开的 fd 上
     验证 `meta.uid() == geteuid()` 且 `mode & 0o022 == 0`；常规读与临时写分别附加
     `O_NOFOLLOW | O_NONBLOCK` 与 `0o600` 权限，避免跟随末级符号链接或在 FIFO 上阻塞。
   - **非 Unix 平台**：通过路径 `symlink_metadata` 检查或 `create_dir_all` 后再调用
     `Dir::open_ambient_dir`，不具备同等的无 TOCTOU 窗口、`O_NOFOLLOW`/`O_NONBLOCK` 或
     `uid`/`0o022` 权限校验。
2. **有界单帧读取与尾部探测**：`read_framed_bounded` 对单个帧的声明载荷实施
   `min(ssd_max_bytes, MAX_SINGLE_FRAME_BYTES)`（`4 GiB`）上限，检查整数转换与
   `header_len + payload_len == meta.len()`，经 `Vec::try_reserve_exact` 失败安全预留，并在
   `read_exact` 后再探测 1 字节拒绝 EOF 处可见的多余尾部字节。该上限约束单个被读取帧的载荷
   分配（写入路径不额外施加 4 GiB 限制），而并发读取或同时持有的 KV + sidecar 载荷总内存仍由
   进程整体内存与 `ssd_max_bytes` 预算控制。
3. **重启扫描与 best-effort 孤立 sidecar 清理**：`TieredPrefixStore::open` 通过
   `scan_existing_ssd_dir` 扫描非符号链接的 2 位十六进制分片目录与 `_recurrent_sidecars`
   下的普通文件，跳过文件名含 `.tmp.` 的暂存文件。扫描仅按文件名重建候选配对（不解析帧内容，
   同一 hash 若在多个 sig 目录下存在多个 sidecar 仅保留最后扫描到的候选），并用 `.nxkv` 的
   `mtime` 初始化淘汰顺序（运行期改用进程内访问时序），超限时按最旧顺序成对尝试删除 `.nxkv`
   及关联 `.nxrec`。启动扫描结束时，对未匹配到 `.nxkv` 且满足
   `scan_start_ms.saturating_sub(sidecar_mtime_ms) > ORPHAN_SIDECAR_GRACE_SECS * 1000`
   （`60` 秒；缺失或早于 epoch 的 `mtime` 记为 `0`，未来时间戳年龄为 `0`）的残留 sidecar 做
   best-effort 删除（删除前不再复查 `.nxkv`），用以降低与并发写入者竞态的概率，而非提供强并发
   回收保证。

## 正式来源

- [`tiered_prefix_store.rs`](../../crates/onnx-genai-kv/src/tiered_prefix_store.rs)
- [`prefix_cache.rs`](../../crates/onnx-genai-kv/src/prefix_cache.rs)

## 相关笔记

- [[memory/Virtual Memory for KV Cache]]
- [[memory/Memory Management for Beginners]]
- [[performance/Chunked Prefill]]
- [[architecture/Turn Transaction Lifecycle]]
