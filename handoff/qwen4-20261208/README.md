## 目标和交接状态

把 Qwen4 Native / hybrid MoE decode 推进到实际硬件上限。此次停止本机开发，交给另一台电脑接续。**尚未达到理论速度；不要把微基准提升写成端到端提升，也不要直接合入存在回退的实验。**

交接源码和证据：分支 `codex/qwen4-handoff-20261208`，目录 [`handoff/qwen4-20261208`](https://github.com/justinchuby/onnx-genai/tree/codex/qwen4-handoff-20261208/handoff/qwen4-20261208)。这是归档分支，不是待合并产品 PR。含基线 SHA、tracked patch、未跟踪源码、实验增量、运行脚本、结果 receipts、SHA256 校验。没有上传模型、构建缓存、dylib 或凭据。脚本中有本机绝对路径，接手时必须重定位和重建。

## 已合并

- 本仓库 #3150：CPU packed/NEON/Cast、GPU graph offloading 等；merge `1737c57aa51cdc364573db3188fe8e8688491140`。
- 上游 [onnxruntime-ep-mlx#183](https://github.com/onnxruntime/onnxruntime-ep-mlx/pull/183)：packed region 原子认证、真实 TopK device-route proof、标准 LinearAttention grouped value heads、精确 ScatterElements ADD。merge `f42074baa91fbb92e23ed8e3f9b1291d28910efd`；待合并提交 `9295a26befe52446ff66c92f713a91c645ad1fdd`。26 项指定测试、strict、release、无 Native resource SDK 构建通过；完整模型 52 行全词表对比通过，max abs≈4.57e-5。
- 另有本仓库 #3153 ORT memory query/transfer sizing，与本次性能实验分开；不要混淆成 mmap 优化。

## 未合并候选及结论

| 候选 | 已有验证 | 当前结论 |
|---|---|---|
| Framework opaque GPU state + Session tensor binding | 104 行全词表对比通过；相同 R3 probe 的 Host/opaque 对照 | Host median 5.6856 tok/s；opaque 5.1914 tok/s，约慢9%。不要默认打开或宣称提速 |
| Regional R1 | 56 行全词表通过，真实 compile/cache HIT | median 4.8896 tok/s，慢于旧 Host；大量很小 region，不能合入默认路径 |
| Regional R5 GPU-lazy DQ→Transpose→packed consumer | 29 regional +22 certification、strict、NoResource、release；独立代码审阅无阻塞 | 最新待测候选；**完整模型数值与性能尚未验证** |
| Q4_K block metadata hoist | 控制微测快2.1–2.6倍；F32/F16/BF16、尾部/偏移/非有限值、真实dispatch、strict/release；Q8 shader保持原样 | 完整模型56行通过、480次真实kernel命中，但仅2.1636 tok/s、CPU .402s/token、328次major faults；比core一次4.2633 tok/s/.204s/8 faults差。环境不等价，先做matched control/profile，不合入 |
| Scatter bounds 无 Host 读取 | 4行pilot及40次cert命中；局部测试/strict/release通过 | 完整性能测试被旧pressure guard中止；尚无收益结论 |

R5 细节：只有通过 codec/dtype/block/grid/GPU 证明的 exclusive DQ/Transpose 链可以进入同一个 safe span 模板。拒绝 expanded bank liveout；shared/external/lexical capture、CPU stream、Reshape、跨 eager barrier 保留旧 barrier。支持真正小型 dense fallback；真实 closure.apply 输出 DAG 验证 fast path 无整块 bank decode，fallback positive control 必须有。包含 packed_nodes 诊断，默认 cost gate 1；无 shader/math 改动。冻结 image SHA256 `db9a42e3483f7bc1440ef556d24e739d151ca7d781e592f671a4232e0f1c321a`，仅作旧机器证据，新机器应重建。

## 在新机器恢复源码

1. 阅读根 AGENTS.md / RULES.md 和 `.agents/skills/profiling/SKILL.md`；上游性能相关 skill 也在上游仓库。模型/厂商无关，使用 typed capability proof；不增加逐对象额度记账。
2. 获取交接分支，先校验 `SHA256.json`。`INDEX.json` 列出三个源码快照的原路径、基线提交和未跟踪文件。
3. 每个快照在**独立 checkout**恢复：checkout该目录 `base.txt`，`git apply --binary tracked.patch`，把 `untracked/` 内容复制到源码根。`framework-current` 对应本仓库，`mlx-opaque` / `mlx-regional-r5` 对应上游 `onnxruntime/onnxruntime-ep-mlx`。不要混用不同候选的增量，不要把 core #183 再重复应用到已含 core 的归档快照。
4. `mlx-regional-r5` 是最新完整 tracked+untracked 快照，不需要按 R1→R5 手工拼增量。`artifacts/` 的 R1–R5 patch/manifest 主要用于审计和分离最终生产改动。
5. **历史 receipts 的 R3 probe 对应 `receipts/nxrt-qwen4-retained-state-r3/source.patch` 和 manifest，不是 framework-current 的最新历史 arena 修复。** 复现实测应严格使用匹配源码；新实验可统一重建当前源码再跑所有 arms。
6. 新机器先 fetch 两仓库 main，检查后续改动，再决定 rebase/cherry-pick。归档保存旧基线是为了准确复现，不代表应以旧 main 发最终 PR。

## 模型和复现条件

模型：`ggml-org/Qwen4-35B-A3B-GGUF`，revision `06c1bf24df22f0045948928730f4ac8169a81f30`，`Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf` 和其余两 shard（共约31GB）。原机器已校验3个 shard SHA；新机器需独立校验，不复制未验证缓存。

原平台：M1 Max，32GiB统一内存，32GPU，AC电源。ORT刻意不可用；native-backend默认，ORT仅测试用。CPU4线程；context32，prompt token IDs 100,200,300；teacher token300；1 warmup+3×12 timed steps，再与 CPU 对比全词表248320项。短 teacher-forced 测试仅用于对齐，不能代替长自然生成吞吐。

本机工具链 `cargo +1.98.0 --locked --offline -j1`；MLX/MLXC同prefix，设置ORT_INCLUDE_DIR、NXRT_RESOURCE_INCLUDE_DIR、DYLD_LIBRARY_PATH。依赖和SDK在新机重新配置；归档脚本保留具体命令及参数供检查，不能原样假设路径存在。

## 优先接续顺序

- [ ] 先构建合并后 baseline，建立新硬件 CPU/Hybrid 正确性和性能基线。
- [ ] R5 trace pilot：核实 DQ/Transpose/packed 进入同模板、packed_nodes>0、cache HIT、无整块 bank 物化；再做完整词表对照和 untraced matched A/B。
- [ ] 对 Q4_K 候选做同版本framework/MLX库/线程/内存条件的交错baseline-candidate-baseline测试；记录CPU时间、GPU时间、实际磁盘读取、fault、pressure。CPU时间大幅增长需要 profiler 证据，不要凭 shader 微测猜根因。
- [ ] 只有证明实际收益后，拆出最小生产补丁、重跑必要测试、自审、按 PR template 写描述并合并。用户明确授权自行merge、不等CI，但不能略过本地验证。
- [ ] opaque-state 若仍回退，保持实验归档或删减；不要为已写代码强行发布新ABI。
- [ ] 最后做更长decode（建议至少200tokens）和不同shape/prefill→decode转换；报告实际硬件和可持续吞吐。

## 测量陷阱与安全收尾

- 原机器 CGPDFService 曾占10–16GiB；用户授权结束时目标已经退出，**未发送SIGTERM**。不要把当时内存条件混入优化归因。
- 最新 harness guard：pressure只允许1/2，free>=8%，warning持续最多60秒，critical立即停，磁盘>=5GiB。R4最新完整benchmark触发guard，**未完成，不是pass**。不要继续放松保护。
- major/pagein 不等于实际SSD读取；`qwen4_proc_rusage.py`另采集真实disk-read。Darwin累计计数可能回退，差值需checked_sub。
- 旧 .217 tok/s 到5–6 tok/s的差距不能归因opaque：旧plugin配新framework也能接近6 tok/s，环境/框架/驻留条件不同。
- 仅权重带宽理想下界：每token约3,562,684,416B（含实际FP32 cached denseweights）；假定400GB/s约8.91ms、112tok/s。**这不是测得带宽或完整引擎理论上限**，未包含其他访存/计算/调度。
- 原 canonical host lock `/private/tmp/onnx-genai-hostlock-darwin.flock`，不要删除/重建inode；新机器使用其本机canonical锁。同机器其他session仅在异常时协调。
- 原用户checkout README已有用户改动，未触碰；实验独立worktree保留。模型与缓存未删除。交接不包含二进制，所有未合并代码保持实验状态。
- gh当前活跃账号为justinchuby-bot。bot无法访问上游仓库（404）；#183使用原justinchuby账号REST成功合并，随后恢复bot。GraphQL曾限流；不要密集轮询。
