# Crate boundaries

The workspace separates contracts, implementations, deployment artifacts and
independent test oracles. A crate's lack of inbound Cargo dependencies does not
establish that it is unused: binaries, Python extensions, C/plugin exports,
standalone libraries and protocol-conformance campaigns are entry points too.

This document records the decisions from the December 2026 crate audit tracked
in [#3102](https://github.com/justinchuby/nxrt/issues/3102) and the boundary
refactors tracked in [#3684](https://github.com/justinchuby/nxrt/issues/3684).

## Ownership rules

- Native and reference execution share one owner for tokenizer, template, model
  interface and Host tensor semantics. ORT-specific sessions, handles and foreign
  views belong to the ORT adapter; shared contracts must not require loading ORT.
- Model construction and import frontends consume canonical graph interface
  facts. An external format importer does not own the universal model schema.
- Model I/O describes tensor geometry and backing without loading hardware
  drivers. Explicit workflow transfers and ORT capture updates use the CUDA
  runtime interop owned by `nxrt-cuda-memory`.
- `nxrt-loader` reads physical containers; `nxrt-model-io` interprets GGUF and
  PEFT adapter factors. The pipeline binds those normalized factors to graph
  targets and retains their memory leases. The serving cache owns access to
  cached files. Model I/O selects GGUF roles and complete shard groups from
  an admitted catalog, verifies headers when the cache opens its files, and
  validates changes to complete companion roles. The cache owns immutable
  source identity, file hashes, and publication ordering. Model I/O verifies
  the inventory and lengths through the cache's directory capability and
  supplies the platform-specific primitive for durable directory flushes.
  Serving owns eviction and uses a coarse Model I/O byte estimate of the
  selected primary source, not a resident-memory measurement.
- EP contracts describe inputs, supported graph regions, resource ownership and
  completion. They do not own ONNX parsing or graph optimization algorithms.
  Compile requests retain the complete original graph for control-flow matching.
  Allocation owners validate fixed-width view bounds through `nxrt-ep-api`,
  independently of the concrete provider executing the kernel.
- Keep operator semantics separate from provider admission. For example, IR
  owns Gemm axes and affine-gather scalar encoding; EP APIs add supported
  dtypes or validate concrete tensor bindings using those shared contracts.
- Peer providers share portable operator contracts and reference implementations
  through `nxrt-ep-ops`; device dispatch stays in the implementing provider.
  CPU and Drift use the same host `Shape` and `Size` kernels, which read tensor
  descriptors without transferring element storage.
  CPU and Drift plugin factories use `nxrt-executor` for control-flow graph
  compilation, without a production dependency on `nxrt-session`. Drift also
  uses that compiler with a portable Host leaf for computed compact row indices;
  direct inputs and inline indices require no Host graph executor. Session owns
  provider ordering, mixed execution and the placement policy for ordinary child
  graphs. Engine resolves variable state axes from declared recurrence and passes
  neutral boundary extent facts to Session. Capture resolves the declared
  axes on the final graph and combines them with structural inference,
  retaining the conservative opaque fallback.
  The [Cargo dependency check](../../.github/scripts/workspace_test_packages.py)
  rejects inverted and peer-provider production dependencies while allowing
  independent test fixtures.
- `com.microsoft` is an ingress-only legacy compatibility domain (aside from
  `com.microsoft::EPContext` as the ONNX Runtime precompiled-context
  interchange container). Importers (`onnx-torch-importer`, `nxrt-mobius`)
  and device-independent optimizers must not emit `com.microsoft` nodes or add/extend
  `com.microsoft` schemas. Before EP handoff, `nxrt-optimizer` lowers
  eligible `com.microsoft` operators to standard `ai.onnx` (opset 17–29) or
  `pkg.torch.aten` equivalents; EPs match and fuse standard ONNX subgraphs in
  their own claim/compile passes (via `nxrt-ir::pattern` /
  `RecognitionRule` into standard fused ops or `pkg.nxrt._private` kernels) to
  preserve performance without relying on `com.microsoft` inputs. Existing
  EP-side `com.microsoft` kernels (`MatMulNBits`, `GroupQueryAttention`,
  `PagedAttention`, `QMoE`, `SkipLayerNormalization`, etc.) remain only until
  equivalent standard-ONNX lowering and EP fusion achieve verified parity with
  no performance regression (see
  [`MICROSOFT_DOMAIN_LOWERING.md`](MICROSOFT_DOMAIN_LOWERING.md)).
- A wire ABI owns layouts, version negotiation and wire errors. Rust adapters
  implement conversion to provider traits; an ABI consumer need not compile the
  adapter. Existing supported external ABI contracts remain distinct from our
  freely changing prerelease Rust APIs.
- One Python generation implementation owns argument resolution and engine
  thread affinity. `nxrt-python` is a product surface and calls the engine;
  general runtime crates must not depend on that binding. The CLI/server wheel
  remains a separate deployment artifact.
- Resource limits remain coarse admission/allocation controls. Moving contracts
  never adds accounting for ordinary wrappers, elements or kernel calls.
- `nxrt-serving` hosts engine owners and exposes the same scheduling, session
  placement, model lifecycle, catalog and request preparation APIs to all
  transports. `nxrt-server` maps HTTP, SSE and WebSocket requests, authentication,
  connection lifetimes and wire errors to these APIs. The serving library must
  not depend on the HTTP service, CLI, Python bindings or Rust facade.
- Shared media codecs belong to `nxrt-preprocess`. Device-limit transactions
  and pool lifetimes belong to the engine's memory authority.
- Metadata owns tool envelope syntax and grammar source. Engine links each
  standalone argument document and compiles the grammar. Serving resolves
  tool selection and output constraints before submitting a turn.

## Retained boundaries

| Crates / family | Reason to retain |
| --- | --- |
| IR, Loader, Shape inference, Optimizer, Quantization | Representation, file loading, inference and rewriting have distinct consumers and dependencies. |
| `onnx-std`, `onnx-std-python`, `onnx-model-package` | Model tooling, Python serialization and package resolution are independent entry points. |
| Session and Eager | Graph execution and explicit single-operation dispatch have different APIs. |
| Cost model and Session | `nxrt-cost-model` describes measured rates and calibration. Native Session can feed a caller-supplied cost model into its explicit placement planner; ordinary provider ordering does not require calibration. |
| CPU and CUDA EPs | Hardware/build boundaries; portable CPU execution remains independent of CUDA. |
| EP API, ORT plugin adapter, CPU/CUDA plugin exports, native plugin ABI/adapters | Capability contracts and independently loadable deployment artifacts serve different consumers. |
| Memory planner, memory API, governor, virtual memory, CUDA memory, memory ABI/host | Activation layout, mechanisms, policy, backing implementations and dynamic ABI are separate concerns. Do not merge them into a universal resource context. |
| Metadata, Preprocess, Mobius | Canonical workflow semantics, request preprocessing and graph construction have distinct responsibilities. |
| KV and Scheduler | Storage/ownership and admission/preemption policy remain separately usable. |
| ComfyUI importer | Offline conversion of external workflows to canonical native metadata. |
| Engine, Serving, Server, CLI, Router, Rust facade | Execution orchestration and deployment interfaces. Do not split Engine/Server by line count or route directory alone. Router is a standalone service. |
| C/Python bindings and DLPack | Foreign ownership, ABI and packaging boundaries. |
| Runtime configuration and CUDA version guard | Shared cold runtime policy and build-time feature diagnostics. Manual benchmark configuration belongs to its harness instead. |
| Tracer, Hostmon, Protocol trace, Bench, xtask | Runtime observability, contention diagnosis, independent protocol replay, measurements and repository automation. |
| Test plugins, ORT testkit, Einsum and PagedAttention conformance | Independent oracles and real dynamic-library boundaries; do not fold their oracle code into the implementation under test. |
| Maintained Regex, Tokenizer, MiniJinja, llguidance and Symphonia packages | Actual custom behavior/contracts plus upstream provenance and corresponding-source packaging. Replacing a fork requires accounting for all local changes first. |

The retained `regex-automata` fork includes retained-allocation visitors for NFA
and capture storage, beyond formatting/lint differences. The Fancy Regex fork
uses explicit bounded execution/cancellation; tokenizer, template, grammar and
audio readers also contain substantive local behavior. Their separate upstream
type identities and packaged source evidence must remain inspectable.

## Components not wired into the normal product path

- `nxrt-cpuinfo` is a standalone native-library wrapper with no inbound
  workspace dependency. CPU kernels currently use their own lightweight ISA or
  topology detection. Keeping the library does not mean it controls dispatch;
  adding it to the CPU EP would add CMake/bindgen/submodule build requirements.
- `nxrt-comm` provides a communicator abstraction, in-process oracle and
  ordering/ownership conformance. This is not evidence that distributed model
  execution is integrated.
- Native EP and memory plugin host crates provide independently tested dynamic
  loaders; absence of an inbound workspace edge is not evidence of deployment
  integration into the default CLI/Engine.

These components need explicit integration work before product claims. Their
independent tests and intended library/protocol entry points justify retention;
there is no reason to merge them into a hot path solely to create a dependency.

## Non-workspace manifests

Fuzz targets, compile-test fixtures, immutable upstream archives and dated
benchmark source snapshots (including historical standalone microbenchmarks
removed from the repository root, such as the former `bench-seqmajor` and
`bench-tokenmajor` experiments) are not additional production components.
Preserve reproducibility and original evidence; do not count or modify archived
snapshots as live package consumers during a rename.

## Validation

Test behavior and ownership at the relevant boundaries, including Native
execution without the ORT runtime, explicit reference tests, callback failure,
thread affinity, source lifetime, cancellation and retry. A zero-test filter is
not validation. Compilation on a host without CUDA hardware is not GPU
execution evidence. Source reorganization alone establishes no latency gain or
zero-overhead guarantee.

## Workspace inventory

Shared model-I/O and native exporter contracts have explicit owners. The
GenAI-config importer and duplicate Python distribution have been removed.
Manifest descriptions below identify responsibilities, not a guarantee of full
operator, ABI or platform support. Integration limits above still apply.

| Crate | Responsibility |
| --- | --- |
| [`nxrt`](../../crates/nxrt/Cargo.toml) | Rust inference runtime for generative AI models on ONNX Runtime |
| [`nxrt-bench`](../../crates/nxrt-bench/Cargo.toml) | Criterion benchmark suite for nxrt |
| [`nxrt-genai-capi`](../../crates/nxrt-genai-capi/Cargo.toml) | C ABI for nxrt: load a model, generate, and plug in a foreign (C) sampler |
| [`nxrt-cli`](../../crates/nxrt-cli/Cargo.toml) | Unified nxrt command-line interface (serve, generate, show, list) |
| [`nxrt-comfyui-config`](../../crates/nxrt-comfyui-config/Cargo.toml) | One-way importer that lowers a ComfyUI API-format workflow JSON into canonical nxrt workflow inference metadata |
| [`nxrt-cuda-version-guard`](../../crates/nxrt-cuda-version-guard/Cargo.toml) | Build-time CUDA binding version guard and shared library discovery tables for onnx-runtime/nxrt crates |
| [`nxrt-engine`](../../crates/nxrt-engine/Cargo.toml) | Text generation engine combining ONNX Runtime, scheduling, and KV caching |
| [`nxrt-fancy-regex`](../../crates/nxrt-fancy-regex/Cargo.toml) | Maintained Fancy Regex matcher with local fuel, scratch limits and cancellation for contextual tokenizer decoding |
| [`nxrt-kv`](../../crates/nxrt-kv/Cargo.toml) | Paged KV cache manager with tiered storage and prefix sharing |
| [`nxrt-llguidance`](../../vendor/llguidance/Cargo.toml) | Audited llguidance compiler with nxrt schema correctness fixes |
| [`nxrt-metadata`](../../crates/nxrt-metadata/Cargo.toml) | Metadata parsing and validation for generative ONNX models |
| [`nxrt-minijinja`](../../crates/nxrt-minijinja/Cargo.toml) | a powerful template engine for Rust with minimal dependencies |
| [`nxrt-minijinja-contrib`](../../crates/nxrt-minijinja-contrib/Cargo.toml) | Extra utilities for MiniJinja |
| [`nxrt-mobius`](../../crates/nxrt-mobius/Cargo.toml) | Typed model graph construction and input frontends for Native GenAI inference |
| [`nxrt-model-io`](../../crates/nxrt-model-io/Cargo.toml) | Backend-neutral model text and workflow I/O contracts |
| [`nxrt-ort`](../../crates/nxrt-ort/Cargo.toml) | Safe Rust APIs for generative model inference with ONNX Runtime |
| [`nxrt-ort-sys`](../../crates/nxrt-ort-sys/Cargo.toml) | Raw FFI bindings to the ONNX Runtime C API |
| [`nxrt-preprocess`](../../crates/nxrt-preprocess/Cargo.toml) | Native image and audio preprocessing for ONNX generative AI models |
| [`nxrt-regex-automata`](../../crates/nxrt-regex-automata/Cargo.toml) | Automata construction and matching using regular expressions. |
| [`nxrt-router`](../../crates/nxrt-router/Cargo.toml) | Lightweight, session-aware router for nxrt inference clusters |
| [`nxrt-runtime-config`](../../crates/nxrt-runtime-config/Cargo.toml) | Typed, process-wide runtime environment configuration for nxrt |
| [`nxrt-scheduler`](../../crates/nxrt-scheduler/Cargo.toml) | Continuous batching and preemption scheduler for LLM inference |
| [`nxrt-server`](../../crates/nxrt-server/Cargo.toml) | OpenAI-compatible HTTP server for nxrt |
| [`nxrt-serving`](../../crates/nxrt-serving/Cargo.toml) | Transport-independent model hosting, scheduling and generation for nxrt |
| [`nxrt-symphonia-isomp4`](../../crates/nxrt-symphonia-isomp4/Cargo.toml) | Maintained Symphonia ISO MP4 reader with bounded sample-exact Opus presentation |
| [`nxrt-symphonia-mkv`](../../crates/nxrt-symphonia-mkv/Cargo.toml) | Maintained Symphonia Matroska reader with explicit bounded Opus presentation |
| [`nxrt-symphonia-ogg`](../../crates/nxrt-symphonia-ogg/Cargo.toml) | Maintained Symphonia Ogg reader with exact Opus packet and initial granule clocks |
| [`nxrt-toktrie-hf-tokenizers`](../../crates/nxrt-toktrie-hf-tokenizers/Cargo.toml) | HuggingFace tokenizers library support for toktrie and llguidance |
| [`onnx-model-package`](../../crates/onnx-model-package/Cargo.toml) | Pure-Rust parsing, selection, resolution, and validation for ORT model-package directories |
| [`nxrt-capi`](../../crates/nxrt-capi/Cargo.toml) | C ABI for the ORT 2.0 runtime: a libonnxruntime.so drop-in surface (skeleton) |
| [`nxrt-comm`](../../crates/nxrt-comm/Cargo.toml) | Runtime communicator, in-process collective oracle, ordering sequencer, and buffer leases |
| [`nxrt-cost-model`](../../crates/nxrt-cost-model/Cargo.toml) | Placement cost model for the ORT 2.0 runtime (docs/architecture/ORT2.md §6): machine-specific device/transfer rate profiles that combine with EP-reported kernel structure to estimate cost. Calibrated from hardware probes, serializable for offline planning. |
| [`nxrt-cpuinfo`](../../crates/nxrt-cpuinfo/Cargo.toml) | CPU hardware detection via pytorch/cpuinfo FFI bindings |
| [`nxrt-cuda-memory`](../../crates/nxrt-cuda-memory/Cargo.toml) | CUDA device memory for the ORT 2.0 runtime: allocators, virtual memory, and governor accounting, separate from operator implementations |
| [`nxrt-dlpack`](../../crates/nxrt-dlpack/Cargo.toml) | DLPack v1.0 C-ABI structs and a memory-owning DLManagedTensor exporter |
| [`nxrt-eager`](../../crates/nxrt-eager/Cargo.toml) | Eager (single-op) execution engine for the ORT 2.0 runtime: dispatch individual ONNX ops to EP kernels without building a graph (docs/execution/EAGER.md) |
| [`nxrt-einsum-conformance`](../../crates/nxrt-einsum-conformance/Cargo.toml) | Independent deterministic ONNX Einsum conformance corpus and oracle |
| [`nxrt-ep-api`](../../crates/nxrt-ep-api/Cargo.toml) | Execution Provider API for the ORT 2.0 runtime: ExecutionProvider and Kernel traits, OpRegistry, and the ORT graph ABI bridge |
| [`nxrt-ep-cpu`](../../crates/nxrt-ep-cpu/Cargo.toml) | CPU execution provider for the ORT 2.0 runtime |
| [`nxrt-ep-cpu-plugin`](../../crates/nxrt-ep-cpu-plugin/Cargo.toml) | CPU execution provider exported as an ORT plugin-EP cdylib |
| [`nxrt-ep-cuda`](../../crates/nxrt-ep-cuda/Cargo.toml) | CUDA execution provider for the ONNX runtime using dynamically loaded NVIDIA libraries and NVRTC kernels |
| [`nxrt-ep-cuda-plugin`](../../crates/nxrt-ep-cuda-plugin/Cargo.toml) | CUDA execution provider exported as an ORT plugin-EP cdylib |
| [`nxrt-ep-ops`](../../crates/nxrt-ep-ops/Cargo.toml) | Shared private-operator contracts and portable implementations, including the host fallback for CUDA `CompressedSparseAttention` |
| [`nxrt-ep-plugin`](../../crates/nxrt-ep-plugin/Cargo.toml) | Outbound adapter: projects any nxrt ExecutionProvider through the ORT plugin-EP C ABI so upstream ORT can load it as a real EP |
| [`nxrt-executor`](../../crates/nxrt-executor/Cargo.toml) | Selected-provider graph build, live buffer and kernel ownership, dispatch, and control flow. Used by Session and by the CPU and Drift factories' native graph compiler |
| [`nxrt-ep-shared-mock-plugin`](../../crates/nxrt-ep-shared-mock-plugin/Cargo.toml) | Test-only CPU-backed shared-EP plugin cdylib used for real-ORT conformance of the shared-EP ownership path |
| [`nxrt-hostmon`](../../crates/nxrt-hostmon/Cargo.toml) | Foreign-CPU contention on a process's confined core set, for trustworthy benchmarks |
| [`nxrt-ir`](../../crates/nxrt-ir/Cargo.toml) | Graph IR for the ORT 2.0 runtime: types, symbolic shapes, strided layouts, device placement, and a mutable graph model |
| [`nxrt-loader`](../../crates/nxrt-loader/Cargo.toml) | ONNX protobuf loader for the ORT 2.0 runtime: model parsing, weight mmap, and shape inference into nxrt-ir |
| [`nxrt-memory`](../../crates/nxrt-memory/Cargo.toml) | Liveness-based activation memory planning for the ORT 2.0 runtime: a pure, deterministic buffer-sharing planner over nxrt-ir that computes the minimal activation arena (peak_bytes) an executor must allocate |
| [`nxrt-memory-abi`](../../crates/nxrt-memory-abi/Cargo.toml) | Stable versioned C ABI for dynamic-plugin memory mechanisms (allocator, virtual backing, shared mapping) |
| [`nxrt-memory-api`](../../crates/nxrt-memory-api/Cargo.toml) | Low-dependency memory mechanism contracts shared by allocators, governors, and execution providers |
| [`nxrt-memory-governor`](../../crates/nxrt-memory-governor/Cargo.toml) | Tiered memory governance contract: one authority owns the VRAM/RAM/disk budgets and every component that holds bytes leases them, so placement, eviction and offloading can be decided in one place |
| [`nxrt-memory-host`](../../crates/nxrt-memory-host/Cargo.toml) | Dynamic loader and Rust-trait adapter for nxmem memory plugins |
| [`nxrt-memory-testplugin`](../../crates/nxrt-memory-testplugin/Cargo.toml) | Out-of-tree-style nxmem memory plugin used to exercise the ABI |
| [`nxrt-operator-selection`](../../crates/nxrt-operator-selection/Cargo.toml) | Shared native execution-provider operator selection catalog |
| [`nxrt-optimizer`](../../crates/nxrt-optimizer/Cargo.toml) | Device-independent graph→graph optimization passes for the ORT 2.0 runtime: dead-node elimination, bounded constant folding, and op fusion over nxrt-ir |
| [`nxrt-ort-testkit`](../../crates/nxrt-ort-testkit/Cargo.toml) | Shared test-only helpers for discovering a real ONNX Runtime and plugin cdylibs. Not published; not part of the shipped runtime. |
| [`nxrt-paged-attention-conformance`](../../crates/nxrt-paged-attention-conformance/Cargo.toml) | Typed schema validator and CPU reference oracle for com.microsoft::PagedAttention v1 (ORT 1.29.0) |
| [`nxrt-protocol-trace`](../../crates/nxrt-protocol-trace/Cargo.toml) | Shared protocol-conformance trace envelope and independent replay-checker harness |
| [`nxrt-python`](../../crates/nxrt-python/Cargo.toml) | Python (PyO3/abi3) binding for nxrt inference, eager ops, and generation |
| [`nxrt-quantization`](../../crates/nxrt-quantization/Cargo.toml) | Shared audited quantization tables and scalar codecs for ONNX Runtime |
| [`nxrt-session`](../../crates/nxrt-session/Cargo.toml) | Native session construction, execution placement, selected graph dispatch and executor orchestration |
| [`nxrt-shape-inference`](../../crates/nxrt-shape-inference/Cargo.toml) | Symbolic shape inference for the ORT 2.0 runtime: an extensible, opset-aware per-op registry with symbolic dimension arithmetic and shape-data propagation over nxrt-ir graphs |
| [`nxrt-tensor`](../../crates/nxrt-tensor/Cargo.toml) | Canonical owned tensors, device bindings, sequences, and Host allocation and completion lifetimes |
| [`nxrt-tracer`](../../crates/nxrt-tracer/Cargo.toml) | Unified, pure-Rust tracing for the ORT 2.0 runtime: a TraceCollector fan-out architecture (Noop/Memory/File/Composite) exporting Chrome Trace JSON, JSONL, and Perfetto protobuf for Perfetto / chrome://tracing |
| [`nxrt-virtual-memory`](../../crates/nxrt-virtual-memory/Cargo.toml) | Virtually contiguous, physically scattered memory: reserve one address range and map separately-allocated blocks into it, so an operator that requires a flat buffer can read paged storage without a copy |
| [`onnx-std`](../../crates/onnx-std/Cargo.toml) | Pure-Rust ONNX standard library: model I/O, textual format, and an extensible validator, built on the shared nxrt-ir IR (see docs/architecture/ONNX_RS.md) |
| [`onnx-std-python`](../../crates/onnx-std-python/Cargo.toml) | Python (PyO3/abi3) bindings for onnx-std model serialization |
| [`xtask`](../../xtask/Cargo.toml) | Repository automation and provenance tools |
