# Crate boundaries

The workspace separates contracts, implementations, deployment artifacts and
independent test oracles. A crate's lack of inbound Cargo dependencies does not
establish that it is unused: binaries, Python extensions, C/plugin exports,
standalone libraries and protocol-conformance campaigns are entry points too.

This document records the decisions from the December 2026 crate audit tracked
in [#3102](https://github.com/justinchuby/onnx-genai/issues/3102).

## Ownership rules

- Native and reference execution share one owner for tokenizer, template, model
  interface and Host tensor semantics. ORT-specific sessions, handles and foreign
  views belong to the ORT adapter; shared contracts must not require loading ORT.
- Model construction and import frontends consume canonical graph interface
  facts. An external format importer does not own the universal model schema.
- EP contracts describe inputs, supported graph regions, resource ownership and
  completion. They do not own ONNX parsing or graph optimization algorithms.
  Compile requests retain the complete original graph for control-flow matching.
- `com.microsoft` is an ingress-only legacy compatibility domain (aside from
  `com.microsoft::EPContext` as the ONNX Runtime precompiled-context
  interchange container). Importers (`onnx-torch-importer`, `onnx-genai-mobius`)
  and device-independent optimizers must not emit `com.microsoft` nodes or add/extend
  `com.microsoft` schemas. Before EP handoff, `onnx-runtime-optimizer` lowers
  eligible `com.microsoft` operators to standard `ai.onnx` (opset 17–29) or
  `pkg.torch.aten` equivalents; EPs match and fuse standard ONNX subgraphs in
  their own claim/compile passes (via `onnx-runtime-ir::pattern` /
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
  thread affinity. The CLI/server wheel remains a separate deployment artifact.
- Resource limits remain coarse admission/allocation controls. Moving contracts
  never adds accounting for ordinary wrappers, elements or kernel calls.

## Retained boundaries

| Crates / family | Reason to retain |
| --- | --- |
| IR, Loader, Shape inference, Optimizer, Quantization | Representation, file loading, inference and rewriting have distinct consumers and dependencies. |
| `onnx-std`, `onnx-std-python`, `onnx-model-package` | Model tooling, Python serialization and package resolution are independent entry points. |
| Session and Eager | Graph execution and explicit single-operation dispatch have different APIs. |
| CPU and CUDA EPs | Hardware/build boundaries; portable CPU execution remains independent of CUDA. |
| EP API, ORT plugin adapter, CPU/CUDA plugin exports, native plugin ABI/adapters | Capability contracts and independently loadable deployment artifacts serve different consumers. |
| Memory planner, memory API, governor, virtual memory, CUDA memory, memory ABI/host | Activation layout, mechanisms, policy, backing implementations and dynamic ABI are separate concerns. Do not merge them into a universal resource context. |
| Metadata, Preprocess, Mobius | Canonical workflow semantics, request preprocessing and graph construction have distinct responsibilities. |
| KV and Scheduler | Storage/ownership and admission/preemption policy remain separately usable. |
| ComfyUI importer | Offline conversion of external workflows to canonical native metadata. |
| Engine, Server, CLI, Router, Rust facade | Execution orchestration and deployment interfaces. Do not split Engine/Server by line count or route directory alone. Router is a standalone service. |
| C/Python bindings and DLPack | Foreign ownership, ABI and packaging boundaries. |
| `cache-fs` | Small deliberate platform/unsafe durability boundary used by a server that forbids unsafe code. |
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

- `onnx-runtime-cpuinfo` is a standalone native-library wrapper with no inbound
  workspace dependency. CPU kernels currently use their own lightweight ISA or
  topology detection. Keeping the library does not mean it controls dispatch;
  adding it to the CPU EP would add CMake/bindgen/submodule build requirements.
- `onnx-runtime-cost-model` implements explicit measured-rate models, calibration
  and serialization, but is not currently consumed by Session/EP placement.
- `onnx-runtime-comm` provides a communicator abstraction, in-process oracle and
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

The workspace has 72 members after removal of the GenAI-config importer.
Shared model-I/O and native exporter contracts have explicit owners, and the
duplicate Python distribution is removed.
Manifest descriptions below identify responsibilities, not a guarantee of full
operator, ABI or platform support. Integration limits above still apply.

| Crate | Responsibility |
| --- | --- |
| [`onnx-genai`](../../crates/onnx-genai/Cargo.toml) | Rust inference runtime for generative AI models on ONNX Runtime |
| [`onnx-genai-bench`](../../crates/onnx-genai-bench/Cargo.toml) | Criterion benchmark suite for onnx-genai |
| [`onnx-genai-capi`](../../crates/onnx-genai-capi/Cargo.toml) | C ABI for onnx-genai: load a model, generate, and plug in a foreign (C) sampler |
| [`onnx-genai-cli`](../../crates/onnx-genai-cli/Cargo.toml) | Unified onnx-genai command-line interface (serve, generate, show, list) |
| [`onnx-genai-comfyui-config`](../../crates/onnx-genai-comfyui-config/Cargo.toml) | One-way importer that lowers a ComfyUI API-format workflow JSON into canonical onnx-genai workflow inference metadata |
| [`onnx-runtime-cuda-version-guard`](../../crates/onnx-runtime-cuda-version-guard/Cargo.toml) | Build-time CUDA binding version guard and shared library discovery tables for onnx-runtime/onnx-genai crates |
| [`onnx-genai-engine`](../../crates/onnx-genai-engine/Cargo.toml) | Text generation engine combining ONNX Runtime, scheduling, and KV caching |
| [`onnx-genai-fancy-regex`](../../crates/onnx-genai-fancy-regex/Cargo.toml) | Maintained Fancy Regex matcher with local fuel, scratch limits and cancellation for contextual tokenizer decoding |
| [`onnx-genai-kv`](../../crates/onnx-genai-kv/Cargo.toml) | Paged KV cache manager with tiered storage and prefix sharing |
| [`onnx-genai-llguidance`](../../vendor/llguidance/Cargo.toml) | Audited llguidance compiler with nxrt schema correctness fixes |
| [`onnx-genai-metadata`](../../crates/onnx-genai-metadata/Cargo.toml) | Metadata parsing and validation for generative ONNX models |
| [`onnx-genai-minijinja`](../../crates/onnx-genai-minijinja/Cargo.toml) | a powerful template engine for Rust with minimal dependencies |
| [`onnx-genai-minijinja-contrib`](../../crates/onnx-genai-minijinja-contrib/Cargo.toml) | Extra utilities for MiniJinja |
| [`onnx-genai-mobius`](../../crates/onnx-genai-mobius/Cargo.toml) | Typed model graph construction and input frontends for Native GenAI inference |
| [`onnx-genai-model-io`](../../crates/onnx-genai-model-io/Cargo.toml) | Backend-neutral model text and workflow I/O contracts |
| [`onnx-genai-ort`](../../crates/onnx-genai-ort/Cargo.toml) | Safe Rust APIs for generative model inference with ONNX Runtime |
| [`onnx-runtime-ort-sys`](../../crates/onnx-runtime-ort-sys/Cargo.toml) | Raw FFI bindings to the ONNX Runtime C API |
| [`onnx-genai-preprocess`](../../crates/onnx-genai-preprocess/Cargo.toml) | Native image and audio preprocessing for ONNX generative AI models |
| [`onnx-genai-regex-automata`](../../crates/onnx-genai-regex-automata/Cargo.toml) | Automata construction and matching using regular expressions. |
| [`onnx-genai-router`](../../crates/onnx-genai-router/Cargo.toml) | Lightweight, session-aware router for onnx-genai inference clusters |
| [`onnx-genai-runtime-config`](../../crates/onnx-genai-runtime-config/Cargo.toml) | Typed, process-wide runtime environment configuration for onnx-genai |
| [`onnx-genai-scheduler`](../../crates/onnx-genai-scheduler/Cargo.toml) | Continuous batching and preemption scheduler for LLM inference |
| [`onnx-genai-server`](../../crates/onnx-genai-server/Cargo.toml) | OpenAI-compatible HTTP server for onnx-genai |
| [`onnx-genai-symphonia-isomp4`](../../crates/onnx-genai-symphonia-isomp4/Cargo.toml) | Maintained Symphonia ISO MP4 reader with bounded sample-exact Opus presentation |
| [`onnx-genai-symphonia-mkv`](../../crates/onnx-genai-symphonia-mkv/Cargo.toml) | Maintained Symphonia Matroska reader with explicit bounded Opus presentation |
| [`onnx-genai-symphonia-ogg`](../../crates/onnx-genai-symphonia-ogg/Cargo.toml) | Maintained Symphonia Ogg reader with exact Opus packet and initial granule clocks |
| [`onnx-genai-tokenizers`](../../crates/onnx-genai-tokenizers/Cargo.toml) | Provides an implementation of today's most used tokenizers, with a focus on performances and versatility. |
| [`onnx-genai-toktrie-hf-tokenizers`](../../crates/onnx-genai-toktrie-hf-tokenizers/Cargo.toml) | HuggingFace tokenizers library support for toktrie and llguidance |
| [`onnx-model-package`](../../crates/onnx-model-package/Cargo.toml) | Pure-Rust parsing, selection, resolution, and validation for ORT model-package directories |
| [`onnx-runtime-capi`](../../crates/onnx-runtime-capi/Cargo.toml) | C ABI for the ORT 2.0 runtime: a libonnxruntime.so drop-in surface (skeleton) |
| [`onnx-runtime-comm`](../../crates/onnx-runtime-comm/Cargo.toml) | Runtime communicator, in-process collective oracle, ordering sequencer, and buffer leases |
| [`onnx-runtime-cost-model`](../../crates/onnx-runtime-cost-model/Cargo.toml) | Placement cost model for the ORT 2.0 runtime (docs/architecture/ORT2.md §6): machine-specific device/transfer rate profiles that combine with EP-reported kernel structure to estimate cost. Calibrated from hardware probes, serializable for offline planning. |
| [`onnx-runtime-cpuinfo`](../../crates/onnx-runtime-cpuinfo/Cargo.toml) | CPU hardware detection via pytorch/cpuinfo FFI bindings |
| [`onnx-runtime-cuda-memory`](../../crates/onnx-runtime-cuda-memory/Cargo.toml) | CUDA device memory for the ORT 2.0 runtime: allocators, virtual memory, and governor accounting, separate from operator implementations |
| [`onnx-runtime-dlpack`](../../crates/onnx-runtime-dlpack/Cargo.toml) | DLPack v1.0 C-ABI structs and a memory-owning DLManagedTensor exporter |
| [`onnx-runtime-eager`](../../crates/onnx-runtime-eager/Cargo.toml) | Eager (single-op) execution engine for the ORT 2.0 runtime: dispatch individual ONNX ops to EP kernels without building a graph (docs/execution/EAGER.md) |
| [`onnx-runtime-einsum-conformance`](../../crates/onnx-runtime-einsum-conformance/Cargo.toml) | Independent deterministic ONNX Einsum conformance corpus and oracle |
| [`onnx-runtime-ep-api`](../../crates/onnx-runtime-ep-api/Cargo.toml) | Execution Provider API for the ORT 2.0 runtime: ExecutionProvider and Kernel traits, OpRegistry, and the ORT graph ABI bridge |
| [`onnx-runtime-ep-cpu`](../../crates/onnx-runtime-ep-cpu/Cargo.toml) | CPU execution provider for the ORT 2.0 runtime |
| [`onnx-runtime-ep-cpu-plugin`](../../crates/onnx-runtime-ep-cpu-plugin/Cargo.toml) | CPU execution provider exported as an ORT plugin-EP cdylib |
| [`onnx-runtime-ep-cuda`](../../crates/onnx-runtime-ep-cuda/Cargo.toml) | CUDA execution provider for the ONNX runtime using dynamically loaded NVIDIA libraries and NVRTC kernels |
| [`onnx-runtime-ep-cuda-plugin`](../../crates/onnx-runtime-ep-cuda-plugin/Cargo.toml) | CUDA execution provider exported as an ORT plugin-EP cdylib |
| [`onnx-runtime-ep-plugin`](../../crates/onnx-runtime-ep-plugin/Cargo.toml) | Outbound adapter: projects any nxrt ExecutionProvider through the ORT plugin-EP C ABI so upstream ORT can load it as a real EP |
| [`onnx-runtime-ep-shared-mock-plugin`](../../crates/onnx-runtime-ep-shared-mock-plugin/Cargo.toml) | Test-only CPU-backed shared-EP plugin cdylib used for real-ORT conformance of the shared-EP ownership path |
| [`onnx-runtime-hostmon`](../../crates/onnx-runtime-hostmon/Cargo.toml) | Foreign-CPU contention on a process's confined core set, for trustworthy benchmarks |
| [`onnx-runtime-ir`](../../crates/onnx-runtime-ir/Cargo.toml) | Graph IR for the ORT 2.0 runtime: types, symbolic shapes, strided layouts, device placement, and a mutable graph model |
| [`onnx-runtime-loader`](../../crates/onnx-runtime-loader/Cargo.toml) | ONNX protobuf loader for the ORT 2.0 runtime: model parsing, weight mmap, and shape inference into onnx-runtime-ir |
| [`onnx-runtime-memory`](../../crates/onnx-runtime-memory/Cargo.toml) | Liveness-based activation memory planning for the ORT 2.0 runtime: a pure, deterministic buffer-sharing planner over onnx-runtime-ir that computes the minimal activation arena (peak_bytes) an executor must allocate |
| [`onnx-runtime-memory-abi`](../../crates/onnx-runtime-memory-abi/Cargo.toml) | Stable versioned C ABI for dynamic-plugin memory mechanisms (allocator, virtual backing, shared mapping) |
| [`onnx-runtime-memory-api`](../../crates/onnx-runtime-memory-api/Cargo.toml) | Low-dependency memory mechanism contracts shared by allocators, governors, and execution providers |
| [`onnx-runtime-memory-governor`](../../crates/onnx-runtime-memory-governor/Cargo.toml) | Tiered memory governance contract: one authority owns the VRAM/RAM/disk budgets and every component that holds bytes leases them, so placement, eviction and offloading can be decided in one place |
| [`onnx-runtime-memory-host`](../../crates/onnx-runtime-memory-host/Cargo.toml) | Dynamic loader and Rust-trait adapter for nxmem memory plugins |
| [`onnx-runtime-memory-testplugin`](../../crates/onnx-runtime-memory-testplugin/Cargo.toml) | Out-of-tree-style nxmem memory plugin used to exercise the ABI |
| [`onnx-runtime-operator-selection`](../../crates/onnx-runtime-operator-selection/Cargo.toml) | Shared native execution-provider operator selection catalog |
| [`onnx-runtime-optimizer`](../../crates/onnx-runtime-optimizer/Cargo.toml) | Device-independent graph→graph optimization passes for the ORT 2.0 runtime: dead-node elimination, bounded constant folding, and op fusion over onnx-runtime-ir |
| [`onnx-runtime-ort-testkit`](../../crates/onnx-runtime-ort-testkit/Cargo.toml) | Shared test-only helpers for discovering a real ONNX Runtime and plugin cdylibs. Not published; not part of the shipped runtime. |
| [`onnx-runtime-paged-attention-conformance`](../../crates/onnx-runtime-paged-attention-conformance/Cargo.toml) | Typed schema validator and CPU reference oracle for com.microsoft::PagedAttention v1 (ORT 1.29.0) |
| [`onnx-runtime-protocol-trace`](../../crates/onnx-runtime-protocol-trace/Cargo.toml) | Shared protocol-conformance trace envelope and independent replay-checker harness |
| [`onnx-runtime-python`](../../crates/onnx-runtime-python/Cargo.toml) | Python (PyO3/abi3) binding for nxrt inference, eager ops, and generation |
| [`onnx-runtime-quantization`](../../crates/onnx-runtime-quantization/Cargo.toml) | Shared audited quantization tables and scalar codecs for ONNX Runtime |
| [`onnx-runtime-session`](../../crates/onnx-runtime-session/Cargo.toml) | Session and inference API for the ORT 2.0 runtime: intent-based SessionBuilder and sequential executor (skeleton) |
| [`onnx-runtime-shape-inference`](../../crates/onnx-runtime-shape-inference/Cargo.toml) | Symbolic shape inference for the ORT 2.0 runtime: an extensible, opset-aware per-op registry with symbolic dimension arithmetic and shape-data propagation over onnx-runtime-ir graphs |
| [`onnx-runtime-tracer`](../../crates/onnx-runtime-tracer/Cargo.toml) | Unified, pure-Rust tracing for the ORT 2.0 runtime: a TraceCollector fan-out architecture (Noop/Memory/File/Composite) exporting Chrome Trace JSON, JSONL, and Perfetto protobuf for Perfetto / chrome://tracing |
| [`onnx-runtime-virtual-memory`](../../crates/onnx-runtime-virtual-memory/Cargo.toml) | Virtually contiguous, physically scattered memory: reserve one address range and map separately-allocated blocks into it, so an operator that requires a flat buffer can read paged storage without a copy |
| [`onnx-std`](../../crates/onnx-std/Cargo.toml) | Pure-Rust ONNX standard library: model I/O, textual format, and an extensible validator, built on the shared onnx-runtime-ir IR (see docs/architecture/ONNX_RS.md) |
| [`onnx-std-python`](../../crates/onnx-std-python/Cargo.toml) | Python (PyO3/abi3) bindings for onnx-std model serialization |
| [`xtask`](../../xtask/Cargo.toml) | Repository automation and provenance tools |
