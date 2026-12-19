# EP Plugin & External Memory ABI Architecture

This document defines the single authoritative plugin wire contract for `nxrt`.

## 1. Execution Provider Plugins: Standard ORT EP C ABI + Versioned nxrt Extensions

Every EP plugin `cdylib` speaks the **standard ONNX Runtime Plugin EP C ABI** as its base layer:

- Required base symbols: `CreateEpFactories` (and `ReleaseEpFactory` for factory teardown), returning standard `OrtEpFactory` / `OrtEp` / `OrtNodeComputeInfo` vtables.
- **Third-party compatibility**: Any standard ORT EP plugin loads into `nxrt` with zero nxrt-specific exports.
- **Upstream compatibility**: First-party plugins (`nxrt-ep-cpu-plugin`, `nxrt-ep-cuda-plugin`, `nxrt-ep-drift-plugin`) remain standard ORT EP plugins usable inside upstream ONNX Runtime.

### Single Extension Discovery Entry Point (`nxrt_ep_query_extensions_v1`)

Plugins that opt into nxrt-native capabilities export **one** additional C symbol alongside `CreateEpFactories`:

- C header: [`crates/nxrt-ep-api/include/nxrt_ep_extensions.h`](../../crates/nxrt-ep-api/include/nxrt_ep_extensions.h)
- Rust contract: `nxrt_ep_api::abi::extensions` (`NxrtEpExtensionsV1`, `QueryEpExtensionsV1`)

Design invariants (fail-closed):
1. **Size & version negotiation**: The host initializes `struct_size = sizeof(NxrtEpExtensionsV1)` and `version = 1`. Mismatched `version` or truncated `struct_size` fails load immediately.
2. **Explicit capability bitmask**: Every optional callback has a dedicated `CAP_*` bit (`configure`, `create_governed_factory`, `cuda_legacy_stream_fence`, `validate_external_device_range`, `retain_model_function`, `get_shared_tensor_allocator`, `query_unload_readiness`, `probe_device_available`, `query_offload_telemetry`, `device_argmax`, `query_device_graph_api`). Unknown bits outside `CAP_KNOWN_MASK` fail closed; advertised bits with NULL pointers fail closed; unadvertised slots are ignored.
3. **Panic containment & explicit ownership**: Every `extern "C"` entry catches panics before returning across FFI, and every owned handle has a paired release callback (plus optional `query_unload_readiness` for teardown gating).
4. **In-kernel resource envelopes**: Per-invocation host resource/arena bindings flow through the versioned `resources.rs` envelope inside `OrtKernelContext` (preserving raw pointer provenance under Miri Stacked Borrows).

Legacy plugins and C test fixtures that do not export `nxrt_ep_query_extensions_v1` fall back to individual legacy symbol probing; new plugins MUST export `nxrt_ep_query_extensions_v1`.

### Runtime Discovery for First-Party CUDA Plugin (`ONNX_GENAI_CUDA_EP_LIB`)

`nxrt-ep-api::abi::cuda_plugin::discover_cuda_plugin_library()` locates `libnxrt_ep_cuda_plugin.so` / `nxrt_ep_cuda_plugin.dll` in deterministic order:
1. `ONNX_GENAI_CUDA_EP_LIB` (explicit full path override; fails closed if missing).
2. Registered search roots (`set_cuda_plugin_search_paths`, e.g. installed Python wheel roots).
3. Sibling of `current_exe()` (covers `target/{debug,release}` and colocated binary distributions).

### Runtime discovery for the AMD GPU plugin

On Linux, build `nxrt-ep-amdgpu-plugin` and install
`libnxrt_ep_amdgpu_plugin.so` beside the application. Explicit `Rocm` device
selection in `SessionBuilder` opens this image through the standard dynamic
plugin loader. The factory binds the selected HIP ordinal and uses the same
HIP stream for the shared device allocator, copies, and MIGraphX execution.
ROCm must be installed under `/opt/rocm`; the runtime does not link the AMD
provider or ROCm libraries.

The initial AMD GPU plugin accepts contiguous, rank-2 FP32 `MatMul` at ONNX
opset 29 only. Older graphs can use the Session's standard opset conversion
policy; the plugin itself does not convert them. It uses the strict Device
profile: unsupported graphs fail to load instead of running on the CPU.
`Session::run` stages host
boundaries explicitly; compatible resident plugin invocations can feed a
device result directly into a later invocation.

For a complete strict Device claim, the Native host verifies that the node
membership and full source boundary match exactly, with no duplicates. The
Compile projection and invocation then use the model's declared port order,
not the order in which the claimed nodes encounter their inputs and outputs.
Referenced provider-owned initializers stay in the Compile projection, not in
the invocation input list. Unused initializers are not projected or uploaded.
The plugin still routes its internal kernel slots.

### Closed rewrites with strict Device initializers

A Native strict Device factory that already owns immutable initializers can
set `ExportedFactory::device_initializer_rewrites`. The adapter replays the
provider's deterministic `custom_passes().closed_replacements()` in
GetCapability and Compile on the original flat, complete partition. Providers
must prove the replacement's operator semantics and implement its plugin
kernel; the adapter checks region closure, the committed input/output
boundary, and executable routing.

A replacement that needs a nonserialized proof can attach it with
`Node::set_required_runtime_artifact` before returning the detached node. The
adapter rejects artifacts on source nodes, optional replacement artifacts, and
previously bound replacement artifacts. Only the validated target graph issues
the fresh proof, and a node carrying it must be claimed as an unscoped graph
kernel. The provider can check the live node with
`Graph::owns_required_runtime_artifact` and must verify the proof's
configuration and ordered bindings. ONNX encoding still rejects nodes with
required artifacts.

Only immutable, Host-held values in recognized shape operand slots (such as
`Unsqueeze` axes) are copied for matching, with a 512-byte limit per tensor.
Only those shape dependencies may be consumed by the rewrite without a runtime
operand. All Device weight binding still uses the original source initializers
and their provider's existing upload and release contract. Arbitrary graph
passes, new initializer backing, staged Device claims, and CPU fallback are not
part of this opt-in. The ORT and nxrt C ABIs do not change.

## 2. Shape Specialization & One-Model-For-All-EPs Rule

**Portable ONNX graphs and inference metadata remain symbolic and EP-agnostic; static-shape specialization is an EP compile-time responsibility, never a universal model constraint.**

- **Do not enforce static shapes across all EPs.** Dynamic EPs (CPU, CUDA, Metal, ROCm) rely on symbolic dimensions (`batch`, `sequence`, `past_seq`) for continuous batching, ragged `token_packed` multimodal inputs, and paged KV caches whose memory scales with active tokens rather than `max_context`.
- **Static-only EPs own specialization at compile time.** An EP targeting hardware that requires fixed shapes (for example NPUs, CoreML/ANE, or mobile DSPs) **MUST** handle symbolic portable graphs inside its own claim/compile path by:
  1. binding symbolic dimensions (`batch`, `sequence`, `past_seq`) to fixed compile-time shape buckets (e.g., `batch=1`, prefill chunk buckets such as `seq ∈ {64, 128}`, decode `seq=1`, fixed `max_context`);
  2. lowering symbolic attention and growing KV state contracts (`state_service` groups) into fixed-capacity static buffers / masked ring or indexed-scatter kernels without requiring a separate NPU-only source graph; and
  3. padding incoming dynamic inputs to the selected compiled bucket and respecting `ValidTokens` / `padding.valid_lengths` (or declining cleanly with an actionable diagnostic when a shape exceeds compiled bounds).
- **Dynamic EPs may still specialize internally.** Dynamic EPs (such as CUDA Graph capture) may freeze shapes or bucket internally at capture time, while continuing to accept the same symbolic graph and metadata without forcing static shapes onto the package.
- **Explicit static packages remain supported, not mandatory.** When a producer explicitly ships a fixed-capacity graph (`TensorDimension::Fixed` + `StateUpdate::IndexedScatter` + `PortRole::ValidTokens`), every EP honors its declared contract directly; no EP may reject symbolic packages merely because another EP prefers static shapes.

## 3. External Memory Mechanisms (`nxmem`)

External memory allocators (ordinary allocation, optional lazy virtual backing, optional shared physical prefix mapping) are orthogonal to EP graph execution and use the standalone dependency-free `nxmem` C ABI (`crates/nxrt-memory-abi`, `crates/nxrt-memory-host`).

## 4. Retired Parallel EP ABI

The earlier experimental parallel non-ORT EP ABI (`onnx-runtime-ep-nxrt-{abi,export,host,testplugin}`) is superseded by the ORT-extended contract above, which retains its version/size/capability-bit/fail-closed/unload-readiness invariants without maintaining a second incompatible EP wire protocol.
