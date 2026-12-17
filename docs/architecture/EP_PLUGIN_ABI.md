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
2. **Explicit capability bitmask**: Every optional callback in the extension table has a dedicated `CAP_*` bit. Unknown bits outside `CAP_KNOWN_MASK` fail closed; advertised bits with NULL pointers fail closed; unadvertised slots are ignored.
3. **Panic containment & explicit ownership**: Every `extern "C"` entry catches panics before returning across FFI, and every owned handle has a paired release callback (plus optional `query_unload_readiness` for teardown gating).
4. **In-kernel resource envelopes**: Per-invocation host resource/arena bindings flow through the versioned `resources.rs` envelope inside `OrtKernelContext` (preserving raw pointer provenance under Miri Stacked Borrows).

Legacy plugins and C test fixtures that do not export `nxrt_ep_query_extensions_v1` fall back to individual legacy symbol probing; new plugins MUST export `nxrt_ep_query_extensions_v1`.

`CAP_DEVICE_ALIAS_V1` certifies exact device aliases for the actual compiled partition, not for an operator name. The writer must accept aliasing and no later operation may read the old input. The host checks exclusive ownership, registered allocator identity, and equal dense geometry before exposing the same allocation as a read-only input and writable output. An in-place step consumes its input owner and publishes the output only after completion; a failed step cannot restore the previous state.

`CAP_DEVICE_BACKING_V1` exposes partial device backing through the configured factory. The host and plugin validate each byte range against its live allocation before an atomic growth operation. New mappings keep the virtual address and existing bytes intact; callers must initialize the new bytes before reading them. Factories without on-demand backing or with a governor that cannot admit the requested mapped growth reject the operation rather than substituting eager memory or dropping the budget requirement.

Native Device invocations can consume a typed allocation from their own configured CUDA factory. An in-place step returns that same owner, not an ORT allocator wrapper around a borrowed pointer. Partial backing is permitted only when the caller can prove the actual kernel's read/write footprint is mapped and all previous work is ordered.

`CAP_DEVICE_COMPUTE_CAPTURE_V1` admits the actual warmed plan. The fixed invocation owns its state, I/O, and exact scratch sequence through graph retirement; ordinary calls to the same plan are refused while it is captured. Replay queues small input changes on the graph stream without allocating Device storage, checks the completion latch, and leaves outputs resident until an explicit readback or handoff. Stable in-place allocations may grow backing without rebinding. Failed completion never publishes an output or releases potentially live storage.

`StrictDevicePluginSpec::from_cuda_factory` attaches a Session (or an Engine trusted Device model) to an already configured CUDA factory. Compilation uses the pinned image and retains the registered device even if the file at its former path is replaced. The Session can prepare exactly the aliases admitted by the compiled partition; the Engine's named-turn path still requires rollback-safe replacement state.

The strict Device boundary includes only actual graph values. An omitted ONNX input or output slot remains absent inside the compiled partition; it does not add an invocation port or waive schema and kernel admission.

### Runtime Discovery for First-Party CUDA Plugin (`ONNX_GENAI_CUDA_EP_LIB`)

`nxrt-ep-api::abi::cuda_plugin::discover_cuda_plugin_library()` locates `libnxrt_ep_cuda_plugin.so` / `nxrt_ep_cuda_plugin.dll` in deterministic order:
1. `ONNX_GENAI_CUDA_EP_LIB` (explicit full path override; fails closed if missing).
2. Registered search roots (`set_cuda_plugin_search_paths`, e.g. installed Python wheel roots).
3. Sibling of `current_exe()` (covers `target/{debug,release}` and colocated binary distributions).

## 2. External Memory Mechanisms (`nxmem`)

External memory allocators (ordinary allocation, optional lazy virtual backing, optional shared physical prefix mapping) are orthogonal to EP graph execution and use the standalone dependency-free `nxmem` C ABI (`crates/nxrt-memory-abi`, `crates/nxrt-memory-host`).

## 3. Retired Parallel EP ABI

The earlier experimental parallel non-ORT EP ABI (`onnx-runtime-ep-nxrt-{abi,export,host,testplugin}`) is superseded by the ORT-extended contract above, which retains its version/size/capability-bit/fail-closed/unload-readiness invariants without maintaining a second incompatible EP wire protocol.
