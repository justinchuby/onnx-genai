# nxrt ABI — Superseded by `EP_PLUGIN_ABI.md`

> **Status: Superseded.** The experimental standalone non-ORT EP plugin crates
> (`onnx-runtime-ep-nxrt-{abi,export,host,testplugin}`) have been retired.
>
> The authoritative EP plugin wire contract is now the **standard ONNX Runtime
> Plugin EP C ABI** (`CreateEpFactories` / `ReleaseEpFactory`) extended by the
> single versioned discovery symbol `nxrt_ep_query_extensions_v1`:
>
> - Architecture & invariants: [`docs/architecture/EP_PLUGIN_ABI.md`](EP_PLUGIN_ABI.md)
> - C header: [`crates/onnx-runtime-ep-api/include/nxrt_ep_extensions.h`](../../crates/onnx-runtime-ep-api/include/nxrt_ep_extensions.h)
> - Rust contract: `onnx_runtime_ep_api::abi::extensions` (`NxrtEpExtensionsV1`, `CAP_*`, fail-closed negotiation, panic containment, and unload-readiness queries)
> - External memory mechanism ABI (orthogonal to EP execution): `crates/onnx-runtime-memory-abi`, `crates/onnx-runtime-memory-host`
