# nxrt-ep-amdgpu

Follow the repository [`RULES.md`](../../RULES.md).

## Owns
- The native Linux AMD GPU EP: provider admission, HIP/HIPRTC kernel modules, HIP device memory/stream ownership, and MIGraphX compilation of admitted ONNX operators.
- Direct bindings for compatible device buffers. Keep transfers explicit when layouts, residency, or ownership require them.
- The EP may select graph regions and rewrite, fuse, lower, or compile them in its claim/compile path rather than interpret them op by op. Reuse shared IR/optimizer mechanisms for common patterns; keep provider-specific optimizations out of the generic runtime.
- Where applicable, the EP chooses physical KV layout and storage and schedules updates internally. Preserve observable ONNX semantics and declared state, device, and ABI contracts: physical capacity must not change logical KV extents or token visibility under masking.

## Device graph replay
- Where the EP and runtime support HIP Graph capture, aim to enable replay by default for eligible steady-state workloads. Warm up kernels and allocate buffers before capture. Require stable shapes and addresses, retain captured resources until graph retirement and in-flight work complete, and keep an eager path for workloads that cannot safely replay or amortize capture.
- Multi-model and multi-component workloads can replay each model or stable stage independently. Keep graph ownership and bindings isolated per session, preserve stream dependencies between stages, and invalidate graphs before replacing or evicting their backing. Combine stages in one graph only when the full boundary and execution order remain stable.
- Before enabling a workload by default, verify output parity, actual replay, and a steady-state benefit on the supported AMD hardware and ROCm stack. For shared-device workloads, also check interleaved model runs and continuation after graph invalidation or model eviction.

## Does not own
- Dynamic factory/ABI registration, CPU fallback, DirectML, model/container import, session orchestration, or serving policies.

## Dependency boundary
- Depends downward on `nxrt-ep-api` and `nxrt-ir`. No production dependencies on peer EPs, `nxrt-session`, `nxrt-engine`, or application crates.
