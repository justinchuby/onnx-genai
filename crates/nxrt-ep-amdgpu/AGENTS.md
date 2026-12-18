# nxrt-ep-amdgpu

Follow the repository [`RULES.md`](../../RULES.md).

## Owns
- Linux AMD GPU provider admission, opset-29 ONNX lowering and fusion in EP claim/compile, and validation of recognized portable model functions. Use the shared IR and optimizer for structural rewrites.
- Native HIP/HIPRTC kernel modules and MIGraphX GPU compilation. Keep operator semantics in the kernel modules and HIP memory, stream, launch, and device-specific capture primitives in the backend.
- Direct bindings for compatible device buffers. Keep transfers explicit when layouts, residency, or ownership require them.

## Does not own
- Dynamic factory/ABI registration, generic graph replay lifecycle, CPU fallback, DirectML, model/container import, session orchestration, or serving policies.

## Dependency boundary
- Depends downward on `nxrt-ep-api` and `nxrt-ir`; reusable rewrite machinery belongs in the shared IR/optimizer, and generic replay ownership and transport belong in the shared EP ABI/adapter. No production dependencies on peer EPs, `nxrt-session`, `nxrt-engine`, or application crates.
