# nxrt-ep-amdgpu

Follow the repository [`RULES.md`](../../RULES.md).

## Owns
- The native Linux AMD GPU EP: provider admission, HIP/HIPRTC kernel modules, HIP device memory/stream ownership, and MIGraphX compilation of admitted ONNX operators.
- Direct bindings for compatible device buffers. Keep transfers explicit when layouts, residency, or ownership require them.

## Does not own
- Dynamic factory/ABI registration, CPU fallback, DirectML, model/container import, session orchestration, or serving policies.

## Dependency boundary
- Depends downward on `nxrt-ep-api` and `nxrt-ir`. No production dependencies on peer EPs, `nxrt-session`, `nxrt-engine`, or application crates.
