# nxrt-ep-amdgpu

Follow the repository [`RULES.md`](../../RULES.md).

## Owns
- The native Linux AMD GPU EP: HIP device memory/stream ownership and MIGraphX compilation of admitted ONNX operators.
- The EP may select graph regions and rewrite, fuse, lower, or compile them in its claim/compile path rather than interpret them op by op. Reuse shared IR/optimizer mechanisms for common patterns; keep provider-specific optimizations out of the generic runtime.
- Where applicable, the EP chooses physical KV layout and storage and schedules updates internally. Preserve observable ONNX semantics and declared state, device, and ABI contracts: physical capacity must not change logical KV extents or token visibility under masking.

## Does not own
- CPU fallback, DirectML, file/container parsing, session orchestration, or GenAI policies.

## Dependency boundary
- Concrete backend depending downward on `nxrt-ep-api` and `nxrt-ir`. No production dependencies on `nxrt-session`, peer EPs, or application crates.
