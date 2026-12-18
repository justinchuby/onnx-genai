# nxrt-ep-cpu

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 7: Separation of Responsibility).

## Owns
- Native CPU Execution Provider: SIMD/parallel/portable host kernels, CPU capability dispatch, and CPU-specific claim/fusion passes.
- The EP may select graph regions and rewrite, fuse, lower, or compile them in its claim/compile path rather than interpret them op by op. Reuse shared IR/optimizer mechanisms for common patterns; keep provider-specific optimizations out of the generic runtime.
- Where applicable, the EP chooses physical KV layout and storage and schedules updates internally. Preserve observable ONNX semantics and declared state, device, and ABI contracts: physical capacity must not change logical KV extents or token visibility under masking.

## Does not own
- GPU/NPU backend code, session orchestration, model/container file parsing, or GenAI policies.
- Hosting shared contracts that other EPs must import (move shared validation, codecs and portable references down into `ep-api`, `ep-ops`, or `quantization`).
- Shared scalar compute domains and dense broadcast strides; import `ComputeDomain` and `broadcast_effective_strides` from `nxrt_ep_ops::arithmetic`.

## Dependency boundary
- Concrete EP; depends downward on `ep-api`, `ep-ops`, `ir`, `optimizer`, `quantization`, `memory-api`, and `memory-governor`. Must not depend on `nxrt-session`, other EPs, or `onnx-genai-*`.
