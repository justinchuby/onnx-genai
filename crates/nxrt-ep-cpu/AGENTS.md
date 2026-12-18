# nxrt-ep-cpu

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 7: Separation of Responsibility).

## Owns
- Native CPU Execution Provider: SIMD/parallel/portable host kernels, CPU capability dispatch, and CPU-specific claim/fusion passes.

## Does not own
- GPU/NPU backend code, session orchestration, model/container file parsing, or GenAI policies.
- Hosting shared contracts that other EPs must import (move shared validation, codecs and portable references down into `ep-api`, `ep-ops`, or `quantization`).
- Shared scalar compute domains and dense broadcast strides; import `ComputeDomain` and `broadcast_effective_strides` from `nxrt_ep_ops::arithmetic`.

## Dependency boundary
- Concrete EP; depends downward on `ep-api`, `ep-ops`, `ir`, `optimizer`, `quantization`, `memory-api`, and `memory-governor`. Must not depend on `nxrt-session`, other EPs, or `onnx-genai-*`.
