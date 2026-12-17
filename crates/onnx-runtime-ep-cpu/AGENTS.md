# onnx-runtime-ep-cpu

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 12: Separation of Responsibility).

## Owns
- Native CPU Execution Provider: SIMD/parallel/portable host kernels, CPU capability dispatch, and CPU-specific claim/fusion passes.

## Does not own
- GPU/NPU backend code, session orchestration, model/container file parsing, or GenAI policies.
- Hosting shared contracts that other EPs must import (move shared validation/codecs down into `ep-api`, `ep-nxrt-ops`, or `quantization`).

## Dependency boundary
- Concrete EP; depends downward on `ep-api`, `ep-nxrt-ops`, `ir`, `optimizer`, `quantization`, `memory-api`, and `memory-governor`. Must not depend on `onnx-runtime-session`, other EPs, or `onnx-genai-*`.
