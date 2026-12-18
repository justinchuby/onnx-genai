# nxrt-ep-cpu

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 7: Separation of Responsibility).

## Owns
- Native CPU Execution Provider: SIMD/parallel/portable host kernels, CPU capability dispatch, and CPU-specific claim/fusion passes.

## Does not own
- GPU/NPU backend code, session orchestration, model/container file parsing, or GenAI policies.
- Hosting shared contracts that other EPs must import (move shared validation, codecs and portable references down into `ep-api`, `ep-ops`, or `quantization`).

## Dependency boundary
- Concrete EP; depends downward on `ep-api`, `ep-ops`, `ir`, `optimizer`, `quantization`, `memory-api`, and `memory-governor`. Must not depend on `nxrt-session`, other EPs, or `onnx-genai-*`.
