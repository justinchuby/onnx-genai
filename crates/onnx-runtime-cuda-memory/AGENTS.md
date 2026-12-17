# onnx-runtime-cuda-memory

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 12: Separation of Responsibility).

## Owns
- CUDA device allocators, CUDA VMM backing/handle pools, capture-gated deferred release, and GPU device capability probing.

## Does not own
- CUDA operator kernels, graph compilation, session execution, or HTTP server logic.

## Dependency boundary
- CUDA memory mechanism; production dependencies flow downward to `memory-api`, `memory-governor`, and `virtual-memory`. Must not depend on `ep-cuda`, `session`, or `onnx-genai-*`.
