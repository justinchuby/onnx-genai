# onnx-genai-scheduler

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 12: Separation of Responsibility).

## Owns
- Continuous batching, request admission, priority/preemption, byte-budgeting, and memory-pressure policy decisions.

## Does not own
- Model execution, tensor/EP kernels, KV backing I/O, or HTTP/SSE transport.

## Dependency boundary
- GenAI policy crate; depends downward on memory/config primitives. Must stay independently testable without `onnx-genai-engine` or `onnx-runtime-session`.
