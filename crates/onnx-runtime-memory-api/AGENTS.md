# onnx-runtime-memory-api

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 12: Separation of Responsibility).

## Owns
- Low-dependency Rust memory mechanism traits (allocators, bindings, deferred release, source mapping, capabilities) shared by governors, sessions, and EPs.

## Does not own
- Concrete OS/CUDA allocators, liveness planning over IR, or GenAI policies.

## Dependency boundary
- Leaf memory contract foundation; zero workspace dependencies. Must not depend on `onnx-runtime-ir`, `onnx-runtime-session`, EPs, or `onnx-genai-*`.
