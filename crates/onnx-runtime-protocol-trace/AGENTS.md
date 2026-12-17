# onnx-runtime-protocol-trace

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 12: Separation of Responsibility).

## Owns
- Shared protocol-conformance trace envelope/identity types (used by `onnx-runtime-comm`) and the independent replay-checker harness.

## Does not own
- Production inference execution, operator kernels, or GenAI policies.

## Dependency boundary
- Leaf verification/trace foundation; zero production workspace dependencies. Keep replay-checking logic decoupled from execution hot paths.
