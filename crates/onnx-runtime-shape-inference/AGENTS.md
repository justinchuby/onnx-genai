# onnx-runtime-shape-inference

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 12: Separation of Responsibility).

## Owns
- Extensible, opset-aware symbolic shape inference and shape-data propagation over `onnx-runtime-ir` graphs.

## Does not own
- Graph execution, weight loading, EP capabilities, or GenAI product policies.

## Dependency boundary
- Graph analysis layer; depends downward only on `onnx-runtime-ir`.
