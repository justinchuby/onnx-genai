# onnx-runtime-optimizer

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 12: Separation of Responsibility).

## Owns
- Device-independent graph-to-graph optimization passes over `onnx-runtime-ir` (DCE, bounded constant folding, pre-EP `com.microsoft` lowering, structural rewrites).

## Does not own
- EP-specific hardware fusions (those live inside each EP's claim/compile pass per Rule 2), execution, or source-format branching.

## Dependency boundary
- Graph compiler layer; depends downward only on `onnx-runtime-ir` and `onnx-runtime-tracer`.
