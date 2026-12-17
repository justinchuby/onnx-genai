# onnx-torch-importer

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 12: Separation of Responsibility).

## Owns
- Pure-Rust (`#![forbid(unsafe_code)]`) PyTorch `.pt2` archive importer lowering ExportedProgram graphs into opset-29 `onnx-runtime-ir::Graph`, keyed weights, and optional metadata.

## Does not own
- Runtime session execution, EP compilation, or emitting `com.microsoft` ops (Rule 2).
- Expanding upward coupling to `onnx-runtime-session` (keep importer output as data; session wiring belongs in callers).

## Dependency boundary
- Frontend importer; should depend downward on `onnx-runtime-ir`, `onnx-runtime-loader`, `onnx-runtime-shape-inference`, and `onnx-runtime-optimizer` (retire `onnx-runtime-session` coupling).
