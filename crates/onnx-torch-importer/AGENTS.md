# onnx-torch-importer

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 7: Separation of Responsibility).

## Owns
- Pure-Rust (`#![forbid(unsafe_code)]`) PyTorch `.pt2` archive importer lowering ExportedProgram graphs into opset-29 `nxrt-ir::Graph`, keyed weights, and optional metadata.

## Does not own
- Runtime session execution, EP compilation, or emitting `com.microsoft` ops (Rule 2).
- Expanding upward coupling to `nxrt-session` (keep importer output as data; session wiring belongs in callers).

## Dependency boundary
- Frontend importer; should depend downward on `nxrt-ir`, `nxrt-loader`, `nxrt-shape-inference`, and `nxrt-optimizer` (retire `nxrt-session` coupling).
