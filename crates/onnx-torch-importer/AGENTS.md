# onnx-torch-importer

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 7: Separation of Responsibility).

## Owns
- Pure-Rust (`#![forbid(unsafe_code)]`) PyTorch `.pt2` archive importer lowering ExportedProgram graphs into opset-29 `nxrt-ir::Graph`, keyed weights, and optional metadata.

## Does not own
- Runtime session execution, EP compilation, or emitting `com.microsoft` ops (Rule 2).
- CLI argument handling or session wiring; the `onnx-torch-importer` binary lives in `nxrt-cli`.

## Dependency boundary
- Frontend importer; depends downward on `nxrt-ir`, `nxrt-loader`, `nxrt-shape-inference`, `nxrt-optimizer`, and `nxrt-metadata`. `nxrt-session` is a development dependency for native CPU execution tests only.
