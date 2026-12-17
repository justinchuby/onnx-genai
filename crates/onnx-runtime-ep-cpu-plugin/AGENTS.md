# onnx-runtime-ep-cpu-plugin

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 12: Separation of Responsibility).

## Owns
- Thin cdylib wrapper exporting `onnx-runtime-ep-cpu` via `onnx-runtime-ep-plugin`.

## Does not own
- Kernel implementations or new direct dependencies on `onnx-runtime-session` (avoid expanding session coupling).

## Dependency boundary
- EP plugin cdylib; wraps `onnx-runtime-ep-cpu` via `onnx-runtime-ep-plugin` and `onnx-runtime-ep-api`. Existing production `onnx-runtime-session` edge (`NativeGraphCompiler`) is legacy coupling to retire rather than expand.
