# onnx-runtime-ep-drift-plugin

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 12: Separation of Responsibility).

## Owns
- MLDrift-backed graph-compiling dynamic plugin EP (`metal` / `opencl` / `opengl_es` / `webgpu`) lowering claimed ONNX subgraphs to MLDrift executables.

## Does not own
- New upward dependencies on `onnx-runtime-session` or sideways dependencies on `onnx-runtime-ep-cpu` (keep shared operator reference helpers in lower crates; unclaimed nodes fall back through normal session partitioning).
- GenAI product policies or container file parsing.

## Dependency boundary
- Concrete plugin EP; depends downward on `ep-api`, `ep-plugin`, `ep-nxrt-ops`, `ir`, `shape-inference`, `optimizer`, `quantization`, and `mldrift-sys`. Retire existing `session`/`ep-cpu` coupling.
