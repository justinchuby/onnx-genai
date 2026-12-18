# nxrt-ep-drift-plugin

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 7: Separation of Responsibility).

## Owns
- MLDrift-backed graph-compiling dynamic plugin EP (`metal` / `opencl` / `opengl_es` / `webgpu`) lowering claimed ONNX subgraphs to MLDrift executables.
- Drift-owned ordinary Host backing shared with its control-flow and portable compact-row leaves.

## Does not own
- New upward dependencies on `nxrt-session` or sideways dependencies on `nxrt-ep-cpu` (keep shared operator reference helpers in lower crates; unclaimed nodes fall back through normal session partitioning).
- GenAI product policies or container file parsing.

## Dependency boundary
- Concrete plugin EP; depends downward on `ep-api`, `ep-plugin`, `ep-ops`, `ir`, `shape-inference`, `optimizer`, `quantization`, and `mldrift-sys`.
- Consume the graph compiler through `GraphKernelCompiler`; the factory uses `nxrt-executor` and the compact-row leaf binds portable Host kernels from lower crates. `nxrt-session` and `nxrt-ep-cpu` are test-only.
