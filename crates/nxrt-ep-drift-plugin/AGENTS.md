# nxrt-ep-drift-plugin

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 7: Separation of Responsibility).

## Owns
- MLDrift-backed graph-compiling dynamic plugin EP (`metal` / `opencl` / `opengl_es` / `webgpu`) lowering claimed ONNX subgraphs to MLDrift executables.
- Drift-owned ordinary Host backing shared with its control-flow leaf. Only computed compact-row bodies still use a concrete CPU execution leaf.

## Does not own
- New upward dependencies on `nxrt-session` or sideways dependencies on `nxrt-ep-cpu` (keep shared operator reference helpers in lower crates; unclaimed nodes fall back through normal session partitioning).
- GenAI product policies or container file parsing.

## Dependency boundary
- Concrete plugin EP; depends downward on `ep-api`, `ep-plugin`, `ep-ops`, `ir`, `shape-inference`, `optimizer`, `quantization`, and `mldrift-sys`. The CPU row execution leaf remains a legacy dependency.
- Consume the graph compiler through `GraphKernelCompiler`; the plugin factory supplies the native `nxrt-executor` implementation for external hosts. `nxrt-session` is test-only.
