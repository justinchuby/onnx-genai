# nxrt-ep-drift-plugin

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 7: Separation of Responsibility).

## Owns
- MLDrift-backed graph-compiling dynamic plugin EP (`metal` / `opencl` / `opengl_es` / `webgpu`) lowering claimed ONNX subgraphs to MLDrift executables.
- Drift-owned ordinary Host backing shared with its control-flow and portable compact-row leaves.
- The EP may select graph regions and rewrite, fuse, lower, or compile them in its claim/compile path rather than interpret them op by op. Reuse shared IR/optimizer mechanisms for common patterns; keep provider-specific optimizations out of the generic runtime.
- Where applicable, the EP chooses physical KV layout and storage and schedules updates internally. Preserve observable ONNX semantics and declared state, device, and ABI contracts: physical capacity must not change logical KV extents or token visibility under masking.

## Does not own
- New upward dependencies on `nxrt-session` or sideways dependencies on `nxrt-ep-cpu` (keep shared operator reference helpers in lower crates; unclaimed nodes fall back through normal session partitioning).
- GenAI product policies or container file parsing.

## Dependency boundary
- Concrete plugin EP; depends downward on `ep-api`, `ep-plugin`, `ep-ops`, `ir`, `shape-inference`, `optimizer`, `quantization`, and `mldrift-sys`.
- Consume the graph compiler through `GraphKernelCompiler`; the factory uses `nxrt-executor` and the compact-row leaf binds portable Host kernels from lower crates. `nxrt-session` and `nxrt-ep-cpu` are test-only.
