# nxrt-ort

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 7: Separation of Responsibility).

## Owns
- Safe Rust adapter over ONNX Runtime (`onnx-runtime-ort-sys`) for ORT-backed inference, I/O binding, and ORT allocator integration.

## Does not own
- New GenAI product logic that duplicates `nxrt-engine` (sampling, speculative policies, memory governance should converge in shared crates rather than forking here).
- Native nxrt execution or graph optimization logic.

## Dependency boundary
- GenAI backend adapter; depends on `onnx-runtime-ort-sys`, `nxrt-metadata`, `nxrt-model-io`, and memory APIs. Must not depend on `nxrt-engine`.
