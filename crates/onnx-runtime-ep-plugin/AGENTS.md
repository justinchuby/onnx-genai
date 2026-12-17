# onnx-runtime-ep-plugin

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 12: Separation of Responsibility).

## Owns
- Outbound adapter projecting any nxrt `ExecutionProvider` through the standard ORT plugin-EP C ABI (plus versioned `nxrt` extensions) for dynamic cdylib loading.

## Does not own
- Concrete operator kernels, session orchestration, or GenAI policies.

## Dependency boundary
- EP ABI export layer; depends downward on `onnx-runtime-ep-api`, `onnx-runtime-ir`, and `onnx-runtime-memory-api`. Must not depend on `onnx-runtime-session` or `onnx-genai-*`.
