# onnx-runtime-ep-cuda-plugin

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 12: Separation of Responsibility).

## Owns
- Thin cdylib wrapper exporting `onnx-runtime-ep-cuda` via `onnx-runtime-ep-plugin`.

## Does not own
- CUDA kernel implementations, session orchestration, or GenAI policies.

## Dependency boundary
- EP plugin cdylib; wraps `onnx-runtime-ep-cuda` via `onnx-runtime-ep-plugin` and `onnx-runtime-ep-api` (plus `onnx-runtime-ir` and optional `onnx-runtime-cuda-memory` hooks). Must not depend on `onnx-runtime-session` or `onnx-genai-*`.
