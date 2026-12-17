# onnx-runtime-capi

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 12: Separation of Responsibility).

## Owns
- C ABI surface for the standalone native ONNX runtime (`nxrt_*`) with strict FFI panic fences and retrievable error messages.

## Does not own
- GenAI product policies (tokenization, chat templates, KV scheduling, HTTP serving), operator kernel implementations, or the ORT `OrtGetApiBase` C vtable.

## Dependency boundary
- Runtime surface; production dependencies flow downward to `onnx-runtime-session`, `onnx-runtime-loader`, and `onnx-runtime-ir`. Must not depend on `onnx-genai-*`.
