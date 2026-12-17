# onnx-runtime-ort-sys

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 12: Separation of Responsibility).

## Owns
- Raw C FFI bindings and dynamic library discovery (`OrtSearchEnv`) for the ONNX Runtime C API.

## Does not own
- Safe Rust session/GenAI wrappers (those live in `onnx-genai-ort` and `onnx-runtime-ep-api`).

## Dependency boundary
- Leaf FFI foundation; zero workspace dependencies.
