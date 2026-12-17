# onnx-std

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 12: Separation of Responsibility).

## Owns
- Pure-Rust ONNX standard library: ONNX model I/O, textual/textproto/JSON codecs, and extensible schema/spec validation built on `onnx-runtime-ir`.

## Does not own
- Runtime execution, EP kernels, or GenAI serving/generation logic.

## Dependency boundary
- ONNX spec/tooling layer; depends downward on `onnx-runtime-ir` and `onnx-runtime-loader`. Must not depend on `onnx-runtime-session`, EPs, or `onnx-genai-*`.
