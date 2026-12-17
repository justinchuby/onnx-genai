# onnx-runtime-python

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 12: Separation of Responsibility).

## Owns
- PyO3 (`abi3`/`abi3t`) Python bindings exposing `nxrt` inference, eager execution, DLPack interop, and `nxrt.genai` generation.

## Does not own
- Inference algorithms, model loading, or scheduling logic that belongs in Rust runtime/engine crates.
- Static linking of `onnx-runtime-ep-cuda` (CUDA EP loads dynamically).

## Dependency boundary
- Top-level language binding surface; delegates to `onnx-runtime-session`, `onnx-runtime-eager`, and `onnx-genai-engine`.
