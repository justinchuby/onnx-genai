# onnx-runtime-python

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 7: Separation of Responsibility).

## Owns
- PyO3 (`abi3`/`abi3t`) Python bindings exposing `nxrt` inference, eager execution, DLPack interop, and `nxrt.genai` generation.
- Stable-ABI Python wheel contract: standard CPython wheels use `abi3-py310` (target `py312`); free-threaded wheels use `abi3t` (target `py315`); keep both configurations separate and test both surfaces.

## Does not own
- Inference algorithms, model loading, or scheduling logic that belongs in Rust runtime/engine crates.
- Static linking of `onnx-runtime-ep-cuda` (CUDA EP loads dynamically).

## Dependency boundary
- Top-level language binding surface; delegates to `onnx-runtime-session`, `onnx-runtime-eager`, and `onnx-genai-engine`.
