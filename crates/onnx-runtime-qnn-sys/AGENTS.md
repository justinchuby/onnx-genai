# onnx-runtime-qnn-sys

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 12: Separation of Responsibility).

## Owns
- Raw bindgen-generated C ABI bindings for Qualcomm QAIRT/QNN v2.x (zero SDK compile dependency).

## Does not own
- Safe Rust wrappers, graph lowering, or runtime execution (those live in `onnx-runtime-ep-qnn`).

## Dependency boundary
- Leaf FFI foundation; zero workspace dependencies.
