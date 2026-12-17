# onnx-runtime-mldrift-sys

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 12: Separation of Responsibility).

## Owns
- Raw C ABI bindings for the MLDrift C/C++ runtime bridge.

## Does not own
- ONNX graph lowering, EP traits, or runtime policy (those live in `onnx-runtime-ep-drift-plugin`).

## Dependency boundary
- Leaf FFI foundation; zero workspace dependencies.
