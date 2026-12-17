# onnx-std-python

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 7: Separation of Responsibility).

## Owns
- Thin PyO3 (`abi3`) Python bindings exposing `onnx-std` model serialization and textual/JSON codecs.
- Stable-ABI Python wheel contract: uses the `abi3-py310` compatibility floor.

## Does not own
- ONNX validation rules, protobuf codecs, or runtime execution logic.

## Dependency boundary
- Language binding surface for `onnx-std`; production dependencies stay within `onnx-std` and `onnx-runtime-loader`.
