# onnx-std-python

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 12: Separation of Responsibility).

## Owns
- Thin PyO3 (`abi3`) Python bindings exposing `onnx-std` model serialization and textual/JSON codecs.

## Does not own
- ONNX validation rules, protobuf codecs, or runtime execution logic.

## Dependency boundary
- Language binding surface for `onnx-std`; production dependencies stay within `onnx-std` and `onnx-runtime-loader`.
