# onnx-genai-metadata

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 12: Separation of Responsibility).

## Owns
- Canonical `InferenceMetadata` schema, parsing, validation, and lowering of model-declared workflow/decoder/adapter/realtime contracts.

## Does not own
- Model weight I/O, ONNX graph execution, runtime EP probing, or HTTP/CLI policy.
- Implicit default elision on semantic fields (keep serialized metadata self-contained).

## Dependency boundary
- GenAI contract crate; pure schema/validation with minimal dependencies. Must not depend on `onnx-genai-engine`, `onnx-runtime-session`, or EPs.
