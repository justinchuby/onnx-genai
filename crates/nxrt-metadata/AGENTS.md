# nxrt-metadata

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 7: Separation of Responsibility).

## Owns
- Canonical `InferenceMetadata` schema, parsing, validation, and lowering of model-declared workflow/decoder/adapter/realtime contracts.
- Transport-neutral tool protocol declarations, argument schema normalization, generation spelling and envelope grammar sources, and output parsing. Compilation and request policy stay above this crate.
- Actual tokenizer ID membership shared by model loading and grammar projection.

## Does not own
- Model weight I/O, ONNX graph execution, runtime EP probing, or HTTP/CLI policy.
- Implicit default elision on semantic fields (keep serialized metadata self-contained).

## Dependency boundary
- GenAI contract crate; pure schema/validation with minimal dependencies. Must not depend on `nxrt-engine`, `nxrt-session`, or EPs.
