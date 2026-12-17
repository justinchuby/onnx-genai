# onnx-genai-engine

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 12: Separation of Responsibility).

## Owns
- Core GenAI orchestration: unified turn transactions, decode/prefill loops, sampling, speculative decoding, pipeline execution, and backend selection.

## Does not own
- New source-container format parsing (maintain existing `pipeline/adapters/` and `engine/prepared_import.rs` ingress paths only until migrated to `onnx-runtime-loader` / `onnx-genai-model-io` / importers; do not add new format-specific branches to `pipeline/`).
- HTTP/CLI transport concerns or EP-internal kernel implementations.

## Dependency boundary
- GenAI orchestration layer; coordinates GenAI policy crates (`metadata`, `model-io`, `kv`, `scheduler`, `preprocess`, `ort`) and `onnx-runtime-session`. Keep `PreparedWorkflow` and execution pipelines format-free as legacy ingress is retired.
