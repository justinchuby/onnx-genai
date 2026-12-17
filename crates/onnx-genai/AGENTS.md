# onnx-genai

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 12: Separation of Responsibility).

## Owns
- Public Rust leaf facade re-exporting high-level GenAI engine, KV, metadata, ORT, and preprocessing APIs for external Rust consumers.

## Does not own
- Core inference logic, scheduling, HTTP/CLI parsing, or container/weight parsing.
- Internal implementation details that belong in `onnx-genai-engine` or lower policy crates.

## Dependency boundary
- Surface facade; depends downward on `onnx-genai-engine` and GenAI policy crates. Workspace CLI/server crates bypass this facade.
