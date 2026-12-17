# onnx-genai-tokenizers

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 12: Separation of Responsibility).

## Owns
- Maintained upstream HuggingFace `tokenizers` fork (with bounded resource limits and exact token-event support).

## Does not own
- Model loading/chat-template orchestration, GGUF container parsing, or runtime/EP dependencies.

## Dependency boundary
- Isolated vendored tokenizer engine; keep free of runtime/engine/server dependencies.
