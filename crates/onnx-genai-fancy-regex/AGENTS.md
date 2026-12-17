# onnx-genai-fancy-regex

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 12: Separation of Responsibility).

## Owns
- Maintained upstream `fancy-regex` fork with local fuel, scratch limits, and cancellation for contextual tokenizer decoding.

## Does not own
- Tokenizer business logic or runtime/GenAI dependencies.

## Dependency boundary
- Isolated vendored regex engine; depends only on `onnx-genai-regex-automata`.
