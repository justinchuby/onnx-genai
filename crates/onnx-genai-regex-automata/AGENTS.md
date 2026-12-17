# onnx-genai-regex-automata

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 12: Separation of Responsibility).

## Owns
- Maintained upstream `regex-automata` fork with bounded compilation/execution limits.

## Does not own
- Tokenizer, chat-template, or runtime/GenAI dependencies.

## Dependency boundary
- Isolated vendored regex engine; zero dependencies on runtime/GenAI crates.
