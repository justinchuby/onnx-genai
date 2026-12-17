# onnx-genai-minijinja

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 12: Separation of Responsibility).

## Owns
- Maintained upstream MiniJinja template engine fork (with fuel/resource bounds for chat and workflow templates).

## Does not own
- Chat-template business rules, tokenizer logic, or workspace runtime/GenAI dependencies.

## Dependency boundary
- Isolated vendored engine; keep zero dependencies on runtime/GenAI crates and minimal delta from upstream.
