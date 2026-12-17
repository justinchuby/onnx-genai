# onnx-genai-minijinja-contrib

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 12: Separation of Responsibility).

## Owns
- Maintained upstream `minijinja-contrib` filters/globals fork used alongside `onnx-genai-minijinja`.

## Does not own
- Model-specific template hacks or dependencies on runtime/GenAI crates.

## Dependency boundary
- Isolated vendored helper; depends only on `onnx-genai-minijinja`.
