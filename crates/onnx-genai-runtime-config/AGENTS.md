# onnx-genai-runtime-config

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 12: Separation of Responsibility).

## Owns
- Typed, process-wide runtime environment configuration snapshot read lazily once and shared consistently across GenAI crates.

## Does not own
- Execution logic, hardware probing, model I/O, or mutable runtime state.

## Dependency boundary
- Low-dependency GenAI foundation; must not depend on `onnx-genai-engine`, `onnx-runtime-session`, or EPs.
