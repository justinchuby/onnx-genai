# onnx-runtime-eager

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 12: Separation of Responsibility).

## Owns
- Single-op eager execution API dispatching individual ONNX operators to registered EPs without building a full session graph.

## Does not own
- Implicit cross-device copies (Rule 4), GenAI decode/KV policies, or kernel math implementations.

## Dependency boundary
- Runtime execution surface; depends downward on `ep-api`, `ir`, `shape-inference`, and EPs. Must not depend on `onnx-genai-*`.
