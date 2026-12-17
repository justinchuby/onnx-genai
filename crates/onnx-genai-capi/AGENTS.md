# onnx-genai-capi

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 12: Separation of Responsibility).

## Owns
- C ABI surface for GenAI generation (`nxrt_*`), panic-fencing Rust errors into machine-parseable status codes and retrievable messages.

## Does not own
- Generation algorithms, model loading logic, or business rules beyond C ABI marshaling and foreign sampler callbacks.

## Dependency boundary
- Top-level surface; depends downward on `onnx-genai-engine` and GenAI policy crates.
