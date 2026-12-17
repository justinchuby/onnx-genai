# onnx-runtime-cost-model

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 12: Separation of Responsibility).

## Owns
- Explicit `structure / rate` placement cost model, hardware rate profiles, and offline calibration serialization.

## Does not own
- Graph execution, concrete EP kernels, or GenAI serving policies.

## Dependency boundary
- Planning foundation; depends downward on `onnx-runtime-ir` and serialization utilities. Must not depend on `onnx-runtime-session` or EPs.
