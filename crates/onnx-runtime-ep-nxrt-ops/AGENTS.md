# onnx-runtime-ep-nxrt-ops

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 12: Separation of Responsibility).

## Owns
- Shared private `pkg.nxrt._private` operator registrations and shared helper contracts used across multiple native EPs.

## Does not own
- Backend-specific kernels (NEON/AVX2/CUDA/Metal), session execution, or GenAI policies.

## Dependency boundary
- Shared EP-helper layer; sits alongside `ep-api` so peer EPs share common private-op contracts without depending on each other.
