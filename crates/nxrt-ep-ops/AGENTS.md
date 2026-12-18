# nxrt-ep-ops

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 7: Separation of Responsibility).

## Owns
- Shared private `pkg.nxrt._private` operator registrations and shared helper contracts used across multiple native EPs.
- Portable host implementations used by multiple EPs, and the block-float codecs and planar bank validation for their private operators.

## Does not own
- Backend-specific kernels (NEON/AVX2/CUDA/Metal), session execution, or GenAI policies.

## Dependency boundary
- Shared EP-helper layer; sits alongside `ep-api` so peer EPs share common private-op contracts without depending on each other.
