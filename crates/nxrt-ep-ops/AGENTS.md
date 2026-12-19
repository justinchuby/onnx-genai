# nxrt-ep-ops

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 7: Separation of Responsibility).

## Owns
- Shared private `pkg.nxrt._private` operator registrations and portable contracts for private and standard ONNX operators such as `Unique`, `Resize`/`Upsample`, and descriptor-only `Shape`/`Size`.
- Shared native claim-time guards for operator capabilities implemented by multiple EPs, including GroupNormalization accumulation precision.
- Checked `Gather` indexing and host lookups of rank-one integer metadata tables.
- Shared scalar compute-domain arithmetic and broadcast indexing, including Host signed INT64 pair evaluation.
- Scalar boolean/ordered comparisons and fixed-width Host selection over broadcast operands.
- Portable numeric `Constant` materialization over shared Host inline tensor storage.
- Portable NonMaxSuppression selection shared by kernel execution and runtime output sizing.
- Portable host implementations used by multiple EPs, including exact integer `Range` sequence generation, and the block-float codecs and planar bank validation for their private operators.

## Does not own
- Backend-specific kernels (NEON/AVX2/CUDA/Metal), session execution, or GenAI policies.

## Dependency boundary
- Shared EP-helper layer; peer providers reuse contracts and portable references here without depending on each other.
