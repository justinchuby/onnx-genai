# onnx-runtime-virtual-memory

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 12: Separation of Responsibility).

## Owns
- Virtually contiguous, physically scattered address-space reservation and page-mapping primitives.

## Does not own
- KV-cache product policy, session orchestration, or EP kernels.

## Dependency boundary
- Low-level memory mechanism; depends downward on `onnx-runtime-memory-api` / OS primitives.
