# onnx-runtime-memory-governor

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 12: Separation of Responsibility).

## Owns
- Tiered VRAM/RAM/disk memory authority: capacity budgets, holder leases, pressure signals, and eviction/offloading governance.

## Does not own
- Raw GPU driver calls, ONNX graph IR, EP kernels, or HTTP/CLI concerns.

## Dependency boundary
- Memory governance layer; depends downward on `onnx-runtime-memory-api`. Must not depend on `onnx-runtime-session`, EPs, or `onnx-genai-*`.
