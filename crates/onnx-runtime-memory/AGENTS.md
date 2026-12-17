# onnx-runtime-memory

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 12: Separation of Responsibility).

## Owns
- Pure, deterministic liveness-based activation memory planner computing buffer-sharing plans and peak activation bytes.

## Does not own
- Physical allocation, GPU drivers, governor leases, or runtime execution.

## Dependency boundary
- Activation-planning foundation; depends only on `onnx-runtime-ir` (keep graph surface minimal).
