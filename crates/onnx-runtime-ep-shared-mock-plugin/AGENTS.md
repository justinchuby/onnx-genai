# onnx-runtime-ep-shared-mock-plugin

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 12: Separation of Responsibility).

## Owns
- Test-only CPU-backed mock plugin cdylib for real-ORT conformance testing of shared-EP ownership and control flow.

## Does not own
- Shipped production EP logic.

## Dependency boundary
- Test-only plugin cdylib; never depended on by shipped runtime crates.
