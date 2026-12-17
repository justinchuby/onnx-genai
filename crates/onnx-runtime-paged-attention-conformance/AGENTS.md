# onnx-runtime-paged-attention-conformance

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 12: Separation of Responsibility).

## Owns
- Typed schema validator and CPU reference oracle for `com.microsoft::PagedAttention` conformance verification.

## Does not own
- Shipped runtime or EP production code.

## Dependency boundary
- Test/conformance-only crate; never depended on by shipped runtime crates.
