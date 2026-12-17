# onnx-runtime-einsum-conformance

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 12: Separation of Responsibility).

## Owns
- Independent deterministic ONNX `Einsum` conformance corpus and reference oracle.

## Does not own
- Shipped runtime or EP production code.

## Dependency boundary
- Test/conformance-only crate; never depended on by shipped runtime crates.
