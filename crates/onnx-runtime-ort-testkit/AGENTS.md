# onnx-runtime-ort-testkit

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 12: Separation of Responsibility).

## Owns
- Test-only helpers for locating a real ONNX Runtime installation and built plugin cdylibs in conformance suites.

## Does not own
- Shipped runtime code or public APIs.

## Dependency boundary
- Test-only crate; never depended on by shipped runtime crates.
