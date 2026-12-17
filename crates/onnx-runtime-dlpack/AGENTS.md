# onnx-runtime-dlpack

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 12: Separation of Responsibility).

## Owns
- DLPack v1.0 C ABI structs and memory-owning `DLManagedTensor` import/export.

## Does not own
- Python/PyO3 bindings, session execution, or EP logic.

## Dependency boundary
- Leaf tensor-interop foundation; zero workspace dependencies.
