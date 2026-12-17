# nxrt-shape-inference

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 7: Separation of Responsibility).

## Owns
- Extensible, opset-aware symbolic shape inference and shape-data propagation over `nxrt-ir` graphs.

## Does not own
- Graph execution, weight loading, EP capabilities, or GenAI product policies.

## Dependency boundary
- Graph analysis layer; depends downward only on `nxrt-ir`.
