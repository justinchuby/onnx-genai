# onnx-runtime-cuda-version-guard

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 12: Separation of Responsibility).

## Owns
- Build-time CUDA binding version guard and shared library discovery tables.

## Does not own
- Runtime execution, memory allocation, or model I/O logic.

## Dependency boundary
- Leaf CUDA foundation; zero workspace dependencies.
