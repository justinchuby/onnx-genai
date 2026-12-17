# onnx-runtime-hostmon

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 12: Separation of Responsibility).

## Owns
- Benchmark-support monitor detecting foreign-CPU contention on a confined core set to keep perf measurements trustworthy.

## Does not own
- Production inference logic or runtime dependencies.

## Dependency boundary
- Benchmarking/observability utility; leaf crate with no runtime/GenAI dependencies.
