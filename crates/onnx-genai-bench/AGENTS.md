# onnx-genai-bench

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 12: Separation of Responsibility).

## Owns
- Criterion and decode-gap benchmark harness for `onnx-genai` and native runtime throughput/latency measurement.

## Does not own
- Shipped runtime/library code.

## Dependency boundary
- Dev/benchmark-only crate; may depend on workspace crates to benchmark them, but no shipped crate may depend on it.
