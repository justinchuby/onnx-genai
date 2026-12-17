# onnx-runtime-tracer

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 12: Separation of Responsibility).

## Owns
- Unified pure-Rust runtime tracing (`TraceCollector` fan-out exporting Chrome Trace JSON, JSONL, Perfetto, CUPTI/ITT hooks).

## Does not own
- Execution, scheduling, IR/graph semantics, or GenAI policies.

## Dependency boundary
- Leaf observability foundation; depends only on `onnx-runtime-cuda-version-guard` (for optional CUPTI lookup) and must not depend on IR, session, EPs, or `onnx-genai-*`.
