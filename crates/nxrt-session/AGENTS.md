# nxrt-session

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 7: Separation of Responsibility).

## Owns
- Native ONNX session construction, placement planning, `EpContext` caching, graph compilation, execution scheduling, and tensor ownership.

## Does not own
- GenAI product policies (tokenization, chat templates, sampling, HTTP serving) or source-container format heuristics (express capacity/aliasing via generic graph/state properties, not product-specific names).
- Upward dependencies on any `onnx-genai-*` crate.

## Dependency boundary
- Runtime orchestration layer; depends downward on `ir`, `loader`, `shape-inference`, `optimizer`, `onnx-std` (standard opset conversion), `cost-model`, `memory*`, `ep-api`, and registered built-in EPs. Must never depend on `onnx-genai-*`.
