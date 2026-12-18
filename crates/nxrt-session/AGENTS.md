# nxrt-session

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 7: Separation of Responsibility).

## Owns
- Native ONNX session construction, placement planning, `EpContext` caching and export, graph compilation, and execution scheduling. Shared provider graph preparation and the immutable selected graph source live in `nxrt-executor`; tensor and binding ownership lives in `nxrt-tensor`.

## Does not own
- GenAI product policies (tokenization, chat templates, sampling, HTTP serving) or source-container format heuristics (express capacity/aliasing via generic graph/state properties, not product-specific names).
- Upward dependencies on any `onnx-genai-*` crate.

## Dependency boundary
- Runtime orchestration layer; depends downward on `ir`, `loader`, `shape-inference`, `optimizer`, `cost-model`, `memory*`, `ep-api`, and registered built-in EPs. Must never depend on `onnx-genai-*`.
