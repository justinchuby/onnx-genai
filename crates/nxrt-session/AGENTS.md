# nxrt-session

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 7: Separation of Responsibility).

## Owns
- Native ONNX session construction, provider ordering, mixed placement/execution, sibling funding, and `EpContext` caching and export. Selected graph building and dispatch live in `nxrt-executor`; tensor and binding ownership lives in `nxrt-tensor`.
- Resolve caller-declared varying boundary axes to symbolic shape facts; their interpretation for replay belongs to the selected executor.

## Does not own
- GenAI product policies (tokenization, chat templates, sampling, HTTP serving) or source-container format heuristics (express capacity/aliasing via generic graph/state properties, not product-specific names).
- Upward dependencies on any `onnx-genai-*` crate.

## Dependency boundary
- Runtime orchestration layer; depends downward on `ir`, `loader`, `shape-inference`, `optimizer`, `cost-model`, `memory*`, `ep-api`, and registered built-in EPs. Must never depend on `onnx-genai-*`.
