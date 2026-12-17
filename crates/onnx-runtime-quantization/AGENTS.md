# onnx-runtime-quantization

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 12: Separation of Responsibility).

## Owns
- Shared, audited quantization lookup tables, block layouts, and scalar encode/decode codecs shared by loaders and EPs.

## Does not own
- EP kernel scheduling, graph rewriting, session state, or GenAI policies.

## Dependency boundary
- Shared codec foundation; minimal dependencies so loaders and all EPs share one canonical quantization implementation without peer-EP coupling.
