# nxrt-model-io

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 7: Separation of Responsibility).

## Owns
- Backend-neutral model asset discovery, config/tokenizer/chat-template loading, decoder I/O role contracts, and source format inspection, including bounded GGUF group inspection of caller-opened members.

## Does not own
- Model execution, decode loops, KV cache management, or HTTP serving.
- Hardware/driver probing (avoid expanding coupling to CUDA version guards or EPs).

## Dependency boundary
- GenAI ingress/policy crate; depends downward on `nxrt-metadata`, `onnx-model-package`, `nxrt-loader`, and `nxrt-ir`. Must not depend on `nxrt-engine` or `nxrt-session`.
