# onnx-genai-model-io

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 12: Separation of Responsibility).

## Owns
- Backend-neutral model asset discovery, config/tokenizer/chat-template loading, decoder I/O role contracts, and source format inspection.

## Does not own
- Model execution, decode loops, KV cache management, or HTTP serving.
- Hardware/driver probing (avoid expanding coupling to CUDA version guards or EPs).

## Dependency boundary
- GenAI ingress/policy crate; depends downward on `onnx-genai-metadata`, `onnx-model-package`, `onnx-runtime-loader`, and `onnx-runtime-ir`. Must not depend on `onnx-genai-engine` or `onnx-runtime-session`.
