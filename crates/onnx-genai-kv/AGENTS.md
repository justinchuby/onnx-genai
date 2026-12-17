# onnx-genai-kv

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 12: Separation of Responsibility).

## Owns
- Paged KV cache management: page tables, prefix sharing, fork/rewind, FP8 KV encoding, and tiered RAM+SSD prefix storage/connectors.

## Does not own
- Graph execution, EP kernels, tokenization, scheduling admission, or HTTP/CLI transport.

## Dependency boundary
- GenAI policy crate; depends downward on memory contracts/governor. Must stay independently testable without `onnx-genai-engine` or `onnx-runtime-session`.
