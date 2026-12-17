# onnx-genai-server

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 12: Separation of Responsibility).

## Owns
- OpenAI/NIM/vLLM-compatible HTTP/SSE/WebSocket server: routing, auth, CORS, request/response envelopes, streaming, metrics, and job/lease orchestration.

## Does not own
- New source-container parsing or shard validation (maintain existing `model_cache.rs` GGUF header checks only until migrated down into `onnx-genai-model-io` / `onnx-model-package`; do not add new format parsing here).
- Media encoding/muxing codecs, tool/reasoning protocol dialects, or direct CUDA memory management (keep in shared core crates so CLI/Python/C ABI share identical behavior).

## Dependency boundary
- Top-level surface; production dependencies flow downward to `onnx-genai-engine` and GenAI policy crates. Retire existing `onnx-runtime-loader` / `onnx-runtime-cuda-memory` edges rather than expanding them.
