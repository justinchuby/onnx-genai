# nxrt-server

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 7: Separation of Responsibility).

## Owns
- OpenAI/NIM/vLLM-compatible HTTP/SSE/WebSocket server: routing, auth, CORS, request/response envelopes, streaming, metrics, and job/lease orchestration.

## Does not own
- Source-container parsing, GGUF role ranking, or shard validation. The Hub adapter admits paths and bounds its listing; the cache opens published members through its directory capability. Both delegate GGUF selection or inspection to `nxrt-model-io`.
- Media encoding/muxing codecs, tool/reasoning protocol dialects, or direct CUDA memory management (keep in shared core crates so CLI/Python/C ABI share identical behavior).

## Dependency boundary
- Top-level surface; production dependencies flow downward to `nxrt-engine` and GenAI policy crates. `nxrt-loader` is test-only. Optional deployment adapters bind provider choices to engine interfaces. Apply device limit policy through the engine's memory authority, not CUDA pools.
