# nxrt-server

Follow the repository [rules](../../RULES.md), especially the layer boundaries in rule 7.

## Owns

- OpenAI/NIM/vLLM-compatible HTTP routes, authentication, CORS, request and response envelopes, SSE, WebSocket framing and connection lifetimes.
- CLI deployment configuration, wire error mapping, Prometheus exposition and the web UI.

## Does not own

- Engine ownership, admission, scheduling, model cache and catalog lifecycle, session placement and leases, or request preparation. Keep those reusable through the public APIs of [nxrt-serving](../nxrt-serving/AGENTS.md).
- Source parsing, GGUF role ranking, shard validation, media codecs, tool or reasoning dialects, or direct CUDA memory management.

## Dependency boundary

Use public serving and engine APIs. Keep the loader test-only. Optional deployment adapters bind provider choices to engine interfaces. Apply device limit policy through the engine's memory authority.
