# nxrt-serving

Follow the repository [rules](../../RULES.md), especially the layer boundaries in rule 7.

## Owns

- Transport-independent model discovery, cache publication, lazy loading, warmup, eviction and shutdown.
- Engine owner threads, worker selection, admission and backfill, session placement and leases, cancellation, streaming and execution snapshots.
- Shared generation defaults, request preparation, tool constraints, multimodal contracts and realtime state transitions.

## Does not own

- HTTP/JSON response envelopes, SSE, WebSocket framing, CLI flag parsing, authentication or deployment policy.
- Model format parsing, tensor execution or provider-specific device allocation. The cache owns file access and transfer quotas. Model I/O selects artifact roles and validates their contents.

## Dependency boundary

Production dependencies flow down to Engine, Model I/O and shared policy crates. Applications consume this library through public Rust APIs. Keep HTTP fixtures behind test-only configuration. Leave deployment-specific provider selection with the caller.
