# nxrt

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 7: Separation of Responsibility).

## Owns
- Public Rust leaf facade re-exporting high-level GenAI engine, optional serving runtime, KV, metadata, ORT, and preprocessing APIs for external Rust consumers.

## Does not own
- Core inference logic, scheduling, HTTP/CLI parsing, or container/weight parsing.
- Internal implementation details that belong in `nxrt-engine` or lower policy crates.

## Dependency boundary
- Surface facade; depends downward on `nxrt-serving` (optional), `nxrt-engine` and GenAI policy crates. Workspace CLI/server crates bypass this facade.
