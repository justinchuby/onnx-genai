# nxrt-engine

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 7: Separation of Responsibility).

## Owns
- Core GenAI orchestration: unified turn transactions, decode/prefill loops, sampling, speculative decoding, pipeline execution, and backend selection.
- Shared device memory authority and batch limit changes; surfaces select policy without managing device pools.
- Decode hot-path buffer discipline: release `StepTransient` pooled outputs before acquiring the next step's buffers (checked by `.github/scripts/verify_hotpath_invariants.py`), mutate pooled UMA state in place, and preserve fixed-KV `Arc` exclusivity.

## Does not own
- New source-container format parsing (maintain existing `pipeline/adapters/` and `engine/prepared_import.rs` ingress paths only until migrated to `nxrt-loader` / `nxrt-model-io` / importers; do not add new format-specific branches to `pipeline/`).
- GGUF and PEFT LoRA source configuration, headers, and factor decoding: consume `nxrt-model-io` source facts and normalized factors. Keep target binding, admission, and cache ownership in the engine.
- HTTP/CLI transport concerns or EP-internal kernel implementations.

## Dependency boundary
- GenAI orchestration layer; coordinates GenAI policy crates (`metadata`, `model-io`, `kv`, `scheduler`, `preprocess`, `ort`) and `nxrt-session`. Keep `PreparedWorkflow` and execution pipelines format-free as legacy ingress is retired.
