# nxrt-engine

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 7: Separation of Responsibility).

## Owns
- Core GenAI orchestration: unified turn transactions, decode/prefill loops, sampling, speculative decoding, pipeline execution, and backend selection.
- Text-level reasoning control resolution against the authored template and tokenizer; surfaces own wire aliases and request defaults.
- Shared device memory authority and batch limit changes; surfaces select policy without managing device pools.
- Explicit workflow value transfers across backend boundaries; device drivers and raw memory operations stay in the device memory layer.
- Decode hot-path buffer discipline: release `StepTransient` pooled outputs before acquiring the next step's buffers (checked by `.github/scripts/verify_hotpath_invariants.py`), mutate pooled UMA state in place, and preserve fixed-KV `Arc` exclusivity.

## Does not own
- Provider-specific fleet files, program sharing rules or backend composition. Client adapters supply placements through the execution interfaces.
- Source-container parsing or GGUF role identity and header-scan defaults. Consume `nxrt-model-io` source roles; keep mapping admission and model construction in Engine ingress, not execution pipelines.
- GGUF and PEFT LoRA source configuration, headers, and factor decoding: consume `nxrt-model-io` source facts and normalized factors. Keep target binding, admission, and cache ownership in the engine.
- HTTP/CLI transport concerns or EP-internal kernel implementations.

## Dependency boundary
- GenAI orchestration layer; coordinates GenAI policy crates (`metadata`, `model-io`, `kv`, `scheduler`, `preprocess`, `ort`) and `nxrt-session`. Keep `PreparedWorkflow` and execution pipelines format-free as legacy ingress is retired.
