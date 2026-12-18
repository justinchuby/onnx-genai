# nxrt-model-io

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 7: Separation of Responsibility).

## Owns
- GGUF model tokenization, legacy tokenizer layout adapters, and bounded decoder stages shared with the engine. Use the upstream tokenizers crate directly.
- Backend-neutral model asset discovery, config/tokenizer/chat-template loading, decoder I/O role contracts, and source format inspection. Owns exact/discover GGUF role identity and the default bounds for GGUF header/group inspection; callers own opening members.
- GGUF catalog primary and sidecar ranking, filename shard grouping, selected-role validation, and whole-role companion changes. Callers admit and bound the catalog and control file access.
- Coarse on-disk source estimates, separate from loader admission and resident memory accounting.
- Exact and resumable cached asset inventory verification through a caller-owned directory capability, and opening directories for supported durable flushes. Authentication, quotas, mutation, and transaction ordering remain with the cache owner.
- GGUF and PEFT LoRA configuration, header inspection, and normalization of exact saved factors using the shared loader and quantization codecs. The caller authorizes the source, supplies memory admission, and binds factors to a model.

## Does not own
- Model execution, decode loops, KV cache management, or HTTP serving.
- Hardware/driver probing, device allocation, or executing transfers. Expose tensor geometry and backing identity; the executing backend consumes them.

## Dependency boundary
- GenAI ingress/policy crate; depends downward on `nxrt-metadata`, `onnx-model-package`, `nxrt-loader`, `nxrt-quantization`, and `nxrt-ir`. Must not depend on `nxrt-engine` or `nxrt-session`.
