# nxrt-preprocess

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 7: Separation of Responsibility).

## Owns
- Native multimodal preprocessing and media encoding/decoding (images, audio, video frames) driven by model metadata.

## Does not own
- Model graph execution, tokenization, scheduling, or HTTP request/response envelopes.

## Dependency boundary
- GenAI policy crate; depends on media/codec foundations (`symphonia-*`, image crates) and `nxrt-metadata`. Must not depend on `nxrt-engine` or `nxrt-server`.
