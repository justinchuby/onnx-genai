# onnx-genai-toktrie-hf-tokenizers

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 12: Separation of Responsibility).

## Owns
- Maintained adapter bridging `onnx-genai-tokenizers` to `toktrie` / `llguidance` for constrained decoding.

## Does not own
- Generation loops, sampling, or runtime/EP dependencies.

## Dependency boundary
- Isolated tokenizer/constraint adapter; depends only on `onnx-genai-tokenizers` and `toktrie`.
