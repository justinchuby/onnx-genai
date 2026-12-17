# onnx-genai-comfyui-config

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 12: Separation of Responsibility).

## Owns
- One-way importer lowering ComfyUI API-format workflow JSON into canonical `onnx-genai-metadata` workflow declarations.

## Does not own
- Graph execution, model loading, HTTP serving, or runtime session/EP logic.

## Dependency boundary
- Standalone metadata importer; depends only on `onnx-genai-metadata` and JSON parsing.
