# nxrt-ep-cuda-plugin

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 7: Separation of Responsibility).

## Owns
- Thin cdylib wrapper exporting `nxrt-ep-cuda` via `nxrt-ep-plugin`.

## Does not own
- CUDA kernel implementations, session orchestration, or GenAI policies.

## Dependency boundary
- EP plugin cdylib; wraps `nxrt-ep-cuda` via `nxrt-ep-plugin` and `nxrt-ep-api` (plus `nxrt-ir` and optional `nxrt-cuda-memory` hooks). Must not depend on `nxrt-session` or `onnx-genai-*`.
