# onnx-genai-router

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 12: Separation of Responsibility).

## Owns
- Session- and prefix-aware HTTP cluster router and backend node poller/proxy for multi-instance `onnx-genai-server` deployments.

## Does not own
- Local model execution, weight loading, tokenization, or runtime EP/memory dependencies.

## Dependency boundary
- Standalone service surface; keep free of `onnx-runtime-*` execution and `onnx-genai-engine` dependencies.
