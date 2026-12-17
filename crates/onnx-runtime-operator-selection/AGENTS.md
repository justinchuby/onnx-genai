# onnx-runtime-operator-selection

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 12: Separation of Responsibility).

## Owns
- Shared native EP operator-selection catalog and selection metadata.

## Does not own
- Concrete kernel execution, session state, or GenAI policies.

## Dependency boundary
- Planning catalog foundation; zero production workspace dependencies. Must not depend on `onnx-runtime-session`, EPs, or `onnx-genai-*`.
