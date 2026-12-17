# onnx-runtime-comm

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 12: Separation of Responsibility).

## Owns
- Distributed collective communicator traits, in-process collective oracle, ordering sequencer, and communication buffer leases.

## Does not own
- Operator kernels, session planning, or GenAI policies.

## Dependency boundary
- Communication foundation; production dependencies stay on low-level foundations (`onnx-runtime-protocol-trace` envelope/identity types and memory/error foundations). Must not depend on `session`, EPs, or `onnx-genai-*`.
