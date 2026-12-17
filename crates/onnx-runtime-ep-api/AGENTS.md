# onnx-runtime-ep-api

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 12: Separation of Responsibility).

## Owns
- Core Execution Provider contract: `ExecutionProvider`, `Kernel`, `KernelFactory`, `TensorView`/`TensorMut`, workspace/resource traits, and inbound ORT EP C ABI bridge.

## Does not own
- Concrete backend implementations (CPU/CUDA/QNN/Drift) or session executor orchestration.
- Duplicating operator schemas that already live in `onnx-runtime-ir` (keep one canonical home per op contract).

## Dependency boundary
- EP contract layer; depends downward only on `onnx-runtime-ir`, `onnx-runtime-memory-api`, and foundation crates. Must never depend on `onnx-runtime-session`, concrete EPs, or `onnx-genai-*`.
