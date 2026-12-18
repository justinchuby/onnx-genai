# nxrt-ep-api

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 7: Separation of Responsibility).

## Owns
- Core Execution Provider contract: `ExecutionProvider`, `Kernel`, `KernelFactory`, `TensorView`/`TensorMut`, workspace/resource traits, and inbound ORT EP C ABI bridge.
- Shared fixed-width host tensor access through `TensorView`, `TensorMut`, and the contiguous borrowed-run `HostTensorRef`.
- Owned plugin partition artifacts: the exact compiled kernel, its source graph for shape replay, and queries against its pinned ABI capabilities.

## Does not own
- Concrete backend implementations (CPU/CUDA/QNN/Drift) or session executor orchestration.
- Duplicating operator schemas that already live in `nxrt-ir` (keep one canonical home per op contract).

## Dependency boundary
- EP contract layer; depends downward only on `nxrt-ir`, `nxrt-memory-api`, and foundation crates. Must never depend on `nxrt-session`, concrete EPs, or `onnx-genai-*`.
