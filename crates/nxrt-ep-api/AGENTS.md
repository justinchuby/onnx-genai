# nxrt-ep-api

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 7: Separation of Responsibility).

## Owns
- Core Execution Provider contract: `ExecutionProvider`, `Kernel`, `KernelFactory`, `TensorView`/`TensorMut`, workspace/resource traits, and inbound ORT EP C ABI bridge.
- Shared fixed-width host tensor access through `TensorView` and `TensorMut`, including strided and byte-backed storage.
- Shared native claim-time guards for operator capabilities implemented by multiple EPs.
- Shared Host tensor access through `TensorView` and `TensorMut`, including strided views, byte-backed storage, broadcast, tiling, permutation, slicing, concatenation, and shape-only copies.
- Materialization of immutable inline payloads into checked Host views, including packed storage.
- Contiguous borrowed-run Host tensor views through `HostTensorRef`.
- Checked host-visible buffer copying, raw allocation, and settled managed Host release; providers retain their backing owners and cache policy.
- Owned plugin partition artifacts: the exact compiled kernel, its source graph for shape replay, and queries against its pinned ABI capabilities.

## Does not own
- Concrete backend implementations (CPU/CUDA/QNN/Drift) or session executor orchestration.
- Duplicating operator schemas that already live in `nxrt-ir` (keep one canonical home per op contract).

## Dependency boundary
- EP contract layer; depends downward only on `nxrt-ir`, `nxrt-memory-api`, and foundation crates. Must never depend on `nxrt-session`, concrete EPs, or `onnx-genai-*`.
