# onnx-runtime-ep-qnn

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 12: Separation of Responsibility).

## Owns
- Native pure-Rust Qualcomm QAIRT/QNN Execution Provider (`QnnHtp` NPU and `QnnGpu`): graph lowering, `rpcmem` buffers, and `QnnSharedContext` weight sharing.

## Does not own
- Other EPs' kernels, `onnx-runtime-session` orchestration, or GenAI policies.

## Dependency boundary
- Concrete EP (reference boundary); production dependencies flow downward to `ep-api`, `ir`, `optimizer`, `cost-model`, `memory-api`, and `qnn-sys`. Must not add production dependencies on `onnx-runtime-session`, other EPs, or `onnx-genai-*` (`[dev-dependencies]` may use them for integration tests).
