# nxrt-ep-qnn

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 7: Separation of Responsibility).

## Owns
- Native pure-Rust Qualcomm QAIRT/QNN Execution Provider (`QnnHtp` NPU and `QnnGpu`): graph lowering, `rpcmem` buffers, and `QnnSharedContext` weight sharing.
- The EP may select graph regions and rewrite, fuse, lower, or compile them in its claim/compile path rather than interpret them op by op. Reuse shared IR/optimizer mechanisms for common patterns; keep provider-specific optimizations out of the generic runtime.
- Where applicable, the EP chooses physical KV layout and storage and schedules updates internally. Preserve observable ONNX semantics and declared state, device, and ABI contracts: physical capacity must not change logical KV extents or token visibility under masking.

## Does not own
- Other EPs' kernels, `nxrt-session` orchestration, or GenAI policies.

## Dependency boundary
- Concrete EP (reference boundary); production dependencies flow downward to `ep-api`, `ir`, `optimizer`, `cost-model`, `memory-api`, and `qnn-sys`. Must not add production dependencies on `nxrt-session`, other EPs, or `onnx-genai-*` (`[dev-dependencies]` may use them for integration tests).
