# nxrt-ep-cuda

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 7: Separation of Responsibility).

## Owns
- Native CUDA Execution Provider: dynamically loaded CUDA/cuBLAS/cuDNN/cuFFT, NVRTC kernels, CUDA graph capture, and CUDA claim/fusion passes.
- The EP may select graph regions and rewrite, fuse, lower, or compile them in its claim/compile path rather than interpret them op by op. Reuse shared IR/optimizer mechanisms for common patterns; keep provider-specific optimizations out of the generic runtime.
- Where applicable, the EP chooses physical KV layout and storage and schedules updates internally. Preserve observable ONNX semantics and declared state, device, and ABI contracts: physical capacity must not change logical KV extents or token visibility under masking.

## Does not own
- CPU EP kernel implementations (reuse portable host fallbacks from `ep-ops`).
- Session orchestration, file/container parsing, or GenAI policies.

## Dependency boundary
- Concrete EP; depends downward on `ep-api`, `ep-ops`, `ir`, `optimizer`, `quantization`, and `cuda-memory`/`memory*`. Must not depend in production on `nxrt-session`, another EP, or `onnx-genai-*`. CPU EP comparisons are test-only.
