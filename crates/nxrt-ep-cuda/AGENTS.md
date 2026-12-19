# nxrt-ep-cuda

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 7: Separation of Responsibility).

## Owns
- Native CUDA Execution Provider: dynamically loaded CUDA/cuBLAS/cuDNN/cuFFT, NVRTC kernels, CUDA graph capture, and CUDA claim/fusion passes.
- The EP may select graph regions and rewrite, fuse, lower, or compile them in its claim/compile path rather than interpret them op by op. Reuse shared IR/optimizer mechanisms for common patterns; keep provider-specific optimizations out of the generic runtime.
- Where applicable, the EP chooses physical KV layout and storage and schedules updates internally. Preserve observable ONNX semantics and declared state, device, and ABI contracts: physical capacity must not change logical KV extents or token visibility under masking.

## Device graph replay
- Aim to enable CUDA Graph replay by default for eligible steady-state workloads. Warm up kernels and allocate buffers before capture. Require stable shapes and addresses, retain captured resources until graph retirement and in-flight work complete, and keep an eager path for workloads that cannot safely replay or amortize capture.
- Multi-model and multi-component workloads can replay each model or stable stage independently. Keep graph ownership and bindings isolated per session, preserve stream dependencies between stages, and invalidate graphs before replacing or evicting their backing. Combine stages in one graph only when the full boundary and execution order remain stable.
- Before enabling a workload by default, verify output parity, actual replay, and a steady-state benefit on CUDA hardware. For shared-device workloads, also check interleaved model runs and continuation after graph invalidation or model eviction.

## Does not own
- CPU EP kernel implementations (reuse portable host fallbacks from `ep-ops`).
- Session orchestration, file/container parsing, or GenAI policies.

## Dependency boundary
- Concrete EP; depends downward on `ep-api`, `ep-ops`, `ir`, `optimizer`, `quantization`, and `cuda-memory`/`memory*`. Must not depend in production on `nxrt-session`, another EP, or `onnx-genai-*`. CPU EP comparisons are test-only.
