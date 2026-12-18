# nxrt-ep-cuda

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 7: Separation of Responsibility).

## Owns
- Native CUDA Execution Provider: dynamically loaded CUDA/cuBLAS/cuDNN/cuFFT, NVRTC kernels, CUDA graph capture, and CUDA claim/fusion passes.

## Does not own
- CPU kernel implementations or new sideways dependencies on `nxrt-ep-cpu` (extract shared contracts/codecs down to `ep-api` / `quantization` / `ep-nxrt-ops` instead).
- Session orchestration, file/container parsing, or GenAI policies.

## Dependency boundary
- Concrete EP; depends downward on `ep-api`, `ep-nxrt-ops`, `ir`, `optimizer`, `quantization`, and `cuda-memory`/`memory*`. Must not depend on `nxrt-session` or `onnx-genai-*`; retire existing `ep-cpu` helper imports.
