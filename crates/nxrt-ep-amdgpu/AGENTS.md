# nxrt-ep-amdgpu

Follow the repository [`RULES.md`](../../RULES.md).

## Owns
- The native Linux AMD GPU EP: HIP device memory/stream ownership and MIGraphX compilation of admitted ONNX operators.

## Does not own
- CPU fallback, DirectML, file/container parsing, session orchestration, or GenAI policies.

## Dependency boundary
- Concrete backend depending downward on `nxrt-ep-api` and `nxrt-ir`. No production dependencies on `nxrt-session`, peer EPs, or application crates.
