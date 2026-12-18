# nxrt-ep-amdgpu-plugin

Follow the repository [`RULES.md`](../../RULES.md).

## Owns
- Linux AMD GPU cdylib registration and per-factory wiring through the shared ORT EP ABI adapter.

## Does not own
- HIP or MIGraphX kernels, runtime device selection, or serving policies.

## Dependency boundary
- Wraps `nxrt-ep-amdgpu` through `nxrt-ep-plugin` and `nxrt-ep-api`. No production dependencies on `nxrt-session` or GenAI crates.
