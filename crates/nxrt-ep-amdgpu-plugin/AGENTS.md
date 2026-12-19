# nxrt-ep-amdgpu-plugin

Follow the repository [`RULES.md`](../../RULES.md).

## Owns
- Linux AMD GPU cdylib registration, per-factory configuration, and forwarding ABI extension callbacks to the AMD provider through the shared ORT EP ABI adapter.

## Does not own
- Kernel code, operator admission, lowering/fusion, capture implementation, generic replay lifecycle, model import, runtime device selection, or serving policies.

## Dependency boundary
- Wraps `nxrt-ep-amdgpu` through `nxrt-ep-plugin` and `nxrt-ep-api`. No production dependencies on peer EPs, `nxrt-session`, `nxrt-engine`, or application crates.
