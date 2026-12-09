# Standard SoftmaxFirst projection placement

Base: `bca1cb24296da85a964100e6bba5a85291a22154`.

## Implemented boundary

Configured Cached placement preserves a fully matched standard softmax-first
region when both actual grouped projections export complete exact programs.
The optimizer still proves source arithmetic, admission and closed uses before
choosing preservation. Non-exportable source geometry retains native whole
fusion. Ordinary CPU/CUDA and non-Cached fusion configuration are unchanged.
One original TopK supplies IDs and probability weights; the complete Exp and
original weighted ReduceSum remain in the standard graph. Both projections use
the already existing strict tensor-body compiler, encoded cache and workspace.
No staged runtime ABI, resource context or per-expert quota API was added.

The standard fixture now lives once in the shared testkit, with its callers
migrated and the former private helper removed.

## Validation

- `cargo test -p onnx-runtime-session --test affine_moe -- --test-threads=1`:
  26 passed, none ignored. Includes ordinary whole-fusion/source reload,
  affine/packed/mixed preservation, source observability and routing guards,
  non-exportable geometry, dynamic/empty/non-finite inputs and complete control
  flow graph claiming. The numeric projection test exposes the whole Exp as an
  additional output, preventing subsequent ordinary CPU preparation from
  re-fusing the graph and comparing the activation itself against the source.
- `cargo test -p onnx-runtime-session --lib cache_selection:: -- --test-threads=1`:
  20 passed, 4 hardware-only tests ignored. New standard-graph tests verify one
  Softmax/TopK/Exp/ReduceSum and two original affine projections; actual target
  calls, cache hit/CPU miss splitting, zero/non-finite probabilities, target
  failure and healthy retry, and dynamic rows `0,1,2,0,3,9,1`.
- Strict Clippy passed for optimizer, CPU EP, testkit and Session libraries,
  and separately the changed `affine_moe` integration target (`-D warnings`).
- Changed Rust files pass rustfmt and `git diff --check` passes.
- Independent source review found no blocking issue.

## Actual MLX execution

All four cache hardware tests passed on Apple M1 Max, 32 GiB, macOS 27.0.1,
Rust 1.98.0. The existing affine/packed/complete-MoE tests and the new standard
softmax-first test use strict real MLX through the loaded external-model path.
The new test checks eleven target calls over three changing static route
snapshots with CPU full-cache misses, then reuses a dynamic session for empty,
small and large batches against the original unfused source graph. Empty rows
assert zero target calls. Larger flattened down batches exercise cache bypass.

```sh
NXRT_HYBRID_MOE_TEST_PLUGIN=/path/to/libonnxruntime_mlx_ep.dylib \
NXRT_HYBRID_MOE_TEST_PROVIDER=mlx NXRT_HYBRID_MOE_TEST_DEVICE=mlx \
cargo test -p onnx-runtime-session --lib cache_selection:: \
  -- --ignored --test-threads=1
```

Plugin SHA256: `db9a42e3483f7bc1440ef556d24e739d151ca7d781e592f671a4232e0f1c321a`.
Executions held the existing shared Darwin flock inode. Builds used two jobs,
disabled incremental compilation and stripped development debug info, retaining
about 1.3 GiB of build artifacts rather than another large debug target.

## Remaining boundaries

Each projection retains its own cache, grouping snapshot and node-level
workspace; this is one TopK authority, not a shared ExpertRoutes object or a
single layer-wide loan. Standard intermediates retain normal Session liveness.
No lower peak-memory or latency result follows from these correctness tests.
This does not expand authored private SoftmaxFirstRoutedMoE nodes, prove total
GPU allocator coverage/residency, or implement selective paging/asynchronous
overlap. No CUDA device execution was attempted.
