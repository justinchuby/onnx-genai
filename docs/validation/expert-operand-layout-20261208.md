# Cold expert operand layout validation

Runtime source base: `0f51d9e25e88d0f186fa6273f658a8ec2f71492a`.

## Change and retained contracts

A private checked ExpertOperand constructor derives each operand's physical body
bytes and canonical contiguous strides once. The full source and body extents
must be addressable, expert count positive, and expert_count * expert_bytes must
exactly partition the original source storage. Affine nibble/block/packed-zero
row geometry and packed-format complete-block checks remain at their existing
source proof boundary. Both current physical operand encodings are UINT8 or
FLOAT; no packed format is reinterpreted as an affine bank.

Both complete-MoE and independent-projection CPU drivers borrow body_strides.
This removes duplicate cold layout reconstruction and per-expert/tile stride
vectors on the uncached projection path. Supported activation/operand metadata
fits existing stack SmallVec storage. Complete-MoE cached calls bind only the
activation, rather than creating original source views and truncating them.
Original source pointer, byte offset, backing and retained owner remain intact
for unbound calls; cached programs retain their existing certified source owners.
Operation loans, live workspace checks, cancellation/error propagation and
successful-only output publication are unchanged. No quota APIs were added.

## Validation

All following runtime test commands ran with ONNX_GENAI_ORT_LIB selecting an
explicitly nonexistent file, so no ORT acceptance substitutes for Native work.

- IR expert-body suite: 10 passed. New coverage rejects mismatched expert byte
  partitions, zero expert count and unaddressable storage, then accepts a healthy
  layout. Existing affine odd-block zero padding and every canonical packed
  format retain their source-layout and arithmetic checks.
- Session expert_dispatch_fixture suite: 23 passed, 10 hardware-only tests
  ignored. Covers cached and uncached target selection, CPU misses, large-batch
  cache bypass, mutable source changes, empty batches, target failures/retry,
  strict target behavior and source ownership.
- Four cache hardware tests: 4 passed, none ignored on actual MLX/M1 Max. Includes
  complete MoE, affine/packed grouped projections and standard softmax-first
  stages with dynamic empty/small/large row specializations.
- Uncached hardware dynamic-cost crossing: 1 passed. The same routed kernel
  switches CPU/MLX with actual expert group rows and matches source arithmetic.
- Strict Clippy passed for IR, CPU EP and Session libraries (-D warnings).
- Changed Rust files pass rustfmt; git diff --check passes.

The actual plugin SHA256 is
`db9a42e3483f7bc1440ef556d24e739d151ca7d781e592f671a4232e0f1c321a`.
Environment: Apple M1 Max, 32 GiB, macOS 27.0.1, Rust 1.98.0. Executions hold the
existing shared Darwin flock; builds use two jobs, disabled incremental state
and stripped debug info. No CUDA execution was attempted.

These are correctness and source-structure results. They do not establish zero
allocations across the entire inference stack, lower peak memory, a measured
speedup, persistent device residency or asynchronous overlap.
