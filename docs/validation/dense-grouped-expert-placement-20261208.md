# Dense grouped expert projection placement

Base: `7f57cae170a16b9f01662db84379d790bdba17f6`.

## Boundary and implementation

Standard FLOAT GroupedMatMul-29 exports each original physical expert bank
slice as a complete standard MatMul body. transB=1 uses an explicit Transpose;
optional bias is a separate post-MatMul Add. The existing affine/packed route,
cache, source-owner, bounded workspace and strict full-body target compiler
handle dense projections too. CPU misses share Native's original ascending-K
contraction order and later bias addition, without another payload allocator.

One IR boundary helper now checks all three independent projection kinds:
known ranks/dtypes and K/N, plus contradictions among known static M/S extents.
Distinct symbolic dimension names are legal, not proof of unequal sizes. The
source's actual geometry protocol still validates live rows/lanes before any
body call. Tests preserve the previously supported packed dynamic output names
and prove a dense mismatched live row batch fails before target execution and
then recovers on healthy input.

Nonempty placed calls require exact source dtype/shape, Host span and contiguous
original bank/bias storage. The driver accepts strided descriptors for its own
inspection, refusing unsupported banks before reads instead of letting Session
silently materialize the entire bank. Activations/routes keep their row/snapshot
support. Ordinary native half/bf16/double and zero E/K/N retain their original
capabilities, validation and precision.

## Validation

All runtime tests select an explicitly nonexistent ONNX_GENAI_ORT_LIB, so ORT
cannot substitute for Native acceptance.

- IR expert-body suite: 13 passed, none ignored. Includes both dense orientations,
  separate bias arithmetic, optional signatures, exact slices/strides and
  shared affine/packed/dense rank/static-conflict/dynamic-symbol checks.
- CPU grouped_matmul suite: 41 passed; one release-only timing test ignored.
  Covers original floating precisions, MatMul-before-bias rounding, strides,
  offsets, aliased/strided output, zero-K/bias and invalid routes, plus the new
  factory capability checks. No timed performance test was run.
- Session cache_selection suite with --include-ignored: 33 passed, none ignored.
  Eight ordinary dense cases cover cache hit/CPU miss splits, duplicate routes,
  target failure/retry, mutable W/bias, large-batch bypass, empty rows/selections,
  explicit graph-produced strided-bank refusal, and independently named dynamic
  dimensions with actual mismatch refusal and recovery.
- The dense-specific suite was rerun after adding explicit absent bias slots:
  all 9 passed, including its real hardware test.
- Strict Clippy passed for IR, EP API, CPU EP and Session libraries (-D warnings).
  Changed Rust files pass rustfmt; git diff --check passes. Independent source
  review found no blocking issue.

The combined Session suite includes five actual MLX hardware tests on Apple M1
Max, 32 GiB, macOS 27.0.1, Rust 1.98.0. The dense hardware case checks both
transB layouts and three bias signatures (omitted, explicit absent, present),
asserting actual body calls and comparing every output with independent scalar
source arithmetic. It also changes runtime W/bias on large batches and proves
uncached target calls see those current values. Existing affine, packed,
complete-MoE and softmax-first hardware cases also pass.

Plugin SHA256: `db9a42e3483f7bc1440ef556d24e739d151ca7d781e592f671a4232e0f1c321a`.
Executions hold the existing shared Darwin flock; builds use two jobs, disabled
incremental state and stripped development debug info. Target artifacts remain
about 1.4 GiB. No CUDA device execution was attempted.

## Limits

Independent placement currently uses Cached policy and FLOAT tensor boundaries.
Other native floating dtypes are not cast into FLOAT target bodies. Cache limits
count original dense/encoded operands per compiled specialization, not all GPU
payloads or the whole model. Correctness results do not establish latency,
peak-memory, residency, selective paging or asynchronous overlap improvements.
