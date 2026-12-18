# Packed activation arithmetic

`pkg.nxrt._private::BlockQuantizedMatMul` and `pkg.nxrt._private::BlockQuantizedMoE` carry
`activation_arithmetic` independently of their compressed weight formats.
This is graph numerical semantics: it cannot change when a resource grant is
refused or when a dense weight cache becomes available.

| Arithmetic | ABI tag (`block_layout_version`) | CPU weights | CUDA |
| --- | --- | --- | --- |
| `float32` (default) | 1; omission means 1 | Existing supported formats | Existing supported formats |
| `q8_0` | Explicit integer 2 required | Q8_0 (`q8_0` or `gguf:q8_0`), `gguf:q4_0`, `gguf:q5_0` | BlockQuantizedMatMul and PackedGroupedMatMul: Q8_0, `gguf:q4_0`, `gguf:q5_0`; BlockQuantizedMoE declines before device initialization |
| `q8_k` | Explicit integer 3 required | `gguf:q2_k`, `gguf:q4_k`, `gguf:q5_k`, `gguf:q6_k` | BlockQuantizedMatMul and PackedGroupedMatMul: `gguf:q4_k`, `gguf:q5_k`, `gguf:q6_k`; BlockQuantizedMoE declines before device initialization |

The explicit version-2 tag makes version-1 factories reject these graphs even
if they ignore unknown attributes. Version 2 with `float32`, version 1 with
`q8_0`, unknown modes and non-string modes are errors. Shared IR validation is
used by CPU, CUDA and shape inference. For MoE, every effective FC1/FC2/FC3
format must implement the selected arithmetic; projections may mix Q4_0 and
Q8_0. No exporter enables the new arithmetic automatically.

Providers opt lowered GGUF projections into integer arithmetic with the
provider-agnostic `NXRT_PACKED_ACTIVATION_ARITHMETIC` policy (for example
`q8_k` or the ordered composite `q8_k,q8_0`), read when each provider's pass
list is built. Every lowered BlockQuantizedMatMul node receives the first
listed arithmetic its claiming provider implements for its weight format (with
the matching `block_layout_version`); other formats keep `float32`. Unset or
`float32` keeps the default; invalid or duplicate choices fail graph
optimization. The policy parser and fail-closed pass live in
`nxrt_optimizer::quantized_matmul`; each provider supplies only its
`implements(arithmetic, format)` predicate.

For `float32` Q2_K packed expert projections, the Arm CPU kernel decodes
coefficients in NEON registers and keeps the scalar kernel's sequential,
non-FMA FP32 reduction. It does not requantize activations or repack weights.

For streamed `float32` Q8_0 projections on Arm64 with FP16 and dot-product
instructions, prefill reuses each register-decoded group of four packed
features across four existing split15 activation rows. It retains the
single-row kernel's separate even/odd FP32 FMA chains, without changing the
packed layout, allocating additional weight storage, or changing the
single-row and partial-tile paths.

For the integer formats it supports, CUDA quantizes each activation row once
into GPU-private code, scale and (for `q8_k`) 16-code-sum planes in the
kernel's declared workspace
(`SessionPersistent` up to 64 rows, `StepScoped` above), computes each weight
block's integer dot with `dp4a`, and folds block results in K order from +0
without FMA contraction, so every non-NaN output equals the CPU EP's bit for
bit (NaN outputs, for example from a NaN bias or overflowing intermediates,
may differ in payload and sign bits; neither backend canonicalizes them). Eager
runs report non-finite activations, unrepresentable `q8_0` activation
scales and non-finite `q8_0` weight scales synchronously; captured and
sync-deferred runs latch `Q8_CAPTURE_ERROR_ARITHMETIC` for the request-level
check. `PackedGroupedMatMul` quantizes each token row once and projects every
route through its selected expert with the same row arithmetic; an
out-of-range expert id writes a zero row and is reported like the float path
(`PACKED_GROUPED_CAPTURE_ERROR_ROUTE` when captured or sync-deferred). On
sm_80+ batches of at least `max(64, groups)` routes are bucketed by expert on
the device and projected as expert-grouped tensor-core tiles with the same
per-element arithmetic.

For multi-row projections on tensor-core devices, CUDA uses pipelined tiles:
activation codes are staged into shared memory with asynchronous copies while
the next K step of weights is prefetched into registers. Q4_K/Q5_K/Q6_K tiles
step half a super-block and fold each super-block in K order; Q8_0/Q4_0/Q5_0
tiles step four blocks and fold each block in K order, both with the same
rounded multiplies and adds as the row kernels. Tall 128-row tiles are used
when the projection fills every SM twice, otherwise 64-row tiles. A bank
without the load alignment, a q8_0-family bank with an odd number of blocks
per row, or a device without the shared-memory budget uses the earlier
tensor-core tiles. Expert-grouped Q4_K/Q5_K/Q6_K projections use the same
pipelined tiles with 64 routes per tile under the same conditions.

Single-row Q4_0/Q5_0 projections over a 4-byte aligned bank give each CTA 16
consecutive output features and spread their block dots over its threads; one
thread per feature then folds the block products in K order with the same
rounded multiply and add as the warp-per-feature row kernel. Other formats,
unaligned banks and rows too long for the shared result buffer use the
warp-per-feature row kernel.

On Windows Arm64, the CPU `PackedGroupedMatMul` integer path can dispatch rows
in expert order for parallel prefill of at least 128 tokens and 64 output
channels. This requires repeated experts and enough live routes to split across
workers. Only row descriptors are reordered: the packed bank and quantized
activations are borrowed, and each result is written to its original route
slot without changing its dot arithmetic. Skipped routes stay zero. Short
batches, other platforms and the default `float32` arithmetic are unchanged.

For example, a CPU packed MatMul with Q4_0 weights uses:

```text
format = "gguf:q4_0"
activation_arithmetic = "q8_0"
block_layout_version = 2
K = <reduction dimension>
N = <output channels>
```

Each activation row is split into blocks of at most 32 values. A block computes
`d = max(abs(x))/127` in f32, stores `d` in f16, rounds `x/d` to the nearest
integer with ties away from zero, and clamps codes to [-127, 127]. The stored
scale is used for reconstruction; codes are computed with the original f32
scale. Partial blocks have zero codes in every unused lane. All-zero blocks
have zero scale and zero codes. Non-finite activations, nonzero activation
scales that round to zero or infinity in f16, and non-finite weight scales
produce actionable errors. Q4_0 uses low 16/high 16 nibbles offset by -8;
Q8_0 uses signed byte codes. Each i32 block dot combines its f32 scale product
with the f32 sum; bias is added after all blocks.

Activation conversion occurs once per row/block per projection, outside the
output-channel loop. MoE retains its existing gather, activation/gate, bias,
routing and scatter semantics. Its separate FC projections currently convert
their activation independently, including gate and up; there is no cross-FC
conversion cache.

Execution uses the existing whole-operation Host workspace loan. A projection
needs `round_up(rows * ceil(K/32) * 34, 4)` activation bytes and, when both rows
and output channels exceed one, `rows * N * 4` column staging bytes. Empty rows
or output channels require neither region. MoE reserves the maximum complete
serial projection demand plus its existing separate FC banks and accumulator.
Standalone MatMul adds a disjoint `rows * N * 4` final-output staging region to
that complete projection layout and a separate packed-weight byte lane for
noncontiguous weights, plus separate A and bias conversion regions when needed.
These regions are simultaneously live. Dense hits initialize final-output and
needed input staging, while admission retains enough projection and packed-byte
capacity for a subsequent streamed fallback.
The byte lane is `round_up(N * ceil(K / block_elements) * block_bytes, 4)`
when packed_B needs copying, and zero for contiguous weights or empty rows.
Nonempty metadata preparation is Deferred: each launch resolves actual strides
before one complete admission. Cold hashing reads the validated logical source
directly; dense builders and streaming/Q8 consume the same admitted byte lane.
Dense-cache hits leave that lane untouched. No execution path materializes a
packed-weight Vec. A/bias conversion likewise uses admitted f32 regions:
`rows * K * 4` and `N * 4` bytes when copying/widening is needed, otherwise zero.
Contiguous aligned F32 inputs borrow their source directly. F16/BF16, strided and
unaligned F32 use the existing conversion implementation, including bulk half
conversion paths, with no input-sized Vec. Empty output validates descriptors
without converting inputs. No extra owner or admission callback is added.
No per-token, per-row, per-block or per-expert quota requests are added.
The existing initialized f32 scratch proof covers the byte loan, including its
rounded tail; every exposed activation block is overwritten before use.

Contiguous, aligned F32 input, router logits, optional router weights and FC
biases in BlockQuantizedMoE are borrowed through their final read. Strided or
unaligned sources convert into six disjoint regions of the same whole-operation
workspace. Only non-borrowable present sources consume conversion capacity;
optional holes consume none. These inputs can coexist across all serial experts,
so their capacities add to the projection/FC/accumulator/packed regions.
Routing scratch and expert grouping share one additional typed arena: with
`M = rows * min(k, experts)`, it holds M decisions and M stable bucket indices,
expert cursors/prefixes and TopK indices, k selected weights, and softmax storage
only when aggregation weights are absent. Twelve outer regions still use one
owner and one admission, with no per-input/expert quota operations. The typed
arena preserves usize/decision alignment; alignment padding is included in the
complete bound. Floating/routing payload Vecs and per-expert task Vecs are absent
from this kernel's execution path. Rank metadata allocations remain.
Score ordering and normalization finish before grouping. Stable buckets preserve
expert and token order without another router evaluation or global route sort.
Counts/prefix work and indirect indices have costs; no latency win is inferred
from allocation removal.
The arena is shared with ONNX integer QMoE. Decisions remain in score order;
expert grouping changes access indices only. QMoE retains each original decision
index as its contribution slot and keeps its final score-order accumulation.
A typed unique-expert/count view serves metrics and prefetch policy without
rebuilding a map or exporting workspace references to the loader worker.
 Runtime metadata validation retains the
op's F32-only interface; reuse of the widening helper does not enable half or
F64 MoE inputs. Projection banks and the final accumulator keep publication
after every source read and successful expert, including when Y overlaps one of
these sources. These input borrows add no cache, pool or quota operations.

Q8 validates its complete workspace before materializing input payloads.
Missing, short or misaligned loans fail; precision never changes to recover.
Arithmetic failures can dirty private scratch/staging but do not publish a
partial tensor. A new prepared execution can reuse the same storage safely.
Q8 never expands weights into the dense-f32 cache, even with a large budget.
Default `float32` retains the existing dense-cache and decoded-row fast paths.

This opt-in mode can change model predictions: the
[numerical study](../benchmarks/packed-q8-dot-contract/README.md) includes a
two-channel argmax reversal. It is not ggml numerical parity, a lossless
optimization or a measured speedup. The initial integer dots are portable Rust
loops using the existing Rayon execution pool. Complete scratch demand may
increase for large groups; no universal memory or latency improvement is
claimed. CUDA execution and model-quality evaluation require separate evidence.
### q8_k

`q8_k` uses ggml `block_q8_K` activations. Each row splits into 256-value
blocks (partial blocks are zero padded). The first value with the largest
magnitude supplies the signed `max`; `iscale = -127 / max`, codes are
`min(127, nearest_int(iscale * x))` with ties to even, `d = 1 / iscale` is
stored as little-endian f32, followed by 256 signed byte codes and 16
little-endian i16 sums of consecutive 16-code groups. All-zero blocks and
blocks whose reciprocal calculation overflows are all-zero on the wire.
Non-finite activations produce actionable errors.

`nxrt_quantization::q8_k::Q8KBlock` borrows one exact 292-byte block to read
its scale, signed codes and group sums. `nxrt_quantization::q8_k::encode_row`
writes the same wire layout into caller-supplied storage; native CPU uses the
shared encoder with AVX2 specialization for full blocks when available.

Per weight super-block, Q2_K computes exact i32 `S = sum_g scale_g * dot_g`
and `M = sum_g min_g * bsum_g` over its sixteen 16-value groups. Each group's
scale is stored in the low nibble and its minimum in the high nibble. Q4_K
and Q5_K instead use eight 6-bit sub-block scales and minimums, with
`M = sum_j min_j * (bsum_2j + bsum_2j+1)`. These formats add
`(a.d * w.d) * S - (a.d * w.dmin) * M` in f32. For explicit `q8_k` on
little-endian AArch64 with dot-product support, CPU Q2_K and Q4_K unpack
the original weights in registers and use SDOT for single outputs and
four-output tiles. Both keep the scalar f32 operation order and need no
weight repack. AArch64 without dot-product support retains the scalar path.
Q6_K adds `(a.d * w.d) * S`
with `S = sum_g scale_g * (dot_g - 32 * bsum_g)` over its sixteen signed
16-value groups. Blocks accumulate in K order from +0, then bias is added.
Scalar and AVX2 implementations produce bit-identical results. Activation
storage is `rows * ceil(K / 256) * 292` bytes, plus the same column staging as
`q8_0`. Activation quantization and integer sums follow ggml, but the f32
combination order is this runtime's, so outputs are not bit-identical to
llama.cpp and differ from `float32`.

