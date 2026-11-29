# CPU floating projection precision

CPU `MatMul`, `Gemm`, `com.microsoft::FusedMatMulBias` and
`com.microsoft::FusedGemm` use F64 arithmetic when a floating participant is
F64. They read original tensor storage through its actual shape, strides and
byte offset, accumulate in F64, and convert only when storing the declared
output. Ordinary F32 and half-precision backend dispatch remains unchanged.
The F64 implementation is portable scalar code; this is a correctness contract,
not a claim of optimized F64 throughput.

The shape and attribute contracts remain those of
[ONNX MatMul](https://onnx.ai/onnx/operators/onnx__MatMul.html) and
[ONNX Gemm](https://onnx.ai/onnx/operators/onnx__Gemm.html): vector promotion,
leading-dimension broadcasting, transposition, alpha/beta and compatible bias.
Gemm still enforces the actual revision's rank/type relationships, including its
opset-29 ND contract. Existing standalone mixed-floating extensions before
opset 29 do not change ONNX schema conformance or the shipped ORT ABI surface.

F64 constants do not enter the F32 conversion/transpose/panel caches. The graph
predictor excludes nodes with a declared F64 participant from retained F32
materialization estimates. Existing half-to-F32 preparations retain their real
Host grants, shared-node ownership and pressure/retry behavior.

Disjoint output storage needs no matrix-sized staging allocation. A possible
input/output overlap uses an exact `8 * output_elements` F64 workspace before
any output is written. Metadata-only planning returns `Deferred`; planning
against the actual live views resolves the requirement and the executor admits
its ordinary step-scoped Host workspace. No kernel-owned payload Vec or
unfunded retry is introduced. Direct EP callers must prepare/pass this workspace
for overlapping views; missing, short or misaligned workspace fails before
writes. Bounding address intervals are conservative for interleaved strided
views. Gemm with beta zero excludes C from its actual read set, so an unread
C/output overlap does not require staging.

Standalone F64 `Relu` uses the same domain and workspace boundary as the fused
projection epilogue. Finite values above/below the F32 range remain finite and
nonzero where the declared F64 output permits; NaNs propagate. This preserves
F64 fused/unfused semantics without changing the existing F32/half fast paths.

These kernels preserve the declared projection contracts. This does not claim
that every other CPU floating operator has an F64 implementation, or complete
automatic LoRA application/format/HTTP compatibility.

## Fused operator precision boundaries

The CPU convenience fusions `FusedMatMulBias` and `FusedGemm` represent
`MatMul -> Add` and `MatMul -> Add -> Relu`. Each original ONNX output has its
own declared dtype. A half-precision MatMul therefore rounds before Add reads
it, even when a wider accumulator keeps that intermediate in registers. Add
similarly publishes its dtype before Relu. The fused kernels preserve these
boundaries in their existing result storage, without a new tensor allocation.
Homogeneous F64 already retains that precision throughout the existing wide
path. Standalone mixed-floating fused extensions keep their established wider
expression contract; the optimizer cannot substitute them for a source chain
with different intermediate types. A single ONNX Gemm keeps its existing
alpha/beta/bias semantics.

The generic optimizer admits these fusions when their declared participants
and intermediates share an implemented floating dtype. Different or unknown
intermediate types, and nonfloating arithmetic, retain their original operators
and validation. This does not remove any standalone operator dtype capability.
A missing precision contract cannot silently erase an operator boundary.

The type rule agrees with the official ONNX reference
[MatMul](https://github.com/onnx/onnx/blob/main/onnx/reference/ops/op_matmul.py)
and [Add](https://github.com/onnx/onnx/blob/main/onnx/reference/ops/op_add.py)
implementations. The `projection_rounding_boundaries` Session integration
fixture checks independent F16/BF16 bit oracles, half intermediate overflow and
F64 extremes while positively proving the actual CPU fusion remains present.
Source definitions require revision-bound execution receipts; they are not a
claim that every backend or mixed-type fusion has been validated.
