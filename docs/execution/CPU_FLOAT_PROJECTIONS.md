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
