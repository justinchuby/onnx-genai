# `com.microsoft` Domain Contract & Pre-EP Lowering

This document defines the durable repository contract for the `com.microsoft`
operator domain across importers, device-independent optimizers, sessions, and
Execution Providers (see [`RULES.md`](../../RULES.md) §2 and
[`CRATE_BOUNDARIES.md`](CRATE_BOUNDARIES.md)).

## 1. Policy

1. **Ingress-only legacy compatibility domain.**
   `com.microsoft` exists solely to accept existing ONNX Runtime contrib models
   at model ingress, with `com.microsoft::EPContext` retained as the ONNX
   Runtime precompiled-context interchange container (see
   [`ORT2.md`](ORT2.md) §55).
   - Never add new operators to `com.microsoft`.
   - Never extend existing `com.microsoft` operator schemas.
   - Never emit `com.microsoft` nodes from importers (`onnx-torch-importer`,
     `nxrt-mobius`) or device-independent optimization passes.

2. **Pre-EP lowering to standard ONNX.**
   Before handing a graph to Execution Providers, the device-independent
   optimization stage runs `nxrt_optimizer::MicrosoftDomainLowering` to
   rewrite eligible `com.microsoft` operators into exact standard `ai.onnx`
   (opset 17–29) operators—or `pkg.torch.aten` (opset 1, with a portable
   model-local `FunctionProto` when exported) when no standard ONNX operator
   exists (such as linear algebra decompositions and matrix inversion).

   Setting session option `"optimization" = "none"` remains a strict no-op
   escape hatch for differential testing, diagnostics, and legacy kernel
   conformance.

3. **EP-side fusion of standard ONNX for zero performance regressions.**
   Execution Providers must not depend on `com.microsoft` operators being
   present in the graph to hit fast paths. Instead, each EP matches and fuses
   standard ONNX subgraphs inside its own claim/compile passes using
   `nxrt-ir::pattern` / `RecognitionRule` into standard fused ops or
   private `pkg.nxrt._private` kernels so throughput and latency match or
   exceed legacy `com.microsoft` paths.

   Standalone CUDA recovers biased GELU and GEMM epilogues in
   `pkg.nxrt._private.cuda`. The ORT plugin still uses the corresponding
   `com.microsoft` operators inside its compile rewrite, which requires an
   advertised descriptor and shape plan. The private operators require
   in-memory rewrite provenance, are not advertised by the plugin, and are not
   emitted for EPContext export. Recovered biased GELU uses the same FP32
   operations as standalone CUDA `Add` and `Gelu`; directly dispatched contrib
   GELU retains its existing arithmetic.

4. **Phased retirement of legacy EP-side `com.microsoft` kernels.**
   Existing EP kernels for non-trivial contrib ops (`MatMulNBits`,
   `GroupQueryAttention`, `PagedAttention`, `QMoE`, `SkipLayerNormalization`,
   etc.) remain supported while models still carry them and are phased out only
   once equivalent standard-ONNX lowering plus EP-side fusion achieves verified
   numerical parity with no performance regression. Lowerable ops are lowered
   immediately before EP handoff.

## 2. Pre-EP Lowering Table (`MicrosoftDomainLowering`)

`MicrosoftDomainLowering` runs inside `OptimizationLevel::All` before
`StandardOpFusion` and before EP claim/compile:

```text
GroupedMatMulTransposeFusion
  → ConstantFolding
  → DeadNodeElimination
  → MicrosoftDomainLowering
  → StandardOpFusion
  → ConstantFolding
  → DeadNodeElimination
```

Every rewrite preserves closed semantics, output value identities, attributes,
optional outputs, and legacy opset pinning (reusing `StandardOpFusion`'s
opset-pinning discipline and respecting single-opset `EPContext` export guards
when `allow_opset_bump = false`):

| Ingress op (`com.microsoft` opset 1) | Lowered target | Required opset | Guards / exactness notes |
| --- | --- | --- | --- |
| `Gelu(X)` | `ai.onnx::Gelu(X, approximate="none")` | `""` @ 20 | 1-to-1 |
| `FastGelu(X[, bias])` | `[Add(X, bias) →] ai.onnx::Gelu(·, approximate="tanh")` | `""` @ 20 | 1-to-1 for all float dtypes when `bias` is absent; the biased form requires matching `Float32`/`Float64` dtypes and a last-axis vector. If the widths cannot be proven equal statically, `Shape(X, start=-1)` and `Reshape` enforce equality before `Add`. |
| `BiasGelu(X, bias)` | `Add(X, bias) → ai.onnx::Gelu(·, approximate="none")` | `""` @ 20 | Same bias geometry and dtype guard as `FastGelu`, preserving narrow FP32 intermediate precision and refusing wider ONNX broadcasting; CUDA recovers a single launch for FP32 via `CudaBiasGeluFusion` |
| `Silu(X)` | `ai.onnx::Swish(X, alpha=1.0)` | `""` @ 24 | 1-to-1 |
| `ScaledSiLU(X[, scale], alpha=1.0)` | `[Cast(f32) →] Mul(X, factor) [→ Cast] → Swish(·, alpha=1.0)` | `""` @ 24 | Preserves exact FP32 multiply precision before rounding `z` to `X`'s dtype for narrow FP16/BF16 inputs with FP32 scale or `alpha != 1.0`. Drift's narrow Swish executes the standard function's storage rounding at `CastLike`, `Mul`, and `Sigmoid` before the final multiply. |
| `BiasAdd(X, bias, skip)` | `Add(Add(X, bias), skip)` | `""` @ 13 | Requires exact `[N, S, C]` / `[C]` / `[N, S, C]` geometry (`bias[0] == X[2]`, `skip.shape == X.shape`) so invalid broadcasts are not silently accepted |
| `LayerNormalization(X, scale[, B])` | `ai.onnx::LayerNormalization` | `""` @ 17 | Requires absent or `FLOAT` (`1`) `stash_type` and matching `Float32` stats outputs |
| `SimplifiedLayerNormalization(X, scale)` | `ai.onnx::RMSNormalization` | `""` @ 23 | Only when `inv_std_var` output 1 is absent/unused (including recursive lexical captures) and `stash_type` is absent or `FLOAT` (`1`) |
| `SkipLayerNormalization(X, skip, gamma[, beta[, bias]])` | `sum = Add(Add(X, skip), bias)` (or `Add(X, skip)`) → `ai.onnx::LayerNormalization(sum, gamma[, beta])` | `""` @ 17 | Requires explicit `epsilon` (avoiding CPU `1e-12` vs CUDA `1e-5` default drift) and `Float32`/`Float64` (keeps narrow FP16/BF16 intact to preserve FP32 accumulation precision); preserves lexically captured outputs |
| `SkipSimplifiedLayerNormalization(X, skip, gamma[, bias])` | `sum = Add(Add(X, skip), bias)` (or `Add(X, skip)`) → `ai.onnx::RMSNormalization(sum, gamma)` | `""` @ 23 | Requires unused `mean`/`inv_std_var` (including recursive lexical captures) and `Float32`/`Float64` (keeps narrow FP16/BF16 intact); CUDA also re-fuses standard `Add → RMSNormalization` via `CudaSkipRmsNormFusion` (BF16, 1-D `[hidden]` scale) and `CudaSkipRmsNormMatMulFusion` (FP16, slot-0 activation consumers) |
| `RotaryEmbedding(X, pos, cos, sin)` | `ai.onnx::RotaryEmbedding(X, cos, sin, pos)` | `""` @ 23 | Reorders inputs and widens INT32 positions to INT64. Proves opset-23 geometry (rank-2 `[B, S]` positions with rank-2 caches, or absent positions with rank-3 caches, and `num_heads > 0` for 3-D `X`); declines 1-D scalar-start positions and non-standard `scale` / `is_packed_batching` |
| `LinearAttention(...)` | `ai.onnx::LinearAttention(...)` | `""` @ 29 | Declines positive `v_num_heads != kv_num_heads` (stripping redundant `v_num_heads`), inverse GQA, contrib-only packed-key layouts, and non-standard attrs/arity/dtypes |
| `FusedMatMul(A, B)` | `[Transpose]` → `ai.onnx::MatMul` [→ `Mul(·, alpha)`] | `""` @ 13 | Uses `nxrt_ir::matmul::fused_operand_axes`; requires known operand ranks when transposing. For non-unit FP16/BF16 scaling, encode the scale as FP32 after rounding to the original dtype, widen operands, then narrow once after scaling the FP32 product |
| `FusedMatMulBias(A, B, bias)` | `Add(MatMul(A, B), bias)` | `""` @ 13 | CPU re-fuses via `OpFusion`; CUDA `bench-tuning` builds can recover FP32 single-launch cuBLASLt `FusedMatMulBias` with `ONNX_GENAI_CUDA_ENABLE_FUSED_GEMM_FUSION=1` (off by default so capturable 2-D `MatMul` chains keep CUDA graph capture and FP16/BF16 rounding is preserved) |
| `FusedGemm(A, B, bias)` | `Relu(Add(MatMul(A, B), bias))` | `""` @ 13 | CPU re-fuses via `OpFusion`; CUDA has the same `bench-tuning` opt-in for FP32 cuBLASLt `FusedGemm` |
| `Inverse(X)` | `pkg.torch.aten::linalg_inv(X)` | `pkg.torch.aten` @ 1 | Only when `MatrixOp::from_node` succeeds and `allow_opset_bump = true` (skipped in single-opset `EPContext` export where no portable `FunctionProto` fallback is attached) |

Unlowered `com.microsoft` ops — including `EPContext`, `MatMulNBits`,
`GroupQueryAttention`, `PagedAttention`, `QMoE`, `CDist`, `QuickGelu` (whose
legacy `-inf → 0` contract diverges from standard `ai.onnx::Swish`'s
`-inf * 0 = NaN`), narrow FP16/BF16 fused skip/bias-GELU ops pending bit-exact
EP recovery, and any op whose attributes/outputs/shapes fall outside the
standard ONNX schema — are left untouched and continue to dispatch to existing
compatibility kernels. On CPU, direct contrib `Gelu` and lowered standard
`Gelu` share one execution kernel; the exact-only contrib factory remains for
opset-pinned graphs and `optimization=none`.

### Legacy CPU gate/up projection fusion

For imported graphs that still use `MatMulNBits`, the CPU EP has an
opt-in pass (`ONNX_GENAI_PROJECTION_FUSION=1`) for compatible 4-bit gate/up
projections that share an activation and feed a SiLU gate followed by a
multiply. It combines constant packed weights and scales at graph build
time, runs one wider projection, then splits the result back into the gate
and up values. This saves a separate projection invocation but requires
memory for the combined initializers.

The pass skips projections with explicit zero points, group indices, or
biases. It does not merge sibling Q/K/V projections. The
[original proposal](../archive/quantization/PROJECTION_FUSION.md) discusses
those broader designs; portable exporters should follow the domain policy
above.
