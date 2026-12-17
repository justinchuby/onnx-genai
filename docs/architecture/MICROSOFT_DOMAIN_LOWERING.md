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
     `onnx-genai-mobius`) or device-independent optimization passes.

2. **Pre-EP lowering to standard ONNX.**
   Before handing a graph to Execution Providers, the device-independent
   optimization stage runs `onnx_runtime_optimizer::MicrosoftDomainLowering` to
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
   `onnx-runtime-ir::pattern` / `RecognitionRule` into standard fused ops or
   private `pkg.nxrt._private` kernels so throughput and latency match or
   exceed legacy `com.microsoft` paths.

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
| `FastGelu(X[, bias])` | `[Add(X, bias) →] ai.onnx::Gelu(·, approximate="tanh")` | `""` @ 20 | 1-to-1 when `bias` absent; `Add` + `Gelu` when `bias` present |
| `BiasGelu(X, bias)` | `Add(X, bias) → ai.onnx::Gelu(·, approximate="none")` | `""` @ 20 | Exact `Erf` GELU over biased sum |
| `QuickGelu(X, alpha=1.702)` | `ai.onnx::Swish(X, alpha)` | `""` @ 24 | Preserves `alpha` (default `1.702`) |
| `Silu(X)` | `ai.onnx::Swish(X, alpha=1.0)` | `""` @ 24 | 1-to-1 |
| `ScaledSiLU(X[, scale], alpha=1.0)` | `Swish(Mul(X, factor), alpha=1.0)` (or `Swish(X)` if unscaled) | `""` @ 24 | `factor` is runtime `scale` (cast to `X`'s dtype if needed) or scalar `alpha` |
| `BiasAdd(X, bias, skip)` | `Add(Add(X, bias), skip)` | `""` @ 13 | Preserves `(X + bias) + skip` evaluation order |
| `LayerNormalization(X, scale[, B])` | `ai.onnx::LayerNormalization` | `""` @ 17 | Preserves `axis`, `epsilon`, `stash_type`, and optional `Mean`/`InvStdDev` outputs |
| `SimplifiedLayerNormalization(X, scale)` | `ai.onnx::RMSNormalization` | `""` @ 23 | Only when optional `inv_std_var` output 1 is absent/unused |
| `SkipLayerNormalization(X, skip, gamma[, beta[, bias]])` | `sum = Add(Add(X, skip), bias)` (or `Add(X, skip)`) → `ai.onnx::LayerNormalization(sum, gamma[, beta])` | `""` @ 17 | Wires optional `mean`, `inv_std_var`, and `input_skip_bias_sum` (output 3 → `sum`) |
| `SkipSimplifiedLayerNormalization(X, skip, gamma[, bias])` | `sum = Add(Add(X, skip), bias)` (or `Add(X, skip)`) → `ai.onnx::RMSNormalization(sum, gamma)` | `""` @ 23 | Only when optional `mean`/`inv_std_var` outputs (1, 2) are absent/unused; wires output 3 → `sum` |
| `RotaryEmbedding(X, pos, cos, sin)` | `ai.onnx::RotaryEmbedding(X, cos, sin, pos)` | `""` @ 23 | Reorders inputs; skips if non-standard attrs (`scale != 1.0`, `is_packed_batching != 0`, unknown attrs) are present |
| `LinearAttention(...)` | `ai.onnx::LinearAttention(...)` | `""` @ 29 | Only when `Heads::from_node(node, Some(29))`, `update_rule`, arity, and standard attrs/dtypes strictly satisfy opset 29 (skips inverse-GQA and contrib-only layouts) |
| `FusedMatMul(A, B)` | `[Transpose(A)]`, `[Transpose(B)]` → `ai.onnx::MatMul` [→ `Mul(·, alpha)`] | `""` @ 13 | Uses `onnx_runtime_ir::matmul::fused_operand_axes`; requires known operand ranks when transposing |
| `FusedMatMulBias(A, B, bias)` | `Add(MatMul(A, B), bias)` | `""` @ 13 | Standard `MatMul` + `Add` (EPs re-fuse into their fast bias-epilogue GEMM) |
| `FusedGemm(A, B, bias)` | `Relu(Add(MatMul(A, B), bias))` | `""` @ 13 | Standard `MatMul` + `Add` + `Relu` (EPs re-fuse into their fast GEMM+ReLU) |
| `Inverse(X)` | `pkg.torch.aten::linalg_inv(X)` | `pkg.torch.aten` @ 1 | Only when `MatrixOp::from_node` succeeds (1 input, 1 output, no attrs) |

Unlowered `com.microsoft` ops (such as `EPContext`, `MatMulNBits`,
`GroupQueryAttention`, `PagedAttention`, `QMoE`, `CDist`, or any op whose
attributes/outputs fall outside the standard ONNX schema) are left untouched
and continue to dispatch to existing compatibility kernels.
