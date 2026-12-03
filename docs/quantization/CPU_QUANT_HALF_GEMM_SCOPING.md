# CPU quantized and half GEMM scope

The CPU EP now uses native kernels without `mlas-sys` or an optional MLAS
feature. Changes to quantized and half GEMM belong in the native implementations
and need independent numerical, dispatch, and governed workspace validation.

The [pre-removal scoping study](2026-12-03-CPU_QUANT_HALF_GEMM_SCOPING.md) preserves the original alternatives
and measurements. Its suggestions to extend the removed MLAS integration are
historical, not the current implementation plan. See
[current validation](../performance/CPU_MLAS_MIGRATION.md).
