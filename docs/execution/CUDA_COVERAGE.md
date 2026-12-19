# CUDA Execution Provider — Op Coverage & Library Mapping

**Crate:** `nxrt-ep-cuda` · **Target:** NVIDIA Hopper (SM90, H100/H200) ·
**Backend stack:** `cudarc` plus dynamic-loaded cuBLASLt, cuFFT, cuDNN, and NVRTC.

This is the **roadmap and source of truth** for which ops the CUDA EP covers,
which off-the-shelf library backs each one, and which ops justify a custom fused
kernel. It follows the governing directive
(`.squad/decisions/inbox/coordinator-cuda-kernel-strategy.md`) and RULES.md #4:

> **Library-first.** Use cuBLAS/cuBLASLt (GEMM), cuDNN (conv/pool/softmax/norm/
> activations), CUTLASS (fused-epilogue GEMM), thrust/cub (reductions, scan,
> sort, topk). Write a **custom kernel only** when nothing off-the-shelf covers
> the op *or* we can measurably beat the library via fusion. **PyTorch-class
> fast. Coverage must be full.**

The **coverage reference set** is the CPU EP registry
(`crates/nxrt-ep-cpu/src/kernels/mod.rs::build_cpu_registry`): the CUDA
EP should ultimately cover the same ops the runtime emits. This matrix is
model-agnostic (RULES.md #2) — every op is shape-/dtype-/attribute-driven.

---

## Running the GPU tests at all

Do not copy a test-file count into this document. The inventory is derived from
the source tree by the same script that polices the tests:

```powershell
python .github/scripts/verify_cuda_test_honesty.py --source-scan
```

The command prints the current number of CUDA test targets. It scans both
`nxrt-ep-cuda/tests` and `nxrt-cuda-memory/tests`, and fails if
either directory contributes no targets. Keeping the enumeration in that guard
prevents a moved or newly added `*_gpu.rs` file from making a prose count stale.

The tests are ignored when `gpu-tests` is disabled. Where a GPU is expected,
enable `gpu-tests` and set `NXRT_REQUIRE_CUDA=1`; otherwise a missing runtime
could make a hardware lane look green without executing device code.

### Point the loader at the wheels

No system CUDA toolkit or `nvcc` is needed. Install the repository's
driver-compatible CUDA 13.1 development set rather than a CUDA 12 package line:

```powershell
python -m pip install -r requirements-cuda-dev.txt
$env:NXRT_CUDA_WHEEL_ROOTS = "<site-packages directory containing nvidia>"
```

The runtime headers needed by NVRTC, including `cuda_fp16.h` and
`cuda_bf16.h`, come from `nvidia-cuda-runtime`. The loader may still probe
CUDA 12 library filenames so one binary can discover compatible deployments;
that compatibility discovery is not the supported development package line.

The component `bin` (Windows) or `lib` directories on the loader path work too;
the environment variable is just the explicit form.

### M5: parked Native CUDA checkpoint acceptance

For an all-CUDA graph, each node's registered factory declares whether it owns
portable semantic state. Verified GGUF calls use the same specialization as
kernel creation. Stateless kernels need no state payload, while CUDA random
kernels preserve their node-local RNG counters without a device transfer.
Unregistered nodes and mixed-provider scopes do not certify portable state.

On a Linux NVIDIA host, use the CUDA 13 configuration above. Check out the
integrated candidate (`33e242db7` for the initial M5 acceptance) and run these
untimed production-path assertions on an idle GPU. Each selector must report
one passing test, not zero selected or one ignored.

```bash
export CUDA_VISIBLE_DEVICES=0 ONNX_GENAI_CUDA_DEVICE=0 NXRT_REQUIRE_CUDA=1
scripts/hostlock.sh run --reason "M5 CUDA lifecycle assertions" --wait -- bash -eu -c '
  cargo test --release -p nxrt-engine --features gpu-tests,cuda-13000 \
    --test native_cuda_default_off_state_capture_gpu \
    parked_named_cuda_checkpoint_restores_original_capture_bindings -- --exact --nocapture
  cargo test --release -p nxrt-engine --features gpu-tests,cuda-13000 \
    --lib engine::native_session_snapshot::tests::parked_cuda_restore_fence_failure_quarantines_only_parked_owner \
    -- --exact --nocapture
'
```

The first test requires replay on the original bindings after a named-session
switch and restore. The second distinguishes clean rollback from quarantine
after an injected post-write fence failure. Compilation and source scans do
not satisfy either assertion.

For the **normal Engine throughput** comparison, build
`cargo build --release -p nxrt-bench --features native-cuda --bin profile_native`
at both the candidate and its comparison base (`e96c619dcc` for the initial
acceptance). Retain separate binaries and export their absolute paths as `HEAD_BIN`
and `BASE_BIN`. Export `MODEL` as the absolute path to the same fully resident,
Native-compatible ONNX package on both sides (metadata, tokenizer, weights, and
context for 8,192 prompt tokens plus generation). Run from the candidate checkout:

```bash
scripts/hostlock.sh run --reason "M5 CUDA paired Engine throughput" --wait -- bash -eu -c '
  common=(--pipeline --model "$MODEL" --backend native --ep cuda
          --prompt-file crates/nxrt-bench/testdata/long-prompt.txt)
  for pair in 1 2 3 4; do
    bins=("$BASE_BIN" "$HEAD_BIN")
    if (( pair % 2 == 0 )); then bins=("$HEAD_BIN" "$BASE_BIN"); fi
    for bin in "${bins[@]}"; do
      printf "\npair=%s binary=%s\n" "$pair" "$bin"
      nvidia-smi --query-gpu=index,uuid,utilization.gpu,clocks.sm --format=csv
      "$bin" "${common[@]}" --prefill-sweep 1024,4096,8192
      "$bin" "${common[@]}" --steady --prompt-tokens 1024 --tokens 128 \
        --decode-skip 16 --warmups 2 --runs 5
    done
  done
'
```

Keep the lock across all pairs. Check for competing work and stable clocks
before measuring; discard contaminated pairs. Record both revisions, package
checksum, GPU and driver, graph and residency settings, actual token counts,
medians and spread. The prefill sweep forces a cold request and rejects cache
hits; steady decode uses the warm cache and excludes the first 16 output
tokens. Neither measures checkpoint creation, fenced restore latency, nor
incremental peak or retired device memory. Those require a separate timed
named-session lifecycle harness.

### Make a skip visible

```
NXRT_REQUIRE_CUDA=1
```

Set it wherever a GPU is supposed to exist. `suite_canary_gpu.rs` then fails —
with the likely cause and the fix — instead of the whole suite quietly passing.
Left unset it is a no-op, so CPU-only machines are unaffected.

There is no GPU runner in CI today; the CUDA lanes compile only. So this is a
developer-machine guard, and the reason the flag exists rather than the check
being unconditional.

---

## Backend legend


| Tag | Backend | When it is the right choice |
|-----|---------|-----------------------------|
| **cuBLASLt** | `cudarc::cublaslt` (`blas.rs`) | GEMM / batched GEMM, incl. fused bias/act epilogues (`CUBLASLT_EPILOGUE_*`). |
| **cuFFT** | dynamically loaded NVIDIA cuFFT (`cufft.rs`) | Batched Fourier transforms over caller-owned EP workspace. |
| **cuDNN** | `cudarc` `cudnn` feature | conv, pooling, softmax, activations, batch/instance/layer norm, LRN. Vendor-tuned, PyTorch's own backend. |
| **CUTLASS/CuTe** | NVRTC-compiled device templates | GEMM epilogue fusions cuBLASLt can't express; flash-attention-class kernels. |
| **thrust/cub** | `cudarc` (device primitives) | reductions, cumsum/scan, sort, topk, argmax. |
| **NVRTC-custom** | runtime-compiled `extern "C"` kernel (`nvrtc_function`) | pointwise elementwise / activation chains, fused norm+residual, RoPE — cases with **no library** or a **fusion win**. |
| **memcpy** | driver D2D copy / view rewrite | pure data-movement ops (no arithmetic). |

Custom kernels are compiled via **NVRTC at runtime** (cudarc dynamic-loading) —
there is **no `nvcc` / `build.rs`** in this crate, so `cargo build` needs no CUDA
toolkit (the driver, cuBLASLt, and NVRTC are `dlopen`'d at run time).

---

## Coverage matrix (reference set = CPU EP registry)

Status: **✅ implemented** on CUDA today · **⏳ next** (clear library mapping,
not yet wired) · **🔬 custom** (needs a fused NVRTC/CUTLASS kernel).

<!-- CUDA_COVERAGE_MATRIX_START -->

### GEMM family

| Op | Domain | Status | Backend | Notes / justification |
|----|--------|--------|---------|-----------------------|
| `MatMul` | `` | ✅ | **cuBLASLt** | Dense rank ≥ 2 with N-D batch broadcasting, f32/f16/bf16, true-fp32 accum (`matmul.rs`); rank-1 promotion pending. |
| `Einsum` | `` | ✅ | **canonical semantic/index plan + cuBLASLt / generic NVRTC / zero-copy views** | Exhaustive native CUDA execution for every legal homogeneous numeric expression: Einsum-12 f16/f32/f64 and signed/unsigned 8/16/32/64-bit integers, plus BF16 only under Einsum-28. The capture-safe GenericNative kernel handles arbitrary operand count, strides, diagonals, broadcast products, named/reduced ellipses, reductions, scalars, zero extents, and arbitrary output order without host materialization or exponential intermediates. Bounded exact-DP/greedy trees use reusable device temporaries and eligible f32 binary steps use cuBLASLt; direct contiguous f16/f32 GEMM/BMM and zero-copy view paths remain fast paths. |
| `Gemm` | `` | ✅ | **cuBLASLt** + NVRTC bias | f32, including Gemm-29 vector and N-D A. Shared rank-2 B; contiguous rows use one GEMM, and a real trailing-axis transpose across multiple batches uses strided-batched GEMM. C broadcasts to the full output. |
| `FusedMatMulBias` | `com.microsoft` | ✅ | **cuBLASLt** `CUBLASLT_EPILOGUE_BIAS` | Dense rank-2 f32/f16/bf16 with an exact per-N bias vector; bias add is fused into GEMM with no elementwise pass. |
| `FusedGemm` | `com.microsoft` | ✅ | **cuBLASLt** `CUBLASLT_EPILOGUE_{BIAS,RELU_BIAS,GELU_BIAS}` | Dense rank-2 f32/f16/bf16; transA/transB and α. CUDA 13's `GELU_BIAS` is the tanh/0.044715 GELU approximation (H200 output differs from exact-erf at the expected ~2.2e-4 for x=1.5); cuBLASLt exposes no exact-erf selector, so this deliberately follows the vendor epilogue rather than adding a separate pass. Bias must be per-N and `beta=1` because `BIAS_POINTER` is unscaled; other β values fail explicitly. Missing `activation` defaults to Relu for the repository optimizer's existing `FusedGemm` contract; empty/Identity selects plain BIAS. |
| `MatMulNBits` | `com.microsoft` | ✅ | **NVRTC-custom + cuBLASLt** | Supports optional packed zero points, group indices, and fused per-N bias. The native optimizer also lowers eligible standard FP32 `DequantizeLinear` → `MatMul` RHS patterns to a single packed GEMV that rounds each decoded weight before accumulation. |
| `QMoE` | `com.microsoft` | ✅ | **NVRTC grouped block-dequant expert GEMV/GEMM** | Single-GPU resident: exact ORT expert-major affine INT1/INT2/INT4/INT8 layouts, optional packed zero points and expert biases, top-k routing/normalization, Relu/Gelu/Silu/Identity and fused or separate-gate SwiGLU. Decode uses per-route GEMV; prefill counts and prefix-groups routes by expert, gathers contiguous rows, runs a tiled dequant-GEMM for experts with at least two tokens, then deterministically combines weighted route outputs. f32/f16/bf16 activations use f32 accumulation; the other T-typed float operands (router_probs, fc1/fc2/fc3 scales, expert biases, and the optional aggregation weights) may independently be f32 or the same half type as the input — matching ORT's single type parameter `T` — and any half operand is losslessly widened to f32 before the unchanged f32 routing/dequant kernels run, so an all-fp16 fused QMoE export runs natively and the pure-f32 path stays byte-identical. tile width, shared-memory fallback, launch width, and saturation grid derive from detected device limits. Native IQ/MXFP4 blocks remain explicitly unsupported because the ORT QMoE affine inputs cannot encode those layouts; they require a block-quantized MoE operator. Weight paging/prefetch and expert-parallel sharding are deferred. |

### Convolution

| Op | Domain | Status | Backend | Notes / justification |
|----|--------|--------|---------|-----------------------|
| `Conv` | `` | ✅ | **cuDNN** | 2-D dense NCHW f32/f16/bf16; strides, dilation, groups, symmetric explicit padding, `VALID`, symmetric `SAME_UPPER`/`SAME_LOWER`, and optional fused channel bias. Asymmetric padding is rejected explicitly. Fused bias+identity forces `CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM`; other paths use v7 heuristics and queried workspace. |

### Pooling

| Op | Domain | Status | Backend | Notes / justification |
|----|--------|--------|---------|-----------------------|
| `MaxPool` | `` | ✅ | **cuDNN** `cudnnPoolingForward` | 2-D NCHW f32/f16/bf16; kernel, strides, symmetric explicit padding, `VALID`, and symmetric `SAME_UPPER`/`SAME_LOWER`. `ceil_mode=1`, dilated pooling, `storage_order`, asymmetric padding, and the optional ONNX Indices output are rejected explicitly. |
| `MaxUnpool` | `` | ✅ | **NVRTC scatter** | Opsets 9/11 support f16/f32/f64; opset 22 adds bf16. Uses full row-major Int64 indices and an optional full output shape; duplicate indices select the last source as in the ONNX reference. Eager CUDA only: reads index-validation status before writing output. |
| `AveragePool` | `` | ✅ | **cuDNN** / **NVRTC** | Unit dilation keeps the 2-D NCHW cuDNN path (symmetric padding and floor mode only). Non-unit dilation uses a native N-D CUDA kernel (opset ≥19), with explicit or automatic padding, ceil mode, and both divisors. Contiguous f32/f16, plus bf16 in opset ≥22; f64 is not supported. |
| `LpPool` | `` | ✅ | **NVRTC-custom** | N-D Lp window reduction with positive integer `p`, strides, dilation, explicit/automatic padding, and `ceil_mode`. f16/f32/f64 since opset 18; bf16 since 22. f16 and bf16 accumulate in f32; f64 stays in f64 (`pooling.rs`). |
| `GlobalAveragePool`, `GlobalMaxPool`, `GlobalLpPool` | `` | ✅ | **NVRTC block reduction** | Arbitrary-rank NCHW-style f32/f16/bf16 global spatial reduction. Average, max, and integer-`p` Lp semantics match the CPU EP (`global_reduction.rs`). |
| `MaxRoiPool` | `` | ✅ | **NVRTC-custom** | NCHW f16/f32/f64 and bf16 from opset 22; quantized ROI bins, clipping, and zero-filled empty bins. Device ROI validation reads back a status word, so CUDA graph capture is not supported. |

### Elementwise — unary / activations

| Op | Domain | Status | Backend | Notes |
|----|--------|--------|---------|-------|
| `Relu`, `Sqrt`, `Erf`, `Tanh`, `Sigmoid` | `` | ✅ | **NVRTC-custom** | f32/f16/bf16; half storage widens to f32 compute and narrows once on store (`elementwise.rs`). |
| `Gelu` | `` | ✅ | **NVRTC-custom** | Standard-domain opset-20 exact or tanh-approximate GELU for f16, bf16, f32, and native f64 (`elementwise.rs`). |
| `SwiGLU`, `GeGLU` | `` | ✅ | **NVRTC-custom** | Opsets 28/29 respectively; identical input shapes, no broadcasting. f16/bf16/f32/f64. |
| `Expm1`, `Log1p` | `` | ✅ | **NVRTC-custom** | Opset 29; f16/bf16/f32/f64. Stable small-value math in the elementwise kernel family. |
| `LogCumSumExp` | `` | ✅ | **NVRTC-custom** | Opset 29; f16/bf16/f32/f64. Log-domain prefix accumulation in the cumulative-sum kernel family. |
| `Pack`, `Unpack` | `` | ✅ | **NVRTC-custom** | Opset 29; fixed-bit and grouped-radix encoding along arbitrary axes, with UINT8/UINT32 words. Eager CUDA only. |
| `GroupedMatMul` | `` | ✅ | **NVRTC-custom** | Opset 29; f16/bf16/f32/f64, INT32/INT64 routes, either weight layout, optional bias. Eager CUDA only. |
| `Gelu`, `Silu` | `com.microsoft` | ✅ | **NVRTC-custom** | Contrib activation forms (`elementwise.rs`). |
| `Abs`, `Neg`, `Reciprocal`, `Exp`, `Log`, `Sign`, `Floor`, `Ceil`, `Round`, `Sin`, `Cos`, `Softplus` | `` | ✅ | **NVRTC-custom** | f32/f16/bf16 with CPU-matched formulas (`pointwise.rs`); `Round` uses ties-to-even and `Sign` preserves NaN. |
| `Tan`, `Sinh`, `Cosh`, `Asin`, `Acos`, `Atan`, `Asinh`, `Acosh`, `Atanh` | `` | ✅ | **NVRTC-custom** | Trigonometric/hyperbolic family (`pointwise.rs`); f32/f16/bf16 with half storage widened to f32 compute, matching the CPU EP's f32-widened reference. |
| `LeakyRelu`, `Elu`, `HardSigmoid`, `Clip`, `Softsign`, `Selu` | `` | ✅ | **NVRTC-custom** | Attribute/input-driven f32/f16/bf16 activations (`activations.rs`), computed in f32 for half storage. Session-constant `Clip` min/max inputs are read once, so a warmed `Clip` is captured into CUDA graphs; non-constant bounds are read back each call and run eagerly. |
| `Swish` (v24), `ThresholdedRelu` (v10) | `` | ✅ | **NVRTC-custom** | Attribute-driven f32/f16/bf16 activations (`activations.rs`); `Swish` is `x·sigmoid(alpha·x)` and `ThresholdedRelu` is `x>alpha ? x : 0` (both `alpha` default `1.0`), computed in f32 for half storage. |

### Elementwise — logical / comparison

| Op | Domain | Status | Backend | Notes |
|----|--------|--------|---------|-------|
| `Not` | `` | ✅ | **NVRTC-custom** | bool→bool, non-zero byte = true, canonical `1`/`0` out (matches CPU `logical.rs`). |
| `And`, `Or`, `Xor` | `` | ✅ | **NVRTC-custom** | bool operands → bool with NumPy right-aligned broadcasting and canonical `1`/`0` output. |
| `Equal`, `Greater`, `Less`, `GreaterOrEqual`, `LessOrEqual` | `` | ✅ | **NVRTC-custom** | f32/i32/i64 operands → bool with NumPy right-aligned broadcasting and ONNX comparison semantics; `Equal` also supports bool operands. |

### Elementwise — binary

| Op | Domain | Status | Backend | Notes |
|----|--------|--------|---------|-------|
| `Add`, `Sub`, `Mul`, `Div`, `Pow`, `Min`, `Max` | `` | ✅ | **NVRTC-custom** | f32/f16/bf16 with NumPy right-aligned broadcasting. Host-computed output shape plus zero-stride metadata drives one generic device index walk; half arithmetic computes in f32. |
| `Sum`, `Mean` | `` | ✅ | **NVRTC-custom** | Variadic f32/f16/bf16 with NumPy right-aligned broadcasting (`nary.rs`); accumulates each input into an f32 scratch buffer, then `Mean` divides by the input count before narrowing once on store. |
| `Mod` | `` | ✅ | **NVRTC-custom** | Before opset 28 (and on the ORT CUDA plugin at all opsets): f32 truncating remainder, i32/i64 floor or truncating remainder. Standalone nxrt at opset 28+: both modes for all schema numeric types, with f16/bf16 computed in f32. Integer zero divisors yield `0` (nxrt convention); floating zero divisors yield NaN. |

### Normalization & softmax

| Op | Domain | Status | Backend | Notes |
|----|--------|--------|---------|-------|
| `Softmax` (v1 & v13) | `` | ✅ | **cuDNN** `cudnnSoftmaxForward` | `ACCURATE` algorithm, f32/f16/bf16. Legacy coerce-to-2D uses INSTANCE mode; opset ≥ 13 uses a 4-D channel view for exact single-axis semantics. Falls back to the prior NVRTC kernel for f32 when cuDNN is unavailable. |
| `LayerNormalization` | `` | ✅ | **NVRTC-custom** (fused) | Mean/var + normalize + affine in **one** pass over one HBM read — beats a cuDNN reduce + separate pointwise affine. Population stats, optional `Mean`/`InvStdDev` outputs, arbitrary `axis` (`normalization.rs`). f32. |
| `LayerNormalization` | `com.microsoft` | ✅ | **NVRTC-custom** (fused) | Contrib-domain registration of the same fused implementation and validated semantics. |
| `SkipLayerNormalization` | `com.microsoft` | ✅ | **NVRTC-custom** (fused) | `LayerNorm(input + skip + bias)·γ + β` — the residual add is fused into the norm, saving a whole tensor round-trip. Optional `beta`/`bias` inputs, optional `mean`/`inv_std`/`input_skip_bias_sum` outputs (`normalization.rs`). f32. |
| `SkipSimplifiedLayerNormalization` | `com.microsoft` | ✅ | **NVRTC-custom** (fused) | `RMSNorm(input + skip + bias)·γ` with no mean subtraction. Right-aligned broadcast `skip`, optional `bias`, and optional mean/inverse-RMS/residual-sum outputs (`normalization.rs`). f32. |
| `RMSNormalization`, `SimplifiedLayerNormalization` | `` | ✅ | **NVRTC-custom** (fused) | Root-mean-square scale, no mean subtraction (LLaMA-family norm). Optional `InvStdDev` output, arbitrary `axis` (`normalization.rs`). f32. |
| `SimplifiedLayerNormalization` | `com.microsoft` | ✅ | **NVRTC-custom** (fused) | Contrib-domain registration of the same fused RMS-normalization implementation. |
| `BatchNormalization` | `` | ✅ | **NVRTC-custom** | Inference-mode channel-wise normalization for contiguous f32/f16/bf16 NCHW-style tensors; custom epsilon and per-channel scale/bias/mean/variance (`batch_normalization.rs`). |
| `InstanceNormalization`, `GroupNormalization` | `` | ✅ | **NVRTC block reduction** | Arbitrary-rank contiguous NCHW-style f32/f16/bf16 normalization. Instance normalization reduces per `(N,C)` slice; group normalization supports opset-18 per-group and opset-21 per-channel affine parameters with float stash semantics (`group_normalization.rs`). |
| `MeanVarianceNormalization` | `` | ✅ | **NVRTC block reduction** | Opset 29 and later; arbitrary reduction axes on contiguous f16/bf16/f32/f64 tensors. Computes centered variance without device intermediates, adds epsilon after the square root, and widens f16/bf16 to f32 for the calculation. |
| `LpNormalization` | `` | ✅ | **NVRTC block reduction** | Axis-wise p=1/p=2 normalization for f32/f16/bf16, including negative and interior axes with CPU-matched tiny-norm clamping (`global_reduction.rs`). |
| `ReduceMean` | `` | ✅ | **cuDNN** `cudnnReduceTensor` | See reductions below. |

### Reductions

| Op | Domain | Status | Backend | Notes |
|----|--------|--------|---------|-------|
| `ReduceSum` | `` | ✅ | **cuDNN** `cudnnReduceTensor` (ADD) | Arbitrary axes (attribute or opset-13+ input), `keepdims`, `noop_with_empty_axes`, negative axes; f32/f16/bf16. RAII workspace, no indices. Falls back to the prior NVRTC f32 kernel when cuDNN is unavailable. |
| `ReduceMean` | `` | ✅ | **cuDNN** `cudnnReduceTensor` (AVG) | Same shape/axis handling and fallback as `ReduceSum`. |
| `ReduceMax` | `` | ✅ | **NVRTC block reduction** (cub-class) | Arbitrary axes and `keepdims`; f32 (NaN-propagating), f16, bf16, i32, and i64. Native CUDA supports BOOL from opset 20; the ORT plugin does not advertise BOOL. BOOL reduces by OR and yields `false` for empty groups. |
| `ReduceMin` | `` | ✅ | **NVRTC block reduction** (cub-class) | Same dtype and axes support as `ReduceMax`, including native-only BOOL. BOOL reduces by AND and yields `true` for empty groups. |
| `ReduceProd` | `` | ✅ | **NVRTC block reduction** (f32) | Product over the reduced group; shares the offset-table plumbing (`reduce.rs`). |
| `ReduceSumSquare` | `` | ✅ | **NVRTC block reduction** (f32) | Sum of squares (`x²`) over the group. |
| `ReduceL1` | `` | ✅ | **NVRTC block reduction** (f32) | Sum of `abs(x)` over the group. |
| `ReduceL2` | `` | ✅ | **NVRTC block reduction** (f32) | `sqrt` of the sum of squares over the group. |
| `ReduceLogSum` | `` | ✅ | **NVRTC block reduction** (f32) | `log` of the sum over the group. |
| `ReduceLogSumExp` | `` | ✅ | **NVRTC block reduction** (f32) | `log(sum(exp(x)))` over the group, matching the CPU EP's naive (no max-shift) accumulation; opset-1 attribute and opset-18 axes-input forms. |
| `NegativeLogLikelihoodLoss` | `` | ✅ | **NVRTC gather and block reduction** | Standalone rank-2 and spatial loss with Int32/Int64 targets, optional class weights, and f16/f32/f64 (BF16 from opset 22). CUDA reads targets back for class-index validation, so this kernel does not participate in CUDA Graph capture. |

> **Why NVRTC block reduction, not cub?** cub's `DeviceSegmentedReduce` is the
> vendor primitive, and our kernel matches its shape (one block per output
> element, cooperative shared-memory tree reduce over that element's group). We
> keep it as an NVRTC kernel so the crate stays toolkit-free (no `nvcc`/`build.rs`);
> the offset tables let it handle any axis set / rank without special-casing.

### Attention

| Op | Domain | Status | Backend | Notes |
|----|--------|--------|---------|-------|
| `Attention` | `com.microsoft` | ✅ | **NVRTC tiled online-softmax + cuBLASLt/softmax fallback** | Fused f32/f16/bf16 prefill, including GQA and additive masks; measured auto-gate retains the cuBLAS baseline where faster. See `CUDA_FLASH_ATTENTION.md`. |
| `Attention` (opset 23/24/25) | `` | ✅ | **CUDA row kernel; split-KV on eligible unwindowed decode** | Standard ONNX SDPA with 3D/4D layouts, GQA, bool/additive masks, and KV cache. Opset 25 windows bound the score and value loops; windowed calls retain logical KV extents rather than using mask-derived frozen capacity. f32/f16/bf16. |
| `RotaryEmbedding` (opset 23) | `` | ✅ | **deterministic CUDA EP fallback** | f32 interleaved/non-interleaved RoPE, partial rotary dimensions, and optional position-id gathering. |
| `RotaryEmbedding` | `com.microsoft` | ✅ | **NVRTC-custom** | Contrib-domain RoPE registration with shape/dtype/attribute validation in `rotary_embedding.rs`. |
| `MultiHeadAttention` | `com.microsoft` | ✅ | **cuBLASLt/softmax SDPA + NVRTC layout adapters** | Contiguous f32/f16/bf16 separate Q/K/V. Query is BSH; K/V may be BSH or BNSH. Supports optional same-dtype projection bias, broadcast additive attention bias, Int32/Int64 key-padding mask, causal mode, and paired BNSH past/present KV. Q/K/V head sizes must match. Packed QKV/KV, DecoderMaskedMHA inputs, unequal V head size, and mixed float dtypes fail closed. Per-call scratch, a host-resolved padding mask, and a trailing synchronization make graph capture unsupported (`multi_head_attention.rs`). |
| `GroupQueryAttention`, `PagedAttention` | `com.microsoft` | ✅ | **shared tiled attention cores** | Registered attention/KV variants with f32/f16/bf16 compute and integer sequence metadata; each variant's shape, cache, and capture bounds are enforced by its claim gate and dedicated GPU suite. |
| `VarlenAttention`, `PackedVarlenAttention` | `pkg.nxrt._private` | ✅ | **shared tiled attention cores** | Runtime-owned variable-length attention variants over the shared tiled cores. |
| `CompressedSparseAttention`, `SparseKvGather`, `DsaIndexSelect`, `IndexShare`, `KvCacheCapacityAppend` | `pkg.nxrt._private` | ✅ | **NVRTC sparse/KV kernels** | Runtime-owned sparse-attention and stable-KV primitives. `KvCacheCapacityAppend` and `IndexShare` have explicit capture-safe device-error paths; see their dedicated GPU suites. |
| `LinearAttention`, `CausalConvWithState` | `` | ✅ | **NVRTC recurrent kernels** | Standard-domain f32/f16/bf16 hybrid-decoder state kernels. `LinearAttention` supports the four update rules and fails closed for unsupported geometry; `CausalConvWithState` implements depthwise causal state carry. |
| `LinearAttention`, `CausalConvWithState` | `com.microsoft` | ✅ | **NVRTC recurrent kernels** | Contrib-domain registrations of the same recurrent kernels. |
| `FusedAttention` | `com.microsoft` | 🔬 | **fusion rewrite to `Attention`** | The fused kernel exists behind `AttentionKernel`; registering/lowering this op name remains. |

### Shape / data-movement / misc

| Op | Domain | Status | Backend | Notes |
|----|--------|--------|---------|-------|
| `Cast` | `` | ✅ | **NVRTC-custom** | Element-wise conversion for f32/f64/f16/bf16, bool, and signed/unsigned 2-, 4-, 8-, 16-, 32-, and 64-bit integers. Native signed FP8 conversion supports `saturate` from opset 19; E8M0 adds `round_mode` from opset 24. Direct FP8/packed-integer conversion is not supported. Packed FLOAT6 supports widening only, from opset 28. |
| `CastLike` | `` | ✅ | **NVRTC-custom** | Same conversions as `Cast` except FLOAT6 widening; the second input supplies the target dtype. |
| `BitCast` (v26) | `` | ✅ | **Device copy** | Preserves exact bytes for equal-width dtypes, including dense packed 2- and 4-bit tensors. Uses an asynchronous stream copy when storage cannot be reused. |
| `Identity` | `` | ✅ | **memcpy** (D2D) | Straight dtype-agnostic device copy into the pre-shaped output (`movement.rs`). |
| `Flatten` | `` | ✅ | **memcpy** (D2D) | Dtype-agnostic D2D copy; the 2-D output shape is metadata-only, so the bytes are copied unchanged (`movement.rs`). |
| `Concat` | `` | ✅ | **NVRTC-custom** | Dtype-agnostic byte copy, arbitrary/negative axis, multiple inputs. |
| `Reshape`, `Squeeze`, `Unsqueeze` | `` | ✅ | **memcpy** | Dtype-agnostic D2D copy into the executor's pre-shaped output; modern axes inputs and legacy attributes are accepted. |
| `Transpose` | `` | ✅ | **NVRTC-custom** | Indexed byte copy or bit-exact 4-/2-bit packed permutation, including odd element counts. Explicit permutation or default axis reversal. |
| `Gather` | `` | ✅ | **NVRTC-custom** | Axis-parametric contiguous indexed copy; Int32/Int64 indices, negative index wrap, arbitrary index rank. |
| `AffineQuantizedGather` | `pkg.nxrt._private` | ✅ | **NVRTC-custom** | EP fusion for single-use per-tensor FLOAT `DequantizeLinear` on INT8/UINT8 data feeding `Gather`; decodes only selected elements. |
| `AffineQuantizedGroupedMatMul` | `pkg.nxrt._private` | ✅ | **NVRTC-custom** | Eager fusion of row-packed unsigned 4-bit affine weights into `GroupedMatMul`; only selected experts are decoded. Routing and intervening MoE operations stay separate. |
| `PackedGroupedMatMul` | `pkg.nxrt._private` | ✅ | **NVRTC-custom** | Fusion of row-aligned GGUF weights into unbiased FLOAT `GroupedMatMul`; only selected experts are read. Formats with a `BlockQuantizedMatMul` fast decode body (K-quants, IQ4, Q8_0, Q4/Q5 legacy, MXFP4) run that same warp-cooperative body per route and are CUDA-graph capturable after one eager warmup (out-of-range expert ids latch `PACKED_GROUPED_CAPTURE_ERROR_ROUTE`); other formats use the eager reference kernel. |
| `DequantizePackedGather` | `pkg.nxrt._private` | ✅ | **NVRTC-custom** | Fusion of GGUF `DequantizePacked` into axis-0 Gather with block-aligned slices; only selected slices are decoded. |
| `GatherElements` | `` | ✅ | **NVRTC-custom** | Dtype-agnostic contiguous element gather with Int64 indices, negative axes/indices, and CPU-matched rank/dimension validation. |
| `ScatterElements` | `` | ✅ | **NVRTC-custom** | f32/f16/bf16/Int64 values with Int32/Int64 indices. Assignment and opset 16 `add`/`mul` and opset 18 `min`/`max` preserve row-major ordering; opset 29 `mean` uses parallel accumulation and includes the original data. |
| `TopK` (v10) | `` | ✅ | **NVRTC-custom** | Deterministic per-slice selection for Float16/BFloat16/Float32/Float64 and signed/unsigned 8/16/32/64-bit integer inputs with Int64 `K`, arbitrary/negative axis, largest/smallest modes, and CPU tie-breaking by lower source index. |
| `CumSum` (v11) | `` | ✅ | **NVRTC-custom** | Deterministic per-lane f32/Int64 scan with scalar axis input, negative axes, and all exclusive/reverse combinations. |
| `RNN`, `GRU`, `LSTM` (v14, v22) | `` | ✅ | **NVRTC-custom** | `RNN` is standalone nxrt only (the ORT CUDA plugin excludes `RNN`); `GRU` and `LSTM` are registered in both standalone nxrt and the ORT plugin. Native FP16/FP32/FP64/BF16 recurrence for both revisions, including GRU `linear_before_reset`, LSTM `input_forget`/peepholes/`initial_c`/`Y_c`, bidirectional/reverse, `layout`, and `clip`. BF16 on opset 14 is an nxrt extension; ONNX first permits it in opset 22. Explicit sequence lengths are validated on the host before the GPU reads them; CUDA graph capture is not supported. |
| `Shape` | `` | ✅ | **host + H2D** | Computes the metadata-only Int64 shape vector on host, including opset-15 `start`/`end`, then uploads it. |
| `Size` | `` | ✅ | **host + H2D** | Computes the metadata-only Int64 element count on host and uploads the scalar (`size.rs`). |
| `Trilu` (v14) | `` | ✅ | **NVRTC-custom** | Dtype-agnostic byte copy that zeroes the elements outside the retained triangle over the trailing two dimensions (`trilu.rs`); `upper` attribute plus optional Int64 `k` diagonal input, matching the CPU EP. |
| `Expand` | `` | ✅ | **NVRTC-custom** | Dtype-agnostic broadcast copy sharing the binary-elementwise zero-stride indexing infrastructure. |
| `Slice` | `` | ✅ | **NVRTC-custom** | Dtype-agnostic strided/stepped copy with opset-10 input-driven ranges, negative axes, and negative steps. |
| `Split` | `` | ✅ | **NVRTC-custom** | Dtype-agnostic byte copy; split input, legacy attribute, even split, negative axis, and opset-18 `num_outputs`. |
| `Tile` | `` | ✅ | **NVRTC-custom** | Dtype-agnostic repeated indexed copy across arbitrary axes. |
| `Where` | `` | ✅ | **NVRTC-custom** | Dtype-agnostic branch selection with right-aligned broadcasting across condition, x, and y. |
| `Constant` | `` | ✅ | **host + H2D** | Uploads `value` tensors (including packed storage and FP8: E4M3/E5M2 variants from opset 19, E8M0 from opset 24) and numeric `value_*` attributes to the device. |
| `BiasGelu` | `com.microsoft` | ✅ | **NVRTC-custom** | Exact (erf) GELU of `X + bias` with the bias broadcast over the last dimension; f32/f16/bf16, GELU evaluated in `double` and the `-inf → 0` guard matched to the CPU EP (`fused_gelu.rs`). |
| `FastGelu` | `com.microsoft` | ✅ | **NVRTC-custom** | Tanh-approximation GELU of `X` plus an optional last-dim bias (1- or 2-input arity); f32/f16/bf16, matched to the CPU EP. |
| `QuickGelu` | `com.microsoft` | ✅ | **NVRTC-custom** | `X · sigmoid(alpha · X)` with the `com.microsoft` default `alpha=1.702`; f32/f16/bf16, numerically stable sigmoid matched to the CPU EP. |
| `CumProd` (v26) | `` | ✅ | **NVRTC-custom** | Deterministic per-lane product for all eight schema dtypes, with an int32/int64 scalar axis. An immutable initializer axis needs no host read and supports graph capture; a runtime axis is validated on the host. |
| `ArgMax` | `` | ✅ | **NVRTC-custom** | Per-lane axis reduction to Int64 indices (f32/f16/bf16 widened to f32), honouring `keepdims` and `select_last_index`; first-index tie-break matched to the CPU EP (`argreduce.rs`). |
| `ArgMin` | `` | ✅ | **NVRTC-custom** | Per-lane axis reduction to Int64 indices (f32/f16/bf16 widened to f32), honouring `keepdims` and `select_last_index`; first-index tie-break matched to the CPU EP (`argreduce.rs`). |
| `GatherND` | `` | ✅ | **NVRTC-custom** | Dtype-agnostic indexed copy with Int64 indices (Int32 since opset 29), negative index wrapping, arbitrary tuple depth, and `batch_dims`; eager execution validates indices before launch and graph capture uses the device error latch (`structural.rs`). |
| `DepthToSpace` | `` | ✅ | **NVRTC-custom** | Standalone nxrt: fixed-width NCHW rearrangement with runtime `blocksize`; DCR default, CRD from opset 11 (`structural.rs`). |
| `SpaceToDepth` | `` | ✅ | **NVRTC-custom** | Standalone nxrt: fixed-width inverse NCHW rearrangement; DCR default, explicit DCR/CRD from opset 28 (`structural.rs`). ORT plugin retains its legacy registration and DCR kernel. |
| `ReverseSequence` | `` | ✅ | **NVRTC-custom** | Standalone only. Byte-exact prefix reversal for supported fixed-width types, including BF16 from opset 10 (added to the ONNX schema in opset 28). `sequence_lens` is read back for bounds validation; the input and output stay on device. No CUDA graph capture or managed strings. |
| `EyeLike` | `` | ✅ | **NVRTC-custom** | Rank-2 identity-like construction with positive/negative diagonal offsets and optional output dtype override. BF16 is supported on either edge from opset 22; the other numeric and boolean types are supported from opset 9 (`structural.rs`). |
| `AffineGrid` | `` | ✅ | **NVRTC-custom** | Two- and three-dimensional sampling-grid construction for f32/f16/bf16/f64 theta, including `align_corners` and singleton spatial dimensions; f64 uses native double arithmetic (`data_transform.rs`). |
| `Compress` | `` | ✅ | **NVRTC-custom** | Dtype-agnostic fixed-width selection with omitted-axis flattening, positive/negative axes, and short conditions (`data_transform.rs`). |
| `DynamicQuantizeLinear` | `` | ✅ | **NVRTC-custom** | Float32 per-tensor dynamic uint8 quantization; one block derives min/max, scale, and ties-to-even zero point before quantizing (`quantization.rs`). |
| `Pad` | `` | ✅ | **NVRTC-custom** | Constant/reflect/edge/wrap, cropping, and subset/negative axes. Byte-aligned storage (including Pad-24 FLOAT8E8M0); native packed INT4/UINT4 (21+), FLOAT4E2M1 (23+), and INT2/UINT2 (25+) (`pad.rs`). |
| `Range` | `` | ✅ | **NVRTC-custom** | FP32/FP64, FP16/BF16, and Int16/32/64; opset 27 supports FLOAT and DOUBLE stash precision. CUDA graph capture cannot resolve a scalar-dependent output length. The ORT CUDA plugin declines runtime-valued shape reads rather than claiming them. |
| `ScatterND` | `` | ✅ | **NVRTC-custom** | f32/f16/bf16/Int64 slice updates with negative index wrapping and ordered assignment/legacy reductions. Opset 29 adds Int32 indices and parallel `mean` including the original data, with exact integer sums and truncation toward zero (`indexing.rs`). |
| `HannWindow`, `HammingWindow` (v17/v29), `BlackmanWindow` (v17) | `` | ✅ | **NVRTC-custom** | Periodic or symmetric signal windows (including symmetric `size=1 -> 1.0`) generated directly on device in f16/bf16/f32/f64, with `HammingWindow` opset-17 (`25/46`, `21/46`) and opset-29 (`alpha`/`beta`, default `0.54`/`0.46`) semantics matched to the CPU EP (`window.rs`). |
| `DFT` (v17/v20) | `` | ✅ | **cuFFT + NVRTC pack/unpack** | Native v17 supports f32 full transforms and RFFT; select CPU for v17 IRFFT. Native v20 adds IRFFT, f64/f16/bf16, Int32 or Int64 `dft_length`, and an optional Int64 axis. f16/bf16 compute in f32. Arbitrary signal axes and truncation/zero padding use governed workspace with cached C2C/Z2Z plans. CUDA-graph capture is unsupported (`dft.rs`, `cufft.rs`). |
| `Det` (v11/v22) | `` | ✅ | **NVRTC-custom + governed workspace** | Batched square matrix determinant for Float16, Float32, Float64, and (opset 22+) BFloat16 using double-precision partial-pivoting LU over step-scoped governed scratch (`det.rs`, `det.cu`). |
| `NonMaxSuppression` (v10) | `` | ✅ | **NVRTC bounded sort/suppress + DeviceWorkspace** | Static contiguous f32 boxes `[B,N,4]` and scores `[B,C,N]`, with `N <= 256` and `B*C <= 256`. One block per batch/class filters and bitonic-sorts scores deterministically, then performs bounded sequential suppression; a second metadata launch reduces per-group counts. Only the 8-byte selected count crosses D2H before one device materialization launch writes exact Int64 rows. Optional scalar inputs remain device-resident. |
| `STFT` (v17) | `` | ✅ | **cuFFT + fused NVRTC frame/window pack + unpack** | Contiguous f32 `[batch, signal, 1|2]`, dynamic Int32/Int64 `frame_step` and optional `frame_length`, optional matching f32 window, complete unpadded frames, full spectrum or real-input onesided output. All frames across the signal batch execute in one PlanMany call through DFT's shared 16-entry plan cache and governed workspace. Runtime scalar reads/plan selection deliberately decline CUDA-graph capture (`stft.rs`, `cufft.rs`). |
| `CenterCropPad` | `` | ✅ | **NVRTC-custom** | Dtype-agnostic fixed-width centered crop/zero-pad over all or selected axes, including negative axes and CPU-matched odd-difference placement (`index_transform.rs`). |
| `Col2Im` | `` | ✅ | **NVRTC-custom** | Arbitrary spatial-rank f32/f16/bf16 inverse image-column transform with overlap accumulation, dilation, strides, and padding; accumulation is widened to f32 (`index_transform.rs`). |
| `Unique` | `` | ✅ | **bounded NVRTC sort/group + governed workspace** | Flattened, contiguous, statically shaped Float32 only; `sorted=0|1`; 1–4 positional outputs; at most `min(1024, device max threads/block)` elements. Axis mode, other dtypes, symbolic shapes, strided input, and larger tensors fail closed. It copies only the 8-byte output count to host before device materialization, so CUDA graph capture is explicitly unsupported (`unique.rs`). |
| `BlockQuantizedMatMul`, `BlockQuantizedMoE` | `pkg.nxrt._private` | ✅ | **NVRTC quantized kernels** | Runtime block-quantized dense and expert paths; packed formats, scales, auxiliary indices, and device geometry are validated by their claim gates. `BlockQuantizedMatMul` also implements `activation_arithmetic` `q8_k` (Q4_K/Q5_K/Q6_K) and `q8_0` (Q8_0/Q4_0/Q5_0) bit-identically to the CPU EP (`docs/quantization/PACKED_ACTIVATION_ARITHMETIC.md`). |
| `GatherBlockQuantized` | `com.microsoft` | ✅ | **NVRTC quantized kernel** | Block-quantized embedding gather; packed formats, scales, indices, and device geometry are validated by its claim gate. |
| `Mish`, `IsInf`, `IsNaN`, `PRelu`, `LogSoftmax`, `Hardmax` | `` | ✅ | **NVRTC-custom** | Implemented activation, predicate, and softmax-family kernels with dtype/attribute bounds locked by the conformance profile. |
| `Celu` | `` | ✅ | **NVRTC-custom** | Legacy Float32, Float16, and BFloat16 at opsets 12–27; typed Float16, BFloat16, Float32, and Float64 at opset 28 onward. The conformance cases execute directly on device buffers. |
| `BitwiseAnd`, `BitwiseOr`, `BitwiseXor`, `BitwiseNot`, `BitShift` | `` | ✅ | **NVRTC-custom** | Integer bitwise family with broadcasting. Standalone nxrt supports signed and unsigned 8/16/32/64-bit `BitShift` from opset 11. Signed types are a native extension before opset 28; the shipped ORT plugin remains unsigned-only. |
| `ConstantOfShape`, `OneHot`, `TensorScatter` | `` | ✅ | **NVRTC / device materialization** | Shape-driven construction and fixed-capacity scatter paths with explicit dtype, bounds, and capture checks. |
| `RandomNormal`, `RandomNormalLike`, `RandomUniform`, `RandomUniformLike` | `` | ✅ | **NVRTC** | Standalone nxrt only. FP16/FP32/FP64 since opset 1; BF16 since opset 22. Seeded streams advance per node across calls and shape changes; samples are not required to match other runtimes or devices. CUDA graph capture is declined; managed string Like inputs require the CPU EP. |
| `QuantizeLinear`, `DequantizeLinear`, `DynamicQuantizeLinear` | `` | ✅ | **NVRTC quantization** | Per-tensor/per-axis constraints and supported integer storage are enforced by each kernel's claim gate. |
| `QLinearMatMul` | `` | ✅ | **NVRTC quantization** | Int8/Uint8 operands and output. Standalone nxrt accepts a common scale dtype of Float32, Float16, or BFloat16 at opset 10+. Half scales before opset 21 are an nxrt extension, not ONNX conformance. The ORT plugin still requires Float32 scales. FP8 storage is not supported. |
| `DequantizePacked` | `` | ✅ | **NVRTC block decode** | All 28 registered opset-29 GGUF profiles, including `gguf:f8_e4m3`, decode directly from device-resident UINT8 payloads into FLOAT, FLOAT16, BFLOAT16, or DOUBLE. This does not imply a specialized packed projection for every profile. |
| `Dropout`, `NonZero` | `` | ✅ | **NVRTC-custom** | Inference Dropout and bounded dynamic-output coordinate extraction; dynamic metadata paths decline capture where host materialization is required. |
| `Resize`, `GridSample` | `` | ✅ | **NVRTC-custom** | `Resize` supports opset 10–29 nearest/linear/cubic interpolation for Float16/BFloat16/Float32/Float64, all ONNX coordinate transformation modes (`half_pixel`, `pytorch_half_pixel`, `align_corners`, `asymmetric`, `tf_crop_and_resize` with `roi`/`extrapolation_value`, `half_pixel_symmetric`), `antialias`, `exclude_outside`, `cubic_coeff_a`, `axes`, and `keep_aspect_ratio_policy` (`stretch`/`not_larger`/`not_smaller`); `GridSample` supports its implemented sampling subset and fails closed on unsupported policies. |
| `ConvTranspose` | `` | ✅ | **NVRTC-custom** | Standalone: 1-D/2-D/3-D f16/f32/f64 and opset-22+ bf16; explicit pads, SAME_UPPER/SAME_LOWER, VALID, and explicit output shape. ORT plugin: existing v1 registration and 1-D/2-D f16/f32/bf16 subset. |
| `DeformConv` | `` | ✅ | **NVRTC-custom** | Opsets 19 and 22; fused N-D interpolation and grouped accumulation, with a specialized 2-D kernel. Supports up to 32 spatial axes on contiguous tensors. |
| `RoiAlign` | `` | ✅ | **NVRTC-custom** | Standalone nxrt only, opsets 10/16/22. Supports f16/f32/f64 (bf16 from opset 22), Int64 batch indices, average/max pooling, and fixed/adaptive sampling. Device-side index validation requires eager execution; the ORT CUDA plugin does not advertise this op. |
| `linalg_inv`, `linalg_cholesky_ex`, `linalg_solve_triangular`, `linalg_lu_factor_ex`, `linalg_lu_solve`, `linalg_qr`, `linalg_svd`, `linalg_eigh` | `pkg.torch.aten` | ✅ | **NVRTC-custom** | Opset-1 batched linear-algebra kernels for real Float16/BFloat16/Float32/Float64 (f32 opmath for half storage, f64 for f64) and `complex=1` packed `[..., 2]` complex64/complex128 (`linalg_ops.rs`, `linalg_ops.cu`). |

<!-- CUDA_COVERAGE_MATRIX_END -->

The opt-in standalone CUDA residual RMSNorm fusion uses a private rewrite
instead of emitting `com.microsoft::SkipSimplifiedLayerNormalization`. It
retains the same BF16 add rounding, normalization kernel, and residual output.
Serializable standalone graphs keep the standard operators. Direct contrib
models and ORT's internal fusion still use the existing contrib registration.

The separate FP32 experiment, enabled by `ONNX_GENAI_CUDA_ENABLE_F32_RESIDUAL_RMS_FUSION=1`
in a `bench-tuning` build, retains both the normalized output and its original
rounded residual. It requires a constant FP32 scale vector and uses the
standalone FP32 reduction rather than the
contrib skip implementation. The BF16 and ORT paths are unchanged.

Standalone CUDA rewrites a closed `Sigmoid(X)` / `Mul(X, sigmoid)` pair in
Float16 or BFloat16 to `pkg.nxrt._private.cuda::DecomposedSilu`. It preserves
both narrow stores and can fuse into SwiGLU. This internal registration is
not part of the coverage matrix or the ORT plugin registry. Source models must
use standard `Sigmoid` and `Mul`; sessions configured for EPContext export
retain those operators so the exported model remains executable after reload.
Export rejects already-rewritten nodes not covered by an EPContext partition
rather than writing a private operator or a derived SwiGLU without its required
runtime artifact. The native alias is bound to the exact rewritten operands,
configuration, and issuing graph lineage. Public
`com.microsoft::Silu` keeps its single-op rounding. ORT's internal optimizer
still uses the contrib spelling with an in-memory marker because its rewrite
admission requires an advertised schema.

Standalone INT16/UINT16 `QuantizeLinear` and `DequantizeLinear` support scalar
scales from opset 10, per-axis scales from opset 13, and blocked scales from
opset 21. Before opset 21, quantization needs a typed zero point to select
16-bit storage. Opset 23 adds explicit division `precision` and independently
typed floating dequantization output.

### Exporting quantized expert projections

Use native `UINT4` or `INT4` initializers with `DequantizeLinear` when the
weights and zero points already have the standard ONNX logical layout. For
opaque byte-packed rows, prefer opset-29 `Unpack` over hand-written bitwise
expansion when the axis, logical count, low-nibble-first order, and unsigned
codes match. `Unpack` yields `UINT8`; use matching zero-point types or cast
both operands consistently. An omitted ONNX zero point means zero, not the
Mobius QMoE default of eight.

The native affine projection fusion covers transposed, unbiased FLOAT
`GroupedMatMul` with last-axis blocked affine weights, accepting either
`Unpack` or the unsigned nibble expansion used by Mobius. It does not claim
direct sub-byte initializers or whole-MoE routing, activation, and reduction.
The GGUF `DequantizePacked` path is described below. The original graph remains
unchanged when a decoded intermediate is shared or the layout cannot be proved.

## Source-derived coverage audit

The authoritative statement of coverage is the **gap set below**. Tests in
`crates/nxrt-ep-cuda/src/kernels/mod.rs` enforce the name and gap
surfaces on every host:

- `every_cpu_only_op_is_named_in_the_coverage_doc` builds the real CPU registry,
  subtracts `CUDA_COVERED_OPS`, and rejects an undocumented gap.
- `every_cuda_covered_op_is_named_in_current_coverage_matrix` parses
  `(domain, name)` pairs between the matrix markers above and requires every
  standalone CUDA name to use an unambiguous domain.

The exact pair comparison needs the real CUDA registry, whose factories hold a
CUDA runtime. Run its source-derived census on a CUDA host:

```powershell
cargo test -p nxrt-ep-cuda --features gpu-tests `
  kernels::tests::cuda_registry_census_is_bidirectional -- --nocapture
```

It builds the actual registry, deduplicates `(domain, op_type)` registrations,
checks that the pair set exactly equals the current matrix and that its name set
exactly equals `CUDA_COVERED_OPS`, and prints the current name, pair, and
dual-domain sets. No census number is stored here.

This section used to carry a table of six hand-maintained counts and the claim
that *"the 2 remaining CPU `ai.onnx` gaps are `NonMaxSuppression` and `Unique`"*.
Both went stale without anything noticing — the header of this very section
already said it "supersedes the stale pre-batch counts retained in the
historical wave notes below", which is the same failure one layer down. By the
time it was re-measured, the advertised count was five short of the registry and
`ai.onnx::DFT` was a third standard-domain gap that appeared nowhere in this
document at all.

The counts are gone rather than corrected. A number no test derives will drift
again, and a wrong number is worse than no number because it reads as evidence.
For a current count, read `CUDA_COVERED_OPS` or run the test above; for what is
missing and why, read the entries in this file. This follows the same reasoning
as #1923: pin the set, not the count, because a count cannot detect a rename or
the arrival of a gap nobody wrote down.

The wave notes further down are explicitly labelled historical snapshots. They
record what each wave landed and are not a statement about today.

### Remaining CPU-only operators

<!-- CUDA_CPU_ONLY_GAPS_START -->

- Deliberately CPU-only (managed host strings): `ai.onnx::RegexFullMatch`,
  `ai.onnx::StringConcat`, and `ai.onnx::StringSplit`.
- Open standard/contrib implementation gaps: `com.microsoft::CDist` and
  `com.microsoft::FusedAttention`.
- Deliberate `com.microsoft` non-gaps: `com.microsoft::Inverse`,
  `com.microsoft::MoE`, and `com.microsoft::PackedMultiHeadAttention`.
- Standalone-only CUDA rewrite targets (registered in
  `register_standalone_kernels` on the standalone provider rather than the base
  `build_cuda_registry` / ORT plugin projection, so it appears in the
  base-registry difference): `pkg.nxrt._private::SoftmaxFirstRoutedMoE` and
  `pkg.nxrt._private::StorageAttention`. `StorageAttention` reads narrow K/V
  without widening the full cache and preserves Float32 arithmetic. It uses
  logical sequence extents and treats a mask only as a visibility input.
  The rewrite retains original ONNX Attention when graph work observes a
  present cache; a bound output can expose its physical backing extent. It
  does not opt into CUDA graph capture or mask-derived capacity.
- CPU-EP private fusion ops (deliberately EP-local; CUDA uses its own fusion
  and kernel suite such as cuBLASLt, `BlockQuantizedMatMul`,
  `CausalConvWithState`, `SwiGLU`, `QMoE`, `BlockQuantizedMoE`,
  `PackedGroupedMatMul`, `GroupQueryAttention`, `PagedAttention`, and
  `PackedVarlenAttention`):
  `pkg.nxrt._private::BlockQuantizedMultiMatMul`,
  `pkg.nxrt._private::BlockQuantizedShortConv`,
  `pkg.nxrt._private::BlockQuantizedSwiGLU`,
  `pkg.nxrt._private::PackedMatMul`,
  `pkg.nxrt._private::TransposedHalfMatMul`,
  `pkg.nxrt._private::PackedGroupedSwiGLU`,
  `pkg.nxrt._private::PackedExpertMlp`,
  `pkg.nxrt._private::QuantizedRoutedMoE`,
  `nxrt.internal::CompactGroupQueryAttention`.
- CPU-only GGML-derived compatibility and backward-pass ops registered under
  `pkg.nxrt._private` (not targeted by the CUDA inference path):
  `pkg.nxrt._private::ArgMax`, `pkg.nxrt._private::ArgSort`,
  `pkg.nxrt._private::CountEqual`, `pkg.nxrt._private::CumSum`,
  `pkg.nxrt._private::Elu`, `pkg.nxrt._private::Expm1`,
  `pkg.nxrt._private::Gelu`, `pkg.nxrt._private::GeluErf`,
  `pkg.nxrt._private::GeluQuick`, `pkg.nxrt._private::GetRowsBack`,
  `pkg.nxrt._private::GgmlPackedAdd`, `pkg.nxrt._private::GgmlPackedCpy`,
  `pkg.nxrt._private::GroupNorm`, `pkg.nxrt._private::HardSigmoid`,
  `pkg.nxrt._private::HardSwish`, `pkg.nxrt._private::Im2ColBack`,
  `pkg.nxrt._private::L2Norm`, `pkg.nxrt._private::Mean`,
  `pkg.nxrt._private::Norm`, `pkg.nxrt._private::Pool2dBack`,
  `pkg.nxrt._private::Relu`, `pkg.nxrt._private::RepeatBack`,
  `pkg.nxrt._private::RmsNorm`, `pkg.nxrt._private::RmsNormBack`,
  `pkg.nxrt._private::RmsNormMul`, `pkg.nxrt._private::Round`,
  `pkg.nxrt._private::Sgn`, `pkg.nxrt._private::Sigmoid`,
  `pkg.nxrt._private::Silu`, `pkg.nxrt._private::Softplus`,
  `pkg.nxrt._private::Step`, `pkg.nxrt._private::Sum`,
  `pkg.nxrt._private::SumRows`, `pkg.nxrt._private::TopK`,
  `pkg.nxrt._private::Trunc`, `pkg.nxrt._private::Upscale`, and
  `pkg.nxrt._private::Xielu`.

<!-- CUDA_CPU_ONLY_GAPS_END -->

Each entry above is enforced against `cpu_registry - coverage_matrix` on every
host (`documented_cpu_only_gap_pairs_match_cpu_registry_minus_coverage_matrix`)
and against `cpu_registry - build_cuda_registry` on CUDA hosts
(`cuda_registry_census_is_bidirectional`). Note that `com.microsoft::Inverse`
is conditionally lowered before EP handoff by `MicrosoftDomainLowering` to
CUDA-covered `pkg.torch.aten::linalg_inv` under `OptimizationLevel::All` when
`allow_opset_bump = true`, and remains in `com.microsoft` when optimization is
`none`/`basic` or opset bumping is disabled (such as single-opset `EPContext`
export). `DFT` was found by the re-measurement described above and has since
been closed with the cuFFT implementation in `kernels/dft.rs`.

Issue #67 batch (2026-07-30): a data-driven placement audit over the real target
decode models (Qwen2.5 0.5b/1.5b/7b, Phi-4-mini, Qwen3.6-27B, Qwen3.5-35B-A3B)
found the classic transformer decode path already places 100% of EP-placeable
nodes on CUDA (the only "uncovered" types are executor-handled control-flow
`If`/`Loop`/`Scan`). The genuine remaining gaps are the **Qwen3.5 hybrid**
(Mamba + linear-attention) family. This batch landed **`CausalConvWithState`**
(new NVRTC fp32/fp16/bf16 kernel — depthwise causal short-conv with rolling
state) and declared the already-registered **`GatherBlockQuantized`** in
`CUDA_COVERED_OPS` with a dedicated GPU parity suite. Its then-open follow-ups
were `com.microsoft::LinearAttention`, `com.microsoft::RotaryEmbedding`, and a
`Bool`-input `NonZero` path; all are represented in the current matrix above.

The decode/transformer-oriented priority set from issue #67 is already covered:
`LogSoftmax`, `Hardmax`, `PRelu`, `IsInf`, the five bitwise/shift operators,
`ArgMax`, `ArgMin`, and `EyeLike`. `BiasGelu`, `FastGelu`, and `QuickGelu` were
also already registered and GPU-tested; they require no kernel change in this
batch.

For `com.microsoft`, `FusedAttention` and `CDist` are the open CPU-only
implementation gaps. `Inverse` (conditionally lowered to
`pkg.torch.aten::linalg_inv` under default optimization), `MoE`, and
`PackedMultiHeadAttention` are deliberate non-gaps explained above and below.
`BiasGelu`, `FastGelu`, and `QuickGelu` are covered by `fused_gelu.rs`. CUDA
additionally exposes `com.microsoft::Attention`.

The three standard-domain text operators listed above consume managed string
tensors, which stay on the host. There are no CUDA kernels for these operators.
`Compress` with `tensor(string)` data also runs on the host, using its rank-one
BOOL condition; CUDA's `Compress` kernel accepts only fixed-width data.
Standalone nxrt can still place eligible numeric subgraphs on CUDA when CPU
fallback is allowed; strict CUDA placement rejects graphs that require managed
strings.

`com.microsoft::MoE` (the float/unquantized form, with dense f32/f16/bf16 FC
weight tensors) is present in the CPU EP but is **not a real CUDA gap**: no
Mobius-exported model fixture emits it — every MoE model we target uses
`com.microsoft::QMoE` (INT4/INT8 packed weights, covered by `qmoe.rs`) or
`pkg.nxrt._private::BlockQuantizedMoE`. The only `MoE` producers in the repo are synthetic
benchmark harnesses (`scripts/ort_ab/gen_moe.py`) and CPU-EP-only e2e test
fixtures. Registering a CUDA `MoE` kernel would be dead code for current targets;
this non-gap is explicitly recorded here to prevent future re-investigation.

`com.microsoft::PackedMultiHeadAttention` is present in the CPU EP
(`packed_multi_head_attention.rs`) but is **not a real CUDA gap** — for the same
"no real producer" reason as `MoE`, though the failure surface is different and
worth stating precisely:

* **No target model emits it.** Upstream ONNX Runtime produces
  `PackedMultiHeadAttention` only from its **opt-in packing-mode conversion
  tool** (`python/tools/transformers/convert_to_packing_mode.py`, class
  `PackingMultiHeadAttention`), which removes padding from variable-length
  batched encoder sequences for throughput. This is a separate transformation a
  user runs deliberately — **not** part of default graph optimization — so it
  cannot arrive through an ordinary PyTorch/TF export. It never appears on the
  decoder-only autoregressive LLM path this project targets, which uses
  `Attention` / `MultiHeadAttention` / `GroupQueryAttention` with a KV cache. The
  real Qwen3.5-0.8B hybrid decode graph (1289 nodes) places on CUDA with **zero
  declines** (`tests/qwen35_0_8b_placement_lock.rs`, which panics rather than
  passing if the GPU or model is absent), so it contains no such node.
  Encoder-decoder models in scope are unaffected for the same reason: Whisper's
  encoder consumes fixed-length 1500-frame mel features, so there is no padding
  to pack out, and its exports carry `MultiHeadAttention`. Across every
  `*.textproto` fixture in the repo the attention ops are `Attention`,
  `GroupQueryAttention` and `MultiHeadAttention` — never the packed variant.
  This project's own packed variable-length attention is the runtime-invented
  `pkg.nxrt._private::PackedVarlenAttention` (already CUDA-covered,
  `packed_varlen_attention.rs`) — the exact analogue of `MoE`→`QMoE` /
  `BlockQuantizedMoE`. The only producer of `com.microsoft::PackedMultiHeadAttention`
  in the repo is one synthetic CPU-EP e2e fixture
  (`crates/nxrt-ep-cpu-plugin/tests/fixtures/packed_mha_assignment_f32/`).

* **Why the CPU EP still implements it, and why CUDA need not.** ORT has **no CPU
  kernel** for this op (verified upstream and recorded in
  `packed_multi_head_attention.rs` and the `plugin_ort_e2e.rs` assignment table),
  so a CPU-EP decline of a node that *did* appear would be a hard *session-load*
  failure rather than a slow fallback — hence the CPU EP carries it defensively.
  ORT **does** ship a native CUDA kernel
  (`contrib_ops/cuda/bert/packed_multihead_attention.cc`), so when a session that
  contains this op also has ORT's native CUDA EP available, a CUDA-plugin decline
  is harmless (ORT runs its own CUDA kernel). Because no target model contains the
  node at all, the harder `[plugin-CUDA-EP, ORT-CPU-EP-only]` failure mode is
  unreachable for current workloads.

* **This is a riskier non-gap than `MoE`, so state the trigger plainly.** For
  `MoE`, ORT *does* have a CPU kernel, so calling it a non-gap wrongly would cost
  only a slow fallback. Here there is no CPU kernel anywhere, so a wrong call
  costs a hard session-load failure. Exactly one condition flips this decision:
  **a model that was pre-converted with ORT's packing-mode tool, loaded on a
  session that does not have ORT's native CUDA EP in its fallback chain.** If
  that combination ever ships, implement the adapter below. Note that the
  "declining is harmless" argument rests on that fallback chain, which has not
  been verified end to end in production configurations — the load-bearing
  evidence for this decision is the absence of any producer, not the fallback.

* **If it ever became real, it is a small adapter, not new kernels.** The CUDA
  `PackedVarlenAttention` kernel already runs cumulative-seqlen packed SDPA over
  the shared attention core, so a `PackedMultiHeadAttention` kernel would be an
  input-reshaping adapter onto that core (separate Q/K/V `[total_tokens, hidden]`
  + `cumulative_sequence_length`, non-causal), mirroring the CPU adapter. It is
  left unimplemented because it would be dead code for current targets; this
  non-gap is recorded here (and pinned by a unit test in `kernels/mod.rs`) to
  prevent future re-investigation.

`ai.onnx::DFT` and `ai.onnx::STFT` are implemented for CUDA in `kernels/dft.rs`
and `kernels/stft.rs`. DFT packs arbitrary ONNX signal axes into contiguous
complex batches and executes cuFFT C2C or Z2Z. DFT-20 IRFFT reconstructs the
Hermitian spectrum before the inverse transform and returns a real signal;
without an explicit length it uses `2 * (bins - 1)`. CUDA IRFFT is standalone
only; the shipped CUDA ORT plugin still declines it, including with both
optional controls omitted. This common
packed-batch/plan-cache seam is reused by STFT, whose fused pack kernel extracts
complete frames and applies the optional window before one batched cuFFT call.

The CPU EP uses governed scratch for one transform at a time, reusing it
across batches. Float64 DFT stays in double precision; it uses radix-2 FFT
for power-of-two lengths and a direct transform for other lengths.

| Backend | CPU-covered gaps mapped here | Rationale |
|---------|------------------------------|-----------|
| **CUTLASS / cuDNN SDPA** | `FusedAttention` | Flash/SDPA implementation avoids materialising the O(S²) score tensor. |

`Unique` supports flattened, contiguous Float32 inputs since opset 11 and
BFloat16 inputs since opset 28, with at most 1024 elements (further clamped to the device's
threads-per-block limit). One device bitonic-sort/grouping phase leaves reusable
state in governed workspace, copies only the 8-byte count to host for output
allocation, then gathers `Y` in the input dtype and produces int64 metadata
on-device. BF16 NaNs compare unequal (as in ONNX's NumPy BF16 reference);
sorted CUDA output places them after numeric values. The standalone session
executor still needs concrete output extents for this kernel; dynamic
`DeviceWorkspace` allocation is available through the ORT plugin adapter.
Axis mode, dynamic input extents, other dtypes, larger inputs, strided layouts,
and CUDA graph capture remain outside this slice.

### Historical coverage-wave snapshots — not current totals

The following counts describe the repository immediately after each named wave.
They are retained only as landing history. Use the source-derived census command
above for the current registry; do not carry any number below into a current
status report.

Wave 4 raises the advertised CUDA set from **48 to 54** op names. Its six
activations are GPU-validated against independent CPU formulas on the local
CUDA 13.0 host; broader performance validation remains separate.

The cuDNN Conv pass raises the advertised set to **55** op names and is
GPU-validated for padded f32, grouped/strided f32, padded f16, and numerically checked
dilated convolution on H200.

The cuDNN pooling pass raises the advertised set to **57** op names and is
GPU-validated on H200 for 2×2 stride-2 MaxPool in f32/f16 and padded AveragePool
with both include-padding and exclude-padding divisor modes.

The cuBLASLt fused-epilogue pass adds two advertised op names.
`FusedMatMulBias` uses `CUBLASLT_EPILOGUE_BIAS`; `FusedGemm` uses
`CUBLASLT_EPILOGUE_BIAS`, `CUBLASLT_EPILOGUE_RELU_BIAS`, or
`CUBLASLT_EPILOGUE_GELU_BIAS`. All three keep bias/activation inside GEMM.

The pointwise dtype/broadcast pass is GPU-validated on H200 for f16 and bf16
`Add`/`Sub`/`Mul`/`Div`, `[4,1,3]` with `[1,5,3]` NumPy broadcasting, and
representative unary/activation kernels. Half storage is widened to f32 for
compute and rounded once on output, matching the CPU EP convention.

The issue #67 operator-coverage batch adds thirteen advertised op names — the
trigonometric/hyperbolic unary family (`Tan`, `Sinh`, `Cosh`, `Asin`, `Acos`,
`Atan`, `Asinh`, `Acosh`, `Atanh`) plus `Identity`, `Flatten`, `Size`, and
`Trilu`. Each is GPU-validated against the CPU EP on the local CUDA host across
the dtypes/attributes it claims (trig ops in f32/f16/bf16; `Trilu` upper/lower
with positive/negative `k` in f32/Int64), raising CPU standard-domain op-type
coverage to **88 / 141**.
The trig parity fixture also covers `Sin` and `Cos`, uses opset 22 for BF16,
and retains opset 17 for f32/f16. It checks opset-21 BF16 rejection at both CUDA
claim and direct execution. Float64 is legal in both ONNX revisions but is not
implemented by these CUDA kernels.

The issue #67 operator-coverage batch 2 adds eleven more advertised op names —
the extended f32 reductions (`ReduceProd`, `ReduceSumSquare`, `ReduceL1`,
`ReduceL2`, `ReduceLogSum`, `ReduceLogSumExp`), the attribute-driven activations
`Swish` (opset 24) and `ThresholdedRelu` (opset 10) in f32/f16/bf16, the variadic
broadcasting ops `Sum` and `Mean` in f32/f16/bf16, and `Mod` (f32 with `fmod=1`
plus i32/i64 truncated and floor modulo). Each is GPU-validated against the CPU
EP on the local CUDA host across the dtypes/attributes it claims (reductions over
several axes/keepdims combinations, including the opset-18 axes-input form for
`ReduceLogSumExp`; `Mod` with negative operands and a zero divisor). This raises
`CUDA_COVERED_OPS` to **113** advertised op names and CPU standard-domain op-type
coverage to **99 / 141**.

The issue #67 operator-coverage batch 4 adds seven more advertised op names — the
integer **bitwise** family (`BitwiseAnd`, `BitwiseOr`, `BitwiseXor`, `BitwiseNot`
over all integer dtypes, broadcasting) plus integer `BitShift` (LEFT/RIGHT), and
the softmax-family axis reductions `LogSoftmax` (f32/f16/bf16, opset-13 per-axis
and legacy opset-≤12 coerce-to-2D) and `Hardmax` (f32/f16/bf16, first-argmax
one-hot). All are **NVRTC-custom** kernels matched to the CPU EP: `LogSoftmax`
uses the stable shifted-`logsumexp` formulation (`max + log(sum(exp(x - max)))`,
the #266 overflow lesson), and `BitShift` preserves the CPU's unsigned
`checked_shl`/`checked_shr` behavior. Signed right shifts are arithmetic; a
negative or out-of-width count produces sign fill for right shifts and zero
for left shifts. Each is
GPU-validated against the CPU oracle on the local CUDA host across the
dtypes/attributes it claims (signed + unsigned bitwise with broadcasting,
over-shift, `LogSoftmax` large-magnitude rows and interior axes, `Hardmax` ties
and negative interior axes). This brings the machine-verified
`CUDA_COVERED_OPS` list length from **118** to **125** op names. (The narrative
"113" figure above is a stale pre-batch-3 snapshot; the authoritative count is the
`CUDA_COVERED_OPS` slice length, which the `covered_ops_have_no_duplicates` test
guards.)

The issue #67 operator-coverage batch 5 adds six more advertised op names — the
`com.microsoft` fused GELU activations `BiasGelu` (exact GELU of `X + bias`),
`FastGelu` (tanh GELU of `X` + optional broadcast bias), and `QuickGelu`
(`X · sigmoid(alpha · X)`) in f32/f16/bf16; the cumulative product `CumProd`
(f32/i64, `exclusive`/`reverse`); and the index reductions `ArgMax`/`ArgMin`
(f32/f16/bf16 → Int64, honouring `keepdims` and `select_last_index`). All are
**NVRTC-custom** kernels matched to the CPU EP: the fused GELUs evaluate the
error/tanh GELU in `double` to stay bit-close to the CPU oracle
(`contrib_fused.rs`) and guard the `-inf → 0` case; `CumProd` mirrors the
deterministic per-lane `CumSum` scan; and `ArgMax`/`ArgMin` reproduce the CPU
first-index (or, with `select_last_index`, last-index) tie-break. Each is
GPU-validated against the CPU oracle on the local CUDA host across the
dtypes/attributes it claims (bias broadcasting, the `FastGelu` no-bias arity and
`-inf` guard, `CumProd` exclusive/reverse/negative-axis and i64 byte-exact, and
`ArgMax`/`ArgMin` keepdims/axis variants plus a falsifiable tie-break probe).
This brings the machine-verified `CUDA_COVERED_OPS` list length from **125** to
**131** op names. `ArgMax`, `ArgMin`, and `CumProd` move out of the CPU `ai.onnx`
gap list, and `BiasGelu`/`FastGelu`/`QuickGelu` are no longer `com.microsoft`
gaps.

The issue #67 operator-coverage batch 6 adds three standard-domain structural
operators: `GatherND`, `SpaceToDepth`, and `EyeLike`. All three use
dtype-agnostic NVRTC byte kernels rather than a vendor library:
`GatherND` supports Int64 indices (Int32 since opset 29), negative wrapping, tuple tails, and
`batch_dims`; `SpaceToDepth` rearranges arbitrary fixed-width NCHW tensors; and
`EyeLike` emits exact zero/one storage for every numeric/bool dtype allowed by
its opset, including BF16 from opset 22. GPU parity covers batch dimensions,
negative indices, multiple channels, dtype overrides, diagonal offsets, and
empty tensors. This raises the
machine-verified `CUDA_COVERED_OPS` count from **131** to **134** and the current
CPU standard-domain parity count from **102 / 141** to **105 / 141**. These ops
move out of the CPU `ai.onnx` gap list.

The issue #67 operator-coverage batch 7 adds `Pad` and `Range`. `Pad` supports
all four ONNX modes, negative cropping, subset/negative axes, and arbitrary
fixed-width element storage. `Range` supports f32/f16/bf16 and Int64 with
positive or negative deltas. GPU parity covers nonzero constant fill, subset
axes, cropping, reflect/wrap modes, fractional float steps, narrow float
storage, and descending Int64 sequences. This raises the machine-verified
`CUDA_COVERED_OPS` count from **134** to **136** and current CPU standard-domain
parity from **105 / 141** to **107 / 141**.

Packed `Pad` crops before selecting source lanes and uses one CUDA thread per
output byte to avoid races and clear unused tail bits. These packed dtypes and
FLOAT8E8M0 are supported in standalone nxrt only; ORT plugin registration and
claim dtypes are unchanged. The
`pad_low_bit_native_cuda_conformance` selector in `cuda_conformance_gpu` checks
independently packed reference bytes on the CUDA provider without CPU fallback.

The issue #67 operator-coverage batch 8 adds `ScatterND`, `HannWindow`,
`HammingWindow`, and `BlackmanWindow`. `ScatterND` performs deterministic,
ordered slice updates with negative-index wrapping and all opset-18 reductions
for f32/f16/bf16/Int64 data. The three window operators share one generalized
NVRTC implementation and support periodic/symmetric generation in
f16/bf16/f32/f64. GPU parity covers slice updates, duplicate indices,
`add`/`mul`/`max`, negative indices, every supported window dtype, and both
periodic modes. This raises `CUDA_COVERED_OPS` from **136** to **140** and CPU
standard-domain parity from **107 / 141** to **111 / 141**.

The issue #67 operator-coverage batch 9 adds per-tensor `QuantizeLinear` and
`DequantizeLinear` (f32 with scalar or blocked scale, with optional matching
INT4/UINT4 or INT8/UINT8 zero points),
deterministic inference-mode `Dropout` (identity data plus optional all-true
mask), and `NonZero` coordinate extraction for f32/f16/bf16. Inline GPU parity
covers signed and unsigned quantization, saturation and ties-to-even rounding,
multi-output Dropout, multiple ranks, narrow float storage, signed zero, and
NaN. This raises `CUDA_COVERED_OPS` from **140** to **144** and CPU
standard-domain parity from **111 / 141** to **115 / 141**.

CUDA `Dropout` accepts an optional scalar ratio (ignored in inference) and an
omitted or false `training_mode`. Opset 22 adds BFloat16 ratios and the four ONNX
FP8 data and ratio types. Explicit `training_mode` requires a scalar device
read and therefore declines CUDA graph capture; omit it to keep capture
available. CUDA rejects `training_mode=true`; stochastic training is not
implemented on either provider. Both providers now reject off-schema integer
data rather than treating it as inference identity.

The issue #67 operator-coverage batch 10 adds `AffineGrid`,
`BatchNormalization`, `Compress`, `DynamicQuantizeLinear`,
`GlobalAveragePool`, `GlobalLpPool`, `GlobalMaxPool`, and `LpNormalization`.
The implementations share three small NVRTC families: fixed-width data
transforms, channel-wise normalization, and block reductions. GPU parity covers
two- and three-dimensional affine grids, `align_corners`, negative and omitted
Compress axes, f32/f16/bf16 normalization and pooling, non-default Lp powers,
negative/interior normalization axes, and dynamic quantization for mixed-sign,
constant, and empty inputs. Historical snapshot after batch 10: **152** advertised CUDA op names, **157**
CUDA `(domain, op_type)` pairs, and **134 / 145** CPU standard-domain op types.

ONNX opset 22 adds BF16 to the three global pooling schemas. The `global_pool_v22`
session tests check exact BF16 results on native CPU and on CUDA without fallback;
the batch 10 tests retain legacy-opset kernel parity coverage.

The issue #67 operator-coverage batch 11 adds `InstanceNormalization` and
`GroupNormalization`; batch 12 adds `LpPool`, `CenterCropPad`, and `Col2Im`.
The latter shares a general N-D pooling geometry path and a fixed-width index
transform module. GPU parity covers p=1/p=2, asymmetric padding, strides,
dilation, `ceil_mode`, mixed crop/pad with odd differences and selected axes,
and overlapping Col2Im accumulation with both stride/padding and dilation.
Historical snapshot after batch 12: **157** advertised CUDA op names, **162**
CUDA `(domain, op_type)` pairs, and **139 / 145** CPU standard-domain op types.

The issue #67 operator-coverage batch 13 adds `QLinearMatMul` and `Resize`.
`QLinearMatMul` preserves the CPU reference's wrapping i32 accumulation,
ties-to-even requantization, and per-tensor/per-row/per-column quantization for
Int8 and Uint8. `Resize` supports nearest and N-D linear interpolation with
`half_pixel`, `align_corners`, `asymmetric`, and Resize-19 `half_pixel_symmetric`
coordinates, scales or sizes, selected axes, and all four standard nearest
rounding modes. Cubic, `pytorch_half_pixel`, `tf_crop_and_resize`, antialiasing,
and non-stretch aspect policies remain fail-closed at the claim gate. GPU parity
covers quantized signed/unsigned and batched per-axis cases plus nearest/linear
upsampling and downsampling across the supported coordinate and control modes.
Historical snapshot after batch 13: **159** advertised CUDA op names, **164**
CUDA `(domain, op_type)` pairs, and **141 / 145** CPU standard-domain op types.

The issue #67 operator-coverage batch 14 adds `ConvTranspose` and `GridSample`.
Standalone `ConvTranspose` covers 1-D/2-D/3-D f16/f32/f64 and opset-22+ bf16
overlap-add with strides, asymmetric pads, dilations, output padding, bias, groups,
and depthwise geometry. SAME_UPPER and SAME_LOWER target `input * stride`;
explicit `output_shape` overrides `pads`.
Standalone `GridSample` supports `bilinear`, `bicubic`, and `nearest` on 2-D
inputs at opsets 16–19; opset 20 onward supports `linear`, `cubic`, and `nearest`
on 1-D, 2-D, and 3-D inputs. All support zeros, border, and reflection with
either `align_corners` setting. X/Y and grid independently support f32 and f16,
plus bf16 starting at opset 22. Higher spatial ranks and other dtypes are not
claimed. The ORT CUDA plugin retains 2-D linear/nearest routes with matching
f32, f16, or bf16 inputs. Historical snapshot after batch 14: **163** advertised CUDA op names, **168**
CUDA `(domain, op_type)` pairs, and **143 / 145** CPU standard-domain op types.

The issue #67 operator-coverage batch 15 adds `com.microsoft::LinearAttention`
(Gated DeltaNet / gated delta-rule linear attention), the recurrent attention of
the Qwen3.5 / Qwen3-Next **hybrid** family. A single NVRTC kernel (f32/f16/bf16
entry points) exploits the fact that each column of the per-head state matrix
`S[d_k, d_v]` evolves independently, mapping one thread to each `(batch, kv_head,
d_v-column)` and running the whole recurrent scan in **f32** (state kept in a
per-thread f32 register array so the arithmetic matches ORT's `float` CPU kernel
regardless of I/O dtype). It covers all four `update_rule` variants (linear,
gated, delta, gated_delta), standard and inverse GQA, key-head sharing
(`n_k < H_kv`), per-head and per-key-dim decay, per-head and shared beta, and
step-to-step state carry via `past_state`/`present_state`. The claim gate
fail-closes on unsupported dtypes and `d_k > 256`. GPU parity validates output
and present_state against the CPU EP oracle across every variant plus a
chained-vs-full state-carry proof. The committed
`qwen35_0_8b_placement_lock.rs` fixture proves all 18 LinearAttention nodes in
Qwen3.5-0.8B place on CUDA. The previously quoted 2B/9B placement counts came
from uncommitted external model probes and are intentionally not repeated as
repository evidence. This pairs with `CausalConvWithState` to land the hybrid
decode path.

---

## Custom-kernel candidates (with WHY)

Ops that justify a **custom fused NVRTC / CUTLASS kernel** — either no library
covers them, or fusion measurably beats calling a library op-by-op. Ordered by
expected impact for transformer inference.

1. **`FusedAttention` → fused `AttentionKernel` lowering** *(Phase-2b kernel
   implemented)* — tiled online-softmax now removes the `[B,H,Sq,Sk]` HBM tensor
   for f32/f16/bf16 prefill and is 1.53x faster for H200 f16 S=512. Long-context
   tuning and the `FusedAttention` graph rewrite remain; automatic dispatch keeps
   cuBLASLt/softmax at measured slower shapes. See `CUDA_FLASH_ATTENTION.md`.
2. **`LayerNormalization` / RMSNorm (fused)** — mean+variance reduction, the
   normalize, and the affine (`γ·x̂+β`) in **one** kernel over one HBM read.
   A library path is a reduction + several pointwise passes; the fused kernel
   removes the intermediate traffic. Add the residual add (`x+sublayer`) to make
   it **residual+norm** — a further fusion that saves a whole tensor round-trip.
3. **`FusedGemm` / `FusedMatMulBias` (cuBLASLt epilogue) — implemented.**
   `CUBLASLT_EPILOGUE_GELU_BIAS` / `RELU_BIAS` / `BIAS` run activation+bias
   inside GEMM, eliminating the separate elementwise pass.
4. **Elementwise chain fusion** — the unary/binary NVRTC kernels are deliberately
   *ours* (not cuDNN OpTensor) precisely so a producer→activation→add chain can
   be fused into a single pointwise kernel (one HBM read/write instead of N).
   This is why activations are NVRTC-custom in the matrix above.
5. **RoPE (rotary position embedding)** — no library op; a small fused kernel
   applying the sin/cos rotation in place over Q/K. Pure win, transformer-
   ubiquitous.
6. **Elementwise chain fusion** remains the next pointwise optimization;
   dtype-generic NumPy broadcasting is now implemented for arithmetic binaries.

Everything else in the matrix (`ReduceMean`→cub, `Softmax`→cuDNN, `Cast`,
data-movement) is a **straight library/primitive mapping**, not a custom-kernel
candidate.

---

## Runtime / build notes

- **Build is toolkit-free.** `cargo build -p nxrt-ep-cuda` compiles with
  no CUDA toolkit because `cudarc` uses `dynamic-loading`; the driver, cuBLASLt,
  and NVRTC are `dlopen`'d at run time. Adding the `cudnn` feature for the ⏳
  norm/softmax/conv rows preserves this (cuDNN is dlopen'd too).
- **cuDNN is enabled** through cudarc's `cudnn` feature and a lazy, stream-bound
  backend in `CudaRuntime`; softmax, reductions, and Conv share that handle.
- **Runtime execution requires the libraries on the loader path.** A host with
  only `libcuda` (driver) but **without** `libcublasLt` / `libcudnn` can *build*
  and can run *pure-driver* code, but cuBLASLt/cuDNN ops error/skip until those
  libs are installed. Every such failure is an actionable `EpError` (RULES.md #1)
  naming the missing library and how to fix it.
- **GEMV and fusion A/B experiments** require building `nxrt-ep-cuda` with
  `bench-tuning` (`gpu-tests` includes it). Standard builds keep the automatic
  kernel and fusion decisions. See the [experiment registry][env-registry] for
  individual overrides and defaults. For diagnostic messages about rejected
  CUDA fusions, dequantization paths, or mask capacity bindings, use
  `RUST_LOG=nxrt_ep_cuda=debug,nxrt_session=debug`.

[env-registry]: ../../.github/scripts/env_var_registry.json

`SkipSimplifiedLayerNormalization` raised the advertised CUDA set to **61** op names; `MatMulNBits` raised it to **62**. `Gather`, `Shape`, and `Constant` raise it to **65**; Gather uses an NVRTC device indexed-copy kernel, while Shape and Constant correctly use host metadata construction plus H2D upload.

---

## Conformance profile & GPU parity sweep

The CUDA EP is validated against the **CPU EP as the reference oracle** through a
declarative *conformance profile* rather than ad-hoc per-op tests. The profile
lives in `crates/nxrt-ep-cuda/tests/cuda_conformance_gpu.rs` and its
shared parity harness in `crates/nxrt-ep-cuda/tests/common/mod.rs`.

### What the profile is

A **conformance profile** is a table with exactly one entry per op in
`CUDA_COVERED_OPS` (`kernels/mod.rs`). Each op is classified as either:

- **`Sweep`** — inline `(op, dtype, shapes, attrs)` parity cases that a single
  generic harness runs on the real GPU and compares to the CPU EP running the
  identical node. New parity coverage is concentrated here on ops that
  previously had *no* dedicated parity test at all (e.g. `Sqrt`, `Erf`, `Tanh`,
  `Sigmoid`, `Abs`, `Neg`, `Reciprocal`, `Log`, `Sign`, `Floor`, `Ceil`,
  `Round`, `Sin`, `Cos`, `Softplus`, `Pow`, `Min`, `Max`, `ReduceMean/Max/Min`,
  `Cast`, `CastLike`, `Not`, `Gemm`, `SkipLayerNormalization`).
- **`Dedicated`** — covered by a named dedicated GPU suite (another
  `tests/*_gpu.rs` file). The profile records the suite file and a one-line note.

### Coverage-of-coverage guards (no GPU required — run in CI)

Three audits run on any host, including GPU-less CI runners, and are the
highest-value deliverable:

- `every_covered_op_has_a_conformance_entry` — **fails the moment an op is added
  to `CUDA_COVERED_OPS` without a parity test entry** (the "claimed but
  untested" defect class — exactly the miss that let `ReduceLogSumExp` and bf16
  coverage gaps slip through). It also flags stale entries for ops no longer
  covered.
- `dedicated_suites_exist_and_name_their_op` — reads each referenced suite file
  and asserts it actually names its op, so a deleted, renamed, or gutted suite
  cannot silently leave an op unverified.
- `profile_has_no_duplicate_entries`.

### How to run

The parity sweep is a normal `#[test]` that **graceful-skips when no CUDA device
is present**, so it is safe on CPU-only CI. Run the whole conformance suite on a
GPU box with:

```bash
CUDA_VISIBLE_DEVICES=0 cargo test -p nxrt-ep-cuda --features cuda \
    --test cuda_conformance_gpu -- --nocapture
```

The no-GPU audits alone (fast, deterministic, CI-friendly):

```bash
cargo test -p nxrt-ep-cuda --features cuda --test cuda_conformance_gpu \
    -- --skip conformance_sweep_matches_cpu
```

There is intentionally **no new GPU GitHub Actions workflow**: hosted CI runners
have no GPU, so the sweep would only ever skip there. The no-GPU audits provide
the enforcement in CI; the on-device parity sweep is run on a GPU host (e.g. an
H100/H200 box) as documented above.
### Standard quantized MatMul patterns

The native CPU and CUDA optimizers fuse FP32 MatMul with a private RHS
decoded by opset-21+ `DequantizeLinear`. The initializer can be native INT4
or UINT4, or opset-29 `Unpack` of UINT8 words into UINT8 4-bit codes. Use
rank-2 weights in `[K,N]` order or `[N,K]` followed by a swap transpose.
Quantization is blocked along K (including negative axis notation), with
a power-of-two block size of at least 16, FP32 scales, and an optional
matching zero-point initializer. An omitted zero point means zero. `Unpack`
must specify an immutable scalar count equal to K.

For GGUF, emit a flat UINT8 initializer, opset-29 `DequantizePacked` with
logical shape `[N,K]`, and a swap transpose. Blocks must fit within each
row without padding. A redundant FLOAT-to-FLOAT Cast before or after the
transpose is allowed. All 28 registered GGUF profiles use the same block
decoder as standalone `DequantizePacked`. Precision-changing casts, shared decoded
values, shared inline GGUF bytes, or other layouts also retain the original
graph.

CUDA uses these fusions only when the activation is statically known to
contain one row and launch geometry permits it. CPU can stream decoded
rows for multiple activation rows. Neither fused path materializes the
full decoded weight matrix.

For eager `BlockQuantizedMatMul` prefill, CUDA materializes FP32 weight chunks
and uses the cuBLASLt workspace sized at preparation. If the aligned re-query
returns an invalid split-K count, CUDA retries the workspace-discovery plan
and validates that it fits the existing allocation before launch. The direct
packed path and the prefill threshold are unchanged.

Packed Gather fuses when axis 0 selects whole block-aligned slices, preserving
the decoded dtype. Packed `GroupedMatMul` fuses unbiassed FLOAT projections
with integer routes and `transB=1` when the `[experts, outputs, depth]`
weight bank is row-aligned. These paths decode only selected slices or expert
projection blocks. Shared decoded tensors retain the original graph.
