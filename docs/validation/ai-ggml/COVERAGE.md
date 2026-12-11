# ggml coverage audit

The inventory uses llama.cpp commit
`d3178706c44cca43ac5f4c37b60715f9aa254938` and its
[`ggml.h`](https://github.com/ggml-org/llama.cpp/blob/d3178706c44cca43ac5f4c37b60715f9aa254938/ggml/include/ggml.h).
It tracks the upstream operator enum, the unary and GLU subtypes, and
packed data formats. The `COUNT` values are sentinels. The
[ai.ggml wire contract](../../architecture/AI_GGML_OPSET.md) describes
the admitted signatures. The [projection tests](../../../crates/onnx-runtime-ep-drift-plugin/tests/ggml_projection.rs)
and [validation notes](README.md) identify exercised paths and providers.

A registered operator proves that its documented wire form has a
lowering. A fixture proves its specific dtypes, attributes, shapes,
and backend. A standard ONNX candidate identifies an export path
that still needs ggml-specific verification. This inventory does
not infer model support from a standalone operator fixture.

## Upstream operator inventory

| Status | Upstream entries | Mapping or remaining work |
| --- | --- | --- |
| Registered | `GGML_OP_MUL_MAT`, `GGML_OP_MUL_MAT_ID`, `GGML_OP_OUT_PROD` | Packed and dense `MulMat`, `MulMatId`, and `MulMatIdExt`, plus `OutProd`. The `MulMatIdExt` wire form omits activation scales. |
| Registered | `GGML_OP_GET_ROWS`, `GGML_OP_SET_ROWS` | Packed and dense rank-two through rank-four `GetRows`, plus functional `SetRows`. Packed batch lookup has rank-three and rank-four cases for all 28 encodings. Physical cache-write behavior remains separate. |
| Registered | `GGML_OP_CONV_TRANSPOSE_1D`, `GGML_OP_CONV_TRANSPOSE_2D`, `GGML_OP_CONV_2D`, `GGML_OP_CONV_2D_DW` | `ConvTranspose1d`, `ConvTranspose2d`, `Conv2d`, `Conv2dDw`. See direct-convolution fixtures for covered geometries. |
| Registered | `GGML_OP_IM2COL`, `GGML_OP_COL2IM_1D` | `Im2Col` and `Col2Im1d`. The fixtures cover static geometries. |
| Registered | `GGML_OP_POOL_1D`, `GGML_OP_POOL_2D` | `Pool1d` and `Pool2d`. Fractional 2D padding and ordered CPU max-pool NaN behavior still need coverage. |
| Registered | `GGML_OP_PAD_REFLECT_1D`, `GGML_OP_ROLL`, `GGML_OP_TIMESTEP_EMBEDDING`, `GGML_OP_TRI` | `PadReflect1d`, `Roll`, `TimestepEmbedding`, and `Tri`. Static-shape fixtures cover both Native CPU and strict Metal. |
| Registered | `GGML_OP_ROPE`, `GGML_OP_ROPE_BACK` | `Rope` and `RopeBack` cover scalar positions, MRoPE, IMRoPE and vision modes. The fixtures exercise offset, factors, YaRN, and representative stream schedules. |
| Registered | `GGML_OP_SOFT_MAX` | `SoftMax` covers scale, periodically repeated additive masks, per-head slopes, and sinks. |
| Registered | `GGML_OP_FLASH_ATTN_EXT`, `GGML_OP_LIGHTNING_INDEXER`, `GGML_OP_TOP_K_MASK` | `FlashAttnExt` and indexed forms, `LightningIndexer`, and `TopKMask`. Consult the attention fixtures for masks, grouping, bias, sinks, and max-bias cases. |
| Registered | `GGML_OP_SSM_CONV`, `GGML_OP_SSM_SCAN`, `GGML_OP_RWKV_WKV6`, `GGML_OP_RWKV_WKV7`, `GGML_OP_GATED_LINEAR_ATTN`, `GGML_OP_SOLVE_TRI`, `GGML_OP_GATED_DELTA_NET` | Corresponding recurrent and triangular-solve operators. See the fixtures for state, broadcast, replay, and snapshot cases. |
| Registered | `GGML_OP_DSV4_HC_COMB`, `GGML_OP_DSV4_HC_PRE`, `GGML_OP_DSV4_HC_POST` | The hyper-connection family. Tests exercise separate and composed variants. |
| Registered | `GGML_OP_GLU` | All seven subtypes have wire names. See subtype inventory below. |
| Registered | `GGML_OP_ADD`, `GGML_OP_SUB`, `GGML_OP_MUL`, `GGML_OP_DIV`, `GGML_OP_REPEAT` | Periodic FP32, FP16 and BF16 arithmetic with FP32 intermediates, and bit-preserving Repeat. AddCast returns FLOAT for low-precision or GGUF-packed A with FLOAT B. Native CPU Add also encodes Q1_0, Q2_0, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, TQ1_0, TQ2_0, MXFP4, NVFP4, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_NL, IQ4_XS and F8_E4M3 outputs. These cover the formats with a registered encoder in the pinned ggml CPU Add path. Packed Add fixtures check exact bytes. Packed output on device remains open. |
| Registered | `GGML_OP_SCALE`, `GGML_OP_CLAMP` | FLOAT, FLOAT16 and BFLOAT16 scalar arithmetic. The fixture covers ordered bounds, NaN input, signed zero and inverted bounds. |
| Registered | `GGML_OP_SQR`, `GGML_OP_SQRT`, `GGML_OP_LOG`, `GGML_OP_SIN`, `GGML_OP_COS`, `GGML_OP_LEAKY_RELU` | FLOAT, FLOAT16 and BFLOAT16. The elementwise math fixture verifies finite examples, domain edges, NaN, infinities and signed zero. |
| Registered | `GGML_OP_SUM`, `GGML_OP_SUM_ROWS`, `GGML_OP_CUMSUM`, `GGML_OP_MEAN`, `GGML_OP_ARGMAX`, `GGML_OP_COUNT_EQUAL` | Native CPU reductions with portable ggml accumulation and ordered ArgMax. The CountEqual reference uses matrices. Device execution remains open. |
| Registered | `GGML_OP_TOP_K`, `GGML_OP_ARGSORT` | Native CPU indices-only row selection, with deterministic ties and NaN placement. Reference checks sorted order for distinct scores and TopK membership. Device execution remains open. |
| Registered | `GGML_OP_DUP`, `GGML_OP_CONCAT`, `GGML_OP_CONT`, `GGML_OP_RESHAPE`, `GGML_OP_PERMUTE`, `GGML_OP_TRANSPOSE` | Dense value movement and packed Dup, Cont, Reshape and Concat. The fixture checks FP16 payloads and Q4_0 row blocks. |
| Registered | `GGML_OP_CPY`, `GGML_OP_VIEW` | Functional copies and bounded dense or packed strided reads. Fixtures check destination shape and dtype, overlapping reads, and Q4_0 unpacking. Native CPU also supports quantizing Cpy with the packed Add codecs. Physical aliasing and device encoding remain open. |
| Registered | `GGML_OP_NORM`, `GGML_OP_RMS_NORM`, `GGML_OP_GROUP_NORM`, `GGML_OP_L2_NORM` | Native CPU normalization and fused RmsNormMul. Fixtures cover BFLOAT16 RMS, uneven channel grouping, L2 epsilon and periodically repeated weights. |
| Registered | `GGML_OP_DIAG`, `GGML_OP_ARANGE`, `GGML_OP_FILL` | Static diagonal construction, range constants and functional fill. The fixture checks raw FP16 diagonal bits, signed zero and fractional steps. |
| Registered | `GGML_OP_UPSCALE`, `GGML_OP_PAD` | Static signed zero-fill and circular padding, nearest interpolation on Native CPU and Metal, and weighted interpolation on Native CPU. |
| Registered | `GGML_OP_ADD_ID` | `AddId` checks expert IDs and preserves skipped routes bit-for-bit. See the independent indexed expert bias fixture. |
| Registered | `GGML_OP_ACC`, `GGML_OP_SET` | `Acc` and `Set` preserve functional results for disjoint in-bounds element ranges. Physical aliasing requires separate execution evidence. |
| Registered | `GGML_OP_IM2COL_3D`, `GGML_OP_CONV_3D` | `Im2Col3d` and direct `Conv3d` with explicit batch and channel axes. See the volumetric fixtures. |
| Registered | `GGML_OP_WIN_PART`, `GGML_OP_WIN_UNPART` | `WinPart` and `WinUnpart` cover row-major windows, bottom and right padding, and cropping. |
| Registered | `GGML_OP_GET_REL_POS`, `GGML_OP_ADD_REL_POS` | `GetRelPos` and `AddRelPos` cover equal-length lookup and two-axis score bias. The lookup fixture verifies odd FP16 extents and preservation of NaN payloads. |
| Registered | `GGML_OP_UNARY` | All 22 subtypes have standalone wire names. See subtype inventory below. |
| Activation gradients | `GGML_OP_SILU_BACK`, `GGML_OP_SIGMOID_BACK` | `SiluBack` and `SigmoidBack` lower to standard ONNX arithmetic with FLOAT intermediates. FLOAT and FLOAT16 projection vectors follow the pinned ggml CPU operand order (DY, X). |
| Periodic reduction | `GGML_OP_REPEAT_BACK` | `RepeatBack` has Native CPU coverage for right-aligned rank reduction and FLOAT accumulation order. |
| Softmax gradient | `GGML_OP_SOFT_MAX_BACK` | `SoftMaxBack` lowers the last-axis FLOAT Jacobian-vector product with explicit scale and zero-only max_bias. The reference uses two independent rows. |
| RMS normalization gradient | `GGML_OP_RMS_NORM_BACK` | `RmsNormBack` preserves Native CPU FLOAT products and DOUBLE summation. The two-row fixture exercises cancellation and epsilon on an all-zero input row. |
| Row gather gradient | `GGML_OP_GET_ROWS_BACK` | `GetRowsBack` has Native CPU FLOAT and FLOAT16 update coverage for ordered duplicates, untouched rows and bounds rejection. |
| Dense cross entropy | `GGML_OP_CROSS_ENTROPY_LOSS`, `GGML_OP_CROSS_ENTROPY_LOSS_BACK` | `CrossEntropyLoss` and `CrossEntropyLossBack` lower to standard ONNX with row-wise softmax and normalization by total row count. Native CPU and strict Metal match the pinned ggml reference on dense labels and large logit offsets. The forward lowering uses an explicit singleton axis after classes to preserve finite Metal results on the tested layout. |
| Pooling gradients | `GGML_OP_POOL_2D_BACK` | `Pool2dBack` has Native CPU FLOAT coverage for max ties, overlapping windows, and padded average gradients over two planes. |
| Patch extraction gradient | `GGML_OP_IM2COL_BACK` | `Im2ColBack` covers 1D and 2D FLOAT Native CPU layouts with batch and channel axes, overlapping taps, padding, stride and dilation. |
| Optimizer updates | `GGML_OP_OPT_STEP_ADAMW`, `GGML_OP_OPT_STEP_SGD` | `OptStepAdamW` and `OptStepSgd` expose updated weights and AdamW moments. The reference captures two updates with different gradients and learning rates. |
| Attention gradient | `GGML_OP_FLASH_ATTN_BACK` | `FlashAttnBack` covers legacy FLOAT attention gradients with grouped KV heads and optional causal masking. Native CPU and strict Metal match the independent ggml fixture. It constructs the packed gradient result directly and calls the retained CPU kernel because the pinned public constructor aborts. |
| Runtime or process-local | `GGML_OP_NONE`, `GGML_OP_MAP_CUSTOM1`, `GGML_OP_MAP_CUSTOM2`, `GGML_OP_MAP_CUSTOM3`, `GGML_OP_CUSTOM`, `GGML_OP_SLEEP` | Graph input and parameter marker, process-local callbacks, and timing operation. No serialized ai.ggml contract. |

## Subtypes

| Status | Upstream entries | Mapping or remaining work |
| --- | --- | --- |
| GLU wire names | `GGML_GLU_OP_REGLU`, `GGML_GLU_OP_GEGLU`, `GGML_GLU_OP_SWIGLU`, `GGML_GLU_OP_SWIGLU_OAI`, `GGML_GLU_OP_GEGLU_ERF`, `GGML_GLU_OP_GEGLU_QUICK`, `GGML_GLU_OP_SWIGLU_CLAMP` | `ReGLU`, `GeGLU`, `SwiGLU`, `SwiGLUOai`, `GeGLUErf`, `GeGLUQuick`, `SwiGLUClamp`. All seven have FLOAT Native CPU coverage and bit-exact FLOAT16 and BFLOAT16 fixtures against pinned ggml on Native CPU and strict Metal. |
| Registered | `GGML_UNARY_OP_ABS`, `GGML_UNARY_OP_SGN`, `GGML_UNARY_OP_NEG`, `GGML_UNARY_OP_TANH`, `GGML_UNARY_OP_ELU`, `GGML_UNARY_OP_RELU`, `GGML_UNARY_OP_SIGMOID`, `GGML_UNARY_OP_SILU`, `GGML_UNARY_OP_HARDSWISH`, `GGML_UNARY_OP_HARDSIGMOID`, `GGML_UNARY_OP_EXP`, `GGML_UNARY_OP_SOFTPLUS`, `GGML_UNARY_OP_FLOOR`, `GGML_UNARY_OP_CEIL`, `GGML_UNARY_OP_ROUND`, `GGML_UNARY_OP_TRUNC` | Standalone wire operations with ggml rounding and constants. Six direct operations also have strict Metal coverage. |
| Registered | `GGML_UNARY_OP_STEP`, `GGML_UNARY_OP_GELU`, `GGML_UNARY_OP_GELU_QUICK`, `GGML_UNARY_OP_EXPM1`, `GGML_UNARY_OP_GELU_ERF`, `GGML_UNARY_OP_XIELU` | Standalone CPU formulas. The fixture also checks XiELU parameter preprocessing. |

## Packed formats and consumers

The 28 IDs in the
[packed format registry](../../../crates/onnx-runtime-ir/src/dequantize_packed.rs)
match the block-encoded IDs in the pinned header. This includes
F8_E4M3's one-byte encoding. The other eight live IDs describe plain
scalar layouts. Removed IDs are excluded.

| Consumer | Evidence | Remaining verification |
| --- | --- | --- |
| `Dequantize` and `GetRows` | The registry and Drift codec admission cover 28 encodings. Tests include independent ggml dequantization references, an all-code F8_E4M3 check, and batched row selection across all codecs at FLOAT, FLOAT16, and BFLOAT16 precision. Native CPU also covers DOUBLE output for batched row selection. | Verify additional layouts and full GGUF model parity. Drift's decode admits FLOAT, FLOAT16, and BFLOAT16. |
| `MulMat` | Packed block metadata, Metal per-codec projections, rank-four packed projections, and dense FLOAT/FLOAT16/BFLOAT16 weights with grouped rank-four broadcasting against ggml. The public SmolLM2 Q4_K_M checkpoint compares all logits at prefill and two cached decode steps with llama.cpp using independently dequantized FLOAT weights. | Native CPU Q8_0 activation arithmetic is verified with Q4_0 and Q8_0 weights at ranks two and four. Verify additional activation dtypes, dot partners and full-model quantized-activation parity. |
| `MulMatId` and fused expert operators | Grouped per-codec tests, route-slot and skipped-route tests, mixed bank formats, explicit fused expert fixtures with partial and all-skipped routing on strict Metal, a serialized biased expert subgraph, and dense routed projection references with FLOAT/FLOAT16/BFLOAT16 weights. The Huihui Q4_K_M checkpoint exercises 84 packed MulMatId nodes on CPU, 28 explicit PackedExpertMlp nodes on Metal, and 28 explicit MulMatIdSwiGLU nodes on Metal in separate graphs against llama.cpp with FLOAT activation arithmetic. A metadata-only top-2 variant exercises both fused Metal graphs with unequal mixture weights against llama.cpp. Native CPU verifies Q8_0 activation arithmetic for Q4_0 and Q8_0 routed banks against ggml, with post-dot expert scaling in MulMatIdExt. | Verify additional fused shapes, codec combinations and scales. |
| `OutProd` | Native CPU and strict Metal match ggml CPU reference outputs for all 26 admitted packed encodings, with two blocks per row, three contraction rows and two batch axes. Both tests reject Q8_1 and Q8_K, which have no pinned ggml OutProd kernel. | Full GGUF model parity remains separate from this operator fixture. |
| `SetRows` | Functional row updates and device execution are tested. | Prove physical in-place Metal cache updates separately. |

## Complete mixed GGUF fixture

`qwen4_mixed_ai_ggml_packed_projections_and_complete_state` builds the
original synthetic Qwen4 GGUF with Q4_K, Q8_0 and IQ4_NL tensors. The
fixture re-encodes recognized packed grouped and dense projections as
`ai.ggml::MulMatId` and `ai.ggml::MulMat`, and remaining packed dequantizers as
`ai.ggml::Dequantize` before Native CPU import. Both the whole-prompt
and chunked schedules compare every logit, hidden value and all eight
state ports against the existing independent NumPy reference for the
same GGUF bytes. Real-checkpoint llama.cpp parity remains separate.

## Source-backed priorities

- Exercise `AddId` within full MoE graph exports for the gate, up, and down
  expert biases in [llama-graph.cpp](https://github.com/ggml-org/llama.cpp/blob/d3178706c44cca43ac5f4c37b60715f9aa254938/src/llama-graph.cpp).
- The remaining RoPE parameter
  forms need a graph export and execution fixture before a coverage claim.
- Once the wire paths are available, validate complete GGUF models with the
  [llama.cpp comparison tooling](../../../scripts/gguf_llama_conformance/README.md).
  Operator fixtures alone only establish local parity.
