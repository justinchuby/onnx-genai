# Experimental ai.ggml operator set

An ONNX model imports domain `ai.ggml` at version **1**. This project-owned
experiment preserves selected ggml operation boundaries while leaving placement,
fusion, scheduling, and storage to the runtime. The import is explicit. Ordinary
ONNX arithmetic continues to use the standard ONNX domain.

## Portable GGUF model functions

`onnx_runtime_loader::encode_gguf_model` emits supported top-level GGUF
calls in `pkg.gguf` opset 1, with their standard ONNX
`FunctionProto` bodies bundled in the same model. Canonical
FLOAT projection bodies cover packed `MulMat`, rank-two shared-activation
`MulMatId`, `MulMatIdSwiGLU`, and weighted `PackedExpertMlp`. Their
overloads identify the packed formats, geometry, and routing count when
applicable. Drift verifies both the declaration and the live function body,
then checks bindings before claiming a packed kernel.

Other bodies reuse existing standard lowerings with a compatible ONNX
opset import. They include packed row lookup and expert projections,
normalization and reduction, interpolation, training gradients, and
control flow with nested graph bodies. `GatedDeltaNet` uses
`LinearAttention` at opset 29, including for per-channel gates and state
snapshots. A static-window `SsmConv` uses `CausalConvWithState` at opset
29. The ordinary model-function path inlines a function when no provider
claims it.

Q8_0 activation arithmetic expands to rounded per-block integer codes,
FLOAT16-stored scales, and integer block dot products for Q4_0 and Q8_0
weight banks. The body checks routes and active block scales.
The ordinary ONNX encoder
keeps its existing serialization behavior.

## MulMatId (version 1)

| Port | Type | Shape and meaning |
|---|---|---|
| `X` | FLOAT | `[M, K]` shared activation rows or `[M, A, K]` with activation slots |
| `W` | UINT8 | Flat original GGUF blocks of a logical `[E, N, K]` expert bank, contiguous in K-major rows |
| `ids` | INT32 or INT64 | `[M, S]` zero-based expert IDs in `[0, E)` |
| `Y` | FLOAT | `[M, S, N]` results in the order of the provided IDs |

The required `shape` attribute is `[E, N, K]` with positive extents. The
required `format` attribute is a supported `gguf:*` block format as defined by
the runtime's `DequantizePacked` metadata. K is a whole number of blocks. The
encoded byte count is exact. Each output element is the dot product of its input
row and the decoded row of its selected expert. Duplicate expert selections
preserve their slots. The default arithmetic uses FLOAT activation
values. Packed `MulMatId` and `MulMatIdExt` also accept the optional
STRING `activation_arithmetic="q8_0"` for Q4_0 and Q8_0 weights on
Native CPU. Each selected activation row uses the same scaled integer
dot arithmetic as packed `MulMat`. `MulMatIdExt` multiplies the FLOAT
expert result by the selected scale after projection. Drift Metal
requires FLOAT activation arithmetic for routed projections.

For `[M,K]`, each route uses the token's shared activation. For
`[M,A,K]`, route slot `s` reads activation slot `s % A`, matching ggml
`MUL_MAT_ID`. `A` is positive and divides `S`. Native CPU and Drift Metal
support both layouts for `MulMatId` and `MulMatIdExt`. Metal borrows
a contiguous window of activation rows when it fits the batch budget.
If modulo reuse makes the window too wide, it stages the referenced
rows within that budget. ID `-1` skips the route and writes an all-zero
output row. All other IDs must be in `[0,E)`. Use `MulMatIdExt-1` for
weight scaling. ggml enum
values, pointers, strides, and opaque op parameter arrays have no wire
representation in this domain.

The source loader retains the public operator. Native execution lowers it to the
existing typed packed grouped projection with the same input and output values.
Metal and CPU use their existing packed kernels. A future version can add other
operators after their layout, state, and numerical contracts have been tested.

Dense `MulMatId(X, W, ids)` uses no attributes and takes
`[E,N,K]` FLOAT, FLOAT16 or BFLOAT16 weights. It follows the
dense `MulMat` activation precision policy. The result is FLOAT.
For `[M,A,K]` activations the slot count and route count must be
statically known. Lowering uses GroupedMatMul and masks skipped
rows to zero. IDs other than `-1` remain subject to GroupedMatMul's
local expert bounds.

## AddId (version 1)

`AddId(X, bias, ids)` adds the FLOAT expert bias selected independently
for each route. X has shape `[M,S,N]` or `[B,M,S,N]`, bias has shape
`[E,N]`, and INT32 IDs have shape `[M,S]`. A leading batch
dimension shares the route IDs across batches. The FLOAT output
preserves X's shape.

IDs in `[0,E)` select a bias row, and ID `-1` copies the corresponding
X row without changing its bits. Other IDs fail at execution time.
The lowering uses checked Gather with a masked Add.

## MulMatIdExt (version 1)

Takes the three `MulMatId` operands followed by a required FLOAT weight
scale. The scale is a scalar, `[1]`, `[E]`, or `[E,N]`. The latter two
forms select one value or one output-channel row by expert ID for every
route. The selected scale multiplies the completed FLOAT dot product.
The lowering supports packed and dense expert weights and applies a
standard ONNX Gather, Unsqueeze when needed, and Mul. The scale table
ends with a unit row reserved for ID `-1`, so skipped output stays zero
even when a real expert has a nonfinite scale. Exporters must
omit the ggml activation-scale form. The pinned ggml CPU implementation
accepts that operand and leaves its value unused.

## MulMat (version 1)

`X` is FLOAT `[...,K]` with one to four axes. `W` is a flat UINT8 bank
with logical shape `[N,K]`. `Y` is FLOAT `[...,N]` and preserves every
leading activation axis. The required `shape` and `format` attributes
have the same byte-layout rules as `MulMatId`. Each result is a dot
product against the same packed bank. Lowering flattens the leading axes
for the packed kernel and restores them on Y. Native CPU and Drift Metal
decode weight blocks during projection. Metal supports the 28 registered
codecs for FLOAT output and uses a dedicated vectorized path for Q8_0.

Packed `MulMat` accepts optional STRING `activation_arithmetic`.
The default `float32` computes against decoded weights. With `q8_0`,
Native CPU quantizes each block of 32 FLOAT activation values to signed
eight-bit codes and a FLOAT16 scale, then uses scaled integer block
dots. The portable ggml reference rule multiplies by a FLOAT reciprocal
and rounds halfway values away from zero. Platform-specific llama.cpp
SIMD quantizers can use a different tie rule. This mode requires Q4_0 or Q8_0 weights, matching their ggml CPU
dot partners. The output remains FLOAT. Drift Metal does not implement
this arithmetic mode. Both modes preserve the same input and output
geometry.
Dense `MulMat(X, W)` uses no attributes. W has shape `[...,N,K]`
with FLOAT, FLOAT16 or BFLOAT16 storage. X has shape `[...,K]` with
the same types. BFLOAT16 weights require FLOAT or BFLOAT16 X.
Like ggml's CPU dot products, FLOAT and FLOAT16 weights use FLOAT
activations after widening, while BFLOAT16 weights round X to
BFLOAT16 before multiplication. Results are FLOAT.

Weight batch axes right-align to the batch axes of X. A singleton
weight batch broadcasts, and larger corresponding X batch axes
must be whole multiples of the weight extent. Repeated weights are
placed in contiguous groups along each expanded axis. The final
axes of X and Y are K and N respectively.

## OutProd (version 1)

Inputs A and B have logical shapes `[...,K,M]` and `[...,K,N]`.
The output is FLOAT `[...,N,M]` and contracts over K as
`Transpose(B) * A`. Ranks two through four are supported with static
dimensions. Leading axes are right-aligned. B determines the output
batch shape. With FLOAT A, each B batch extent must be an integer
multiple of A's extent along that axis. Consecutive groups of B
batches select the same A batch, following ggml's grouped broadcast.

B is always FLOAT. FLOAT16 A and packed A require matching logical
batch extents in accordance with the pinned ggml CPU kernels. Packed A
is a UINT8 byte vector with the `format` and logical `shape` attributes
used by `Dequantize`. The lowering decodes A to FLOAT before matrix
multiplication. It accepts registered ggml weight formats with an
upstream OutProd implementation.

## Conv2d and Conv2dDw (version 1)

These operators correspond to ggml's direct 2D convolution. Inputs
are weights W followed by FLOAT activations X in `[N,C,H,W]` layout.
`Conv2d` accepts FLOAT or FLOAT16 weights in `[O,C,KH,KW]`.
`Conv2dDw` accepts FLOAT, FLOAT16, or BFLOAT16 weights in
`[C,1,KH,KW]` and has one output channel per input channel.
Both produce FLOAT outputs in NCHW order.

`strides`, `dilations`, and symmetric `pads` are height-width pairs.
The defaults are unit strides, unit dilations, and zero padding.
Negative padding crops the corresponding axis. The runtime lowers
these operators to standard Conv, promoting lower-precision weights
to FLOAT and using one group per input channel for depthwise Conv.

## ConvTranspose1d and ConvTranspose2d (version 1)

Inputs are weights followed by FLOAT activations. Weights accept FLOAT
or FLOAT16. `ConvTranspose1d` uses weights `[Cin,Cout,KW]` and a
single `[Cin,W]` input, producing `[Cout,OW]`. `ConvTranspose2d`
uses weights `[Cin,Cout,KH,KW]` and a batched `[N,Cin,H,W]` input,
producing `[N,Cout,OH,OW]`. Output is FLOAT for both operators.

The optional positive integer `stride` defaults to one and applies
to both spatial axes in 2D. Both operators have zero padding and
unit dilation, matching the pinned ggml constructors. The runtime
uses ONNX ConvTranspose with a size-one height dimension for 1D.

## Repeat and periodic arithmetic (version 1)

`Repeat(X)` requires the target `shape` as an integer list. Source
dimensions are right-aligned with the target, and each target extent
must be a positive integer multiple of the source extent. Output
indices wrap modulo the source dimension. The operator preserves FLOAT,
FLOAT16, BFLOAT16, INT16, or INT32 element bits.

`RepeatBack(X)` takes FLOAT X and the target `shape` as an integer list.
X and the target have one to four positive static dimensions. The target
rank may be smaller, with implicit leading dimensions of one. Each X
extent must be an integer multiple of the aligned target extent.
Native CPU maps each X index modulo the target dimensions and sums
the matching elements in FLOAT, in source index order. The output has
the target shape and FLOAT type.

`Add`, `Sub`, `Mul`, and `Div` take FLOAT, FLOAT16 or BFLOAT16 A.
B has A's type or is FLOAT. They repeat B using the same modulo rule
before computing in FLOAT in A, B order. Singleton and equal axes use
ordinary ONNX broadcasting. The output has A's shape and element type.
Dense inputs have one to four static dimensions.

`AddCast` has FLOAT output and takes FLOAT B. A can be FLOAT16 or
BFLOAT16, with matching row width and periodically repeatable outer axes
in B. Packed AddCast takes rank-one UINT8 A with `format` and logical
`shape` attributes, and requires B to match that logical shape.

Packed `Add` uses the same attributes and shape rules as packed
`AddCast`. Native CPU supports Q1_0, Q2_0, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0,
TQ1_0, TQ2_0, MXFP4, NVFP4, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_NL, IQ4_XS, and F8_E4M3. It decodes A,
adds in FLOAT, and encodes the output into a UINT8 vector with A's
format and length. The portable Q8_0 encoder uses the ggml scalar
reference's halfway-away-from-zero rounding. F8_E4M3 uses nearest-even
rounding, saturates signed infinities to finite extrema, and canonicalizes
NaNs. The block-scaled encoders reject a
nonfinite sum, normalization scale, or reciprocal scale before writing
output. MXFP4 also rejects a nonzero peak whose scale exponent is outside
the encoded range. For an IQ4_NL block below the ggml zero threshold,
Native CPU emits a zero scale and zero payload. The pinned ggml CPU
traits have no packed Add encoder for IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS,
IQ2_S, IQ3_XXS or IQ3_S. Use FLOAT-output AddCast for those encodings.

## Scalar arithmetic (version 1)

`Scale(X)` takes a FLOAT `scale` and optional FLOAT `bias` with
default zero. It multiplies then adds in FLOAT, with one final cast to
the input type. A zero bias on FLOAT input uses multiplication alone.
Upstream vector kernels that contract multiply-add can differ in the
last bits.

`Clamp(X)` takes FLOAT attributes `min` and `max`. It computes
`upper = x < max ? x : max`, followed by
`upper > min ? upper : min`. This preserves operand choice on ties,
NaNs and inverted bounds. Both operators preserve X's dtype and shape
and accept FLOAT, FLOAT16 or BFLOAT16 with one to four static dimensions.

## Elementwise math (version 1)

`SiluBack(DY, X)` and `SigmoidBack(DY, X)` return the activation gradient.
Both inputs have identical static shapes and storage type, FLOAT or FLOAT16.
The result preserves that shape and type. Neither operator has attributes.
With `s = 1 / (1 + exp(-X))`, the derivatives are respectively
`(DY * s) * (1 + X * (1 - s))` and `(DY * s) * (1 - s)`.
FLOAT16 inputs widen before evaluation and the result narrows once.

`Sqr`, `Sqrt`, `Log`, `Sin`, `Cos`, and `LeakyRelu` preserve
the shape and dtype of FLOAT, FLOAT16 or BFLOAT16 X with one to four
static dimensions. They compute in FLOAT before any final cast.
`Sqr` multiplies each lane by itself. `Log` uses the natural logarithm
and the trigonometric operations take radians. `LeakyRelu` requires
a FLOAT `negative_slope`. It evaluates
`(x > 0 ? x : 0) + negative_slope * (x < 0 ? x : 0)`,
including for zero and NaN inputs. The other operations take no attributes.

## Reductions (version 1)

The Native CPU reductions accept one through four positive static dimensions
with the ggml innermost axis stored last. They take no attributes.

- `Sum` returns one element as a vector of shape `[1]` with the input
  dtype. FLOAT sums use FP64 row accumulators and an FP64 row-total
  accumulator. FLOAT16 and BFLOAT16 sums use FLOAT for both stages.
- `SumRows` and `Mean` accept FLOAT and keep the last axis as length one.
  They round each row sum to FLOAT after portable FP64 accumulation.
  Mean divides that FLOAT sum by the row width.
- `CumSum` accepts FLOAT and returns inclusive prefix sums independently
  for each row. The first lane copies the first input and the remaining
  lanes accumulate in FLOAT in row order.
- `ArgMax` takes rank-two FLOAT `[rows, columns]` and returns INT32
  `[rows]`. It selects the last equal maximum and preserves the ggml
  ordered comparison and index update when it encounters a NaN.
- `CountEqual` takes equal-shaped INT32 A and B and returns one INT64
  count as a vector of shape `[1]`.

## Row selection (version 1)

`ArgSort` and `TopK` accept FLOAT with one to four positive static
dimensions, and return INT32 indices relative to the innermost axis.
`ArgSort` takes integer `order` (0 ascending, 1 descending) and retains
the input shape. `TopK` takes integer `k` between zero and the row
width inclusive and replaces the last extent with `k`.

Native CPU orders the selected TopK indices by descending score. Both
operators break ties by increasing source index and place NaNs after
numeric values. The pinned ggml CPU TopK leaves output ordering unspecified
and its sort comparators do not define NaN placement.

## Tensor geometry (version 1)

`Diag(X)` takes FLOAT, FLOAT16 or BFLOAT16 `[N]` or `[...,1,N]`
with one through four static dimensions. It returns `[...,N,N]`, copying
the diagonal element bits and setting the other entries to positive zero.

`Fill(X)` takes FLOAT or FLOAT16 with one through four static dimensions
and a FLOAT `value` attribute. It returns a tensor with X's shape and
dtype, and rounds the fill value once to the storage dtype.

`Arange` takes no inputs and finite FLOAT attributes `start`, `stop`
and `step` with `stop > start` and positive step. It produces a FLOAT
vector of length `ceil((stop-start)/step)` using FLOAT arithmetic for
the length and the expression `start + step * i`. The vector is
materialized at graph lowering. Upstream kernels using a fused multiply
and add may differ in the last bits.

## Padding and interpolation (version 1)

`Pad(X)` accepts FLOAT with one through four static dimensions.
`pads` lists the signed beginning pads followed by the signed ending
pads in ONNX axis order. The default uses positive zero outside the
input. Set integer `circular=1` for modular wrapping on each axis.
Negative pads crop and the output extents must stay positive.

`Upscale(X)` accepts FLOAT with one through four static dimensions.
`sizes` gives the output extents in ONNX order and `mode` selects
`nearest`, `bilinear` or `bicubic`. The last two axes are spatial.
Leading axes use nearest samples even for weighted interpolation.
Integer `align_corners=1` enables corner alignment on the spatial axes.
Integer `antialias=1` selects ggml's normalized triangle filter in
bilinear mode. Ordinary weighted modes use half-pixel coordinates
unless corner alignment is enabled. Bicubic uses coefficient −0.75.
Nearest and both Pad modes run on Native CPU and Metal. Weighted
Upscale runs on Native CPU.

## Normalization (version 1)

The Native CPU operators `Norm`, `RmsNorm`, `RmsNormMul`,
`GroupNorm`, and `L2Norm` preserve the shape and dtype of FLOAT X
with one to four positive static dimensions. Unfused `RmsNorm`
also accepts BFLOAT16. Each takes a nonnegative FLOAT `epsilon`.

`Norm` subtracts the row mean before scaling by
`1 / sqrt(variance + epsilon)`. `RmsNorm` uses the mean square with
no centering. `L2Norm` uses `1 / max(sqrt(sum(x²)), epsilon)`.
`GroupNorm` accepts integer `groups` and groups the channel axis
of right-aligned `[B,C,H,W]`. Each group spans the spatial axes and
up to `ceil(C / groups)` consecutive channels. The last group may
be shorter. These signatures use portable ggml CPU rounding stages.

`RmsNormMul` takes FLOAT X and W, normalizes X, and multiplies by W
during row writeout. W has X's row width. Its outer axes repeat modulo
their extents, which must divide the corresponding right-aligned X axes.

`RmsNormBack(DY, X)` returns FLOAT DX with the same static shape as
both FLOAT inputs. The last axis is the normalization row. The required
FLOAT `epsilon` is finite and nonnegative. For row width `N`, let
`s = sum(X * X)` and `t = sum(X * DY)`. Native CPU multiplies in FLOAT,
accumulates both sums in DOUBLE, and narrows before the scalar divisions.
It computes `(DY + X * (-t / (s + epsilon * N))) * (1 / sqrt(s / N + epsilon))`
in FLOAT with these operation boundaries.

## Tensor movement (version 1)

Dense `Dup`, `Cont`, `Reshape`, `Permute`, `Transpose` and
`Concat` preserve element bits and take one to four static dimensions
in ONNX axis order. `Dup` and `Cont` preserve shape by default.
`Cont` can take an integer list `shape` and `Reshape` requires it.
The target shape must preserve element count. `Permute` takes an
integer `axes` list that maps each **input** axis to an output axis.
`Transpose` swaps the two innermost axes. `Concat` takes two inputs
of the same dtype and an integer `axis`.

Packed `Dup`, `Cont`, `Reshape`, and `Concat` take rank-one UINT8
storage with a GGUF `format` and logical `shape`. Packed reshape
uses `target_shape` and packed concat requires `b_shape` for the second
input. Both shapes and resulting shapes contain complete blocks on
the innermost axis. The output is raw UINT8 storage with logical shape
described by the wire attributes. Concat moves row-wise bytes without
decoding or re-encoding. These operators expose value semantics.
Physical storage identity and aliasing are governed by the executor.
Low-precision and packed Concat currently run on Native CPU.

### View and Cpy

`View` reads row-major backing X using a positive static `shape`,
nonnegative `strides` in axis order and an optional nonnegative
`offset` defaulting to zero. The innermost stride is one. Dense strides
and offset use element units. Packed UINT8 input supplies a GGUF
`format`, logical backing `shape`, and logical `target_shape`.
Packed outer strides and offset use whole-block units. The lowering
checks the entire address range and gathers a value with the requested
layout. Overlapping reads are allowed.

`Cpy(A,B)` returns A's values with B's logical shape and storage dtype.
It exposes a new output value and uses B for geometry and dtype.
Dense copies allow identical types, conversions between FLOAT,
FLOAT16 and BFLOAT16, and conversions between FLOAT and INT32.
Packed A supplies `format` and logical `shape`. Packed B uses the
same codec with `b_shape`; FLOAT B requests unpacking to its shape.
The source and destination must contain equal logical element counts.
For dense-to-packed copies on Native CPU, FLOAT, FLOAT16 and BFLOAT16 A
can target a format supported by the packed Add encoder. Provide
`format` and `b_shape`. Both row widths must contain whole blocks.
The encoder widens A to FLOAT before applying the ggml scalar codec.
The bytes of B are unused and its storage is left intact.

## Standalone unary operations (version 1)

Each unary subtype has an explicit wire operation.
`Abs`, `Sgn`, `Neg`, `Step`, `Tanh`, `Elu`, `Relu`,
`Sigmoid`, `Gelu`, `GeluQuick`, `Silu`, `HardSwish`,
`HardSigmoid`, `Exp`, `Expm1`, `Softplus`, `GeluErf`,
`Xielu`, `Floor`, `Ceil`, `Round` and `Trunc` preserve the shape
and dtype of FLOAT, FLOAT16 or BFLOAT16 X with one to four static
dimensions. Intermediate arithmetic is FLOAT.

`Gelu` uses the ggml tanh approximation, with the pinned FLOAT path
rounding through FP16 between −10 and 10 and saturating outside that range.
`GeluQuick` uses the 1.702 sigmoid approximation and `GeluErf` uses
the error function.
`Round` rounds exact ties away from zero. `Expm1` computes
`exp(x) - 1` with a FLOAT subtraction. `Xielu` takes finite FLOAT
parameters `alpha_n`, `alpha_p`, `beta` and `epsilon`. The kernel
applies ggml's softplus preprocessing to the alphas. Other unary
operations take no attributes.

`Abs`, `Neg`, `Tanh`, `Exp`, `Floor` and `Ceil` use existing
CPU and Metal elementwise kernels. The other standalone unary
signatures use the Native CPU ggml reference formulas. Vector math
implementations can differ in the last bits.

## Rope and RopeBack (version 1)

Scalar-position RoPE takes X `[T,H,D]` or `[B,T,H,D]`, INT32 positions
`[T]`, and optional FLOAT frequency factors. X and output share
FLOAT, FLOAT16, or BFLOAT16. `mode` is `normal` for adjacent pairs
or `neox` for split halves. An even `offset` defaults to zero.
The positive even `rotary_dim` and offset select the rotated channels.
The factor vector must cover at least `rotary_dim/2` pairs.

`freq_base`, `freq_scale`, and `attn_factor` default to 10000, 1,
and 1. For YaRN, set `ext_factor`, `n_ctx_orig`, `beta_fast`,
and `beta_slow`. `truncate` defaults to one and controls correction
bound rounding. Rotation uses FLOAT arithmetic. Lower-precision
unrotated channels pass through FLOAT conversion, which can change
NaN payload bits.

Modes `mrope`, `imrope`, and `vision` take INT32 positions `[4,T]`
in time-height-width-extra order and a four-element `sections` list.
MRoPE uses consecutive channel groups, IMRoPE interleaves the time,
height, and width streams, and vision resets frequencies at section
boundaries. Vision requires `offset=0` and `rotary_dim=D/2` and
rotates all D channels. If provided, the vision frequency factor vector
covers all D/2 channel pairs.

`RopeBack` has the same signatures and negates the sine term,
matching ggml's transposed rotation.

## SoftMax and SoftMaxBack (version 1)

The FLOAT input has one to four static axes, right-aligned to
`[B,H,Q,K]`. Output has the original shape. The optional FLOAT or
FLOAT16 additive mask follows the same axis convention. Its key
extent matches K, the query extent is at least Q, and its batch and
head extents divide those of X. The mask repeats by modulo on batch
and head axes, and extra query rows are ignored.

`scale` defaults to one and multiplies logits before masking.
Positive `max_bias` applies ggml's per-head slopes to the mask.
Optional FLOAT sinks `[H]` contribute to the denominator without
adding output columns. For sink-only inputs, leave the mask slot
empty. The lowering normalizes through standard ONNX Softmax.

`SoftMaxBack(DY, Y)` computes the logits gradient from the upstream
gradient DY and forward probabilities Y. Both are FLOAT with identical
static shapes of rank one through four. The FLOAT result has the same
shape. Each row computes `scale * (DY - sum(Y * DY)) * Y`, with the sum
taken over the innermost axis. Optional FLOAT `scale` defaults to 1 and
must be finite. Optional FLOAT `max_bias` defaults to 0 and accepts only
zero, as in the pinned ggml CPU implementation. The dot reduction follows
the provider's FLOAT arithmetic, so rounding can differ from ggml's SIMD
dot kernel.

## Cross entropy (version 1)

`CrossEntropyLoss(X, labels)` takes FLOAT logits and dense FLOAT labels
of identical static shape, with one to four positive dimensions.
The last axis holds classes. The other axes form `N` independent rows.
The FLOAT result has shape `[1]` and equals
`-sum(labels * log_softmax(X, axis=-1)) / N`.

`CrossEntropyLossBack(DY, X, labels)` returns a FLOAT logits gradient
with X's shape. FLOAT DY has scalar or `[1]` shape. The operator applies
ggml's `(softmax(X, axis=-1) - labels) * (DY / N)` formula, which is
the derivative for normalized target rows. Both operators have no
attributes. The standard ONNX lowering uses provider FLOAT reductions.

## Optimizer steps (version 1)

`OptStepSgd(W, G, params)` returns `W_next`. FLOAT params is
`[alpha, weight_decay]`. The update is
`W * (1 - alpha * weight_decay) - alpha * G`.

`OptStepAdamW(W, G, M, V, params)` returns `W_next, M_next, V_next`.
FLOAT params is `[alpha, beta1, beta2, epsilon, weight_decay, beta1h, beta2h]`.
The final two values are the caller's multiplicative bias corrections.
It uses the updated moments
`M_next = M * beta1 + G * (1 - beta1)` and
`V_next = V * beta2 + G * G * (1 - beta2)`. The weight update is
`W * (1 - alpha * weight_decay) - alpha * (M_next * beta1h) / (sqrt(V_next * beta2h) + epsilon)`.

All tensor state and gradient inputs are FLOAT with identical static
shapes of rank one through four, and outputs preserve W's shape.
Both operators have no attributes. ggml mutates weight and moment buffers.
The wire operations expose those updates as graph outputs, so callers
can pass the results into the next optimization step.

## GetRelPos and AddRelPos (version 1)

`GetRelPos` takes a static FLOAT16 table `[2*L-1,C]` for equal query
and key lengths L. It returns FLOAT16 `[L,L,C]`, where output
`[q,k,:]` reads row `L-1+q-k`. The lowering uses a bit-preserving
FLOAT16 gather, including NaN payloads.

`AddRelPos` takes FLOAT scores `[P,QH*QW,S*S]`, width bias
`[P,QH,QW,S]`, and height bias of the same shape. Each score reads one
bias from each key coordinate on the S-by-S key grid. It adds the
height bias first when the height coordinate is no larger than the
width coordinate, and adds the width bias first otherwise. This
preserves the ggml CPU operation order. The FLOAT output preserves the
scores shape. Neither operator requires attributes.

## WinPart and WinUnpart (version 1)

`WinPart` takes a static FLOAT `[H,W,C]` image and a positive integer
`window_size`. It pads the bottom and right edges with zeros to a
multiple of the window size, then outputs FLOAT
`[ceil(H/window_size)*ceil(W/window_size),window_size,window_size,C]`.
Windows use row-major order and preserve channel order within each pixel.

`WinUnpart` takes that window tensor and requires `window_size`,
`height`, and `width`. It restores FLOAT `[height,width,C]` and drops
the bottom and right padding. The supplied window count and sizes must
match the requested image dimensions.

## TimestepEmbedding and Tri (version 1)

`TimestepEmbedding` takes a FLOAT timestep vector of static length T
and produces FLOAT `[T,dim]`. The positive integer attributes `dim`
and `max_period` are required. Each output row stores cosine values
followed by sine values, using frequencies
`exp(-log(max_period) * j / floor(dim/2))`. An odd width ends in zero.
Width one produces a column of zeros.

`Tri` masks the final two axes of a rank two through four tensor with
positive static square matrices. The required `mode` is
`upper_diagonal`, `upper`, `lower_diagonal`, or `lower`. The output
preserves the input shape and dtype (FLOAT, FLOAT16, or BFLOAT16).
Selected values are copied and masked values become positive zero.

## PadReflect1d and Roll (version 1)

Both operators accept FLOAT input with one to four positive static
dimensions and produce FLOAT output. `PadReflect1d` reflects the last
axis without repeating its endpoints. Its `pads=[left,right]`
attribute requires nonnegative extents smaller than the last input
dimension. All preceding axes are preserved.

`Roll` preserves the entire shape. Its `shifts` list follows tensor axis
order, from outermost to innermost. A positive shift moves values toward
higher indices with wraparound. Each shift's magnitude must be smaller
than its axis extent, as required by ggml.

## Pool1d and Pool2d (version 1)

Pooling uses the final one or two axes and preserves all leading axes.
Inputs are FLOAT or FLOAT16 and the result is FLOAT. Shapes are static
with at most four axes. Set `mode` to `average` or `max`, and supply
`kernel_shape` in spatial axis order. `strides` defaults to one and
symmetric integer `pads` defaults to zero.

One-dimensional average pooling divides by the number of in-bounds
samples, returning zero for an empty window. Two-dimensional average
pooling divides by the entire window area. Max pooling uses the ggml
finite lower bound `-FLT_MAX`. Its NaN handling follows the selected
ONNX pooling implementation. Ordered NaN behavior of the ggml CPU loop
is outside this lowering's parity coverage.

### Pool2dBack (version 1)

`Pool2dBack(DY, X)` takes FLOAT input X and FLOAT upstream gradient DY
with the spatial shape implied by `Pool2d(X)`. It uses the same
`mode`, `kernel_shape`, `strides`, and symmetric `pads` attributes.
Native CPU returns FLOAT DX with X's shape. Average mode divides by
the full kernel area and contributes only to valid input coordinates.
Max mode starts at the ggml floor `-FLT_MAX` and routes the gradient
to the first maximum above the floor for windows without NaNs.
Overlapping windows accumulate in output row-major order.
A window with no winner contributes no gradient.

## Im2Col (version 1)

The input has layout `[N,C,W]` or `[N,C,H,W]`. The output has layout
`[N,OW,C*KW]` or `[N,OH,OW,C*KH*KW]`, with channels first within each
patch, followed by kernel height and width. `kernel_shape` specifies
the spatial kernel dimensions. `strides` and `dilations` default to one.
`pads` specifies symmetric padding per axis and defaults to zero.
Negative padding crops the sampling window. Spatial attributes follow
the input axis order. Samples outside the original input are zero.

The kernel geometry is specified in attributes because ggml uses only the
kernel tensor's shape. This lowering accepts positive static dimensions
and FLOAT input with FLOAT or FLOAT16 output. FLOAT16 input requires
FLOAT16 output and passes through FLOAT during patch extraction.

### Im2ColBack (version 1)

`Im2ColBack(DY)` takes FLOAT patch gradients with the 1D or 2D
`Im2Col` output layout. The integer list `shape` specifies the original
image extent `[N,C,W]` or `[N,C,H,W]`. It also takes the forward
`kernel_shape`, `strides`, `pads`, and `dilations`. Only the weight
geometry enters this computation, so the kernel tensor is represented
by its spatial dimensions. Native CPU returns FLOAT with the supplied
shape and sums valid contributions in height-tap then width-tap order.
Coordinates skipped by the forward stride or dilation receive zero
when no patch contributes.

## Im2Col3d and Conv3d (version 1)

Both take FLOAT activations in static `[N,C,D,H,W]` shape. Exporters
split ggml's packed `N*C` axis into explicit batch and channel axes.
The stride, symmetric padding, and dilation lists use depth-height-width
order and default to one, zero, and one respectively.

`Im2Col3d` takes a required `kernel_shape=[KD,KH,KW]` attribute and
outputs FLOAT or FLOAT16 `[N*OD,OH,OW,C*KD*KH*KW]` in ggml patch order.
`Conv3d` takes FLOAT or FLOAT16 weights `[O,C,KD,KH,KW]` before X and
produces FLOAT `[N*O,OD,OH,OW]`, matching ggml's direct operator.
For convolution the lowering extracts FLOAT patches and contracts
them with the weights using MatMul.

## Col2Im1d (version 1)

Input columns have shape `[frames,C*K]` and store K consecutive taps per
channel. The positive integer `channels` is required and must divide the
patch width. Positive `stride` defaults to one. Nonnegative `padding`
defaults to zero and crops that many samples from each end.

The output shape is `[C,(frames-1)*stride+K-2*padding]`. Overlapping
frames sum at the same sample, and uncovered samples are zero. Both
tensors share FLOAT, FLOAT16, or BFLOAT16. The lowering accumulates in
FLOAT before converting to the output dtype.

## SolveTri (version 1)

Inputs and output are FLOAT. A has shape `[...,N,N]`, while B and X
have shape `[...,N,M]`. Up to two static batch axes must match between
A and B. The operation solves `A * X = B` by forward substitution,
reading only the diagonal and lower triangle of A. The optional integer
attributes default to the values supported by the pinned ggml
implementation, `left=1`, `lower=1`, and `unit_diagonal=0`.
Positive and negative zero diagonals are rejected at execution time.
The current lowering carries the solution through ONNX Scan, one
substitution step per row.

## Acc and Set (version 1)

These operations take a base and an update tensor with one to four
positive static dimensions. The result has the base shape and dtype.
`Acc` adds FLOAT updates to the base. `Set` replaces addressed values
and supports FLOAT and INT32.

`offset` defaults to zero and specifies the flat output element where
the update begins. `strides` lists one nonnegative element step per
update axis except the last, in outer-to-inner order. The last axis
has implicit unit stride. Exporters convert ggml byte offsets and steps
to aligned element indices. All addressed elements must be in bounds
and update rows must be disjoint. The result is functional; the wire
contract makes no physical aliasing guarantee.

## SetRows (version 1)

Inputs, in order, are FLOAT cache `[C, D]`, INT64 indices `[R, 1]`, and
FLOAT replacements `[R, D]`. The result is FLOAT `[C, D]`. Each index
addresses one whole row along axis 0. Rows outside the update retain
their input values. Attribute-free row replacement is the only mode.
The exporter must supply distinct indices in `[0, C)`, as required by
ggml for destination rows. The lowering uses ScatterND-18. Distinct
nonnegative indices give the same row selection with both schemas.
The physical destination is an executor choice. The serialized result
does not grant permission to mutate the input buffer.

## Hyper-connections (version 1)

| Operator | Inputs | Output and rule |
|---|---|---|
| `Dsv4HcPre` | residual `[T,C,D]`, weights `[T,C]` | `[T,D]`, summing residual streams with per-stream weights |
| `Dsv4HcPreGated` | residual and gate `[T,C,D]` | `[T,D]`, summing residual streams weighted by sigmoid of each gate element and multiplying by explicit finite FLOAT `scale` |
| `Dsv4HcPost` | X `[T,D]`, residual `[T,C,D]`, post weights `[T,C]`, optional comb `[T,C,C]` | `[T,C,D]`, adding weighted X to the residual mixed from source to destination streams |
| `Dsv4HcComb` | mixes `[T,C*(C+2)]`, scale vector with at least three elements, base `[C*(C+2)]` | FLOAT matrix `[T,C,C]` ordered by source then destination |

Pre and post use matching FLOAT or BFLOAT16 tensors. BFLOAT16
arithmetic is accumulated in FLOAT and narrowed at the output.
Omitting comb selects identity residual mixing. The comb operator
reads the final `C*C` entries of mixes and base and multiplies mixes
by `scale[2]` before adding base. It applies softmax over destinations,
adds the nonnegative finite FLOAT `epsilon`, then normalizes over
source streams using the sum plus epsilon for each destination. Each remaining iteration normalizes
destinations followed by sources with the same denominator offset.
The positive INT32-sized `iterations` attribute sets the total number
of source normalizations. The importer derives the stream count from
the static mix width and lowers repeated normalization to ONNX Loop.

## RwkvWkv6, RwkvWkv7, and GatedLinearAttn (version 1)

Each signature follows ggml operand order.

| Operator | Inputs |
| --- | --- |
| `RwkvWkv6` | K, V, R, time bonus, time decay, prior state |
| `RwkvWkv7` | R, W, K, V, A, B, prior state |
| `GatedLinearAttn` | K, V, Q, G, prior state |

All sequence tensors and Y are FLOAT `[B,T,H,D]`. Prior and final states
are FLOAT `[B,H,D,D]` in key-major then value-major order. Transpose
the last two axes when importing or exporting a raw WKV7 ggml state.
The WKV6 time bonus uses FLOAT `[H,D]` and is shared across tokens and
sequences. Decay inputs contain factors directly. `GatedLinearAttn`
requires an explicit finite FLOAT `scale`. The RWKV signatures take no
attributes. Each operator returns Y followed by final state.

With `kv = k * v^T`, the recurrence for WKV6 is
`state_next = decay[:,None] * state + kv` and
`y = r^T * (state + time_bonus[:,None] * kv)`.
WKV7 updates with `state_next = w[:,None] * state + kv + b * (a^T * state)`
and reads `y = r^T * state_next`. GatedLinearAttn updates with
`state_next = g[:,None] * state + kv` and reads
`y = scale * q^T * state_next`. The importer lowers each recurrence to
ONNX Scan.

## SsmConv (version 1)

Inputs are FLOAT history `X[B,C,L]` and weights `W[C,K]`. Output is
FLOAT `Y[B,L-K+1,C]`. The importer requires a positive static channel
count from at least one input. The kernel window has no padding and
uses unit stride. For each batch, token and channel the result is
`sum(X[b,c,t+i] * W[c,i], i=0..K-1)`. History includes the caller's
`K-1` preceding samples when evaluating a streaming chunk. There are no
attributes or bias. A static window uses CausalConvWithState-29 with the
first `K-1` rows as history. A dynamic window uses grouped ONNX Conv.
Both paths transpose the result into token-major order.

## SsmScan (version 1)

Inputs in order are the FLOAT state bank `[slots,H,D,S]`, X
`[B,T,H,D]`, dt `[B,T,H]`, A `[H,1]` or `[H,S]`, B and C
`[B,T,G,S]`, and INT32 state IDs `[B]`. IDs select nonnegative slots
from the state bank. The static positive head and group counts satisfy
`H % G = 0`. Head `h` takes B and C from group `h / (H/G)`, rounded down.

For each token set `step = softplus(dt)`. Each state element becomes
`state * exp(step * A) + B * (X * step)`. Y `[B,T,H,D]` sums
`state * C` over the state width. The second output contains
`[min(T,snapshot_count),B,H,D,S]` FLOAT states with the newest state
first, including the final state at index zero. `snapshot_count` defaults
to 1 and must be 1 for per-state A. Only initialized ggml snapshots are
exposed when the request exceeds the number of tokens.

The lowering uses ONNX Scan. When multiple snapshots are requested it
materializes the state trajectory before selecting the requested prefix.
The static token extent uses Gather for the snapshot prefix, while a
symbolic extent uses Slice.

## GatedDeltaNet (version 1)

All six inputs and two outputs are FLOAT. Q, K and V use `[B, T, H*D]`.
Prior and present state use `[B, H, D, D]`, in key-major then value-major
order. Scalar log decay and beta use `[B,T,H]`. Per-channel log
decay uses `[B,T,H,D]` and scales each key row independently. The output is
`[B, T, H*D]`. Required attributes are positive integer `num_heads=H`
and finite positive FLOAT `scale`. For each head and token, the recurrence is
`S0 = exp(log_decay) * prior`, `delta = beta * (v - k^T * S0)`,
`present = S0 + k * delta^T`, and `y = scale * q^T * present`.
Later prompt tokens consume the preceding state in the same way.

The importer selects LinearAttention-29 for scalar and vector gates
after expanding Q and K to the V head count when needed. Optional positive
integer `q_num_heads` and `k_num_heads` default to `num_heads` and must
divide it. Q and K are `[Bq,T,Hq*D]` and `[Bk,T,Hk*D]`. Each V head
`h` maps to Q head `h % Hq` and K head `h % Hk`. Statically declared
Q/K batch counts may divide the V batch count. V sequence `b` reads
Q sequence `floor(b/(B/Bq))` and K sequence `floor(b/(B/Bk))`.
An exporter converting raw ggml state must
transpose its stored value-major state and separate the packed output
and final state. For ggml parity, set `scale = 1/sqrt(D)`. With optional positive
`snapshot_count=K`, the second output is
`[min(K,T),B,H,D,D]` newest first. Without that attribute, the second
output is the rank-four final state. Per-channel gates or requested
snapshots require a positive static state depth. Multiple
snapshots currently materialize a
trajectory before trimming its newest-first prefix.

## GatedDeltaNetReplay (version 1)

Append pending K `[B,P,Hk*D]` and V `[B,P,H*D]`, pending log decay
`[B,P,H]` or `[B,P,H,D]`, beta `[B,P,H]`, and INT32 replay counts
`[B]` to the six GatedDeltaNet inputs. All pending tensors use the same positive static capacity `P`.
Each sequence replays its first `count` pending tokens before evaluating the
current chunk. Counts must lie in `[0, P]`. Pending token outputs are discarded.
`Y` contains only the current chunk. With `keep=1` the state output is the
committed state immediately after replay. With `keep=0` (default) it is the
state after the current chunk. The pending and current log decay use the
same gate width and head mapping as GatedDeltaNet. Exporters split ggml's
packed pending gates and beta into separate tensors and transpose state as
described for GatedDeltaNet.

## LightningIndexer (version 1)

Inputs are FLOAT Q `[B,T,H,D]`, K `[B,S,D]`, prescaled FLOAT weights
`[B,T,H]`, and FLOAT16 or FLOAT mask `[M,T,S]`. `M` divides `B`.
The output is FLOAT `[B,T,S]`. Each candidate score is the sum over
heads of `weight * relu(dot(Q,K))`, plus the mask for stream `b % M`.
K can use FLOAT, FLOAT16, BFLOAT16, FLOAT8E4M3FN, or a flat UINT8 bank
with explicit `format` and logical `shape`. The current lowering uses
static shapes and materializes typed or packed K as FLOAT before MatMul.

## TopKMask (version 1)

Inputs are FLOAT or FLOAT16 mask `[Bm,Hm,Tm,C]`, INT32 picks
`[B,H,T,P]`, optional FLOAT scores `[B,H,T,U]`, optional INT32 blocks
`[U,L]`, and optional INT32 extra cells `[B,H,T,A]`. Omitted operands
can leave empty positions. The result is `[B,H,T,C]` in the mask
dtype. Mask row extents divide the corresponding result extents and
are indexed modulo. Picks select block rows when blocks are supplied
and individual cells otherwise. A score must be greater than negative
infinity for a pick to be live. Invalid picks and cells are skipped,
and valid extras are kept independently of scores. Each kept cell
retains its mask value. Other cells become negative infinity.

The lowering uses static shapes and scatter-max over binary indicators,
so repeated picks and overlapping block memberships remain idempotent.

## TopKRows and TopKRowsMask (version 1)

These signatures expose ggml's internal TopK row operation. Inputs are picks, optional scores, optional blocks, and
optional extra cells, with the same static shapes as TopKMask without
the original mask input. The attributes are positive INT32-sized
`num_cells`, optional `capacity`, and optional `group_size` from 1 to 32.
The default group size is one. Capacity defaults to the number
of picks times the block width plus the number of extra cells, and must
at least cover that extent.

The importer sorts picks in ascending order before checking scores
or expanding blocks. Duplicate picks and duplicate block cells keep
their slots. Invalid picks, invalid cells and trailing capacity produce
`-1` in the INT32 list. Extra cells follow the entire pick region, with
their original order. TopKRowsMask returns FLOAT or FLOAT16 zero for a
valid cell and negative infinity elsewhere. With group size one, both outputs have shape `[B,H,T,capacity]`.

For group size `G > 1`, each group shares an ascending union of the
candidates that are live for at least one query. Each candidate's block
cells keep their order and multiplicity. Extras follow the union in
query order and are visible only to their originating query. If `U`
is the number of candidates, `P` is the pick count, `L` is the block
width (one without blocks), and `A` is the extra count, capacity defaults
to `min(U,G*P)*L + G*A` and may be larger. With
`N = ceil(T/G)`, the list has shape `[B,H,N,capacity]` and the mask has
shape `[B,H,N*G,capacity]`. Padded queries have no visible cells.
The lowering uses dense per-query candidate membership while building
the grouped lists.

## FlashAttnBack (version 1)

Takes finite FLOAT `Q[B,H,N,D]`, `K[B,G,M,D]`,
`V[B,G,D,M]`, and `DY[B,H,N,D]`. Returns separate FLOAT
`DQ`, `DK`, and `DV` tensors in the corresponding input layouts.
All dimensions are static and positive, `H` is a multiple of `G`,
and `M >= N`. Query head `h` uses KV head `h % G`. The backward
pass sums KV gradients across all query heads sharing that KV head.

The scale is `1/sqrt(D)`. The optional integer `masked` defaults to
0. With `masked=1`, query row `i` attends through key column
`M-N+i`, inclusive. This wire form follows the retained legacy ggml
CPU kernel's transposed V layout and causal offset. The pinned ggml
public constructor currently aborts while awaiting adaptation to
`FlashAttnExt`. The fixture assembles the legacy CPU node directly
and reads its three gradient segments.

## FlashAttnExt (version 1)

Inputs are FLOAT Q `[B, Hq, Tq, Dk]`, K `[B, Hkv, Tk, Dk]`, V
`[B, Hkv, Tk, Dv]`, and an optional rank-four FLOAT bias broadcastable
to `[B, Hq, Tq, Tk]`. The FLOAT output is `[B, Hq, Tq, Dv]`.
Require `Hq` to be an integer multiple of `Hkv`. The FLOAT `scale`
is explicit, finite and positive. Optional finite nonnegative FLOAT
`softcap` defaults to zero. The lowering uses Attention-29 with the
supplied additive bias. Encode visibility in that bias. This subset
covers ordinary packed-head layouts. Use `FlashAttnExtRows` for indexed
KV rows. Exporters reorder ggml output axes into the declared ONNX
layout.

See the [projection and state experiments](../validation/ai-ggml/README.md).

Optional finite nonnegative FLOAT `max_bias` defaults to zero and applies
ggml's per-query-head ALiBi slope to the additive mask, after adding any
indexed bias. With positive `max_bias` and a mask, declare a static
positive query head count `Hq`. Let `P` be the largest power of two at
most `Hq`. Head `h < P` uses `(2^(-max_bias/P))^(h+1)`. Remaining
heads use `(2^(-max_bias/(2*P)))^(2*(h-P)+1)`. The importer broadcasts
the slopes across batch, query positions, and key positions. The same
rule applies to `FlashAttnExtRows` before excluding skipped KV rows.
Sinks retain their own logits.

## FlashAttnExtRows (version 1)

Inputs are FLOAT query `[B,Hq,Tq,Dk]`, shared FLOAT key
`[1,Hkv,C,Dk]` and value `[1,Hkv,C,Dv]` caches, FLOAT additive mask
broadcastable to `[B,Hq,Tq,S]`, and INT32 or INT64 row indices
`[B,S]`. `C` is positive. The output is `[B,Hq,Tq,Dv]`.

Each batch gathers its cache rows in index order. Repeated indices
retain their slots and each slot has its own bias. Negative indices
mark padding. Their logits are masked with negative infinity.
Nonnegative indices must be less than `C`. The lowering materializes
selected rows through standard ONNX Gather and runs Attention-29 with
the supplied `scale` and optional `softcap`. Strict Drift Metal uses
INT32 row IDs. Both attention forms support the optional indexed bias
and head sinks below, along with the same `max_bias` attribute.

## FlashAttnExtGroupedRows (version 1)

Inputs are FLOAT Q `[B,Hq,T,Dk]`, shared FLOAT K and V with leading
batch extent one, a FLOAT or FLOAT16 mask `[B or 1,Hq or 1,G*R,S]`,
and INT32 or INT64 indices `[B,1,G,S]`. The positive integer
`group_size=R` determines `G=ceil(T/R)`. The indices can come directly
from TopKRows with a singleton list-head axis. The output is FLOAT
`[B,Hq,T,Dv]`.

The importer folds the group axis into the batch axis for
FlashAttnExtRows, gathering one K/V slice per group. It restores the
query layout and removes padded queries from the result. Scale,
softcap, max_bias and optional sinks follow FlashAttnExtRows. Optional
bias tables and bin indices cover the padded query dimension `G*R`.
The current lowering requires static input dimensions.

## Indexed attention bias

Both attention forms accept an optional pair after their normal inputs.
A FLOAT table has shape `[B,Hq,Tq,bins]` and INT32 bin indices have
shape `[B,Tq,S]`. `S` is the mask's final dimension. For an unindexed KV
cache it is the cache length. Every bin index is in `[0,bins)`,
including slots reserved for KV padding. The same bin index applies
across heads, and each head has its own table values.

The required additive mask is combined with the selected bias after
score scaling and softcap. KV padding still has negative-infinity
logits. Native lowering uses checked batched GatherND and Add before
Attention-29. A producer converting ggml's bias storage rearranges
the flattened batch/query axis into the separate `B` and `Tq` axes.

## Attention sinks

A FLOAT vector `sinks[Hq]` can follow the normal operands of either
attention form, or follow the optional bias table and indices. For
`FlashAttnExt` without a mask, keep the mask position empty. For each
query, its head's sink contributes a logit to the softmax denominator
and zero to the value sum. The sink logit is already in score units
and is independent of score scale, softcap, and bias lookup.

The current lowering pads one zero row onto K and V and appends the
sink logit as the last additive mask column. The zero key yields the
correct sink score for finite query tensors. This implementation
materializes the padded tensors and expanded mask. The strict Metal
fixture uses statically declared query and selected-row dimensions.

## Packed decoding and row selection (version 1)

`Dequantize(W)` takes a rank-one UINT8 tensor containing the original GGUF
blocks in row order. Required attributes `format` and `shape` specify a
`gguf:*` encoding and the logical decoded shape. Optional `output_dtype`
selects FLOAT (default), DOUBLE, FLOAT16, or BFLOAT16. Native lowers this operator
to DequantizePacked-29.

`GetRows(W, ids)` uses the same attributes with
`shape=[...,rows,width]` and zero to two leading batch axes.
The rank-one UINT8 payload stores all rows in batch order.
INT32 or INT64 IDs have the same leading batch axes and a trailing
selection axis. They select independently within each batch and the
output has shape `[...,selections,width]`. Repetitions are preserved.
Negative indices count from the end of the local batch under ONNX
gather semantics. Native CPU and Drift Metal decode only selected rows.
Drift handles all 28 registered packed formats, resolves local indices
on the host, then reads selected blocks with one Metal shader.
The IQ decoders use read-only canonical grids. The packed bank enters
the shader through the existing host-buffer binding.

Dense `GetRows(W, ids)` uses no attributes. W has shape
`[...,rows,width]` with zero to two leading batch axes. INT32 or INT64
IDs have the same batch axes and a trailing selection axis. The result
has shape `[...,selections,width]`. Each ID selects a row within its own
batch, including repeated IDs and ONNX-style negative indices. FLOAT
and INT32 rows preserve their values and storage type. FLOAT16 and
BFLOAT16 rows widen to FLOAT after selection. Metal GatherND can copy
the narrow rows directly before the conversion.

The packed metadata table admits 28 encodings across the Q, IQ, TQ,
MXFP4, NVFP4, and F8_E4M3 families. The ai.ggml profile
`gguf:f8_e4m3` stores one OCP E4M3FN code per byte. It preserves signed
zero and subnormals, and codes 0x7f and 0xff decode to NaN. GGUF keyed
weights also support type 43 as ordinary typed FLOAT8E4M3FN storage. See
[`Format`](../../crates/onnx-runtime-ir/src/dequantize_packed.rs) for exact
block sizes and registered names. Plain scalar types use ordinary typed
ONNX tensors. Backend support for a packed consumer is checked separately
from whether a byte layout can be decoded.

### GetRowsBack (version 1)

`GetRowsBack(DY, IDs)` takes FLOAT or FLOAT16 updates `[count,width]`
and INT32 IDs `[count]`. The positive integer `rows` gives the output
row count. Native CPU returns FLOAT `[rows,width]` initialized to zero.
It widens FLOAT16 updates and adds each update into its indexed row
in input order. Duplicate IDs accumulate, untouched rows stay zero,
and each ID must be in `[0,rows)`.

## Fused projections (version 1)

| Operator | Inputs in order | Result and attributes |
|---|---|---|
| `MulMatIdSwiGLU` | `X, gate, ids, up` | `silu(gate_projection) * up_projection`, `[M,S,H]`. Gate/up logical shape `[E,H,K]`. Required `shape`, `format`, `up_format`. |
| `PackedExpertMlp` | `X, gate, ids, up, down[, weights]` | Adds the selected expert's down projection. Required gate/up attributes as above, plus `down_format` and `down_shape=[E,N,H]`. Without weights, output `[M*S,1,N]` flattens routes in token-major order. With FLOAT weights `[M,S]` and `mixture_selections=S`, returns the weighted route sum `[M,N]`. |
| `ParallelMulMat` | `X, W0, …, Wn[, down]` | Shared FLOAT activation `[M,depth]`. Required scalar `depth` plus `widths` and `weight_dtypes` arrays describing the banks. Each bank is a rank-two FLOAT/FLOAT16/BFLOAT16 `[width,depth]` or flat UINT8 Q8_0. Optional `swiglu` consumes the gate and up outputs and appends a dependent down projection. Optional `slice_swish` preserves the first output and appends a dependent projection. |

The routed SwiGLU and expert MLP operators accept the same `[M,K]`
and `[M,A,K]` activation layouts as `MulMatId`. Drift uses the route's
selected activation row for both gate and up. The down projection
consumes the SwiGLU result for that route. A weighted mixture combines
completed down projections for each token.

See [`parallel_metadata`](../../crates/onnx-runtime-ir/src/packed_matmul.rs)
for the positional stage attributes and ordering of outputs. The routed
fusions share `MulMatId` routing semantics, including zero expert outputs
for ID `-1`. A weighted mixture multiplies these zeros by the supplied
coefficients before reducing. Drift accepts the 28 codecs
listed under `GetRows` for shared-activation routed projections and
expert fusions, including mixed-format banks. Q2_K and Q4_K retain
their specialized sub-block dot products. The
fused names describe graph contracts in this domain, including compositions
built from several ggml operations.

## Split gated activations (version 1)

All variants take separate, equal-shaped `gate` and `up` operands of
the same FLOAT, FLOAT16, or BFLOAT16 type. The output keeps that shape
and type. Low-precision inputs use FLOAT arithmetic followed by a cast
to the input type. FLOAT16 `GeGLU` and `GeGLUQuick` also round the
activated gate before multiplying, as in the ggml FP16 lookup tables. Exporters split
ggml's concatenated forms and account for swapped halves before emitting
these signatures.

| Operator | Result | Attributes |
|---|---|---|
| `ReGLU` | `gate * up` for positive gate, positive zero otherwise | None |
| `SwiGLU` | `silu(gate) * up` | None |
| `GeGLU` | `gelu_tanh(gate) * up` | None |
| `GeGLUErf` | `gelu_erf(gate) * up` | None |
| `GeGLUQuick` | `gate * sigmoid(1.702 * gate) * up` | None |
| `SwiGLUClamp` | `silu(min(gate, limit)) * clip(up, -limit, limit)` | `limit` |
| `SwiGLUOai` | `g * sigmoid(alpha * g) * (clip(up, -limit, limit) + 1)` where `g = min(gate, limit)` | `alpha`, `limit` |

The attributed forms require positive finite FLOAT attributes. Clamping
the gate applies an upper bound, so a gate below `-limit` retains its
value. Native lowering uses versioned standard ONNX operators and
leaves backend fusion to the execution provider.

## Coverage gaps

See the [pinned upstream coverage audit](../validation/ai-ggml/COVERAGE.md)
for operator, subtype, packed format, and backend verification status.

The compact v1 signatures still leave `MUL_MAT_ID_EXT` activation
scales outside their scope. `SetRows` preserves functional output semantics. On
Drift the current shader writes the full result even when updating one
row. See the validation notes for which contracts ran on each backend.
