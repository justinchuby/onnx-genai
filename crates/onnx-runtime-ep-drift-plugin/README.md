# ML Drift execution provider

ML Drift runs ONNX operators through the nxrt Session plugin bridge. Set
`NXRT_ML_DRIFT_BACKEND_LIBRARY` to a backend library exposing the ABI in
[`drift_backend.h`](native/drift_backend.h). Drift compiles claimed nodes into
GPU graphs and manages device allocations, dispatch, and completion. Sessions
can use ordinary host bindings or Metal shared bindings for supported dense
FP32 tensors. See [platform evidence](native/README.md#platform-evidence) for
validated backend and device combinations.

The deployable Session plugin is built from [`src/lib.rs`](src/lib.rs) and
loads the GPU backend built from [`native/`](native/). The nxrt
`SessionBuilder` loads the plugin through `PluginExecutionProvider`.
Native GenAI applications can load a model package through
`Engine::from_dir` and call `Engine::generate`. For Metal packages that use
device-owned KV, set `EngineConfig::native_shared_kv_axes` alongside the
plugin device to declare the cache axes. The package acceptance test
exercises that configuration end to end, including prefill, cached decode
and reuse across requests. The strict Session coverage lives in
[`tests/strict_session.rs`](tests/strict_session.rs), and decoder performance
is measured by the Session crate's `ml_drift_decoder` Cargo benchmark.

Native GenAI callers can set `require_full_graph: true` on
`NativeDecodeDevice::Plugin` and use the
registration name `ml_drift:<backend>`. The Session then rejects a graph
containing executable nodes the plugin cannot claim. For a plugin resolved
from model configuration, `session.disable_cpu_ep_fallback=1` selects the
same placement policy. Drift specializes GPU kernels for concrete shapes.
For a fixed workload, native decoder callers can supply
`dimension_overrides` as model port, axis and extent triples. Use
`NativeDecodeSession::load_with_io` to pass explicit decoder port roles
for an export whose ports cannot be distinguished by shape alone. Drift
declares plans with no hidden state stateless through the nxrt semantic-state
ABI. Portable GenAI snapshots retain KV explicitly through model tensors.

On macOS, build the native Metal backend from the pinned ML Drift checkout
and the nxrt Session plugin from this repository. Deploy the two libraries
built from the same nxrt revision. Register
`libonnx_runtime_ep_drift_plugin.dylib` with nxrt under `ml_drift:metal` and
set `NXRT_ML_DRIFT_BACKEND_LIBRARY` to the absolute path of
`libnxrt_drift_metal.dylib` in the serving process.

```sh
crates/onnx-runtime-ep-drift-plugin/native/build-backend.sh /path/to/ml-drift metal /absolute/path/libnxrt_drift_metal.dylib
cargo build --locked --release -p onnx-runtime-ep-drift-plugin --lib
```

Processes using the default GenAI Session options can select the same
plugin through the runtime configuration. Select the native decode backend
and use automatic device selection so the runtime resolves the declared
provider.

```sh
export NXRT_ML_DRIFT_BACKEND_LIBRARY=/absolute/path/libnxrt_drift_metal.dylib
export ONNX_GENAI_EP='plugin:/absolute/path/libonnx_runtime_ep_drift_plugin.dylib|name=ml_drift:metal|device=GPU'
export ONNX_GENAI_ORT_SESSION_OPTIONS='session.disable_cpu_ep_fallback=1'
```

The explicit Rust device configuration also lets callers bind model port
dimensions and opt into shared KV storage.

Verify that deployment pair on a Metal GPU through the Session integration
test.

```sh
NXRT_ML_DRIFT_BACKEND_LIBRARY=/absolute/path/libnxrt_drift_metal.dylib \
  NXRT_ML_DRIFT_TEST_PLUGIN="$PWD/target/release/libonnx_runtime_ep_drift_plugin.dylib" \
  NXRT_ML_DRIFT_TEST_DEVICE=metal \
  cargo test --locked --release -p onnx-runtime-ep-drift-plugin --test strict_session -- --ignored --nocapture
```

Verify native GenAI package loading and generation with the same Metal
libraries.

```sh
NXRT_ML_DRIFT_BACKEND_LIBRARY=/absolute/path/libnxrt_drift_metal.dylib \
  NXRT_ML_DRIFT_TEST_PLUGIN="$PWD/target/release/libonnx_runtime_ep_drift_plugin.dylib" \
  cargo test --locked --release -p onnx-genai-engine --no-default-features \
    --features native-backend --lib -- \
    native_decode_device::tests::engine_external_kv_runs_declared_workflow_and_releases_scheduler \
    --exact --ignored --nocapture
```

The plugin library provides `shared_tensor::SharedBackend` for callers that
bind Metal shared buffers to a Session. Each `SharedTensor` owns the native
allocation and keeps the backend library loaded until release. Callers must
retain the tensor through synchronous execution and exclusively borrow
writable outputs. This API currently allocates dense FP32 tensors on Metal. Drift shared tensors and
plugin-provided allocations implement the nxrt EP API
`ExternalDeviceAllocation` contract. For synchronous runs, use
`ExternalTensorBinding::input` and `output` with
`InferenceSession::run_with_external_tensor_bindings`. The descriptor borrows
input memory immutably and output memory exclusively. The caller still
verifies device affinity and synchronous completion. Use persistent Session
bindings for capture and asynchronous use.
The [decoder validation](native/decoder-validation.md) measures this path
with real ONNX prefill and decode.

The integration test uses `PluginExecutionProvider::without_cpu_fallback()`.
It checks that each Add → Mul graph is covered by one nxrt plugin partition,
compares six runs to a host calculation, and checks that an unsupported Mod causes Session construction to fail.
The integration test also checks that multiple operations compile together,
that a region can expose both an intermediate and its final result, and
that a compiled region reuses an immutable matrix across runs.

ONNX ImageDecoder (opset 20+) accepts a rank-one UINT8 encoded byte
stream and produces RGB, BGR or Grayscale in runtime-sized HWC UINT8.
It is an explicit host preprocessing kernel in the Drift provider. It
supports BMP, JPEG, PNG, portable anymap, TIFF, WebP and JPEG 2000
(JP2 and raw codestreams). Boxed JPEG 2000 also supports sYCC, CMYK, YCCK
and supported ICC profiles with up to four coded components. CMYK/YCCK
without an embedded profile use the bundled CGATS profile and convert to
sRGB. Embedded ICC profiles are limited to 1 MiB. RGB-derived grayscale
uses the ONNX reference decoder's fixed-point BT.601 rounding.
Malformed input returns an empty HWC tensor with the requested channel
count. The host kernel rejects inputs that exceed its resource limits.
JPEG decoding uses the Rust image codec. Its subsampled chroma interpolation
can differ from the ordered rounding described by the
[ONNX ImageDecoder specification](https://onnx.ai/onnx/operators/onnx__ImageDecoder.html).

The com.microsoft operators QuickGelu and ScaledSiLU support FP32,
FP16 and BF16. BiasAdd supports FP32 and FP16, with intermediate rounding
before the skip addition. ScaledSiLU accepts an optional scalar FP32,
FP16 or BF16 scale independent of the input type. IsAllFinite reduces
variadic homogeneous FP16, BF16, FP32 or FP64 inputs to scalar BOOL on
the GPU, including NaN-only and infinity-only checks.

The FP32 unary kernels include Abs, Acos, Acosh, Asin, Asinh, Atan, Atanh,
Ceil, Cosh, Erf, Exp, Floor, Gelu (including its tanh approximation), HardSwish,
Log, Mish, Reciprocal, Relu, Shrink, Sign, Sinh, Softsign, Tan and Tanh. Each can
run as a standalone Drift kernel or inside a compiled region. The layout
kernels cover Flatten, Identity, and Squeeze, including Squeeze with omitted
axes or an explicit runtime INT64 axes input from opset 13.
Standalone Transpose uses bit-preserving GPU permutation for fixed-width
numeric and Boolean inputs, with explicit or default axis order.
For byte-aligned numeric and Boolean values other than FP32, ConstantOfShape
repeats the value bits, including FP16 and BF16, for runtime shapes through
rank four on little-endian hosts. FP32 retains its existing expand path;
complex, sub-byte and variable-width fill values are not claimed.
Expand broadcasts byte-aligned fixed-width values other than FP32 without
changing their bits, including FP16, BF16 and complex values, through rank
four or rank five with a leading singleton. FP32 retains its existing path.
Concat preserves byte-aligned fixed-width values other than FP32 through rank
four for statically known input and output shapes on little-endian hosts.
Multiple inputs are combined in GPU passes; odd-sized or unaligned buffers can
require host staging. FP32 retains its existing path.
FP16 MatMul with a statically known output uses the existing fused-matmul GPU
path, widening to FP32 for the product and rounding back to FP16. Symbolic
outputs and BF16 MatMul are not claimed by this path; FP32 retains its existing
implementation. Odd-sized or unaligned FP16 buffers can require host staging.
CastLike preserves FP32 and INT64 values when their type already matches
the template, and converts INT64 or BOOL to FP32. The output shape follows
the data input.
BitCast-26 copies the storage of equal-width schema types on the GPU,
including packed 2-bit and 4-bit tensors and partial final words.
ReverseSequence reverses each runtime-length prefix in batch-first or
time-first order and preserves the underlying tensor bytes.
FP32 CenterCropPad supports static nonempty inputs through rank four, with
runtime target sizes and optional ordered axes.
EyeLike generates rectangular numeric or boolean matrices on the GPU,
including explicit output dtype and diagonals outside the matrix.
Col2Im folds FP32 columns into N-dimensional images on the GPU, with
runtime image and block shapes, per-axis strides and dilations, and asymmetric padding.
AffineGrid generates 2-D and 3-D FP32 sampling grids on the GPU from
affine matrices and a runtime INT64 size, with either corner alignment mode.
GridSample consumes FP32 2-D and 3-D grids, including dynamic AffineGrid
outputs. It supports nearest and linear interpolation, 2-D cubic interpolation,
and zeros, border or reflection padding.
DeformConv runs 2-D FP32, FP16 and BF16 NCHW convolution with runtime offsets
and optional mask and bias. Convolution groups and offset groups may differ.
The GPU widens 16-bit ports to FP32, interpolates with zero padding, accumulates
in one dispatch and rounds the output to its declared type.
On Metal, FP32 arithmetic can flush subnormal values to zero, including
BF16 subnormals widened for DeformConv.
STFT frames and windows FP32 real or complex signals in the same GPU graph
as the Fourier transform. It accepts runtime step, window and length controls.
DFT runs FP32 real and complex transforms on the GPU with radix-2 FFT for
power-of-two lengths and Bluestein convolution for other lengths. It accepts
runtime axis and length controls and supports one-sided forward and inverse modes.
Det computes batched FP32 and FP16 determinants on the GPU using partial
pivoting and FP32 elimination. The FP16 route unpacks on the GPU and rounds
the scaled pivot product directly to FP16. Both types return one for each
empty square matrix.
FP32 `com.microsoft::CDist` computes squared Euclidean or Euclidean row
distances directly on the GPU. It uses no pairwise feature workspace and
preserves subnormal squares even on devices that flush them. FP32
`com.microsoft::Inverse` inverts batched square matrices with GPU partial
pivoting and reports singular or nonfinite input with its batch index.
Both accept symbolic extents and empty tensors. Their FLOAT64 variants
are available through the native CPU provider when fallback is permitted.
Sessions requiring exclusive Drift GPU execution reject those variants.
The `pkg.onnax::SumToShape` broadcast adjoint reduces FP32, FP16, and BF16
gradients to a live INT64 target vector. The native graph applies the selected
reductions in FP32 and rounds narrow results once. Empty gradients produce
zeros of the requested compatible shape, including scalar outputs. The plugin
preserves the canonical serialized function through model loading after
verifying its operator body and bound constants. A regular custom function
with the same name follows its own ONNX definition.
The standalone FP32 onnax AttentionVJP call supports saved and recomputed
outputs, grouped heads, packed and explicit head layouts, and boolean or
additive masks. It computes selected gradients on the GPU using dense score
buffers. Model-local function bodies remain executable through their ordinary
ONNX definitions unless the provider verifies the declared semantics.
The loader recognizes exported opset 23–28 dQ, dK and dV bodies with explicit
or shape-derived FP32 scale, rank-three packed or rank-four explicit heads,
and saved or recomputed outputs. It supports causal attention and optional
boolean or additive masks with runtime width. The dQ and dK kernels select
the first probability maximum and replace its cotangent to conserve each
softmax row, as in the exported body.
The loader expands unmatched functions into their declared ONNX operators.
FP32 Einsum uses the shared ONNX equation planner. Compatible contractions run
through batched GPU MatMul. A GPU product-and-sum kernel covers other equations,
including repeated labels, ellipsis broadcasting and variadic inputs. Sessions
with symbolic shapes specialize the GPU graph from the current input extents.
FP32 RNN, GRU and LSTM compile the sequence into one GPU graph per shape.
The graph supports reverse and bidirectional recurrence, runtime sequence
lengths, optional initial state and bias, and both layouts from opset 14.
GRU supports both reset modes. LSTM supports peepholes and coupled gates.
FP32 RandomUniform, RandomNormal and their Like variants generate samples on
the GPU. Each node retains its own counter across invocations and changes to
the Like input shape. An explicit seed reproduces the stream in a fresh Session.
Plans with random operators require a portable stream-state ABI before snapshot
and restore can include them.
FP32 Bernoulli samples the input probabilities on the GPU. Multinomial uses
FP32 logits and returns INT32 or INT64 class indices. It shifts each row by
its maximum before building the cumulative distribution and samples it with
the same node-local counter stream. Finite logits and negative infinity are
accepted where at least one class per row has a finite score.
FP32 NegativeLogLikelihoodLoss and SoftmaxCrossEntropyLoss compute per-label
losses and reductions on the GPU. They support class weights and ignored
labels. SoftmaxCrossEntropyLoss also supports the optional log-probability
output from the same graph.
TfIdfVectorizer matches numeric INT32 and INT64 tokens on the GPU, including
skip-grams and sparse output coordinates. It supports TF, IDF and TFIDF modes.
Unique shares ONNX grouping and optional index/count outputs with the CPU
implementation and gathers the representative values or axis slices on the GPU.
NonMaxSuppression computes packed overlap masks in GPU tiles, then selects
boxes in stable descending score order for each batch and class.
NonZero compacts positions from dense numeric or boolean host inputs,
then generates axis-major INT64 coordinates on the GPU. Scalar and empty
inputs use the ONNX zero-storage output shapes.
MaxUnpool preserves FP16, BF16, FP32 and FP64 payload bits, supports runtime
output shapes, and uses the last input value for repeated flat indices.
MaxRoiPool uses exact clipped integer bin boundaries and GPU maximum
reduction for FP32 regions in batched feature maps.
RoiAlign supports FP32 feature maps and ROI coordinates with INT64 batch
indices, fixed or adaptive sampling, and average or maximum pooling.
Resize supports rank 1–4 FP32, FP16 and BF16 tensors, runtime scales or sizes,
and nearest, linear, or cubic interpolation without antialiasing. The shared
ONNX geometry planner supplies per-axis sampling tables. Nearest resize
copies packed 16-bit payloads exactly. Interpolation widens packed data to
FP32 on the GPU and rounds results to the output dtype.
Legacy FP32 Upsample uses the same GPU interpolation with asymmetric
coordinates, including NCHW height and width attributes, per-axis scale
attributes, and runtime scales through opset 9.
If, Loop and Scan use the native Session graph compiler for control decisions.
With fallback disabled, their subgraphs use Drift for admitted tensor
kernels. Values crossing the graph-kernel ABI boundary must be fixed-width
tensors. Scan-8 and unbound external initializers are outside that ABI path.
The native Session handles Optional and Sequence containers, including
SplitToSequence and ConcatFromSequence, inside and outside control flow. The
strict placement policy still applies to tensor arithmetic at these boundaries.
ONNX ML Binarizer, Normalizer and Scaler support FP32, INT32 and INT64 inputs.
Binarizer preserves the input type and compares integral thresholds exactly
for integer data. Normalizer supports MAX, L1 and L2 row normalization, and
Scaler applies scalar or per-feature offset and scale to produce FP32 output.
ArrayFeatureExtractor preserves FP32, FP64, INT32 and INT64 element bits while
gathering the final axis with INT64 indices. Imputer supports FP32, INT32 and
INT64 values, and FeatureVectorizer assembles FP32 rows from FP32 or integer
inputs with per-input width and zero padding.
Numeric LabelEncoder maps FP32 or INT64 keys to FP32 or INT64 values using
a GPU dictionary lookup. Opset 2 compares float keys by their bits, and
opset 4 matches every NaN payload to a NaN key. Output values preserve their bits.
Numeric ONNX ML OneHotEncoder accepts FP32, INT32, and INT64 inputs with
integer categories and `zeros=1`. The GPU appends a category axis and emits
FP32 rows, with all-zero rows for unknown categories.
MelWeightMatrix builds FP32 filterbanks on the GPU using runtime mel-bin
count, DFT length, sample rate, and frequency edges. The host computes
the integer band boundaries and the GPU expands them into the dense matrix.
HannWindow, HammingWindow, and BlackmanWindow generate FP32 coefficients on
the GPU, with a runtime INT32 or INT64 length and periodic or symmetric
geometry.
OneHot runs with runtime INT32 or INT64 indices and positive scalar depth,
arbitrary insertion axes, and exact 32- or 64-bit numeric output values.
Negative in-range indices wrap and invalid indices yield the off value.
Range supports runtime FP32, INT32 and INT64 scalars. The Session resolves
the length using the CPU kernel's arithmetic. The GPU generates exact integer
words and rounds the FP32 product before adding the start value.
Shape and Size use the Session host metadata path for runtime dimensions
and element counts, without reading or uploading tensor contents.
Dropout uses a bit-preserving GPU copy in evaluation mode and in training
with ratio zero. Its optional boolean mask is generated on the GPU.
Compress supports whole-word data tensors (32-, 64-, and 128-bit values),
a runtime Bool vector, an explicit or omitted axis, and empty selections.
The host resolves output length and selected indices; the GPU copies the data.
ScatterElements supports FP32 replacement, add, multiply, min, and max,
plus bit-preserving replacement for 32-, 64-, and 128-bit elements. The host validates and
groups indices, and the GPU applies updates in their input order.
Legacy ONNX Scatter uses the replacement kernel from opset 9.
ScatterND uses the same update kernel for indexed slices. It accepts INT64
index tuples and INT32 tuples from opset 29.
GatherND uses the same word-preserving indexed GPU copy as Compress for
32-, 64-, and 128-bit elements. It accepts INT64 indices and opset 29 INT32
indices, including batched and repeated tuples.
GatherElements also preserves 32-, 64-, and 128-bit elements with INT32 or
INT64 indices along any of its supported axes.
TensorScatter-24 updates a fixed-capacity KV cache in linear or circular mode
with optional per-batch INT64 write positions, preserving 32-, 64-, and 128-bit elements.

Drift also runs FP32 Gemm with transpose flags and broadcast bias, broadcast
Sum/Mean/Max/Min and Clip, ordered FP32 comparisons, and boolean And/Or/Xor/Not.
Add, Sub, Mul and Div also accept homogeneous FP16 or BF16, and Pow accepts
homogeneous FP16. These narrow paths round GPU results to the input dtype and
preserve BF16 subnormal arithmetic even on devices that flush FP32 subnormals.
They support broadcast shapes through rank four and equal shapes at higher
ranks. BF16 Pow is declined; use FP16/FP32 or permit CPU fallback.

On little-endian hosts, ReduceMean and GlobalAveragePool also accept dense FP16
inputs of rank up to four, alongside existing FP32 support. The FP16 path widens
on the GPU, reduces in FP32, then rounds the result to FP16. A no-op reduction
preserves the input bits. BF16 mean reductions are declined; use FP16/FP32 or
permit CPU fallback.
Sqrt also supports dense FP16 inputs on little-endian hosts. BF16 Sqrt is
declined; use FP16/FP32 or permit CPU fallback.
BitwiseAnd, BitwiseOr, BitwiseXor and BitwiseNot preserve signed and unsigned
8-, 16-, 32- and 64-bit integer values. Binary forms support multidirectional
broadcasting on static shapes up to rank four.
BitShift uses the same integer path, with unsigned tensors from opset 11
and signed tensors from opset 28. Left shifts discard overflow bits. Signed
right shifts extend the sign bit, including for out-of-range counts.
Integer Mod supports the same widths and broadcast shapes, with both floor
and truncating remainder modes.
FP32 Sin and Cos use portable range reduction and polynomial evaluation
for angles through 4096 radians, with driver trigonometry for larger angles.
FP32 Pow handles negative bases with integer exponents, signed zero,
infinity, and NaN consistently across shader backends.
FP32 Mod supports truncating remainder since opset 10 and floor remainder
since opset 28. It reduces binary significands directly and preserves signed
zeros and subnormals.
SpaceToDepth and DepthToSpace support DCR and CRD from their respective ONNX
opsets. The GPU permutes raw words for fixed-width floating-point, integer and
boolean tensors, preserving NaN payloads, signed zeros and integer bits.
TopK supports FP64, FP32 and FP16 values, and BF16 from opset 24, with
INT64 indices. It reads the legacy K attribute through opset 9 and the
runtime INT64 K input afterward. Signed and unsigned 8-, 16-, 32- and
64-bit integer values are supported from opset 11. The GPU compares FP64
and 64-bit integer values by their high and low words. The FP64, FP16 and
BF16 paths preserve selected payload bits and subnormals, order NaNs after
numbers in either direction, and resolve ties by lower input index.
The FP32 reduction kernels accept static input tensors up to rank four and
specialize to attribute or runtime axes. Global average/max pooling and
global Lp pooling for p = 1 or 2 reuse those reductions. The FP32 normalization
kernels support the primary output of LayerNormalization, RMSNormalization,
InstanceNormalization and inference-mode BatchNormalization. GroupNormalization
uses per-group scale and bias in opsets 18–20 and per-channel scale and bias
from opset 21. SimplifiedLayerNormalization supports the default and
`com.microsoft` domains, arbitrary axes, and optional inverse RMS output.
FP32 SkipLayerNormalization and SkipSimplifiedLayerNormalization run the
residual sum, affine transform, and requested statistics in one Drift graph.
LpNormalization
supports L1 and L2 normalization along any valid axis. FP32 LRN supports
rank-two through rank-four inputs and odd or even channel windows. FP32 CumSum and
CumProd (opset 26) accept runtime INT32 or INT64 axes and support the reverse
and exclusive flags.
FP32 MeanVarianceNormalization-29 uses centered variance and supports explicit
or default axes with scalar epsilon.
Tile accepts positive runtime repeats. HardSigmoid, Swish and SwiGLU
support their scalar attributes and run inside a single Drift graph. FP32
`com.microsoft::BiasGelu` broadcasts a runtime bias over the last axis and
applies the standard GELU in that graph.

FP32 LpPool supports NCHW rank-four inputs, positive powers, strides and
explicit floor-mode padding with unit dilation.

The FP32 spatial kernels include NCHW Conv with explicit padding, grouped
runtime weights, stride, dilation and optional bias. Windowed AveragePool
and MaxPool support floor-mode two-dimensional kernels with explicit
padding and unit dilation. The FP32 space/depth permutations support
DCR and CRD order. GatherElements accepts INT32 and INT64 indices, and
GatherND accepts INT64 tuples with batch dimensions. FP32 Split supports
legacy split attributes, runtime split lengths and opset 18 `num_outputs` for
nonempty outputs. FP32 Pad supports constant, reflect, edge and wrap modes,
including signed cropping that leaves a nonempty input. FP32 ConvTranspose
supports NCHW with explicit padding, unit dilation, runtime weights and
optional bias.
FP32 LogSoftmax supports both legacy flattened and modern axis semantics.
FP32 PRelu accepts a runtime slope broadcastable to the input. FP32 Hardmax
selects the first maximum along any valid axis from opset 13. FP32 ArgMax and
ArgMin return INT64 indices and support both tie policies from opset 12.
FP32 TopK (opset 10+) accepts runtime K on any axis, returns INT64 indices,
and resolves ties by the smaller index. It returns results in order even
when the caller permits unsorted output.
DequantizeLinear supports scalar, per-axis and blocked FP32 scales, with
optional matching zero points for INT8, UINT8, INT16, UINT16, INT4, UINT4
and INT32 codes. Packed codes are expanded to INT32 for backend transfer.
QuantizeLinear supports FP32 inputs and scales with the same granularity,
round-to-nearest-even, and saturating INT4, UINT4, INT8, UINT8, INT16 or
UINT16 outputs. The host bridge packs the integer output lanes into ONNX storage.
MatMulBlockQuantizedFp4Weight projects FP16 or BF16 activations against
packed E2M1 weights with E4M3FN block scales and a scalar FP32 weight scale.
The portable weight-only path supports optional bias and accepts the optional
activation scale without changing activation precision.
MatMulBlockQuantizedFp8Weight projects FP16 and BF16 activations against
E4M3FN weights with FP32 block scales. The GPU handles weight dequantization,
optional activation quantization with a scalar FP32 scale, and optional bias.
DynamicQuantizeLinear derives the FP32 scale and UINT8 zero point on the GPU
and uses both to produce UINT8 codes within the same backend graph.
MatMulInteger accepts INT8 and UINT8 inputs, promotes vectors and broadcasts
batch dimensions. Its GPU accumulation wraps at 32 bits. Zero points may be
scalar, shared row or column vectors, or one such vector per operand batch.
QLinearMatMul shares that integer kernel and requantizes inside the same GPU
dispatch. It accepts FP32 scales with matching scalar or row/column input zero
points, scalar output parameters, and INT8 or UINT8 output.
ConvInteger and QLinearConv use a shared N-D GPU convolution for INT8 and UINT8
operands with concrete, nonempty inputs and outputs that fit signed 32-bit
shader indexing. It supports grouped filters, dilation, explicit or automatic
padding, and scalar
or per-output-channel weight zero points. ConvInteger returns wrapping INT32
accumulators. QLinearConv accepts matching weight scales, an optional INT32
bias, and scalar input/output parameters. The same GPU dispatch requantizes
with ties-to-even rounding and saturation to INT8 or UINT8.
The `com.microsoft::GatherBlockQuantized` embedding operator accepts UINT8
storage for 2-, 4-, and 8-bit rows, INT32/INT64 indices, FP32 per-block scales,
and optional packed UINT8 zero points. It gathers and unpacks selected rows
in one GPU dispatch. The host bridge validates negative and out-of-range IDs.
It packs and uploads immutable table, scale, and zero-point initializers once
per compiled kernel. Runtime feeds are staged from their current bindings on
each run.
MatMulNBits consumes packed 2-, 4-, or 8-bit weights with FP32 activations
and scales. The GPU unpacks coefficients inside the dot product and supports
optional packed zero points, group indices and bias. All supported
accuracy levels use FP32 arithmetic.
Opset-29 GroupedMatMul projects runtime-selected rows of the weight
bank for FLOAT, FLOAT16 and BFLOAT16. It supports both weight layouts,
INT32 or INT64 routes and optional grouped bias. The provider validates
routes before dispatch and rounds packed MatMul intermediates before bias.

Standard LayerNormalization (opset 17+, rank 1–4) supports FLOAT, FLOAT16
and BFLOAT16 with FLOAT stash precision and any subset of its optional
FLOAT mean and inverse standard deviation outputs. Packed inputs retain
normalized and affine intermediate rounding on the GPU.
Standard RMSNormalization (opset 23+) accepts FLOAT16 and BFLOAT16 tensors
and supports FLOAT, FLOAT16 and BFLOAT16 stash precision. It rounds the
normalized value to the Scale dtype before multiplying by Scale.
Both registered SimplifiedLayerNormalization domains also accept FLOAT16 and
BFLOAT16. They use FLOAT computation and retain nxrt's activation-typed Y and
optional inverse RMS outputs, including when Scale uses FLOAT storage.
Standard InstanceNormalization also supports FLOAT16 from opset 6 and
BFLOAT16 from opset 22. It accepts rank 3 and higher with one-dimensional
channel scale and bias, computes spatial statistics and the affine transform
in FP32, then rounds the result to the output dtype.
Standard GroupNormalization supports packed FLOAT16 and BFLOAT16 tensors.
Opsets 18–20 use per-group scale and bias and normalize at the input precision.
From opset 21, scale and bias are per channel and the normalization stage
uses FLOAT by default. Explicit FLOAT16 and BFLOAT16 stash types are also
supported. The affine stage uses the input precision.
Standard LpNormalization supports FLOAT16 from opset 1 and BFLOAT16 from
opset 22 with either L1 or L2 normalization along any valid axis. It widens
arithmetic to FP32, emits positive zero for zero norms and rounds the result
once to the output dtype.
Standard Softmax and LogSoftmax support FLOAT16 from opset 1 and BFLOAT16
from opset 13. Earlier opsets normalize a flattened suffix starting at the
selected axis. From opset 13, normalization is along the selected axis alone.
Packed inputs use max-shifted FP32 arithmetic with one output cast.

Opset-29 LogCumSumExp runs inclusive GPU prefixes along any valid
axis for FLOAT, FLOAT16 and BFLOAT16. The scan keeps FP32 intermediates
and rounds packed outputs after all stages. NaN takes precedence over
positive infinity, and negative infinity contributes zero to each prefix.

FusedMatMul uses the GPU batched matrix primitive for FP32, FP16 and BF16.
It supports vector promotion, broadcast batches, last-axis and batch-axis
transposes, and applies alpha to the FP32 accumulator before narrowing.
Opset-29 Expm1 and Log1p support FLOAT, FLOAT16 and BFLOAT16. The GPU kernels
preserve tiny inputs and signed zero and handle IEEE domain boundaries.
Opset-29 Pack and Unpack implement the shared fixed-width and grouped-radix
formats on the GPU with UINT8 or UINT32 storage, arbitrary axes, and exact zero
padding of packed tails. Unpack takes its logical extent from the INT64 scalar
input. The GPU checks digit or group validity and returns one error flag.
DequantizePacked decodes GGUF Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q8_1, Q2_K,
Q3_K, Q4_K, Q5_K and Q6_K to FLOAT, FLOAT16 or BFLOAT16. It uses the ONNX
format metadata for shape validation and little-endian packed storage.
QMoE accepts canonical expert-major symmetric UINT8-packed INT4 and INT8
weights with per-output-row or power-of-two blocked scales. Activations, router
scores, scales and optional biases share the FP32, FP16, or BF16 element type.
GPU routing resolves ties in expert-index order and applies the ONNX
`normalize_routing_weights` attribute. Both GPU projections decode selected
packed coefficients in the dot product. Intermediate activation storage is
proportional to token count times top-k rather than the total expert count.
The fused path covers ReLU, tanh GELU, SiLU, identity and both fused SwiGLU
layouts. Expert banks and feature widths require static shapes. Symbolic
token counts and empty token batches are supported. Immutable packed banks and
scale initializers are uploaded when a shape-specialized GPU graph is compiled
and reused on subsequent runs of that graph. Runtime banks and scales
remain execution inputs.
CausalConvWithState runs a channels-first, depthwise convolution on FP32,
FP16, and BF16 activations. Bias and past state are optional. The GPU
returns the trailing history for use by the next chunk and copies packed
16-bit state bits without widening. Standard ONNX uses unit dilation at
opset 27/28 and supports explicit positive dilation from opset 29 when the
graph has concrete output shapes. The com.microsoft form supports optional
present state and unit dilation.
ONNX-ML LinearRegressor evaluates rank-one or rank-two FP32, INT32, or INT64
inputs with resident coefficients and optional intercepts. It produces FP32
predictions and applies NONE, LOGISTIC, SOFTMAX, SOFTMAX_ZERO, or PROBIT on
the GPU.
Numeric ONNX-ML LinearClassifier shares that projection. The GPU emits
exact INT64 labels from raw-score decisions and FP32 scores using the MLX
binary and multiclass conventions. Drift requires numeric labels and one
intercept per computed score.
ONNX-ML SVMRegressor accepts rank-one or rank-two FP32, INT32, or INT64
inputs and returns FP32 predictions. The GPU uses resident direct weights or
support vectors with LINEAR, POLY, RBF, or SIGMOID kernels, followed by
the specified post-transform or one-class decision.
Numeric ONNX-ML SVMClassifier uses the same GPU kernels for support-vector
scores. It emits exact INT64 labels and FP32 direct or pairwise scores, with
GPU voting and optional binary probability calibration. Drift matches MLX's
numeric label behavior and rejects multiclass calibration.
FP32 RotaryEmbedding supports opset 23 and the com.microsoft form, including
heads-first and flattened-head inputs, split-half or interleaved rotation,
partial rotation and runtime position IDs.
`com.microsoft::MRotaryEmbedding` uses three position streams for
regular batches, with contiguous or interleaved stream assignments,
dynamic sequence length, and an unchanged tail for partial rotation in
FP32, FP16 and BF16.
Standard FP32 Attention supports rank-three and rank-four Q/K/V, grouped
heads, causal and broadcast boolean/additive masks, a past K/V pair, and
optional present K/V outputs. Short masks are padded with masked scores. Opset 24
can instead consume an external KV cache with per-batch valid lengths.
FP32 `com.microsoft::GroupQueryAttention` supports separate or packed Q/K/V,
ragged KV cache updates, and local sliding windows.
FP32 `com.microsoft::MultiHeadAttention` admits rank-three and pretransposed
rank-four K/V, dynamic sequence lengths, optional past/present K/V and QK
outputs, projection and attention bias, and padding masks.
`com.microsoft::PackedMultiHeadAttention` supports FP32, FP16, and BF16 inputs,
separate or packed QKV, projection and attention biases, and ragged batch
segments driven by cumulative sequence lengths.
For FP16 or BF16 `com.microsoft::PagedAttention`, bind each unquantized cache
input/output pair with `Session::allocate_device_binding` and use
`run_with_device_bindings`. SEPARATE uses distinct key and value caches.
LATENT uses one cache, with keys read from the entire head and values read
from its leading `v_head_size` channels. An asymmetric LATENT configuration
requires an explicit scale. Drift validates writable aliases before running
and commits staged cache updates after device completion. Optional slot
mapping, fused rotary with an offset, head sinks and paired Q/K RMS weights
are supported. Sliding-window size counts the number of preceding tokens and
softcap is applied to scaled QK logits before softmax. Cache quantization is
outside this kernel's admission.
FP32 `com.microsoft::GatedAdd` supports a singleton gate on the last axis.
FP32 `com.microsoft::GatedRMSNorm` supports RMS groups within the last axis
and SiLU, Swish, and Sigmoid gating.
The com.microsoft packed state operators accept INT32 cumulative offsets for
variable-length batches. VarlenCausalConvWithState supports depthwise dilation,
optional bias and SiLU, and retains raw FP32, FP16 or BF16 state bits in history
and optional transition captures. GatedDeltaNet supports packed QKV with
inverse-grouped heads, optional Q/K L2 normalization, scalar per-head gates,
four recurrence rules, FP32 V-major state, and compact transition capture.
Both operators handle empty sequences and changing token counts in a Session.
LinearAttention supports the `linear`, `gated`, `delta`, and `gated_delta`
updates for FP32, FP16, and BF16 inputs. The GPU accumulates in FP32 and accepts
dense packed Q/K/V with runtime batch and sequence lengths. Contrib inputs can
use inverse GQA and distinct packed key and recurrent state head counts. An
optional `state_window` retains the most recent recurrent states and consumes
the last slot when resuming. Standard ONNX opsets 27 and later require
`present_state`, accept a different float dtype for the recurrent state, and
add independent value heads and optional state trajectories at opset 29.
State and activations use the dense Session ABI. The native recurrence keeps
one complete key-depth column per GPU lane vector and requires all packed
tensor extents to fit the backend's signed indexing range.
FP32 `com.microsoft::LinearAttentionGate` computes scaled Softplus decay
and an optional Sigmoid beta output.

Rebuild the native backend together with the Rust plugin after updating
the internal backend ABI.

Within an nxrt partition, the plugin groups eligible static FP32 operations
into Drift graphs. A region submits once and keeps its intermediate tensors
within the native backend. ONNX initializers embedded during the first
region execution remain resident for the lifetime of the compiled graph.
The current plugin ABI exposes host-accessible buffers at region and
Session boundaries. On Metal, callers can allocate a GPU-visible shared
tensor and lend the same allocation to successive Session runs using
external memory bindings. Drift packs and unpacks its native layout on
the GPU. The [decoder validation](native/decoder-validation.md) demonstrates
this handoff from prefill through two decode steps.

The plugin builds as a separate library, so building nxrt's default Session
does not require Bazel, a GPU SDK, or an ML Drift checkout.
