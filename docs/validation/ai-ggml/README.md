# Qwen4 packed expert projection experiment

See the [pinned upstream coverage audit](COVERAGE.md) for the operator
inventory and its relation to these fixtures.

Compare three paths with the same byte-encoded `blk.0.ffn_gate_exps.weight`
bank, one fixed Float32 activation row, and eight fixed expert IDs.

- ggml `MUL_MAT_ID` provides the independent reference.
- Standard ONNX `DequantizePacked-29 → GroupedMatMul-29` exercises existing
  packed graph recognition on strict Metal.
- `ai.ggml::MulMatId-1` directly imports the packed projection. Run it on both
  Native CPU and strict Metal.

This is an operator comparison using original Qwen4 weights and synthetic
activations and routes. It measures neither complete decoder throughput nor
production route distribution. Record timings with tracing disabled and
measure Metal graph nodes separately with tracing enabled.

## Inputs and reproduction

Use `ggml-org/Qwen4-35B-A3B-GGUF` at
`06c1bf24df22f0045948928730f4ac8169a81f30`. Read only
`blk.0.ffn_gate_exps.weight` from the second original Q4_K_M shard. Derive the
byte range by adding the tensor offset to `header_bytes` in the
[archived shard header](../2026-12-05-qwen4-full-native/reference-generation/headers/Qwen4-35B-A3B-Q4_K_M-00002-of-00003.json).
The expected extent is 150,994,944 bytes and the SHA-256 of this extracted range
is `7d72095fe1a47f1eaa98ea6278958bce032e232de2bc6a668afacbb6cc61264d`.
Name the extract `bank.q4k`.

Build ggml from llama.cpp `d3178706c44cca43ac5f4c37b60715f9aa254938` with
Metal enabled. From the nxrt checkout, compile the reference generator:

```sh
cc -O2 -I "$LLAMA_SRC/ggml/include" -I "$LLAMA_SRC/ggml/src" docs/validation/ai-ggml/ggml_projection.c \
  -L "$GGML_BUILD/bin" -Wl,-rpath,"$GGML_BUILD/bin" \
  -lggml -lggml-base -lggml-metal -lggml-cpu -o "$FIXTURE/ggml_projection"
(cd "$FIXTURE" && ./ggml_projection)
```

On a host whose Metal capability checks decline the op, run
`./ggml_projection --cpu-f32` in that directory. This uses ggml to decode the
same Q4_K data before computing Float32 `MUL_MAT_ID` on CPU. Use that arm for
numerical comparison only. The generator emits `activation.f32`, `routes.i32`,
and `ggml.f32`.

Build the plugin and Metal backend following the
[Drift provider README](../../../crates/onnx-runtime-ep-drift-plugin/README.md).
Under the shared host lock run:

```sh
NXRT_GGML_PROJECTION_DIR="$FIXTURE" \
NXRT_ML_DRIFT_BACKEND_LIBRARY="$DRIFT_BACKEND" \
NXRT_ML_DRIFT_TEST_PLUGIN="$DRIFT_PLUGIN" \
  cargo test --release --locked -p onnx-runtime-ep-drift-plugin \
  --test ggml_projection ggml_projection_metal -- --exact --ignored --nocapture
```

Repeat with `NXRT_DRIFT_METAL_TIMING=1` for dispatch evidence. Each output
must satisfy `abs(actual - reference) <= 0.0002 * (1 + abs(reference))`.
The Metal arms must match each other exactly. The test binds the strict
provider without CPU fallback.

## Observed on Apple Paravirtual Metal

nxrt baseline source: `43d2fa038`. ML Drift backend source:
`a575efa02cd528d9e3bbe7f6e1d2d865fcd6cb3a`.

| Path | Graph nodes observed | Maximum normalized error vs ggml CPU Float32 |
|---|---:|---:|
| ggml CPU Float32 | 1 | Reference |
| nxrt Native CPU, ai.ggml | 1 lowered packed projection | 1.92e-6 |
| Drift Metal, standard ONNX control | 1 Metal shader node | 4.94e-7 |
| Drift Metal, ai.ggml | 1 Metal shader node | 4.94e-7 |

Each Metal arm produced 4,096 Float32 results and matched the other arm
bit-for-bit. Every traced invocation had one `drift_ffi_shader` node. Thus the
standard ONNX matcher already recognizes the same packed route for this
projection. The explicit boundary avoids relying on that pattern at import,
but did not remove GPU nodes here. The test order was fixed and same-arm
timings varied. These measurements do not qualify a latency improvement.

On this VM unmodified ggml declined the packed Metal operation because the
virtual device did not advertise the necessary SIMD-group capability. For a
diagnostic run only, allowing SIMD-group reduction in the isolated ggml
checkout enabled `kernel_mul_mv_id_q4_K_f32_nsg=2_split=0`, with one graph node
and 0.290 ms warm compute median. No BF16 or matrix SIMD capabilities were
overridden. Both strict Drift arms matched that output within 2.34e-7
normalized error. This diagnostic ggml compute timing excludes Session output
readback and is not directly comparable with Drift Session wall time.

## Full routed expert body

Extract two more ranges from the same shard using the archived tensor header.
Both ranges have length 150,994,944 bytes.

| File | Tensor | SHA-256 of range |
|---|---|---|
| `up.q4k` | `blk.0.ffn_up_exps.weight` | `e22af3b379104bf8c7ec6d10f767147c6e53f4cfbf5ceff21034bbb29df01ef5` |
| `down.q4k` | `blk.0.ffn_down_exps.weight` | `f52993778dadb181a9f6ebbf0830e01151e3cf346e8772252b15dd0a35723959` |

Add `--expert-mlp` to the reference generator and run
`ggml_expert_mlp_metal` instead of `ggml_projection_metal`. This checks
gate and up projection, SwiGLU, and down projection for eight matched
routes. It retains all expert outputs and excludes router scoring, final
expert mixture, the shared expert, and other decoder layers.

| Route | Observed graph nodes | Maximum normalized error vs ggml Metal |
|---|---:|---:|
| ggml Metal with the VM capability override above | 4 ggml nodes | Reference |
| nxrt Native CPU, ai.ggml | — | 9.56e-7 |
| Drift strict Metal, standard ONNX control | 2 Metal shader nodes | 4.87e-7 |
| Drift strict Metal, ai.ggml | 2 Metal shader nodes | 4.87e-7 |

Both Drift graphs used two shader nodes on all 21 traced invocations per
arm. Their 16,384 outputs matched bit-for-bit and also passed against the
independent CPU Float32 reference. The untraced Drift Session medians were
0.458 and 0.455 ms, respectively, from a fixed-order diagnostic run.
The already-fused standard ONNX path reached the same executable graph.
The 4 ggml nodes describe its graph structure, while Drift's trace counts
compiled Metal shader nodes. These numbers do not qualify a speedup or
establish the number of ggml GPU dispatches.

## Cache row update

The `ggml_projection --set-rows` reference needs no weights. On ordinary
ggml Metal without overriding device capabilities, it checks the input
and output addresses match, mutates a single FLOAT row, and validates
every untouched cell. The input cache is `[capacity, 256]` and the row
update is 1,024 bytes for both tested capacities.

Run `ggml_set_rows_metal` with the same strict plugin and trace configuration.
Both the direct domain and the ScatterND control return the same updated
value and preserve their input cache. Each produced one Metal shader node.
The Drift scatter shader reads old slices and writes the full output.
Counting just destination writes, the tensor extent is 262,144 bytes at
capacity 256 and 2,097,152 bytes at 2,048. These are logical write extents
from the execution contract and shader, not measured memory-controller
traffic. ggml only addresses the selected row. The difference is a physical
buffer ownership and execution issue, and persists with an explicit operator
boundary.

The composed `ggml_stateful_attention_metal` test adds a reshape and masked
attention consuming the updated cache, and also returns that cache for the
next step. Both import paths returned the same expected state and attention
values. Both traces have the same one-node row-update region and three-node
attention region. A separate `ggml_gated_delta_net_metal` test fed present
state from one decode into the next and checked both steps against the
recurrence. It passed for both import paths. These are controlled state
tests, separate from the real-weight expert-body test and full-model
latency. The isolated fixture produced two passing CPU cases and six
passing strict Metal cases.

The versioned domain gives producers an explicit way to carry packed
operands and state transitions into nxrt. In the covered cases the standard
ONNX path reached the same Drift execution. The remaining SetRows
difference requires executor authorization to reuse the physical input
buffer and a shader whose grid covers just the updated rows.

## Explicit quantized and fused contracts

- `ggml_quantized_formats_cpu` iterates the 28 registered GGUF block
  encodings and verifies selected rows against full materialization.
  It also compares packed rank-two MulMat with two independent activation
  rows against scalar dots using the materialized weights. These paths
  share the portable decoder.
- `ggml_quantized_reference_cpu` compares Native CPU decoding against ggml
  on two blocks with varying bytes and scales for all 28 formats.
  Q8_1 has no upstream row decoder. Its reference uses ggml CPU dot
  products with one-hot Q4_1 operands to recover each decoded lane. Generate the references with
  `(cd "$FIXTURE" && ./ggml_projection --quantized-reference)` before
  running the ignored tests.
- `ggml_batched_packed_get_rows_reference_cpu` and
  `ggml_batched_packed_get_rows_reference_metal` compare rank-three and
  rank-four banks for all 28 codecs at FLOAT, FLOAT16, and BFLOAT16 output
  precision. Native CPU also covers DOUBLE. Each row spans two blocks.
  The rank-three case uses INT32 indices, and the rank-four case uses INT64.
  Exact narrow-output checks cover the FP4 zero codes as well. The pinned ggml fixture
  executes GetRows for 26 codecs. It recovers Q8_1 values with the ggml
  dot-product basis and uses ggml's Q8_K row decoder for the other
  intermediate encoding. Generate fixtures with
  `(cd "$FIXTURE" && ./ggml_projection --packed-get-rows-codecs)` before
  running the ignored `ggml_batched_packed_get_rows_reference` filter
  with `NXRT_GGML_PROJECTION_DIR="$FIXTURE"`.
- `ggml_packed_out_prod_reference_cpu` and
  `ggml_packed_out_prod_reference_metal` compare all 26 admitted packed
  encodings against ggml CPU OutProd. Each case uses two blocks per row,
  three contraction rows and four batches over two batch axes. Both tests
  also check rejection of Q8_1 and Q8_K.
  Generate fixtures with `(cd "$FIXTURE" && ./ggml_projection --packed-out-prod)`.
  Set `NXRT_GGML_PROJECTION_DIR="$FIXTURE"` and run the ignored
  `ggml_packed_out_prod_reference` test filter. The Metal test requires the
  same plugin environment as the other strict Metal fixtures.
- `ggml_explicit_fused_experts_metal` uses the same real Qwen4 Q4_K bank
  slices as the projection fixture. The CPU reference fixture also emits
  `ggml_swiglu.f32`. The explicit SwiGLU body, complete expert MLP, and
  weighted route sum matched the ggml-based reference with maximum
  normalized errors of 4.73e-7, 3.87e-7, and 1.67e-7, respectively.
  Their strict Metal traces recorded one, two, and three shader nodes.
- `ggml_codec_grouped_metal` checks all 28 packed routed
  codecs using two experts and repeated selections.
  `ggml_mixed_codec_expert_metal` checks fused MLPs with Q4_0/Q4_K/Q5_0
  and IQ2_XS/Q4_K/IQ3_S gate/up/down banks. The IQ case uses two
  activation slots per token with four routes. Both cases check the
  SwiGLU result, down projection, and weighted per-token mixture
  against dot products with ggml-decoded weights. The existing Q4_K real-weight fused tests also
  run against the rebuilt plugin.
- `ggml_codec_mul_mat_metal` checks all 28 codecs that decode
  weight blocks inside a Drift projection. Expected dot products use
  ggml-decoded reference weights. The fixture covers one and two
  activation rows, with two blocks per weight row.
- `ggml_get_rows_metal` checks selected FLOAT rows against the pinned
  ggml reference for all 28 registered packed codecs. It covers negative,
  repeated, and out-of-range indices. The shader only decodes the
  selected rows. The test makes no claim about full-bank upload traffic.
- `ggml_indexed_bias_cpu` and `ggml_indexed_bias_metal` check a distinct
  bias table per batch, head, and query, with softcap before bias
  application. Dense and indexed KV each match 16 output lanes from
  the pinned ggml CPU implementation. The same fixtures check per-head
  sinks with and without indexed bias in both KV layouts, each against
  16 ggml CPU output values. Negative bin IDs are rejected.
- `ggml_indexed_attention_cpu` and `ggml_indexed_attention_metal`
  check two batches sharing one cache with grouped heads, per-slot
  bias, duplicate rows, and negative padding. Pinned ggml CPU with
  aligned cache rows and a negative-infinity padding mask agreed on
  all 16 compared output lanes.
- `ggml_per_route_projection_cpu` and `ggml_per_route_projection_metal`
  check two slots across four routes and 12 slots across 24 routes per
  token. The latter has two tokens and crosses a modulo wrap inside a
  Metal batch. The tests cover per-expert scaling and reject a slot
  count that does not divide the route count. The four-route expected
  values were checked against pinned ggml CPU with equivalent FLOAT
  weights.
- `ggml_scaled_projection_cpu` checks scalar, singleton, per-expert,
  and per-channel-per-expert scales using packed Q8_0 weights and a
  repeated, nonmonotonic route sequence. Direct pinned ggml CPU
  execution with the equivalent FLOAT weights returned the same
  arrays for the three weight scale modes. Adding a scalar activation
  scale in ggml CPU left the result unchanged.
- `ggml_split_glu_cpu` checks all seven split GLU variants against
  analytic FLOAT values, including asymmetric gate clipping and the
  OpenAI-style offset. It also checks errors for a missing clip limit.
  A direct CPU check on the pinned ggml build with gate `[1,-1]` and up
  `[2,-3]` agreed within 1e-6 for six variants. The ggml FLOAT tanh GeGLU
  used an FP16 lookup table and differed by 2.34e-4 at the largest lane.
- `ggml_parallel_mul_mat_metal` exercises shared-input Q8_0 projections,
  a dependent SwiGLU projection, and a dependent Slice-Swish projection
  with deterministic synthetic weights and analytic reference values.

With the weights and reference files from the earlier steps in one
fixture directory, run the full suite by omitting the positional test
filter from the command above and passing
`-- --ignored --nocapture --test-threads=1`.

### Gated Delta Net replay

The replay fixture uses two sequences with counts 0 and 2 at capacity 2.
The slots skipped by the first sequence contain NaN keys. Both keep modes
produce the same current-chunk output, and the returned state is compared
with the committed and final states respectively. The fixture also submits
counts of -1 and 3 and checks that both fail. A direct reference run through
the pinned llama.cpp `ggml_gated_delta_net_ext` CPU operator independently
confirmed both states and the current output after accounting for ggml's
state layout and fixed attention scale.

### SSM convolution

The fixture uses two sequences, two distinct channels, and a three-tap
asymmetric filter. A direct run through `ggml_ssm_conv` from the pinned
llama.cpp checkout produced the same eight FLOAT values as the fixture,
including the token-major channel order. The importer test also checks
the diagnostic for a weight channel count that differs from the input.

### SSM scan

The fixture checks selected state slots in reversed batch order, four
heads across two projection groups, both scalar and per-state decay,
and snapshots in newest-first order. It requests more snapshots than
tokens in one case and rejects a negative state slot. A direct reference
run through the pinned `ggml_ssm_scan` CPU operator agreed with the
same scalar recurrence for every output and initialized snapshot.

### RWKV and gated linear attention

The shared fixture compares all output tokens and the final state across
two sequences, two tokens per sequence, and two 16-wide heads. The
pinned `ggml_rwkv_wkv6`, `ggml_rwkv_wkv7`, and `ggml_gated_linear_attn`
CPU operators matched the scalar fixture, including the WKV7 state
transpose and WKV6's distinct read and update paths.

### Flash attention max bias

The three-head fixture covers both branches of the ggml ALiBi slope
formula. It isolates the additive logits by setting Q and K to zero
and compares plain masks, indexed bias, and indexed KV rows with one
skipped row. The pinned ggml CPU attention operators independently
matched all three cases.

### Skipped expert routes

The Q8_0 fixture checks mixed and all-skipped routes with INT32 and
INT64 IDs, then rejects IDs below -1 and IDs beyond the bank. The
activation slots used only by skipped routes contain NaNs. A separate
weight-scale case checks that skipped output remains zero with a NaN
scalar scale. The pinned ggml CPU reference returned the same skipped
rows and route order for both `ggml_mul_mat_id` and
`ggml_mul_mat_id_ext`.

### Gated Delta Net head and sequence broadcasting

The fixture expands two Q and K heads across four V heads with tiled
head indexing. It also expands two Q sequences and one K sequence
across four V sequences. The replay case has one pending token for two
of those sequences and a separate pending K bank with two heads. The
pinned ggml CPU operator independently matched each output and final
state, accounting for ggml's fixed scale and transposed state layout.

### Gated Delta Net per-channel decay and snapshots

The fixture checks per-key-channel decay with a nonzero, nonsymmetric
prior and compares the final state and the most recent one or two
snapshots. A scalar case requests more snapshots than tokens to verify
that only initialized states are returned. A separate replay case uses
different decay factors for the two state rows and checks both keep
modes. Standalone probes against the pinned ggml CPU implementation
matched all output tokens and initialized states.

### GGML F8_E4M3

The standalone decoder and packed GetRows fixtures cover all 256 byte
codes, including both signed zeros, subnormals and the two NaN codes.
A direct row decode through the pinned ggml type traits validated the
same code points. The shared projection fixtures also exercise this
codec in packed MulMat and routed MulMatId.

### Hyper-connections

The fixture exercises two and four streams, weighted and sigmoid-gated
pre-aggregation, and post mixing with an explicit matrix or identity.
The asymmetric four-stream case uses three normalization iterations
and matches the pinned ggml CPU operators across all five outputs.
A Native CPU BFLOAT16 fixture verifies the output rounding path and
checks that mismatched stream extents produce a shape diagnostic.

### Sparse attention

The LightningIndexer fixture uses four streams with two repeating mask
streams and checks dense and Q8_0 keys. The TopKMask fixture covers
duplicate picks, invalid picks and member cells, NaN and negative
infinity scores, extra cells, and cyclic mask rows. The pinned ggml
CPU operators independently matched both indexer cases and all three
mask configurations.

### TopK row lists

The sparse attention fixture checks ascending pick order, repeated
picks, filtered and invalid slots, block members and extras, and
trailing capacity. An independent CPU probe invoked the pinned ggml
internal TopK row operator for both INT32 row lists and FLOAT or FLOAT16
visibility tensors and matched all three fixture configurations.

The grouped fixture uses three query rows in groups of two. It covers
a shared candidate union, repeated block cells, nonfinite scores and
out-of-range cells, extras visible only to their owning row, and a
padded final query. All three outputs were matched against the pinned
ggml grouped internal operator.

### Grouped indexed attention

The grouped TopK fixture feeds its row list and FLOAT16 visibility
mask directly into two-head indexed attention. It checks distinct
values per head, repeated selected rows, the partial final group,
and the combination of indexed bias, ALiBi and sinks. A standalone
probe reproduced the same grouping and attention outputs with the
pinned ggml CPU operators.

### Triangular solve

The fixture solves non-unit lower triangular systems for four batch
entries and two right hand sides. Upper triangle entries contain NaN
and must be ignored. It rejects a zero diagonal and an unsupported
right-side solve. A direct call to the pinned ggml CPU SolveTri
operator matched all 24 solution entries for the nonsingular cases.
Run `"$FIXTURE/ggml_projection" --solve-tri` with the reference generator
built above. This mode runs on CPU and requires no model weights.


### Image-to-column extraction

Run `"$FIXTURE/ggml_projection" --im2col` for the pinned ggml CPU
reference. It checks 28 patch elements across a two-channel 1D case
with stride and dilation and a padded 2D case. The Native and strict
Metal fixtures exercise both geometries with FLOAT input and FLOAT or
FLOAT16 output, as well as FLOAT16 input and output.


### Outer-product contraction

Run `"$FIXTURE/ggml_projection" --out-prod` for the pinned ggml CPU
reference. It verifies 82 values across two-axis grouped FLOAT
broadcast, packed Q4_0 input, and FLOAT16 input. The Native and strict
Metal fixtures use identical geometry and also reject a packed A with
an inconsistent byte extent.


### Direct dense and depthwise convolution

Run `"$FIXTURE/ggml_projection" --conv2d` for the pinned ggml CPU
reference. The two geometries exercise dense stride and padding,
and depthwise dilation and cropping. The Native and strict Metal
fixtures check the same 20 outputs across the supported weight
precisions and reject a zero dilation.


### Transposed convolution

Run `"$FIXTURE/ggml_projection" --conv-transpose` for the pinned ggml CPU
reference. It checks 60 values across overlapping 1D windows and
strided 2D output with FLOAT and FLOAT16 weights. Native and strict
Metal fixtures use the same values and verify padding is rejected.


### One-dimensional column-to-signal reconstruction

Run `"$FIXTURE/ggml_projection" --col2im` for the pinned ggml CPU
reference. The Native and strict Metal tests use the same 48 outputs,
covering two-channel overlap with cropping and a single-channel case
with gaps, each in FLOAT, FLOAT16, and BFLOAT16.


### 1D and 2D window pooling

Run `"$FIXTURE/ggml_projection" --pool` for the pinned ggml CPU reference.
It checks 56 outputs across the two average divisors, empty 1D windows,
negative maximums, negative infinity, and FLOAT/FLOAT16 input.


### Reflect padding and circular shifts

Run `"$FIXTURE/ggml_projection" --layout` for the pinned ggml CPU
reference. The fixture checks 30 outputs across asymmetric reflect
padding, signed shifts on both axes, and an all-zero shift.


### Timestep embeddings and triangular masks

Run `"$FIXTURE/ggml_projection" --signal` for the pinned ggml CPU
reference. It checks 30 embedding values across even, odd, and unit
widths, and 96 Tri elements across four modes and three precisions,
including signed zero and infinity.


### Indexed expert bias

Run `"$FIXTURE/ggml_projection" --add-id` for the pinned ggml CPU
reference. It verifies 16 values with repeated routes and shared
route IDs across batches, including bitwise checks for negative zero
and a NaN payload on skipped routes. Native and strict Metal fixtures
also check both route ranks and rejection of invalid negative and positive IDs.


### Strided updates

Run `"$FIXTURE/ggml_projection" --strided-update` for the pinned ggml CPU
reference. It checks 48 outputs across FLOAT Acc, FLOAT Set, and INT32
Set, including non-monotonic row addresses and INT32 values beyond
FLOAT's exact integer range. Native and strict Metal tests also verify
overlap rejection, bounds checks, and base preservation.


### Volumetric patch extraction and convolution

Run `"$FIXTURE/ggml_projection" --volume` for the pinned ggml CPU
reference. It checks 96 values across two batches, two input channels,
two filters, and nonunit depth stride with padding. The cases cover
FLOAT and FLOAT16 patch outputs and convolution weights.


### Window partition and reconstruction

Run `"$FIXTURE/ggml_projection" --windows` for the pinned ggml CPU
reference. It checks 110 values across intermediate windows and restored
images for both padded and aligned two-channel inputs.


### Visual relative position

Run `"$FIXTURE/ggml_projection" --relative-position` for the pinned ggml
CPU reference. It verifies 43 values, including directional lookup
with an odd number of channels, FP16 NaN payloads, negative zero and
infinity. It also checks two score planes and FP32 bias additions
whose order affects rounding. Native and strict Metal fixtures
add a UINT8 Gather with odd byte extents and negative indices.


### Standalone softmax

Run `"$FIXTURE/ggml_projection" --softmax` for the pinned ggml CPU
reference. It verifies 144 probabilities across FLOAT and FLOAT16
masks, mask repetition across batches and heads, extra mask query
rows, head slopes for a non-power-of-two count, and per-head sinks.


### Scalar-position rotary embeddings

Run `"$FIXTURE/ggml_projection" --rope` for the pinned ggml CPU reference.
It verifies 72 outputs across adjacent and split-half layouts, negative
positions, channel offsets, frequency divisors, and fractional YaRN
correction bounds in FLOAT, FLOAT16, and BFLOAT16.


### Multistream and backward rotary embeddings

Run `"$FIXTURE/ggml_projection" --multistream-rope` for the pinned ggml
CPU reference. It verifies 64 FLOAT outputs covering contiguous
MRoPE sections, interleaved IMRoPE, repeated vision section resets,
and the backward rotation. The projection fixture also covers
the batched wire layout.


### Serialized biased expert MLP

The fixture loads the first three experts from each original Qwen4
gate, up, and down bank listed above. It uses synthetic biases,
the existing `activation.f32`, and routes `[2,-1,0,2]`. Generate
the independent llama.cpp CPU reference with:

```sh
(cd "$FIXTURE" && ./ggml_projection --biased-expert-mlp)
```

The generator decodes the original Q4_K blocks to FLOAT and runs
ggml MUL_MAT_ID, ADD_ID, split SwiGLU, and the down projection.
It writes `ggml_biased_hidden.f32` and `ggml_biased_output.f32`.

The fixture serializes an ONNX graph containing three `MulMatId`
nodes, three `AddId` nodes and one `SwiGLU` node, checks those
operators in the source IR, and executes the model bytes through
Native CPU and Drift Metal with CPU fallback disabled. Compare
2,048 hidden values and 8,192 down-projection values at the existing
normalized tolerance of 0.0002. The skipped route must remain zero,
and duplicate routes must agree.

```sh
NXRT_GGML_PROJECTION_DIR="$FIXTURE" \
NXRT_ML_DRIFT_BACKEND_LIBRARY="$DRIFT_BACKEND" \
NXRT_ML_DRIFT_TEST_PLUGIN="$DRIFT_PLUGIN" \
  cargo test --release --locked -p onnx-runtime-ep-drift-plugin \
  --test ggml_projection ggml_serialized_biased_expert_metal -- --exact --ignored --nocapture
```

This fixture covers an expert subgraph over real checkpoint weights.
Full decoder export and inference are tracked in the coverage audit.

On the Apple Paravirtual Metal validation host, the observed maximum
normalized errors were:

| Backend | Hidden SwiGLU output | Down projection after bias |
| --- | ---: | ---: |
| Native CPU | 2.08e-6 | 9.5e-7 |
| Strict Drift Metal | 4.7e-7 | 2.9e-7 |

Reference SHA-256s were
`e56d17d6001472d79c986ef6a941c2ef830575f045456416e90d506e1f8846d8`
for the hidden output and
`875a67a2103b3528298c19e5d492a94995ef0653212e032e95181c72b99e7b18`
for the final output.


### Periodic tensor broadcasting

Run `"$FIXTURE/ggml_projection" --periodic-broadcast` for the pinned ggml
CPU reference. It checks 105 values across FP32 Add, Sub, Mul, and Div
with a repeated `[2,3]` operand and FP16 Repeat with a NaN payload,
negative zero, and a subnormal. The projection fixture uses the same
cases on Native and strict Metal.

Run `"$FIXTURE/ggml_projection" --mixed-arithmetic` for the pinned ggml
reference for FP16 midpoint rounding and FLOAT output from dense and packed
`ai.ggml::AddCast`. Dense AddCast takes FLOAT16 or BFLOAT16 A and FLOAT B
with matching row widths and periodically repeatable outer dimensions. Packed
AddCast takes rank-one UINT8 A and required `format` and logical `shape`
attributes. FLOAT B must match that logical shape. Both forms return FLOAT.

Run `"$FIXTURE/ggml_projection" --packed-add` to check 236 output bytes
against pinned ggml CPU. The fixture covers sign selection and nibble
packing in Q4_0, affine minima in Q4_1 and Q5_1, Q5 high-bit planes,
signed Q8_0 lanes, zero blocks, and two logical rows.
The scalar Q8_0 reference also checks exact ties. The native runtime
fixture exercises the same graph and rejects a nonfinite second block.
Packed output currently runs on Native CPU.

Run `"$FIXTURE/ggml_projection" --low-bit-packed-add` to check 156
output bytes across Q1_0, Q2_0, TQ1_0 and TQ2_0. The fixture exercises
sign packing, two-bit lanes, base-three digits and the scale fields.

Run `"$FIXTURE/ggml_projection" --fp4-packed-add` to check 53 output
bytes across MXFP4 and NVFP4, including E2M1 midpoint selection, subnormal
and saturated UE4M3 scales, and independent 16-lane NVFP4 groups.

Run `"$FIXTURE/ggml_projection" --q3-k-packed-add` and
`"$FIXTURE/ggml_projection" --q6-k-packed-add` to produce the pinned
ggml fingerprints for 330 Q3_K and 630 Q6_K output bytes. The three
blocks in each fixture
exercise varied signed local scales, the zero block, and preservation
of fitted codes when the global FP16 scale underflows to zero.

Run `"$FIXTURE/ggml_projection" --affine-k-packed-add` for the pinned
ggml fingerprints of 1,212 output bytes across Q2_K, Q4_K and Q5_K.
These fixtures exercise the weighted affine fit, packed group minima
and scales, Q5_K high bits, zero blocks, and FP16 scale underflow.

Run `"$FIXTURE/ggml_projection" --iq4-packed-add` for the pinned ggml
fingerprints of 20 IQ4_NL and 272 IQ4_XS bytes. The IQ4_NL comparison
covers the full nonzero block and the zero block's scale. The reference
leaves the zero block's lane payload unspecified. The native test also
checks that the runtime emits a zero payload for that block.

Run `"$FIXTURE/ggml_projection" --fp8-packed-add` to check 12 F8_E4M3
output bytes, including ties to even, subnormal carry, signed zero,
infinity saturation, and canonical NaNs.

Run `"$FIXTURE/ggml_projection" --scalar-arithmetic` for 72 reference
outputs from Scale with bias and Clamp. The fixture checks three dtypes,
NaN, signed zero, infinities, and inverted bounds.

Run `"$FIXTURE/ggml_projection" --elementwise-math` for 144 reference
results from Sqr, Sqrt, Log, Sin, Cos and LeakyRelu across three dtypes.
The fixture checks domain boundaries and the ggml ordered LeakyRelu masks.

Run `"$FIXTURE/ggml_projection" --reductions` with the pinned ggml
built using `-DGGML_ACCELERATE=OFF` for 24 portable CPU reference outputs.
The fixture covers cancellation, cumulative signed zeros, low-precision
sums, ArgMax ties and NaN, and integer equality counts. The Accelerate
row-sum path can use a different accumulation order and precision.

Run `"$FIXTURE/ggml_projection" --row-selection` for pinned ggml
ArgSort order and TopK membership on rows with distinct and tied values.
The native fixture also checks its deterministic tie and NaN rules and
empty TopK output.

Run `"$FIXTURE/ggml_projection" --geometry` for 38 reference outputs
from Diag, Fill and Arange. The diagonal fixture includes batched FP16
matrices, NaN payloads, signed zero and a subnormal diagonal entry.

Run `"$FIXTURE/ggml_projection" --pad-upscale` for 95 reference results
from signed zero-fill padding, circular padding, nearest interpolation with
and without corner alignment, bilinear, bicubic, and antialiased downsampling.

Run `"$FIXTURE/ggml_projection" --normalization` using
`-DGGML_ACCELERATE=OFF` for 124 references. The fixture covers centered
row normalization, RMS, uneven groups, L2 epsilon clamping, and the
RMS-plus-multiply graph with periodic weights.

Run `"$FIXTURE/ggml_projection" --movement` for 288 reference bytes
covering non-self-inverse permutation, contiguous reshape, FP16
payload preservation and Q4_0 row-block concatenation.

Run `"$FIXTURE/ggml_projection" --view-copy` for 644 reference bytes
from overlapping dense views, whole-block Q4_0 views, FP16-to-FLOAT
copies, and packed copying and unpacking.

Run `"$FIXTURE/ggml_projection" --quantizing-copy` for 108 Q4_0
reference bytes. The fixture quantizes FLOAT, FLOAT16 and BFLOAT16
sources with 32-element rows into a 64-element destination row. The native
test also checks that incompatible source row widths are rejected.

Run `"$FIXTURE/ggml_projection" --unary-family` for 66 rows of six
reference values, covering 22 operations at three storage dtypes. Native CPU tests all 22 operations across
three storage dtypes. The strict Metal fixture exercises the six
operations that reuse standard elementwise kernels.

Run `"$FIXTURE/ggml_projection" --activation-back` for four rows of six
reference gradients. Rows are ordered by FLOAT and FLOAT16, then SiLU and
Sigmoid. The upstream invocation uses `(DY, X)` with distinct inputs.

Run `"$FIXTURE/ggml_projection" --repeat-back` for six FLOAT sums.
The reference folds input shape `[2, 4, 6]` to `[2, 3]` in slowest-to-fastest
dimension order. The first lane includes cancellation-sensitive values.

Run `"$FIXTURE/ggml_projection" --split-glu-low-precision` for the
raw FLOAT16 and BFLOAT16 result bits of all seven GLU variants.
The two-row inputs cover both sides of the clamp, distinct up values,
and FP16 activations that distinguish the rounded gate from an
unrounded FLOAT intermediate.

Run `"$FIXTURE/ggml_projection" --flash-attn-back` for unmasked and
causally masked FLOAT gradients with four query heads, two KV heads,
two query tokens and four key tokens. The generator reproduces the
legacy result layout around the retained ggml CPU kernel and prints
the three contiguous gradient segments in wire output order.

Run `"$FIXTURE/ggml_projection" --softmax-back` for two rows of three
FLOAT gradients with `scale = 0.625` and `max_bias = 0`.

Run `"$FIXTURE/ggml_projection" --rms-norm-back` for eight FLOAT gradients.
The first row exercises DOUBLE accumulation with cancellation. The zero
input row exercises a nonzero epsilon.

Run `"$FIXTURE/ggml_projection" --get-rows-back` for the FLOAT and FLOAT16
update cases. Both results are FLOAT and include a repeated row and an
untouched row.

Run `"$FIXTURE/ggml_projection" --cross-entropy` for the scalar loss and
twelve logits gradients from four rows of dense labels. The logits include
large positive and negative offsets, and the upstream gradient is negative.

Run `"$FIXTURE/ggml_projection" --pool-2d-back` for max and average
pooling gradients across two planes. Each result includes overlapping
windows and horizontal padding.

Run `"$FIXTURE/ggml_projection" --im2col-back` for 1D and 2D patch
gradients with two batches and two channels. The examples combine
padding with stride and dilation and retain holes in the destination.

Run `"$FIXTURE/ggml_projection" --optimizer-step` for two SGD weight updates
followed by the weight, first moment, and second moment of each of two
AdamW updates. The Rust fixture feeds the first outputs into the second step.

Run `"$FIXTURE/ggml_projection" --dense-get-rows` for four batches of
dense row selections with FLOAT, FLOAT16, BFLOAT16, and INT32 banks.
The INT32 reference includes values that cannot round-trip through
FLOAT. The Rust fixture also verifies the rank-two and rank-three slices.

Run `"$FIXTURE/ggml_projection" --packed-get-rows` for eight row values
from a four-batch Q4_0 table. Each value repeats across a full block.
The Rust fixture also verifies rank-three selection, local negative
indices and rejection of IDs that would spill into another batch.

The complete mixed GGUF fixture runs with
`cargo test --locked -p onnx-genai-mobius --test qwen4exp_mixed_native qwen4_mixed_ai_ggml_packed_projections_and_complete_state`.
It uses the original keyed checkpoint and the independent NumPy oracle
for both whole and cached chunked execution.

Run `"$FIXTURE/ggml_projection" --q8-activation-matmul` for the
native ggml CPU Q4_0 and Q8_0 dot kernels with runtime FLOAT
activations. Both consume two full quantization blocks per row.
The Rust fixture compares both weight formats with explicit
`activation_arithmetic="q8_0"` at ranks two and four and checks
that the `float32` arithmetic gives different values.

Run `"$FIXTURE/ggml_projection" --q8-activation-mul-mat-id` for
Q4_0 and Q8_0 weights projected with Q8_0 activation arithmetic
in the native ggml CPU grouped kernel. The wire fixture covers
two tokens, two activation slots, duplicate expert selections,
zeroed skips, invalid negative routes, and per-expert scaling
after the integer dot.

A full-model probe also converted the pinned SmolLM2 weights through
FLOAT to Q8_0 with llama.cpp, producing GGUF SHA-256
`da8903ebf447ec9a19b6c79de8b21553f1804a0e850a4d8e2806ea73df388b4b`.
With the same GGUF in both engines and all 211 Native packed
projections set to `q8_0` activation arithmetic, the prefill logits
still differed from unmodified llama.cpp (maximum absolute error
0.822, RMS 0.217 in the initial probe). A follow-up at the same
llama.cpp revision replaced only the ARM runtime Q8_0 quantizer
with `quantize_row_q8_0_ref`. The two llama.cpp runs differed by
0.529 maximum absolute and 0.121 RMS on the prefill row. The ARM
quantizer rounds ties to even and the portable reference rounds
them away from zero. After aligning Native's reciprocal multiplication
with the reference, all seven first-layer projections matched the
scalar-quantizer llama.cpp run within 0.000004 max absolute error.
The full prefill row still differed by 0.665 maximum absolute and
0.240 RMS against that scalar-quantizer build.

A prefill trace located the first projection with an output error over
0.001 at `blk.2.ffn_down.weight` (zero-based layer index). Its two FLOAT
inputs differed by at most 0.000004. Applying the same ggml scalar
quantizer to both inputs changed exactly one Q8_0 code, lane 12 of
flattened activation block 28, from 54 to 55. The stored scale was the
same on both inputs. Replaying both packed inputs with the same
weights and scaled integer dot arithmetic reproduced the 0.001263
maximum output difference. The replay matched each source's own
projection within 0.000065 maximum absolute error. The boundary fixture
keeps the two observed values and block maxima and checks both results
through the public MulMat wire path. Full-model quantized activation
parity remains open.

Run `"$FIXTURE/ggml_projection" --dense-mul-mat` for FLOAT, FLOAT16
and BFLOAT16 weight references with FLOAT activations. The rank-four
fixture exercises grouped and singleton batch broadcasting. The
activation values distinguish BFLOAT16 rounding from the FLOAT
activation path used by FLOAT and FLOAT16 weights.

Run `"$FIXTURE/ggml_projection" --dense-mul-mat-id` for FLOAT, FLOAT16
and BFLOAT16 expert banks with FLOAT activations. The fixture uses
multiple activation slots, reused experts and skipped routes.

## Public checkpoint comparison with llama.cpp

The CPU comparison uses the [SmolLM2-135M-Instruct Q4_K_M checkpoint](https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/blob/c6f2d396a5faa22c9722908d47e8da81a5d8cebc/SmolLM2-135M-Instruct-Q4_K_M.gguf).
It contains Q4_K, Q5_0, Q6_K, and Q8_0 tensors. Download the pinned file
and verify its SHA-256 before generating the reference.

```sh
MODEL="$FIXTURE/SmolLM2-135M-Instruct-Q4_K_M.gguf"
curl -fL 'https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/c6f2d396a5faa22c9722908d47e8da81a5d8cebc/SmolLM2-135M-Instruct-Q4_K_M.gguf' -o "$MODEL"
printf '%s  %s\n' 2e8040ceae7815abe0dcb3540b9995eaa1fa0d2ca9e797d0a635ae4433c68c2d "$MODEL" | shasum -a 256 -c

cmake -S "$LLAMA_SRC" -B "$FIXTURE/llama-parity-build" \
  -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF \
  -DLLAMA_BUILD_COMMON=OFF -DGGML_METAL=OFF -DGGML_BLAS=OFF
cmake --build "$FIXTURE/llama-parity-build" --target llama
LIB="$FIXTURE/llama-parity-build/bin"
cc -Wno-deprecated-declarations -I "$LLAMA_SRC/include" -I "$LLAMA_SRC/ggml/include" \
  docs/validation/ai-ggml/llama_logits.c -L "$LIB" -Wl,-rpath,"$LIB" \
  -lllama -o "$FIXTURE/llama_logits"
"$FIXTURE/llama_logits" --dequantize "$MODEL" "$FIXTURE/smollm2-dequantized.gguf"
"$FIXTURE/llama_logits" "$FIXTURE/smollm2-dequantized.gguf" "$FIXTURE/smollm2-llama.f32"
NXRT_AI_GGML_CHECKPOINT="$MODEL" NXRT_AI_GGML_LLAMA_LOGITS="$FIXTURE/smollm2-llama.f32" \
  cargo test --release --locked -p onnx-genai-mobius --test ai_ggml_checkpoint \
  smollm2_q4_k_m_ai_ggml_logits -- --ignored --nocapture
```

The commands above assume the pinned llama.cpp checkout used by the
operator fixtures and a little-endian host. Both engines use FLOAT KV
and fixed token IDs. The test compares all vocabulary entries after a
three-token prefill and each of two single-token cached decode steps.
The Native graph binds the original checkpoint and exercises 211 packed
`ai.ggml::MulMat` nodes with FLOAT activations. The llama.cpp reference
decodes the same weight bytes to FLOAT before graph execution to match
that arithmetic contract. The direct llama.cpp packed CPU path also
quantizes activations for its dot kernels. Running that path on the
original checkpoint gave max absolute error 1.333 and RMS error 0.498
on the prefill row when compared with Native. With FLOAT activations
on both sides the largest observed error across all three rows was
0.000055, with worst-row RMS error 0.000013.

### Routed public checkpoint

[Huihui-MoE-1.2B-A0.6B Q4_K_M](https://huggingface.co/mradermacher/Huihui-MoE-1.2B-A0.6B-GGUF/blob/cc69103635bfc6993d1a07a8bd17599219f6b203/Huihui-MoE-1.2B-A0.6B.Q4_K_M.gguf)
uses the Qwen3 MoE architecture with 28 layers and one selected expert
out of three. The Native test imports 113 `ai.ggml::MulMat` nodes and
84 `ai.ggml::MulMatId` nodes, covering gate, up, and down expert
projections from the original GGUF.

For this checkpoint, use an isolated pinned llama.cpp checkout. Apply
the following reference-only patch to cast packed projection weights
to FLOAT inside the llama.cpp graph. This uses llama.cpp's own codecs
and routing graph and avoids writing a second, expanded checkpoint.
Build llama and compile the reference generator as above with this
checkout and a separate build directory.

```sh
MODEL="$FIXTURE/Huihui-MoE-1.2B-A0.6B.Q4_K_M.gguf"
curl -fL 'https://huggingface.co/mradermacher/Huihui-MoE-1.2B-A0.6B-GGUF/resolve/cc69103635bfc6993d1a07a8bd17599219f6b203/Huihui-MoE-1.2B-A0.6B.Q4_K_M.gguf' -o "$MODEL"
printf '%s  %s\n' 5416f67047d2376b678244889dc2e458feea24dbe54515cc4c261436adbecd9e "$MODEL" | shasum -a 256 -c
git -C "$LLAMA_SRC" apply --unidiff-zero "$(pwd)/docs/validation/ai-ggml/llama_float_weight_graph.patch"
# Build llama and link llama_logits to that build before running it.
"$FIXTURE/llama_logits" "$MODEL" "$FIXTURE/huihui-moe-llama-f32.f32"
NXRT_AI_GGML_MOE_CHECKPOINT="$MODEL" NXRT_AI_GGML_MOE_LLAMA_LOGITS="$FIXTURE/huihui-moe-llama-f32.f32" \
  cargo test --release --locked -p onnx-genai-mobius --test ai_ggml_checkpoint \
  huihui_moe_q4_k_m_ai_ggml_logits -- --ignored --nocapture
```

Across the prefill and two cached decode rows, maximum absolute error
was 0.000123 and worst-row RMS error was 0.000031. The original
llama.cpp packed CPU path with default weight packing yielded a maximum
absolute error of 1.472 and RMS error of 0.318 on the prefill row.
The CPU FLOAT comparison exercises the routed projection wire contract.

Run the same checkpoint against the same reference with the Drift
Metal plugin to exercise each explicit fused wire form. One graph
uses 28 weighted `PackedExpertMlp` nodes. The other uses 28
`MulMatIdSwiGLU` nodes followed by 28 packed down projections. The test
counts the expert operators inside the compiled plugin partitions.
Host execution is available for other graph operations such as Gather.
For both fused graphs the three complete logits rows had a maximum
absolute error of 0.000032 and a worst-row RMS error of 0.000007.

```sh
NXRT_AI_GGML_MOE_CHECKPOINT="$MODEL" NXRT_AI_GGML_MOE_LLAMA_LOGITS="$FIXTURE/huihui-moe-llama-f32.f32"   NXRT_ML_DRIFT_BACKEND_LIBRARY="$DRIFT_BACKEND" NXRT_ML_DRIFT_TEST_PLUGIN="$DRIFT_PLUGIN"   cargo test --release --locked -p onnx-genai-mobius --test ai_ggml_checkpoint   huihui_moe_q4_k_m_ai_ggml_fused_metal_logits -- --ignored --nocapture
```

To exercise two selected experts with the same weights, copy the
hash-verified Huihui checkpoint and change its scalar UINT32
`qwen3moe.expert_used_count` from 1 to 2. This fixture is a metadata
variant. Its weights are the original top-1 checkpoint weights.

```sh
TOP2="$FIXTURE/Huihui-MoE-top2.Q4_K_M.gguf"
cp "$MODEL" "$TOP2"
python3 - "$TOP2" <<'PY'
import struct
import sys

key = b"qwen3moe.expert_used_count"
marker = struct.pack("<Q", len(key)) + key + struct.pack("<II", 4, 1)
with open(sys.argv[1], "r+b") as model:
    header = model.read(32768)
    if not header.startswith(b"GGUF") or header.count(marker) != 1:
        raise ValueError("expected the pinned Huihui top-1 GGUF header")
    model.seek(header.index(marker) + len(marker) - 4)
    model.write(struct.pack("<I", 2))
PY
printf '%s  %s\n' eb493e90a20438f04b25aa9541f694bf79552392243914688ab66b42207f851e "$TOP2" | shasum -a 256 -c
"$FIXTURE/llama_logits" "$TOP2" "$FIXTURE/huihui-moe-top2-llama-f32.f32"
NXRT_AI_GGML_MOE_TOP2_CHECKPOINT="$TOP2" NXRT_AI_GGML_MOE_TOP2_LLAMA_LOGITS="$FIXTURE/huihui-moe-top2-llama-f32.f32" \
  NXRT_ML_DRIFT_BACKEND_LIBRARY="$DRIFT_BACKEND" NXRT_ML_DRIFT_TEST_PLUGIN="$DRIFT_PLUGIN" \
  cargo test --release --locked -p onnx-genai-mobius --test ai_ggml_checkpoint \
  huihui_moe_top2_ai_ggml_fused_metal_logits -- --ignored --nocapture
```

The weighted MLP test also reads one layer's executed mixture
coefficients. For each token it requires two positive, unequal
weights summing to one. Across the prefill and two cached decode rows,
maximum absolute logit error was 0.000041 for the weighted MLP graph
and 0.000055 for the SwiGLU graph.
