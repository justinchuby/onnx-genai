# Apple Neural Engine execution provider

This opt-in macOS arm64 plugin lowers a closed nxrt graph to MIL with
[ane](https://github.com/computer-graphics-tools/ane/tree/ff3dfdb0af57d5d6624fc48ba94f9773b2ea547e).
It requires private AppleNeuralEngine APIs and permission to allocate IOSurfaces.
Recheck hardware execution after OS updates.

[Apple placement](../nxrt-apple-placement/README.md) owns deployment plans and mixed execution policy binding.

## Build and verify

Run from the workspace root on Apple Silicon.

```sh
cargo build --locked --release -p nxrt-ep-ane
cargo test --locked --release -p nxrt-ep-ane --lib
NXRT_ANE_PLUGIN="$PWD/target/release/libnxrt_ep_ane.dylib" \
  cargo test --locked --release -p nxrt-ep-ane --test transformer -- \
  strict_transformer --exact --ignored --nocapture
```

Register the dylib with `NativePluginSpec::host`, registration, provider and
device label `ane`, and `HostPluginPlacement::Exclusive`. The
[Native session test](tests/transformer.rs) shows the full call sequence.
The CPU provider supplies host resources and runs a separate reference session.
The test requires exactly one fused plugin node. `NXRT_ANE_PLUGIN` is a test
variable pointing to trusted native code.

## Admission and execution

- One or more computed outputs, statically shaped FP16 tensors of rank 1–4 with
  positive dimensions, standard ONNX opsets 13–25.
- MatMul with rank at least two, Add, Sub, Mul, Div, Pow, binary Max,
  Relu, Softmax, Sigmoid, Abs, Log, Sqrt, Transpose, Concat, NCHW Conv with
  inline immutable weights, unpadded 2D MaxPool and AveragePool, and
  single-output LayerNormalization (opset 17+, last axis, vector scale and
  optional vector bias). The compiler makes the final hardware feasibility
  check. Compilation errors propagate to the caller.
- Host tensors cross the plugin boundary. The kernel stages inputs and outputs
  through reusable IOSurfaces and waits for completion on every call. Inline
  immutable weights become constants. Session-certified immutable boundary
  inputs upload once per compiled kernel. Runtime inputs refresh on every call.
- The provider currently requires the whole submitted graph to qualify. It
  has no packed quantization, dynamic KV cache, token generation loop or
  per-engine scheduling. The session test builds IR directly.

## In-process FP32 graphs with FP16 compute

Call `AneExecutionProvider::compile_fp32_with_fp16_compute` explicitly on a
loaded opset 18 graph with inline weights. This opt-in path compiles one ANE
program and keeps FP32 input and output ports. A symbolic leading batch
specializes to one. The default FP16 plugin admission contract stays separate.
The in-process compiler needs full immutable weight payloads for Conv and
constant projections. It does not obtain them through plugin shape metadata.

The EP matches regular Gather windows, real and complex spectral projections,
one-sided DFT with identity framing, spatial reductions and grouped classifier
projections. It verifies static operands and preserves shared outputs. Other
structures may fail compilation. No provider fallback is involved. Reduced
precision can change logits and rankings. Evaluate representative recordings
before deploying a classifier.

See the [waveform comparison](../../examples/ane-audio/README.md) for
original ONNX file inputs, hardware requirements and measurement scope.

## Binding comparison

On Apple M5 Ultra, 96 GiB, macOS 27.2.1 build 26B131, the same FP16 MIL
and weights ran through the direct binding and
[mil_infer's Espresso interface](https://github.com/savageAZfck/mil_spec/blob/main/crates/mil_infer/src/e5rt.rs)
with the ANE mask. The workload was a single pre-norm encoder block with
one attention head, ReLU, two residuals and a 4× hidden expansion. Final outputs
matched bit for bit. Times below are microseconds, median of six round
medians, alternating route order, 10 warmups and 101 samples per measurement.

| Sequence × width | Route | Synchronous run | Host I/O alone | I/O + run |
|---|---|---:|---:|---:|
| 64 × 128 | ane | 143.5 | 1.50 | 137.1 |
| 64 × 128 | e5rt | 154.5 | 0.42 | 149.7 |
| 256 × 256 | ane | 175.4 | 5.00 | 147.4 |
| 256 × 256 | e5rt | 159.5 | 3.21 | 153.5 |

Each column measures a separate loop. Scheduling variation can exceed copy
costs. The timed compile/load calls took 40/85 ms for ane and 127/129 ms
for Espresso in that run. System compiler caches were left intact. The direct
binding provides explicit IOSurface reuse and avoids maintaining a second
private FFI layer. Neither route showed a consistent latency advantage.

The session test measures the full Native `run` call separately, including
plugin dispatch and host staging. It uses deterministic synthetic weights
and checks both the original and sign-flipped inputs against the CPU EP.

On the same M5 Ultra, five independent release test processes each ran 10
warmups and 101 measured calls per EP. The table reports the median and range
of the five p50 latencies in microseconds. Session construction is excluded.

| Sequence × width | CPU EP | ANE EP | Maximum absolute difference |
|---|---:|---:|---:|
| 64 × 128 | 129 (121–133) | 198 (182–228) | 0.00293 |
| 256 × 256 | 1,237 (1,218–1,299) | 274 (255–291) | 0.00488 |

The CPU EP won on the smaller graph. The larger graph ran about 4.5× faster
on ANE. These numbers apply only to this synthetic encoder on this machine.

## Host-staged GGUF inference

The in-process `prefill::MixedPrecisionProvider` accepts a session's host
provider and an explicit throughput profile. It reuses the host optimizer,
allocator and KV state. For each concrete activation shape it compares the
host compute estimate with ANE dispatch, activation staging and compute time.
The per-program cap covers FP16 weights only. Budget separately for transient
conversion, IOSurfaces and the complete set of distinct weight banks.

By default, eligible regions are complete, bias-free `BlockQuantizedSwiGLU` operations
with three immutable banks and F32 boundaries. First execution decodes the
banks and compiles one ANE model per distinct set of weights and geometry.
One multi-function model shares constants and a single input/output
IOSurface pair across prefill widths and optional single-row decode.
The default prefill widths are 32, 64, 96 and 128. The host writes directly
into the selected view, clears its unused tail and publishes only valid rows.
Direct normalization and residual addition can eliminate both explicit
activation copies for matching regions.
The cache retains the original byte owners for the provider lifetime and
serializes access to each binding. Within a worker, banks with the
same input and ordered output widths share activation storage.
Each port and allocation size has a distinct slot. The provider locks
that group from input preparation through synchronous execution and
output publication. A `ProgramPool` shares compiled procedures across
workers. Banks participating in paired decode retain independent
storage per bank shared by both workers for the rendezvous.
`Counters::surface_bytes()` reports cumulative full-tile bytes allocated
and reused across banks, excluding allocator rounding and smaller views.
Use a separate provider per loaded model.
Internal FP16 rounding
can change the greedy token. Small batches and unsupported regions continue
through the host provider. An admitted device failure propagates to the caller.
`Counters::program_denials()` counts shared program compilation failures
with the observed Apple Neural Engine resource signature (NSError domain
`com.apple.appleneuralengine`, code 54, load stage 4, underlying status 5).
These fields are private to macOS and can change. Missing or unfamiliar values
remain unclassified. The EP never retries a partially executed forward.

The optional packed target compares estimated single-row weight read time on
the host and device, including dispatch and F32 boundary transfers. It compiles
a single `PackedMatMul` through the trusted plugin ABI. Only the activation
and packed matrix enter this region. The model's dynamic cache stays outside.

```sh
cargo build --release --locked -p nxrt-bench --no-default-features \
  --features checkpoint --example native_checkpoint_probe
cargo build --release --locked -p nxrt-ep-drift-plugin
# Set MODEL to the GGUF and NXRT_ML_DRIFT_BACKEND_LIBRARY to the Metal backend.
target/release/examples/native_checkpoint_probe --ane-prefill-fp16 \
  --drift-projection "$PWD/target/release/libnxrt_ep_drift_plugin.dylib" \
  --benchmark 1 3 24 --prompt-len 256 --last-logits \
  "$MODEL" /tmp/mixed 8589934592 512 100 200 300
```

Use a fresh output prefix for each run. Omit `--drift-projection` and its
path for ANE with host decode. Replace both accelerator options with
`--host-reference` for the CPU baseline. The probe records all forward
timings, saves F32 logits and reports completed accelerator calls. Benchmark
mode requires nonzero calls on each requested accelerator. Use
`--prompt-text TEXT --greedy-feedback` in place of `--prompt-len 256` and
omit the trailing IDs for autoregressive generation with the model tokenizer.

Use `--ane-tile-rows N` to cap the largest procedure in the probe.
The provider builds up to four prefill procedures. It rounds the quarter
tile stride up to 32-row alignment. If that leaves a spare slot, the
provider splits the highest complete stride at its midpoint rounded up
to 32 rows when possible. A 192-row cap therefore offers 192, 160, 128
and 64 rows. A 336-token prompt launches 192 and 160 rows, with 16
padding rows. The default 128-row cap keeps 128, 96, 64 and 32 rows.

For the minimum launch count, the provider selects the combination of
compiled widths with the least total padding across the entire prompt.
It prefers wider procedures first on ties. With a 320-row cap, 672 tokens
use 288, 288 and 96 rows. Taking a full tile first would need 320, 288
and 96 rows and waste 32 rows per projection. The cost model and tile
search use the same combinations as execution. Decode-enabled banks
also offer a one-row tail. The probe reports excess rows across all
projection launches as `ane_padding_rows`. Narrower procedures reuse
the largest procedure's IOSurface storage under the same lock. Extra
procedures increase compilation work on a cache miss.

### Standalone projection prefill

Enable `Profile::linear_prefill` (probe flag `--ane-linear`) to include
bias-free Float32 `BlockQuantizedMatMul` nodes with an immutable packed
bank. The EP uses the same geometry and resident-weight budget for offers
and concrete dispatch. Both feature dimensions must fit the 8192-channel
limit used by the lowering, with full blocks along K. A single row stays
on the host or configured packed target. A small multi-row input can
also stay on the host when dispatch, staging and padded compute outweigh
the estimated savings. The profile charges for transfers beyond the work
already required on the host, including any plain input or output copy.

In prefill-only sessions, the provider asks cooperating host fusions to
leave a packed projection visible if it can save time at a full tile and
the replacement is unsupported. The CPU short convolution pass checks
both projection banks before replacing a chain. If either needs independent
placement, the host fuses just the private three-way split, gates, layout
changes and causal convolution into `GatedCausalConvWithState`. It reads
token-major projected rows directly, produces token-major gated rows and
keeps channel-major history. This leaves both projections available to ANE
without materializing the two transposes. Mixed decode sessions keep the
original full host fusion. Admission still
checks concrete rows and resident bytes after graph optimization.
Recalibrate saved plans after a graph change because region IDs can change.
Unfunded projections may execute separately on the host.

When a single private result feeds an equal-shape `Add(skip, result)`,
the EP can add each tile directly from its locked output IOSurface.
Only the activation is copied into the input surface. A configured
packed target keeps the original node boundary when its single-row cost
beats the host estimate or the bank geometry is unresolved.
Enabling this option allows extra FP16 rounding and increases cold
compilation and resident weights. Measure the serving workload before
opting in.

For the two Qwen2.5 Q4_0 GGUF checkpoints on M5 Ultra, compare the same
probe with and without `--ane-linear`. Use eight Rayon threads,
`ONNX_GENAI_PREFILL_LADDER=0`, context 512, seed IDs 100 200 300 and
`--ane-fp16 --ane-timing --fixed-attention --benchmark 2 6 1
--prompt-lens 84,379 --last-logits --greedy-feedback`. The table reports
warm prefill medians in ABBA order with 12 samples per cell.

| Parameters | ANE programs off → on | Tokens | Off (ms) | On (ms) |
| --- | ---: | ---: | ---: | ---: |
| 0.5B | 24 → 48 | 84 | 35.91 | 34.21 |
| 0.5B | 24 → 48 | 379 | 114.39 | 111.73 |
| 1.5B | 28 → 56 | 84 | 85.57 | 81.18 |
| 1.5B | 28 → 56 | 379 | 265.33 | 234.93 |

Greedy IDs agreed for all 96 paired predictions. The minimum cosine
similarity of corresponding last-logit vectors was 0.99984 or higher.
The single decode step varied from 14.77 to 15.90 ms on 0.5B and
37.87 to 40.80 ms on 1.5B across the four conditions per model.
These measurements cover mixed CPU and ANE execution including the
remaining host attention and multi-projection work.

### Head-major projection inputs

For a private F32 transpose from `[B,H,S,D]` to `[B,S,H,D]` followed by a
`[0,0,-1]` reshape and a packed residual projection, the provider can
write each head directly into the token's row in the ANE input surface.
The transpose result and reshape result must have no other consumers or
public outputs. The source model stays unchanged.

The staged byte counter still includes the surface write. The cost model
credits the equivalent host transpose. Host fallback packs the same rows
in its planned workspace. At sequence length one the layouts coincide
and the projection reads the original storage directly.

A private reshape back to `[B,S,H,D]`, multiply by a Float32 gate
`[B,S,H,1]` in either operand order and flatten can also fold into this
write. Only the head dimension D broadcasts. The gate producer remains
in the graph. Each head is scaled as it enters the surface, so this
arithmetic write does not count as a staging copy. The host path still
applies the gate for a single token even when no permutation is needed.
Exposed intermediates and gates broadcast across heads keep the original
operations.

### Shared-input linear projections

The same `--ane-linear` option covers Float32
`BlockQuantizedMultiMatMul` nodes with immutable weight banks. One
activation surface feeds all projections in a single ANE request.
Each result has its own surface shared across tile sizes. The host
publishes valid rows in graph order, adding any declared F32 vector
bias during the write. A missing bias leaves the following weight in
its original slot. Explicit integer activation modes stay on the host.

Each tile uses the synchronous executable request cache keyed by the bound
IOSurface IDs. The program bank stays locked until all valid outputs have
been published. Only outputs copied without arithmetic contribute to
`ane_staged_bytes`. A group with a mixture of plain and biased outputs
counts only the plain widths.

When a normalized projection feeds a private head split and transpose,
the provider can publish the bank directly in `[B,H,S,D]` order. A
matching standard `RotaryEmbedding` can run on this four-dimensional
view with the same position and cache inputs. For explicit full-width
split-half or interleaved rotation with a head dimension divisible by
eight and shared per-token F32 cosine and sine tensors, publication
applies the bias and rotation while reading the IOSurface. This avoids
a separate read and rewrite of the projected heads. Indexed and partial
rotation stay in the host graph. Banks qualify independently.
An exposed intermediate, mismatched head count or bank wider than the
activation keeps its original layout. Host fallback reuses the finished
RMS activation workspace for one bank at a time. Single-token decode
requires no permutation and still applies any folded rotation.

Placement prices plain transfers beyond work already needed on the host.
A bias addition or a head permutation can consume a surface directly.
A plain head write still contributes to the physical staged byte count.
The host can already reuse the activation across banks. To estimate
`host_multi_gflops`, divide twice the product of rows, input width and
summed output widths by the host projection time, counting every group
in the trace. On M5 Ultra with eight Rayon workers, 379-token host
multi-projection time was 20.04 ms across 24 groups on the smaller
checkpoint and 63.99 ms across 28 on the larger one. These rates of
0.94 and 1.04 TFLOP/s motivate the experimental 1000 GFLOP/s setting.
Use local rates when configuring a different host.

Repeat the ABBA probe above with `--ane-linear` on both builds.
The baseline covers standalone projections and SwiGLU. Program counts
include all three types of region in the new build.

| Parameters | Tokens | Programs before → after | Previous (ms) | New (ms) |
| --- | ---: | ---: | ---: | ---: |
| 0.5B | 84 | 48 → 48 | 34.48 | 33.55 |
| 0.5B | 379 | 48 → 48 | 113.60 | 114.28 |
| 1.5B | 84 | 56 → 84 | 76.25 | 63.98 |
| 1.5B | 379 | 56 → 84 | 235.79 | 194.42 |

All 96 paired greedy predictions agreed. The smaller groups stayed on
the host. For the larger model each extra group used one F32 input
and three F32 output surfaces per tile. The 379-row prefill exposed
about 145 MiB more across the 28 layers, including outputs read directly
for bias addition. Extra compilation and residency also matter for cold
or memory-limited deployments.

### Linear output layout

A dense F32 output with a row width that misses the 64-byte surface
alignment can still fit a dense tile. The EP reshapes the MIL result
into aligned physical rows without changing its contiguous element
order. Publication uses the original logical dimensions, valid rows
and optional per-output bias. No extra host copy or padded weight bank
is needed. If the full tile cannot form aligned rows, the cost model
keeps the projection on the host. This check applies to each output
of a shared-input group independently.

### Direct normalization for shared inputs

With direct normalization enabled, the EP can fold a private final-axis
F32 RMSNormalization into a shared-input projection. It checks the
immutable scale, bank shapes and estimated savings for a full tile.
Specialization still checks the actual row count and residency budget.
The host RMS kernel writes directly into the locked input IOSurface.
Output publication and F32 bias handling stay unchanged. A host fallback
uses workspace for the normalized activation. Use `--ane-stage-input`
to compare against a separate normalization and input copy.

On the same M5 Ultra ABBA probe with 128-row tiles, the original
counter reported 1,486,815,232 bytes for 1.5B across warmups and measured
requests, down from 2,124,021,760 bytes. Both totals included surface
reads for bias addition. Each 379-token prefill avoided one input copy of
`379 × 28 × 1536 × 4` bytes across the layers. The 84- and 379-token
prefill medians changed from 64.17 to 63.98 ms and 190.18 to 194.16 ms
respectively. The input copy savings are independent of bias handling.
Latency varied with tile size and run order. The 0.5B groups remained
on the host. All 192 measured last-token logits vectors across both
models matched the previous build byte for byte.

### Optional blockwise constants

Add `--ane-blockwise` to the probe with `--ane-fp16` or
`--ane-prefill-fp16`, or to single-model serving with `--ane both` or
`--ane prefill`. The default still emits literal FP16 constants. Only
choose blockwise storage when the compilation cost is acceptable.

For each Q4_0 bank the provider separates the original scales and repacks
the two nibble planes into signed INT4 column order once during graph
construction. MIL `constexpr_blockwise_shift_scale` and a transposed RHS
matmul replace literal weights and linear. This avoids a dense FP16
weight buffer in the provider. It still allocates codes and scales and
the binding copies constants. Other formats keep the existing FP16 path.
Execution uses the same IOSurface views. All residency estimates stay at
the dense size because the compiler may expand the constants internally.
Neither INT4 arithmetic nor reduced physical device traffic is assumed.

On M5 Ultra with Qwen2.5-0.5B Q4_0, an initial blockwise run took 94.93 s
for the first forward including compilation. A repeat in a new process
took 0.59 s, consistent with a compiler cache hit. Literal FP16 took
0.95 s in a warmed comparison. Process peak RSS was 1.18 vs 1.61 GB.
No cache eviction was forced. The probe used `--ane-fp16 --ane-timing
--benchmark 1 3 12 --prompt-lens 84,182 --last-logits`, context 512,
eight Rayon threads and IDs 100, 200, 300. Median single-step rates were
83.1 and 82.2 tokens/s respectively. This small difference does not
establish a decode speedup. All 104 saved F32 logits vectors matched
byte for byte.

With the server binary, a separate first 0.5B HTTP request took 100.4 s
despite the earlier probe. Restarting the same server binary brought
the first request down to 0.98 s. Warm medians were 490 ms blockwise
and 489 ms literal across four requests after the first, each with 182
prompt tokens and 24 greedily generated tokens. All five texts matched across
encodings with 3000 calls per run. Warm the actual serving binary before
admitting traffic. A probe run alone does not guarantee a cache hit.

For 1.5B, limiting the budget to 90000000 bytes admitted one wide FFN
with split hidden channels. Both encodings executed 27 ANE calls and
matched on three HTTP responses with 182 input and eight generated tokens.
This checks partial placement only. The rest of that model ran on CPU.

### Measuring ANE dispatch and partial tiles

Add `--ane-timing` in benchmark mode to collect wall nanoseconds for input
staging, synchronous execution and output publication. Totals include
warmups and exclude compilation and bank lock acquisition. The two groups
classify the original activation as multi-row or single-row. A one-row
tail of a longer prompt belongs to prefill. Synchronous execution includes
driver overhead and waiting. Disable timing for normal serving.

Using the two Q4_0 checkpoints below on M5 Ultra, compare the previous
128-row plus decode program with the shared views. Run the probe above
with `--ane-fp16 --ane-timing`, no Drift projection, `RAYON_NUM_THREADS=8`
and the same context, last logits and IDs. Use `--benchmark 1 6 1
--prompt-lens 32,48,64,84,96,144,182` for 0.5B and `--benchmark 1 4 1
--prompt-lens 32,84,128,182` for 1.5B. The table lists warm medians
for two lengths and summed synchronous prefill execution over the sweep.

| Model | Procedures | 32 tokens ms | 84 tokens ms | ANE calls during prefill | ANE run ms |
|---|---|---:|---:|---:|---:|
| 0.5B | Fixed | 24.41 | 37.57 | 1512 | 676.8 |
| 0.5B | Shared views | 21.43 | 37.09 | 1512 | 582.5 |
| 1.5B | Fixed | 66.29 | 110.18 | 700 | 692.6 |
| 1.5B | Shared views | 61.86 | 106.79 | 700 | 656.3 |

All 138 saved F32 last-logit vectors matched byte for byte. Peak process
RSS was 1.91 vs 1.90 GB and 4.29 vs 4.27 GB in these paired runs.
RSS varies between launches. The hardware test checks the actual shared
addresses. Decode remained essentially unchanged. On 0.5B the 24 FFN
calls took 373.9 ms over 49 single-token steps, or 7.63 ms per token
before attention and sampling. This alone exceeds the 7.14 ms budget for
140 tokens/s. Prefer whole Drift for latency-sensitive single-stream
decode on this machine.

### Qwen2.5-0.5B-Instruct Q4_0 on M5 Ultra

The checkpoint was [Qwen's Q4_0 GGUF](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/blob/main/qwen2.5-0.5b-instruct-q4_0.gguf)
with SHA256 `7671c0c304e6ce5a7fc577bcb12aba01e2c155cc2efd29b2213c95b18edaf6ed`.
Release builds used `RAYON_NUM_THREADS=8`, F32 KV, a 512-token context,
one warmup and three measured runs. The probe's rates are experimental
estimates for this machine. The table uses median prefill time, 24 divided by
median total decode seconds, median summed forward time, and process peak RSS.
It excludes model opening, tokenization, sampling and writing logits.

| 256 prompt tokens, teacher forcing | Prefill ms | Decode tokens/s | 25 forwards ms | Peak RSS GB |
|---|---:|---:|---:|---:|
| Host reference | 593 | 49.8 | 1074 | 0.93 |
| ANE SwiGLU, host projection | 115 | 66.3 | 478 | 1.58 |
| ANE SwiGLU, Drift projection | 111 | 66.7 | 473 | 1.60 |
| ANE prefill only, Drift projection | 113 | 45.4 | 639 | 1.59 |

For both-phase execution replace `--ane-prefill-fp16` with `--ane-fp16`.
Each both-phase run compiled 24 shared programs. Across all four iterations
the 256-token workload executed 2496 ANE calls, including two tiles per
prefill block. All 25 predictions matched the host on this repeated input
and on a separate 84-token prompt with greedy feedback. A test of lengths
127, 128, 129, 255, 256, 257, 130 and 1 with two decode steps each gave a
minimum cosine similarity of 0.99987 and 24/24 matching argmax values for
ANE with Drift against the host. The tanh form of SiLU reduced average
relative L2 error against the host on these inputs from 3.34% to 0.73%
with ANE and host projection. Rounding can still affect other prompts.

First prefill took 1.11–2.72 s with the system compiler cache left intact
across both-phase runs. First decode took 16–18 ms. A traced Drift run
reported one mapped weight, zero weight upload, zero repack and 607744 direct
output bytes on each of 100 projections. ANE reads packed weights from the
retained mapping, converts to FP16 with tiled F32 scratch, and reuses its
IOSurfaces. These measurements predate the residual fusion below.

### Consuming SwiGLU results from unified memory

The mixed provider folds a single-consumer `Add(skip, BlockQuantizedSwiGLU(...))`
with a down projection and matching F32 shapes. The residual stays on CPU.
While the bank lock protects the synchronous output surface, the CPU reads
each valid tile from that surface and writes the sum to its final destination.
This avoids the intermediate output copy and a separate Add dispatch.
With input staging enabled, the host copies the input and reads the
output surface. The counter
`ane_staged_bytes` counts explicit activation copies and excludes padding,
direct arithmetic reads, final sum writes and internal driver traffic.

Graph outputs, multiple consumers, broadcasting and graphs with subgraphs
keep the separate operations. The replacement keeps the projection's node
ID for weight admission. An unfunded or below-crossover projection runs
on the supplied host provider and adds the residual to the completed
output. The cost estimate still charges both directions conservatively.

Compare commit `764519362` against `d724f00e8` with Qwen2.5-0.5B Q4_0, the same release
probe and `RAYON_NUM_THREADS=8`. Use `--ane-fp16 --ane-timing --benchmark
1 5 16 --prompt-len 182 --last-logits`, a 512-token context and IDs
100 200 300. Count the warmup when comparing staging and saved vectors.
All 24 FFNs fused. The two runs each executed 2592 ANE calls. Explicit
activation copies fell from 204,374,016 to 102,187,008 bytes. All 102
last-logit vectors matched byte for byte. Warm medians were 77.48 and
76.18 ms for prefill and 83.36 and 85.05 tokens/s for reciprocal median
decode step time. This small timing difference may reflect run variation.

For host fallback use `--ane-prefill-fp16 --benchmark 1 2 5 --prompt-lens
1,182` with the same context, IDs and last-logit setting. All 18 vectors
from the short case matched `--host-reference --prompt-len 1`. The long
case executed 144 ANE calls across the three prefills.

### Writing normalized inputs directly

When the activation is a private last-axis F32 RMSNormalization of the
same skip tensor, the mixed provider also folds that producer. It requires
an immutable rank-one F32 scale, matching static widths and F32 stash.
The existing host kernel writes directly to the locked ANE input surface.
The provider limits host normalization calls to whole rows covering up to
48 KiB of output, or one row if wider. This bounds scratch and avoids
repeated worker pool overhead on these tiles. The ANE procedure width and
number of dispatches are unchanged. The input timing now includes RMS
arithmetic. The CPU fallback borrows space for the normalized activation
and reuses the same executor scratch for both sequential kernels.

For an A/B comparison, set both `ONNX_GENAI_CPU_DECODE_THREADS` and
`RAYON_NUM_THREADS` to 20 and run the release probe four times using
`--ane-fp16 --benchmark 1 6 16 --prompt-len 182 --last-logits` with the
0.5B checkpoint, context and IDs above. Add `--ane-stage-input` on the
first and last launches. This disables direct normalization only. Compare
each saved F32 vector with the corresponding step from the first launch.

| Input path | Copied bytes per launch | Prefill ms | Decode tokens/s |
|---|---:|---:|---:|
| Staged | 119,218,176 | 87.59 | 82.24 |
| Direct | 0 | 87.57 | 82.35 |

Each launch ran 3024 FFN calls including warmup. All 119 vectors per
launch matched. Times use 12 warm runs per path and decode uses 16
divided by median summed step seconds. An earlier full-tile direct write
measured 89.25 ms against 87.29 ms staged. With smaller strips the timing
difference is negligible. Zero explicit activation copies at these
boundaries still entails reading and writing shared memory. The placement
estimate retains the conservative staging charge.

With the 1.5B Q4_0 model, use the same worker settings and compare
`--benchmark 1 3 6 --prompt-len 129` with and without `--ane-stage-input`.
All 28 regions including their one-row tails used the direct path.
The two runs matched on all 28 saved vectors. Staged bytes fell from
92,897,280 to zero across 896 calls. Warm median prefill was 206.45 vs
206.07 ms. Reciprocal median decode step rates were 28.02 vs 27.97
tokens/s. Prefer whole Drift for standalone decode on this machine.

### Reusing one session across request lengths

```sh
RAYON_NUM_THREADS=8 target/release/examples/native_checkpoint_probe \
  --ane-fp16 --benchmark 0 2 4 --prompt-lens 64,84,256,257,64 --last-logits \
  "$MODEL" /tmp/lengths 8589934592 512 100 200 300
cargo test --release --locked -p nxrt-ep-ane --lib -- \
  prefill::tests::shared_swiglu_handles_partial_tiles_and_decode --exact --ignored
```

Each length resets the KV state and uses a separate output prefix. On the
same machine this sweep reduced ANE compilations from 144 to 24 and peak RSS
from 4.62 to 1.98 GB compared with exact-shape compilation. The first forward
after returning to length 64 took 39 ms, down from 931 ms. The dedicated
hardware test checks nonzero offsets, guard values, uneven final tiles and
single-token reuse against a scalar reference.

## Shared ANE weight budget for several models

The native checkpoint probe can load independent models into separate sessions
and run concurrent greedy generation. Each session retains its own KV state and
mapped weights. Workers exchange control events and token IDs with the coordinator.
The shared budget covers resident ANE FP16 weights. It excludes KV, mapped files,
compilation scratch, host allocations, Drift resources and IOSurfaces.
Set host allowances independently and leave room for those costs.

The ANE provider estimates positive time savings for eligible SwiGLU regions
in the compiled graph using the actual prompt length and a one-row decode.
The scheduler multiplies the two estimates by expected traffic over a common
horizon, subtracts setup time once per region, and ranks by savings per byte.
By default it compares the resulting packing with the best single region.
An optional positive `ane_max_regions` also limits resident regions across
models when compilation resources are scarce. With a binding count limit the
scheduler also tries ranking by total savings and by savings relative to the
larger share of the two budgets. These estimates assume additive gains and
exclude contention. Admission is frozen
before specialization and validated against the observed weight bindings.
Unused regions stay on the host. The caller selects Drift candidates explicitly.

Save the following as `serving.json` with local checkpoint paths. Only use
trusted configurations because `drift_projection` loads a native plugin.
Use `null` to leave that projection on the host.

```json
{
  "ane_weight_bytes": 3221225472,
  "setup_us_per_region": 40000,
  "runs": 3,
  "models": [
    {
      "path": "/path/to/qwen.gguf",
      "host_bytes": 17179869184,
      "context": 512,
      "prompt": "<|im_start|>user\nA small research team has three laptops and one server. They need to run a language model locally without uploading private documents. The laptops have limited memory and slow processors. The server has more memory and can run two requests at a time. Explain how the team should distribute the work, what to cache, and how to measure whether the system is fast enough. Give three short recommendations.<|im_end|>\n<|im_start|>assistant\n",
      "decode_steps": 12,
      "expected_requests": 100,
      "ane_decode": true,
      "drift_projection": null
    },
    {
      "path": "/path/to/qwen15.gguf",
      "host_bytes": 17179869184,
      "context": 512,
      "prompt": "<|im_start|>user\nA small research team has three laptops and one server. They need to run a language model locally without uploading private documents. The laptops have limited memory and slow processors. The server has more memory and can run two requests at a time. Explain how the team should distribute the work, what to cache, and how to measure whether the system is fast enough. Give three short recommendations.<|im_end|>\n<|im_start|>assistant\n",
      "decode_steps": 12,
      "expected_requests": 100,
      "ane_decode": true,
      "drift_projection": "target/release/libnxrt_ep_drift_plugin.dylib"
    }
  ]
}
```

```sh
# Set NXRT_ML_DRIFT_BACKEND_LIBRARY to the Metal backend before running.
RAYON_NUM_THREADS=8 target/release/examples/native_checkpoint_probe --serve-plan serving.json
```

Each round contains one request per model. `expected_requests` weights the
planning horizon only. Calibration rotates the order of serial execution,
simultaneous starts, and staggered starts that overlap one model's decode
with the next model's prefill. The probe selects the lowest median batch
completion time and runs a fresh validation round. Every request checks its
greedy output against the baseline serial warmup and verifies KV length.
The default plan keeps each request on one worker. See the optional
phase split below for transferring a fixed prefix to a second executor.

### Wider projections and two-model measurements

The second checkpoint was Qwen2.5-1.5B-Instruct Q4_0, SHA256
`dcd819ff094852c38faba6873d8ff0c9d51eadb2844539e52042ae5d647bbfdb`.
Its 8960-channel SwiGLU projection exceeded a compiler stride constraint.
The EP now partitions wide contractions on quantization block boundaries and
sums partial down projections inside the ANE graph. This keeps the expanded
activation off the host. With a 128-token prompt and eight decode steps, two
warm runs measured 150–164 ms for prefill using ANE plus Drift versus
1086–1091 ms on the host. All 18 greedy choices matched.

The table reports median wall time in milliseconds for one pair of requests
across three calibration rounds. Both prompts had 84 tokens and each worker
ran 12 decode steps. The validation column is one separate execution of the
selected schedule. Only the larger model used Drift in the marked rows.

| Weight limit | Expected requests (small / large) | Drift | ANE regions (small / large) | Serial | Concurrent | Staggered | Validation |
|---|---|---|---|---:|---:|---:|---:|
| 0 | 100 / 100 | off | 0 / 0 | 2036 | 1929 | 2029 | 1850 |
| 1 GiB | 150 / 40 | on | 24 / 5 | 1547 | 1362 | 1387 | 1339 |
| 1 GiB | 40 / 150 | on | 0 / 13 | 1549 | 1249 | 1352 | 1357 |
| 3 GiB | 100 / 100 | off | 24 / 28 | 745 | 560 | 593 | 555 |
| 3 GiB | 100 / 100 | on | 24 / 28 | 715 | 498 | 532 | 524 |

All five configurations selected concurrent starts. The measured program
counts matched the selections. Both models produced the same 13 greedy IDs
as their respective host references in each validation round. This is one
machine and workload. Compare per-request queue, prefill and decode times
when optimizing first-token latency instead of pair completion time.

## Native decoder and HTTP serving

Build on Apple silicon with the opt-in `ane` feature. The server and
`nxrt generate` accept the same placement flags. Start with the Q4_0 file
and Drift libraries described above. Only load a trusted plugin.

```sh
cargo build --locked --release -p nxrt-cli --bin nxrt --no-default-features --features ane
export NXRT_ML_DRIFT_BACKEND_LIBRARY="$PWD/target/ane-eval/libnxrt_drift_metal.dylib"
export RAYON_NUM_THREADS=8 RUST_LOG=nxrt_engine=info,nxrt_server=info
target/release/nxrt serve target/ane-eval/qwen.gguf \
  --addr 127.0.0.1:8080 --device cpu --cpu-cores 8 --parallel 2 \
  --host-ram-limit 8GiB --ctx-size 512 --ane both \
  --drift-projection "$PWD/target/release/libnxrt_ep_drift_plugin.dylib"
```

`--device cpu` keeps the dynamic graph, KV and allocator under Native CPU
ownership. `--ane both` permits FP16 SwiGLU for prefill and decode.
`--ane prefill` excludes single-row calls. Omit `--drift-projection` to keep
the packed output projection on CPU. Remove both flags for the CPU reference.
Native state files and mutable parameter overlays are excluded.

With `--drift-projection`, add `--calibrate-projection` to alternate between
Drift and streamed CPU for the first 12 eligible single-row calls per
projection. Each row runs once. Discard one cold call per provider, then
select Drift if its median over five samples beats CPU by more than 5%.
This comparison only covers the projection within the mixed graph.

For latency-sensitive requests with a free GPU, compare the entire decoder
on Drift. Use the same environment and a trusted plugin built as above.

```sh
target/release/nxrt serve target/ane-eval/qwen.gguf \
  --addr 127.0.0.1:8080 --cpu-cores 8 --parallel 1 \
  --host-ram-limit 8GiB --ctx-size 512 --fixed-attention \
  --drift-metal "$PWD/target/release/libnxrt_ep_drift_plugin.dylib"
```

This profile requires one unpadded sequence with contiguous absolute
positions, full causal attention, default scale and equal K/V head widths.
Fixed-capacity state keeps the decode graph stable. Size the context for
the workload because state replacement and attention can touch unused slots.
The dynamic graph remains the default.

The engine ranks regions in the optimized graph by estimated warm savings
with `--ane-prompt-rows` (128) and `--ane-decode-steps` (32). The loader
reserves selected FP16 bytes against shared Host capacity once per model,
up to `--ane-weight-bytes` (2147483648). If no profitable bank fits,
loading fails with guidance. Allow extra headroom for compiler scratch,
driver allocations and IOSurfaces. Actual dispatch checks each input shape.

Independent workers share the primary model's program pool and reservation.
The first binding of a different address verifies the original packed bytes
before reuse. Each unpaired worker binds its own IOSurface views once
per bank. Each worker reuses the largest allocation so far for each
input or output port across projection shapes. When a port grows, earlier
bindings retain their original storage. The worker holds the surface
lock from input preparation through publication. Different workers can
prepare independent requests even when they use the same compiled
procedure. A single bank used by multiple workers can therefore allocate
more surface memory than a serialized binding.
Each worker owns its own KV and Drift bindings. Shutdown logs report
per-worker compilations, calls, surface allocation and reuse, and
logical activation bytes staged. Unfused boundaries copy valid F32 rows.

### Local HTTP measurements

M5 Ultra, Qwen2.5-0.5B-Instruct Q4_0, settings above. Send non-streaming
`POST /v1/completions` with model `qwen.gguf`, temperature 0 and max_tokens
24. Use these prompts in order, five for single requests and ten for pairs.

```python
prompts = [
    c + " " + "Describe the world in a few simple words. " * 18
    + "Count from 1 to 50, separated by commas. 1, 2,"
    for c in "ABCDEFGHIJ"
]
```

Each request processed 182 prompt tokens with zero cached tokens and
returned 24 generated tokens. Report the median of four rounds after
one warmup. End-to-end time includes the local HTTP round trip.

| One worker, one request | First request ms | Warm prefill ms | Warm decode tokens/s | Warm end-to-end ms |
|---|---:|---:|---:|---:|
| CPU | 2757 | 1407 | 18.9 | 2634 |
| ANE both phases, CPU projection | 1509 | 159 | 65.7 | 524 |
| ANE both phases, Drift projection | 1520 | 168 | 56.2 | 605 |
| ANE prefill, Drift projection | 3759 | 170 | 18.9 | 1403 |
| Drift Metal whole graph, fixed KV | 456 | 57 | 264.1 | 148 |

All five configurations returned identical completion text and finish reasons
for each prompt. The first request includes lazy compilation after server
startup. Compiler caches were left intact. Among the mixed paths, CPU projection won this
isolated test. The fastest configuration used Drift alone.

With ANE both phases and Drift projection, submit two simultaneous requests
per round. The median time to finish both fell from 1083 ms with one worker
to 649 ms with two. All ten responses matched between runs. Two workers
completed 3000 ANE calls and 120 Drift calls each. They compiled 24 programs
in total, retaining one 627572736-byte FP16 weight payload. The ANE path
staged 176332800 logical activation bytes per worker across five requests.

In a separate `generate` run, `--ane both --ane-weight-bytes 104857600`
admitted and compiled four regions (104595456 bytes). A one-byte cap
rejected placement at load. For a multi-model catalog, use the validated
placement export below to configure each model independently.

### Single-sequence bandwidth estimate

For this 0.5B checkpoint at 182 past tokens, count one read of active
weights including a single 504-byte embedding row, the 144643072-byte Q8_0
output matrix and 4472832 bytes of live F32 KV (24 layers × 2 arrays ×
2 heads × 64 elements × 4 bytes × 182). These and the other non-FFN
weights total 174175224 bytes including normalization. The three FFN
projections per layer add 176504832 bytes in Q4_0 or 627572736 bytes as
FP16 ANE weights.

At [Apple's M5 Ultra bandwidth](https://www.apple.com/mac-studio/specs/)
of 1.2 TB/s, dividing by 350680056 or 801747960 bytes gives ideal streaming
rates of 3422 or 1497 tokens/s respectively. This assumes no cache hits,
no extra reads or writes and no compute, dispatch or synchronization cost.
The shared peak does not specify ANE bandwidth. The measured 264.1 tokens/s
corresponds to 92.6 GB/s of useful data under this accounting. A decode
trace showed mapped weights, zero host weight upload bytes and no input or
output blits. Fixed KV replacement, scalar repacking and a hidden-state
download still incur traffic.

At 140 tokens/s the entire step must fit in 7.14 ms. In a separate
synchronized mixed run the 24 sequential ANE FFN calls alone took around
9 ms per step. Instrumentation adds overhead. Compare placements with
profiling disabled. On the same fixed Drift graph, a 32-lane projection
kernel reading the original 18-byte Q4_0 blocks improved warm forward
decode from about 135 to 266 tokens/s and prefill from 304 to 56 ms.

### Search across whole-graph and mixed sessions

Add this top-level field to the two-model serving JSON above to include
strict mapped Metal sessions in the search. Use a trusted library.

```json
{
  "drift_search": {
    "library": "target/release/libnxrt_ep_drift_plugin.dylib",
    "eligible": [0, 1],
    "max_sessions": 2,
    "max_candidates": 4
  }
}
```

Each subset of eligible model indices up to `max_sessions` runs as a
separate experiment. The limit counts primary Metal decoders, including
phase splits and pipelines.
Other workers keep their original mixed policy including any configured
projection plugin. The probe reallocates the FP16 budget among these
remaining workers. By default the empty subset is the reference and counts toward
`max_candidates`. Oversized searches fail before loading weights. Only
include models that support fixed attention. Any failure to compile or
match the reference greedy tokens aborts calibration.

By default the probe ranks warm median pair completion times, then reopens the
winning placement for another warmup and validation. Setup and warmup
are excluded. No two candidate fleets remain resident together.

M5 Ultra, same 84-token prompts and 12 decode steps as above, 3 GiB ANE
weight limit, 100 expected requests per model and three rounds per schedule.
Only the 1.5B mixed path used Drift projection.

| Whole-graph Drift | ANE regions (small / large) | Serial ms | Concurrent ms | Staggered ms |
|---|---|---:|---:|---:|
| Neither | 24 / 28 | 657 | 491 | 521 |
| 0.5B | 0 / 28 | 624 | 482 | 532 |
| 1.5B | 24 / 0 | 339 | 201 | 202 |
| Both | 0 / 0 | 189 | 130 | 146 |

Both models on Drift validated in 133 ms. A separate run with
`max_sessions` set to 1 and `max_candidates` to 3 picked the 1.5B model
for Drift, with the 0.5B model on ANE and CPU. Staggered execution took
196 ms in validation. Concurrent and staggered calibration medians for
this mixed pair differed by about 1 ms. Recalibrate for the deployment
load before choosing a schedule.

### Search layer boundaries across models

Each model can offer interior layer boundaries in `pipeline_cuts`. For
example, adapt the two-model configuration above before writing it to disk.

```python
for model, cut in zip(plan["models"], [3, 1], strict=True):
    model.update(pipeline_cuts=[cut], ane_decode=True, ane_direct_input=True,
                 decode_steps=12, drift_projection=None)
plan["drift_search"].update(whole_reference=True, max_sessions=2,
                            require_drift_decode=True, max_candidates=4)
```

This compares both whole models, each prefix with its peer on whole Drift,
and both prefixes together. Set `require_drift_decode` to false and raise
`max_candidates` to nine to include Host routes. Setting `include_split`
adds a separate Host prefill option per model. With both switches enabled
the example has nine combinations. Guarded requests keep whole Drift peers.

To keep single-token decode on whole Drift, supply `prefill_cuts` on a
model. Each entry adds a distinct route for multi-row prompts only.
For example, add `prefill_cuts=[3]` on the small model and
`prefill_cuts=[1]` on the large one alongside the same `pipeline_cuts`
above. With `require_drift_decode=True`, `include_split=False` and
`max_candidates=9` this compares three choices per model.

A prefill cut sends the initial multi-row input through the Host prefix
and Drift suffix. The next single row uses the original whole decoder,
which appends to the same fixed KV allocations. No session transfer or
KV reconstruction is needed. This is a row-count policy. Single-token
prompts use whole Drift too. Only multi-row work earns ANE savings in
the residency calculation. The exported pipeline has `"scope":"prefill"`
and cannot use decode pairing. Calibrate with at least two prompt tokens.

Cuts require distinct positive boundaries within each phase, positive decode steps and
`whole_reference` with all models eligible. Each trial uses one owner per
model. The Host prefix runs attention and eligible ANE projections, with a
Drift suffix and shared fixed KV storage. The planner prices regions from
each optimized prefix under the same `ane_weight_bytes` cap as other Host
regions. A prefix left with no funded region rejects that candidate. The
probe also checks every greedy token against whole Drift, verifies that
every forward used both stages and checks for actual ANE calls. A winning
pipeline exports its cut, funded regions and one worker for `--apple-plan`.
Use `--pipeline-plan` for the separate two-replica throughput experiment.

After latency and token checks, `drift_search.min_pipeline_gain_percent`
defaults to 3. A pipeline must beat the best feasible placement without
layer cuts by more than this percentage on the workload score including
any amortized setup charge. The margin does not apply between cuts or
when every alternative without cuts failed a gate.

On M5 Ultra, Qwen2.5 Q4_0 0.5B and 1.5B with 84 and 78 prompt tokens,
12 decode steps each, 8 CPU threads, concurrent arrivals and a shared
161,021,952-byte FP16 budget gave these warm medians over three rounds.

| Small / large | Pair completion (ms) |
|---|---:|
| Drift / Drift | 116.85 |
| Cut 3 / Drift | 118.41 |
| Drift / cut 1 | 132.81 |
| Cut 3 / cut 1 | 139.62 |

At 82,575,360 bytes the joint cut lost funding. In a seven-round trial
the small cut alone scored 116.97 ms against 117.25 ms for both on Drift.
Before adding the margin, we deployed those two plans in ABBA order with
25 simultaneous request pairs per process, dropping five warmups each.
Both delivered about 216 output tokens/s including prefill. The small
model's HTTP decode rate fell from 202–204 to 159–160 tokens/s with the
cut. All text matched. Each cut process reported 327 split forwards,
zero whole fallbacks and zero ANE input staging bytes. Input staging
counters exclude KV updates and other traffic. This near tie motivated
the margin. Recheck on the target workload and hardware.

### Serve the measured multi-model placement

Build the CLI and the probe with `--features ane` on Apple silicon. Use the
same trusted plugin for search, optional packed projections and serving.
Use the two-model `serving.json` example above. Set a unique HTTP model ID
on **every** entry to request deployment output. This defaults to scoring
simultaneous arrivals. HTTP requests run independently, so the server
cannot enforce the probe's serial or staggered start order.

```sh
cargo build --release --locked -p nxrt-bench --no-default-features \
  --features ane --example native_checkpoint_probe
python3 - <<'PY'
import json
with open("serving.json") as source:
    plan = json.load(source)
for model, name in zip(plan["models"], ["small", "large"], strict=True):
    model["id"] = name
plan["drift_search"] = dict(
    library="target/release/libnxrt_ep_drift_plugin.dylib",
    eligible=[0, 1], max_sessions=1, max_candidates=3)
with open("search.json", "w") as dest:
    json.dump(plan, dest)
with open("catalog.json", "w") as dest:
    json.dump(dict(models=[dict(id=m["id"], path=m["path"])
                           for m in plan["models"]]), dest)
PY
export RAYON_NUM_THREADS=8 ONNX_GENAI_PREFILL_LADDER=0
# Use the same NXRT_ML_DRIFT_BACKEND_LIBRARY as for the single-model test.
target/release/examples/native_checkpoint_probe --serve-plan search.json \
  > measurements.jsonl && tail -1 measurements.jsonl > placement.json
```

After a successful run the final line is the validated plan. The server
reads its trusted library path only from the command line. Start it with

```sh
RUST_LOG=nxrt_engine=info,nxrt_server=info target/release/nxrt serve \
  --models-config catalog.json --apple-plan placement.json \
  --drift-metal "$PWD/target/release/libnxrt_ep_drift_plugin.dylib" \
  --addr 127.0.0.1:8080 --cpu-cores 8 --parallel 1 --host-ram-limit 16GiB
```

Requests select `small` or `large` in the usual `model` field. The plan
sets context and attention per model. Do not pass global attention or
ANE overrides. Use a local catalog without package variants or managed
downloads. Set `eager` to false for lazy loading. Each load checks the
canonical path and the import digest covering the graph, original sources,
tokenizer and metadata. Restore the calibrated inputs or regenerate the
plan after changing them. The plan does not authenticate a plugin binary.

The search assigns whole Drift, mixed Host execution or split prefill
when `include_split` is enabled. On mixed routes, each worker reuses the
selected optimized node IDs and checks FP16 sizes before admission.
Unselected offers remain on the fallback even when another model is idle.
The shared ANE weight budget counts immutable FP16 regions. It excludes
KV, executable storage and scratch. Size the server Host allowance for
the concurrent set. Resident assignments stay fixed until restart.
Adaptive plans can change the prefill route per fresh request.

### Long prompts arriving during generation

When requests arrive independently, simultaneous starts and arrivals
during generation can favor different placements. To replay the latter,
start with the two-model search above and set the following before writing
the JSON. Keep `ONNX_GENAI_PREFILL_LADDER=0` in both the probe and server.

```python
small, large = plan["models"]
plan["runs"] = 5
small["prompt"] = "A " + small["prompt"].replace(
    "A small research", "Consider this recurring workload. "
    + "One laptop is busy while another is idle. " * 32 + "A small research")
small["decode_steps"] = 4
large["decode_steps"] = 95
plan["drift_search"].update(max_sessions=2, max_candidates=4,
                            arrival_after_prefill=1, whole_reference=True)
large["max_decode_gap_ms"] = 10
# For the latency-sensitive short answer, replace the last line with
# small["max_first_token_ms"] = 120
```

`arrival_after_prefill` names the zero-based leading model. It must have
at least one decode step. The other clients arrive together when its
first prediction and any handoff are complete. They do not wait for
decode to finish. Their latency clocks start at release. This simulates
external arrivals and installs no scheduling barrier in the HTTP server.

`max_first_token_ms` and `max_decode_gap_ms` limit warm medians over `runs`.
First-token time includes queueing, prefill and handoff. For decode, each
request contributes its longest interval between consecutive predictions.
Set `small["max_observed_first_token_ms"] = 180` to reject a route if
even one measured first token takes longer than 180 ms in any tested
arrival schedule. Use `large["max_observed_decode_gap_ms"] = 10` for the
same check on decode intervals. Each peak limit can stand alone or
accompany a tighter median limit. Both gap limits require positive
`decode_steps`. The `latency_check` records include medians and observed
peaks. Leave room for HTTP overhead when choosing an engine budget.
The maximum over a few warm rounds cannot guarantee future client latency.

To account for interactive latency below the hard limit, add a soft target
to any model in the probe input. For example, give the short request a
120 ms first-token target and charge one extra millisecond per millisecond
over it. A separate target on the long request can charge half a millisecond
per millisecond beyond its target for the worst decode gap.

```python
small["first_token_cost"] = {"target_ms": 120, "weight_percent": 100}
large["decode_gap_cost"] = {"target_ms": 8, "weight_percent": 50}
```

Each target uses nonnegative integer milliseconds and a positive integer
weight in percent. A zero target charges the entire observed latency.
Each round costs its elapsed time plus the sum of the weighted excesses.
The probe takes the median of these paired observations per schedule
before applying arrival and prompt weights. Omitted targets add no charge.
The `round_cost` trace separates `median_wall_ms` from `median_cost_ms`.
Calibration and paired guard replay use the same formula. A soft target
never overrides a failed latency gate. The exported plan contains the
chosen routes, so changing objectives requires a fresh calibration.

For a sustained decode target, use tokens per second. The measurement
starts when the first prediction is ready after handoff and ends at
the last prediction. A request with `decode_steps=N` has N gaps.
Queue time, prefill and handoff remain in the first-token and completion
metrics. The worst gap is still measured independently.

```python
large.update(min_decode_tps=215, min_observed_decode_tps=200,
             decode_rate_cost={"target_tps": 225, "weight_percent": 100})
```

These optional settings require positive integer rates and at least one
decode step. Each schedule must meet `min_decode_tps` at its median
decode duration and `min_observed_decode_tps` at its longest duration.
The trace reports `decode_tps_at_median` and `observed_min_decode_tps`.
For 48 steps at 225 tokens/s, the soft budget is 213.33 ms. At weight
100 a 220 ms decode adds 6.67 ms to that round. This penalty enters
measured placement scores and replay. It does not raise the estimated
benefit of moving prefill alone. Throughput can change when live traffic
differs from the calibration workload.

To account for when each request finishes, set `completion_cost` on the
models whose responses matter. The clock starts at that request's own
arrival and includes queueing, prefill, handoff and all decode steps.
It excludes HTTP overhead and time waiting for peers after the last
prediction. A short request can finish much earlier even when the batch
wall time barely changes.

```python
for model in plan["models"]:
    model["completion_cost"] = {"target_ms": 0, "weight_percent": 100}
small.update(max_completion_ms=180, max_observed_completion_ms=220)
```

These weights price one round as batch wall time plus the sum of individual
completion times when no other costs are set. The two optional limits apply
to the median and slowest observed completion for that model. They also
work for a single prediction with `decode_steps=0`. Inspect
`median_completion_ms` and `observed_completion_ms` in each `latency_check`.
Choose limits from local service requirements.

The probe checks hard limits before ranking by round cost and optional
setup cost, then again over `runs` rounds with fresh sessions. By default
it reopens only the winner. Set `plan["drift_search"]["max_validation_candidates"] = 3`
to try up to three distinct placements in cost order if validation misses
a latency limit or a weighted guard loses its measured advantage.
Only placements that cleared calibration and the original
pipeline margin qualify. A rejection logs `validation_rank` and
`rejected_placement`. A confirmed ANE program capacity denial also
allows the next ranked candidate within this limit. Other execution errors
and prediction mismatches during validation stop the search. No plan is
emitted if none passes.

`whole_reference` requires all models to be eligible for simultaneous
whole Drift sessions within the search limits. It runs that candidate
first, even if it later fails the latency filter. Other candidates
whose greedy predictions differ are excluded with the model and first
divergent step. During calibration, a confirmed program capacity denial
excludes the alternative with `rejected: ane_program_capacity` and the
original failure in `reason`. Single-owner trials can use an already
reserved `split_retries` slot. Failures of the reference, other execution
errors and mismatches at final validation stop the probe. Without this
option, the first candidate remains the reference and calibration stops on
any mismatch or program denial.

On M5 Ultra the 1.5B model led with 84 prompt tokens and 96 predictions.
The 0.5B model had 379 prompt tokens and five predictions. Both candidates
that ran 1.5B with mixed weights diverged at zero-based step 34. With a
10 ms gap budget on 1.5B, the selected plan put all 24 small FFNs on ANE
and kept 1.5B on Drift. Its validation median worst gap was 8.02 ms.
With a 120 ms first-token budget on 0.5B instead, both models went to
Drift and the small model validated at 70.31 ms.

Replay each exported plan with two SSE clients and one worker per model.
Start the small request on receipt of the first nonempty large text
chunk, then repeat with simultaneous starts. For each pattern, run ten
pairs, changing the initial A in the small prompt through J. Check
`prompt_n` on every response. Repeating an identical prompt in a pilot
reused all but one row on the dynamic Host path while the fixed graph
replayed the full prompt. Every measured pair processed 379 and 84 rows.

| Arrival | Small model | Pair ms | Small first text ms | Large worst text gap ms | Large decode tokens/s |
|---|---|---:|---:|---:|---:|
| During decode | Drift | 591.99 | 70.03 | 15.23 | 175.56 |
| During decode | ANE and CPU | 564.38 | 327.45 | 6.59 | 187.85 |
| Simultaneous | Drift | 609.83 | 112.53 | 11.86 | 184.03 |
| Simultaneous | ANE and CPU | 565.06 | 330.59 | 6.24 | 187.69 |

Values are medians over the last eight pairs per pattern. The gap is the
largest interval between **nonempty SSE text chunks** in each large
response. First text is relative to the small request's own start.
All 80 texts matched the corresponding all-Drift controls. The mixed
server recorded 3360 ANE calls. Its first-text time exceeded the probe's
165.50 ms engine median considerably. Validate tight limits with the
actual HTTP worker configuration. These observations apply to this load
and do not imply the mixed route wins on symmetric prompts.

### Offload part of a long prefill during a peer decode

Use the preceding 379 and 84 token inputs with four and 95 decode
steps respectively. Keep both models eager. For this sweep remove the
gap limit and allow the smaller model to spend more time on prefill.

```python
plan.update(cpu_cores=8, runs=3, setup_us_per_region=0, ane_weight_bytes=627572736)
small.update(ane_direct_input=True, prefill_cuts=[1, 3, 6, 12, 20])
large.pop("max_decode_gap_ms", None)
plan["drift_search"].update(require_drift_decode=True, max_candidates=6)
```

On M5 Ultra, calibration chose cut 20 at 555.41 ms per pair over whole
Drift at 581.43 ms. Reopening the winner gave 559.61 ms. Repeat with
`small["max_first_token_ms"] = 100` and `prefill_cuts=[6, 12, 20]`.
Cuts 12 and 20 missed that limit and cut 6 saved less than 3%, so the
planner retained whole Drift.

For HTTP replay, use eight CPU threads and one worker per model. Start
the small request when the first nonempty text arrives from the large
request. Stream 96 and five greedy output tokens respectively from the
large and small models. Compare whole Drift and the exported cut in
ABBA order, 12 pairs per server, discarding two warmups. Medians across
the remaining 20 pairs per plan include client time for both requests.

| Plan | Pair ms | Output tokens/s | Large decode tokens/s | Small first text ms |
|---|---:|---:|---:|---:|
| Both whole | 586.32 | 172.26 | 177.33 | 70.07 |
| Small prefill cut 20 | 563.50 | 179.24 | 185.66 | 162.15 |

All 48 pairs matched in text. Each cut process logged 12 split and 50
whole forwards including startup, zero ineligible calls and 720 ANE
dispatches with zero input staging bytes. This tradeoff depends on the
arrival order and prompt length. Simultaneous short prompts with 84 and
78 tokens and 12 decode steps did not clear the 3% gain threshold.

### Use a layer cut only during peer decode

Combine `decode_guard` with `prefill_cuts` on the guarded model. The
probe compares whole Drift, full Host prefill under load, a fixed cut
and a guarded cut. Each additional cut also consumes one candidate per
guard wait setting. The winning plan can encode a `cut` under
`decode_guard`. Peers keep their whole Drift decoders.

Starting from the long prompt configuration above, use the following
settings for a traffic mix dominated by overlapping requests.

```python
plan.update(ane_weight_bytes=522977280, runs=3)
small.update(prefill_cuts=[20], max_first_token_ms=200)
search = plan["drift_search"]
search.pop("arrival_after_prefill", None)
search.update(decode_guard=0, max_candidates=4, arrival_mix=[
    {"schedule": "Isolated", "weight": 1},
    {"schedule": {"DuringDecode": 1}, "weight": 9},
])
```

To search without specifying layer numbers, replace the explicit cuts
in this example and reserve bounded trials on the guarded route only.

```python
small.pop("prefill_cuts", None)
search.update(require_drift_decode=True, guard_cut_probes=4, max_candidates=6)
```

For each full guard variant, the probe traces dependencies from the
decoder's layer-indexed KV inputs through the optimized graph. The
deepest state input reaching a region estimates the earliest residual
cut that can include it. Node numbers need not follow layer order.
The `guard_cut_model` trace lists `offer_depths` in the order of the
full graph's offers. A null value means that state provenance was
incomplete. In that case the sampler estimates funded depth from the
fraction of profitable FP16 bytes funded and the residual count. A
region limit also bounds this fraction by slots per profitable region.

The sampler spends the funded bytes and available slots in depth order.
It uses the same expected traffic and setup cost as admission. Guard
probes can skip an unfunded projection and keep accumulating net savings
from independent regions. Ordinary split probes instead stop before a
partly funded layer. A boundary is useful when it adds
positive savings within that estimate. It includes the deepest useful
interior boundary, then spreads trials across the remaining cost gaps.
For example, if twenty equal-cost layers fit, four probes give cuts
5, 10, 15 and 20. If cuts 10 and 20 are already explicit, two additional
probes give 5 and 15. Explicit cuts are evaluated separately.

If whole Drift misses a hard limit for any weighted prompt, the probe
uses measured results to refine the guard cuts. This needs known
dependency depths and at least two cut probes. It starts at the deepest
funded boundary outside the explicit list and bisects the remaining
boundaries. A feasible placement favors a shallower cut on the next
trial. A miss favors a deeper cut. The widest deferred interval is
available when the preferred side is empty, since performance can vary
non-monotonically. Each width and wait variant has a separate history.
The trace reports the next suggestion after each measurement, within
the same `guard_cut_probes` limit. The final ranking still uses measured
workload cost across all feasible trials.

These estimates only propose trials. Each prefix gets its own optimized
graph, residency check and measured score under the same traffic mix.
A candidate must still pass the token, latency and gain checks. No extra
sessions are retained during serving.

The `suggested_cuts` field lists only additional trials. Reserve up to
`guard_cut_probes` additional candidates for each full guard variant,
including wait and tile alternatives, even if the graph yields fewer
cuts. Unfunded guards and graphs with no interior boundary yield none.

A guarded pipeline uses the same fixed KV as the whole decoder. Startup
warms the calibrated prefix once and clears its synthetic state. With
no wait configured, the split requires another active single-row forward,
a fresh prompt at the measured row count and a free Host slot. A request
arriving between peer forwards can therefore stay on Drift. As with
full Host guards, a configured peer wait also considers outstanding
requests. The guard never waits on decode tokens or other prompt lengths.

On M5 Ultra the search selected the guarded cut. For online validation,
start eager HTTP servers in guarded, whole, fixed-cut and guarded order.
Repeat the following cycle ten times on each server. Issue the 379-row
request alone, then during peer decode, then use the 84-row prompt on
both models during overlap. Use the same first-text release and 5/96
output limits as above. Drop two cycles per server for timing. These
are pooled medians, with the small model's first text measured from
its own request start. The overlap throughput includes both prompts.

| Route | Idle long first text ms | Busy long first text ms | Busy long output tokens/s | Busy short first text ms |
|---|---:|---:|---:|---:|
| Whole Drift | 65.01 | 69.75 | 171.19 | 18.48 |
| Fixed prefill cut 20 | 154.71 | 155.17 | 179.58 | 42.82 |
| Guarded prefill cut 20 | 65.25 | 164.13 | 179.04 | 18.43 |

All texts matched within each scenario. Each guarded process split all
ten overlapping long requests and none of the twenty other requests.
Including startup, each reported 11 split forwards, 142 whole forwards,
zero ineligible forwards, 660 ANE calls and zero input staging bytes.
The guarded cut retains the busy long prompt latency penalty. Set a
first-token limit reflecting the deployment before calibration.

### Validate more lengths on the selected guard

The optional model field `guard_prompts` supplies extra representative
inputs for the model named by `decode_guard`. Use the setup above and
add the following before saving the search JSON.

```python
unit = "One laptop is busy while another is idle. "
small["guard_prompts"] = [
    large["prompt"],
    small["prompt"].replace(unit * 32, unit * 24),
    small["prompt"].replace(unit * 32, unit * 38),
]
```

Both `prompt` and each entry in `guard_prompts` accept a string or an
object with `text` and optional positive integer millisecond limits. For
example, after constructing the list above, constrain the short request
separately from a longer one.

```python
small["prompt"] = {"text": small["prompt"], "max_first_token_ms": 55}
small["guard_prompts"][0] = {
    "text": small["guard_prompts"][0],
    "max_completion_ms": 500,
}
```

`max_first_token_ms` and `max_completion_ms` constrain medians.
`max_observed_first_token_ms` and `max_observed_completion_ms` constrain
the slowest sample. Each uses the tighter of the model and request
limits during calibration and replay. A peer keeps its base limits.
These checks select plans offline. They provide no runtime deadline.

By default the base prompt selects the placement and funds the regions.
If a guard wins, its already resident sessions compare whole and guarded
execution for each additional length. Peers keep their original prompts.
Each length needs a distinct token count greater than one and enough
space for decode. The probe checks greedy tokens against the primary,
warms the alternate and alternates measurement order for each arrival
schedule. It compares weighted warm medians without charging for the
same weights again. The guard has to satisfy every latency limit and
beat a feasible primary by more than `min_pipeline_gain_percent`.
A mismatch or insufficient gain leaves that length on whole Drift.
An omitted length has no latency guarantee.

The plan stores only accepted additional lengths in `extra_rows`.
Startup warms each admitted shape and resets synthetic KV. Lookup is
exact. Intermediate lengths, including those between two accepted
lengths, stay on the primary until measured.

To select the placement across all four inputs, set positive integer
weights in the order of `prompt` followed by each entry in `guard_prompts`.

```python
small["guard_prompt_weights"] = [1, 7, 1, 1]
```

This assigns 70% of requests to the first extra prompt. Every candidate
replays each input under the same arrival mix, so calibration time grows
with the number of prompts. The longest prompt determines which banks
can be bound. For each bank, the probe estimates prefill savings at
every length on the same optimized graph and takes the weighted mean.
A projection left on the host at a given length contributes zero there.
The shared residency budget counts the bank and its setup cost once.
Decode savings retain their original per-step estimate. This pricing
applies both to full prefill and to individual prefix cuts.

Set `prune_calibration=True` in the search to stop an individual
guard trial once a mandatory arrival has an irrecoverable latency or
decode-rate violation. A single peak miss suffices. Median limits need
more than half the configured rounds over budget. A majority of rounds
on all schedules can also establish that a length cannot beat its whole
reference by the requested margin. Remaining lengths still run, including
those needed for combination search. Whole references and independent
replay always complete their measurement rounds.

To search widths for a weighted guard, set `ane_tile_search_max` on
the guarded model to a multiple of 32 such as 480. Omit
`ane_tile_candidates` and `split_probes`. The EP proposes widths
at launch or padding changes across the prompt lengths, including exact
single-launch widths. Each width competes for the same fleet budget
using the configured request frequencies. The probe measures up to
`ane_tile_probes` additional widths (default one, minimum one) with
strictly higher estimated fleet savings. Each can propose its own cuts.
For one whole reference, one guard, one extra width and two cuts per
width, set `max_candidates` to at least seven. The baseline remains
eligible even if every proposed width fails on the device.

For two to four distinct lengths, a searched guard whose tile equals
the longest prompt can compile each length as its own procedure in
the same weight bank. With 433, 379, 307 and 84 rows, each prompt
takes one launch per funded projection without padding. Linear outputs
that cannot bind every width densely keep the ordinary tile schedule.
The exported `ane_prefill_widths` list preserves the calibrated bank,
including lengths later routed to Drift. Only approved guard lengths
can select the alternate route. Plans without this field retain the
ordinary schedule.

On reopening a guard, the longest approved prompt determines the
available banks. Lengths assigned to whole Drift still count toward
request volume and contribute zero ANE savings. If a cut loses funding,
the probe can try the next ranked plan within the validation limit.

Each length has its own whole Drift token reference and latency
measurements. A guard must dispatch ANE and clear the same gain
and latency checks for that length. Otherwise its score uses the whole
Drift cost there. If neither route meets the limits, the candidate fails.
The probe ranks placements by the weighted mean of those costs plus any
amortized setup charge counted once. A full guarded prefill must beat the
best feasible unguarded placement without cuts by the configured margin
across the mix. A pipeline cut must then clear the same margin against
the best remaining alternative without cuts. These checks keep a win on
one rare length from funding a second executor for the whole workload.

The probe reopens the winner and validates all inputs, including those
that stay on Drift. For a weighted guard it times each guarded input
again on both the primary and the selected route, reversing their order
each round under each arrival schedule. This adds one whole-model replay
per guarded input per schedule per round. Warmup dispatch alone cannot
qualify a length. The guard must still clear the gain threshold at that
length if the primary meets the latency limits. A losing length stays on
the measured primary. Replay can remove lengths but cannot add new ones.

The `guard_replay` report compares the weighted costs of the two routes
using their original amortized setup charges. Inputs left on Drift count
equally on both sides. When the whole route remains feasible, the full
mix must also clear the gain threshold. If neither path qualifies at a
length, a depth loses all its lengths, or the mix fails, the probe rejects
the placement and can try the next ranked candidate
within `max_validation_candidates`.

The longest approved guard length becomes
`prompt_rows` and the others become `extra_rows`. This lets a short base
prompt stay on Drift while longer requests use the alternate during
peer decode. Check first-token latency separately when setting limits.
Faster completion of the pair can come at the cost of slower prefill.

To test multiple prefix depths on the same worker, reserve one extra
search candidate beyond the individual cuts.

```python
search.update(combine_guard_cuts=True, guard_cut_probes=4, max_candidates=7)
```

This example assumes one whole reference, one full guard and four probes.
Each measured cut can own the programs for compatible shallower cuts.
For a given owner, the scheduler compares subsets of compatible alternatives
with a positive setup charge. Each length uses the cheapest eligible measured
route in that subset, including the owner and whole decoder. Ties prefer the
whole decoder and then measurement order. When enumeration would exceed
one million route/length comparisons, the scheduler uses a linear pass in
measurement order. That pass retains a route if it fills a missing case or
saves more weighted time than its setup. One combination competes for replay
alongside the single-depth candidates. Each participating depth must retain
a length after replay with all its peers resident.

A shallow cut measured alone can fund additional regions that the
deeper graph cannot afford. With `combine_guard_cuts` enabled and at
least one spare slot after reserving the combined candidate, the probe
can remeasure one shallow cut with just the corresponding banks of a
deeper owner. For example, increase `max_candidates` from seven to
eight in the example above to allow this measurement even if all four
cuts run. The probe matches offers in dependency order and requires
matching sizes. It uses standalone timings to prioritize a possible
improvement over the best measured placement or compatible combination.
Only fresh measurements with the restricted bank list enter the
combination score. The probe
logs that list as `prefix_banks` and still checks the actual programs
on replay. The original single-depth candidates remain available.

The `decode_guard.prefixes` array records each alternate cut, its exact
lengths and its funded regions. Regenerate older multi-depth plans with
`--serve-plan`. The primary cut serves the remaining approved lengths.
All cuts borrow the same fixed KV. Separate stage sessions and residual
buffers still need host memory. Each alternate reuses the leading
ANE programs of the owner, so its banks are charged once.
The probe orders funded nodes by graph dependencies because optimized
node IDs may differ across cuts. Binding checks the bank
contents, formats, dimensions and execution policy before sharing.

### Calibrating the CPU budget for a deployment

The native CPU budget affects prefill too. Setting only `RAYON_NUM_THREADS`
leaves other native worker pools at their own defaults. To match a server
running with `--cpu-cores 8`, set the top-level `cpu_cores` to 8 in the
probe input. To search for a budget, use `cpu_core_candidates` instead.
For example, apply these changes to the long-prompt experiment above.

```python
plan["runs"] = 3
plan["cpu_core_candidates"] = [8, 16, 20, 24]
small["max_first_token_ms"] = 205
large["max_decode_gap_ms"] = 10
```

Supply strictly increasing positive worker counts within host parallelism.
Each budget starts a fresh process to initialize both pools before opening
sessions. At each width the probe ranks placements by the same latency
and setup costs as a fixed-width run. It stops at the first budget whose
placement validates. Each width has its own `max_validation_candidates`
budget. Once it is exhausted the probe moves to the next width. Model load or execution
errors stop the search. An exhausted search returns an error and emits
no deployable plan. Only save the last JSON line on successful exit.

The exported `cpu_cores` applies process-wide on `nxrt serve --apple-plan`.
Omit `--cpu-cores` from the earlier server command to use it. An explicit
flag or `ONNX_GENAI_CPU_CORES` takes precedence. A different value logs a warning. Omitting
both budget fields in the probe retains the existing pool defaults.
Worker counts do not pin threads to physical cores.

On the same M5 Ultra the mixed route took 324.14 and 224.62 ms to
produce the small model's first prediction at 8 and 16 workers. Whole
Drift exceeded the large model's gap limit at both widths. The probe
stopped at 20 workers, validating at 186.47 ms for the small model and
7.13 ms for the large model's worst gap. It placed all 24 small FFNs
on ANE, with CPU for the remaining work and whole Drift for 1.5B.

Repeat the SSE experiment above with the exported plan, an explicit
8-worker override, and a whole Drift control using 20 workers.

| Arrival | Small model | Workers | Pair ms | Small first text ms | Large worst text gap ms | Small / large decode tokens/s |
|---|---|---:|---:|---:|---:|---:|
| During decode | ANE and CPU | 8 | 563.87 | 328.75 | 6.35 | 64.35 / 188.04 |
| During decode | ANE and CPU | 20 | 569.61 | 191.65 | 6.45 | 73.35 / 185.04 |
| During decode | Drift | 20 | 591.50 | 69.80 | 16.01 | 235.02 / 175.72 |
| Simultaneous | ANE and CPU | 8 | 566.40 | 331.31 | 6.69 | 63.72 / 187.02 |
| Simultaneous | ANE and CPU | 20 | 566.41 | 192.38 | 6.15 | 74.34 / 186.44 |
| Simultaneous | Drift | 20 | 611.03 | 111.22 | 11.03 | 202.49 / 185.80 |

All 80 mixed responses matched the corresponding control texts. Each
mixed deployment recorded 3360 ANE executions and 1,317,765,120 bytes
of activation staging across 20 small requests before residual fusion.
The higher budget
improved first text while pair times were similar. These warm medians
exclude startup and do not bound individual requests.

Replaying the same exported 20-worker plan after residual fusion kept
3360 ANE executions and 183840 rows. Explicit staged bytes fell to
658,882,560. All 40 responses matched the whole Drift control. With
arrivals during generation the median pair completed in 564.41 ms,
small first text took 190.35 ms and the large worst gap was 5.80 ms.
Simultaneous starts measured 564.53, 191.97 and 6.31 ms respectively.

### Comparing input paths under concurrent load

The single-model mixed provider enables direct normalization by default.
Fleet plans opt into it per model. Existing plans without `ane_direct_input`
keep the staged path they measured. To compare, start from the asymmetric
experiment with both latency limits, remove `cpu_core_candidates` and set

```python
plan["cpu_cores"] = 20
small["ane_direct_input"] = True
plan["drift_search"].update(compare_staged=True, max_candidates=6)
```

The comparison includes a staged variant for every opted-in host or
split placement, including each enabled weight encoding. Whole Drift
needs no duplicate. Variant indices appear in `staged`. Setting the
cap to five rejected the search before model loading. The exported
assignment records the selected input policy. Repeat the same HTTP
replay after calibration because the probe measures engine token gaps
and the client measures the time between nonempty text chunks.

On M5 Ultra all three mixed-precision 1.5B candidates diverged at step
34 and whole Drift exceeded the 10 ms gap limit. With 1.5B on Drift
and 24 small FFNs on ANE, direct and staged input measured 577.41 and
576.70 ms respectively. Staged input won by less than a millisecond.
Reopening it gave 186.32 ms to the small first token and a 6.97 ms
median worst large decode gap.

Replay that plan with the SSE procedure above and then enable
`ane_direct_input` on the small assignment to isolate the input path.

| Arrival | 0.5B input | Pair ms | Small first text ms | Large worst text gap ms |
|---|---|---:|---:|---:|
| During decode | Staged | 565.02 | 191.18 | 6.87 |
| During decode | Direct | 577.28 | 196.17 | 11.76 |
| Simultaneous | Staged | 564.99 | 191.44 | 6.25 |
| Simultaneous | Direct | 573.84 | 197.24 | 9.67 |

All 80 responses matched the corresponding whole Drift control. Each
mixed plan executed 3360 ANE calls. Direct input removed 658,882,560
bytes of explicit staging across 20 small requests but exceeded the
experimental client gap target during generation. The engine measured
6.94 ms for that candidate in calibration. The client and engine limits
are not interchangeable.

### Removing contention at the first token

In the preceding experiment, macOS sampling showed holder unregistration
sorting all allocation snapshots under the process registration gate while
the other model waited to reserve token payload capacity. Checking immutable
holder IDs directly keeps live and quarantined ownership checks in place.
Neither the sort nor that wait appeared in a repeat eight-second sample.

Repeat the SSE experiment with ten serial pairs before the two arrival
modes, small request first. Use the same 20 workers and reset the prompt
sequence for each mode. Discard the first two pairs per mode for timing.
The last column is the median of each request's longest gap between
nonempty large-model text chunks.

| Arrival | 0.5B route | Pair ms | Small first text ms | Large worst text gap ms |
|---|---|---:|---:|---:|
| During decode | Drift | 595.44 | 69.97 | 15.07 |
| During decode | ANE + CPU staged | 566.01 | 189.50 | 6.86 |
| During decode | ANE + CPU direct | 562.59 | 190.22 | 6.88 |
| Simultaneous | Drift | 612.58 | 111.40 | 12.24 |
| Simultaneous | ANE + CPU staged | 563.28 | 190.02 | 6.92 |
| Simultaneous | ANE + CPU direct | 573.61 | 192.70 | 6.93 |

With this same serial warmup before the change, direct input measured
10.31 and 10.69 ms respectively in the last column. All 120 mixed
responses matched the corresponding Drift text and the pre-change
responses. Each mixed launch made 5040 ANE calls over 30 small prompts.
Direct input avoided 988,323,840 bytes of explicit input staging.
Whole Drift still served serial pairs fastest (637.41 vs 808.78 ms
direct) and favored small-model first text. Use a gap budget when
protecting an active stream matters more than small-model latency.

### Selecting one placement for mixed arrivals

Use relative frequencies of complete rounds, each with one request per
model. Starting with the staged/direct search above, vary the mix while
keeping the prompt, generation length and resident weight budget fixed.

```python
search = plan["drift_search"]
search.pop("arrival_after_prefill", None)
small.pop("max_first_token_ms", None)
large.pop("max_decode_gap_ms", None)
plan["runs"] = 3
search["arrival_mix"] = [
    {"schedule": "Isolated", "weight": 8},
    {"schedule": "Concurrent", "weight": 1},
    {"schedule": {"DuringDecode": 1}, "weight": 1},
]
```

`Isolated` starts each request clock after the previous request finishes.
`Concurrent` releases all clients together. `DuringDecode` takes the same
zero-based leader index as `arrival_after_prefill`. List each scenario
once with a positive integer weight. The mix replaces the single-leader
option. Each scenario runs equally often, rotating the starting scenario.
Every scenario must pass the per-model latency limits. The probe ranks
eligible candidates by the weighted mean of scenario wall-time medians
(`weighted_ms`) plus any amortized setup cost, then reopens the winner and
checks every scenario before export. The server loads one placement.
It does not delay arrivals to reproduce calibration timing.

On M5 Ultra the six candidates gave the following results. The weights
follow the order above. The HTTP column reweights the earlier SSE medians
for the same exported placements. The 1.5B model stayed on Drift.

| Weights | Large gap limit | Small route | Engine weighted ms | HTTP weighted ms |
|---|---|---|---:|---:|
| 8, 1, 1 | None | Drift | 637.68 | 630.73 |
| 1, 4, 5 | None | ANE + CPU direct | 600.08 | 591.62 |
| 8, 1, 1 | 10 ms | ANE + CPU direct | 766.77 | 760.65 |

In the second run whole Drift scored 613.69 ms and staged input scored
601.95 ms. In the third run whole Drift failed only during decode
(11.54 ms). The reopened direct plan measured 6.89, 6.76 and 6.97 ms
respectively and staged zero input bytes over 1680 ANE calls. Each search
excluded three candidates that changed the large prediction at step 34.

### Moving prefill off Drift during a peer decode

Use `decode_guard` to add a candidate that leaves every decoder on Drift
and switches one model's fresh prefill to the mixed Host executor when
a peer is decoding. Continue from the mixed arrivals example with
the same 379 and 84 token prompts. This experiment isolates arrivals
after a peer's first prediction from requests without overlap.

```python
search.update(decode_guard=0, compare_staged=False, max_candidates=5,
              arrival_mix=[{"schedule": "Isolated", "weight": 8},
                           {"schedule": {"DuringDecode": 1}, "weight": 2}])
large["max_decode_gap_ms"] = 10
```

The zero-based index requires a named model with decode steps, a whole
Drift reference, and a mix with both isolated and peer decode arrivals.
Omit `adaptive_prefill` for this search. The additional candidate consumes
the same Drift slots as the reference and reserves the alternate's
regions under the fleet budget. Both executors share fixed KV storage.
Calibration warms both routes, checks both against the reference and
times the alternate on followers in the peer decode scenario. The
immediate guard uses the primary for concurrent starts. All regular
candidates still compete.

In the HTTP server the alternate needs the calibrated row count, a fresh
request, a single-row primary forward in flight and a free shared Host
slot. Otherwise Drift handles the request. A sample between peer forwards
can miss activity. A simultaneous start can precede any decode work.
The first alternate may incur program compilation if warmup is skipped.
Measure client gaps and cold latency for the intended traffic before
deployment.

Before adding startup warmup for the alternate, the guarded route on M5
Ultra won at 632.05 weighted ms against 773.22 ms for the static mixed
route. Whole Drift missed the gap limit. Reopening
the winner measured a 6.81 ms median worst peer gap during decode.
Using the exported plan in the same HTTP replay gave these warm medians.

| Arrival | Alternate calls / 10 | Pair ms | Small first text ms | Large worst text gap ms |
|---|---:|---:|---:|---:|
| Isolated | 0 | 636.00 | 65.02 | 6.90 |
| During decode | 10 | 564.37 | 222.07 | 6.85 |
| Simultaneous (outside mix) | 0 | 615.71 | 113.09 | 12.73 |

All 60 texts matched whole Drift. The 10 shared KV handoffs took
12–35 µs each and 720 ANE calls staged zero input bytes. The first
overlap took 1115 ms to small first text, including cold compilation.
Even warm, this plan would miss a 205 ms small first-token target.
Include simultaneous starts in the mix when they matter.

#### Recognizing simultaneous requests

To compare the immediate guard with a short wait for another model,
extend the preceding search. The example gives isolated traffic 60% of
the weight and splits the rest equally between the two overlap modes.

```python
search.update(peer_wait_us=1500, max_candidates=6,
              arrival_mix=[{"schedule": "Isolated", "weight": 6},
                           {"schedule": {"DuringDecode": 1}, "weight": 2},
                           {"schedule": "Concurrent", "weight": 2}])
```

`peer_wait_us` takes a positive number of microseconds up to 65535.
It requires `decode_guard` and a `Concurrent` or `Offset` scenario. The candidate
keeps one guarded model and all its peers on whole Drift decode. Peers
register their committed Native stream before prompt preparation and
release it on completion, cancellation or error. The guarded request
checks for a peer before reserving the alternate. With no peer in flight
it can wait up to the configured timeout. The wait contributes to
first-token latency and round time. Thread scheduling can delay wakeup.
The primary stays available for other prompt lengths and when the
shared Host slot is occupied. There is no wait on individual decode steps.

This policy trades small-model first-token latency for a smoother peer
stream. Set the small model's first-token limit as well when it matters.
Measurements on committed HTTP streams do not establish a latency bound
for batched execution or other processes.

On M5 Ultra the window won at 619.35 weighted ms. The static mixed
route measured 723.07 ms. Whole Drift and the immediate guard missed
the large-model gap limit and two candidates changed prediction 34.
Reopening the winner measured a 6.78 ms median worst gap for concurrent
starts.

For an HTTP comparison, replay the preceding immediate plan and the
window plan using the same binary. Run ten pairs each in the order
below. Reverse the client submission order for the second simultaneous
group, keeping results indexed by model. Submission order does not
guarantee server arrival order. Discard two pairs per group for timing.
Each column shows immediate guard / window medians in milliseconds.

| Arrival | Pair | Small first text | Large first text | Large worst text gap |
|---|---:|---:|---:|---:|
| Isolated | 639.56 / 639.14 | 65.22 / 68.12 | 48.03 / 47.85 | 6.82 / 6.89 |
| During decode | 563.14 / 568.27 | 217.50 / 218.37 | 47.81 / 47.95 | 6.84 / 6.84 |
| Together, small submitted first | 614.18 / 562.06 | 112.63 / 218.37 | 89.59 / 48.96 | 11.93 / 6.87 |
| Together, large submitted first | 607.16 / 562.80 | 111.83 / 219.07 | 89.29 / 49.10 | 11.75 / 6.79 |
| Isolated again | 639.53 / 639.13 | 65.19 / 67.97 | 47.89 / 47.77 | 6.78 / 6.88 |

All 200 texts matched the corresponding whole Drift control. The window
used the alternate for all 30 overlapping prompts and none of the 20
isolated prompts. Including startup, 2232 ANE calls staged zero input
bytes. One final isolated request had a 10.65 ms gap despite the group
median passing the target.

#### Choosing a wait for closely spaced arrivals

Start with the 1500 µs example above, 20 CPU cores, three trials per
scenario and the direct 128-row path. The following adds two delays
between clients and compares two more wait windows.

```python
search.update(max_candidates=8, peer_wait_candidates_us=[500, 4000])
search["arrival_mix"].extend(
    {"schedule": {"Offset": {"first": 0, "delay_us": us}}, "weight": 1}
    for us in (700, 2400)
)
large.pop("max_decode_gap_ms", None)
large.update(max_first_token_ms=75, max_observed_decode_gap_ms=10)
```

`Offset` releases the zero-based `first` model at round start. It releases
all other clients together after the specified delay, independent of
prefill completion. Each follower's latency clock starts at release.
Round time includes the delay. Both delay and wait use positive integer
microseconds up to 65535. Scheduling can overshoot, so inspect
`followers_released_us` in the trial log and `guard_alternate` on the
guarded request. Only the probe delays the clients. The HTTP server
observes real arrivals and applies the selected wait.

Each distinct wait adds one guarded candidate before tile and staging
alternatives. Values must be unique across `peer_wait_us` and
`peer_wait_candidates_us`. Either field can be used alone. The
immediate guard remains in the comparison. Only the winning window
is exported to the server.

On M5 Ultra, the 500 µs wait missed all six delayed arrivals. The
1500 µs wait caught all three at 700 µs and missed all three at
2400 µs. For that longer delay, actual release was 3009 µs at the
median and the large model peaked at 13.27 ms between predictions.
Whole Drift and the immediate guard also exceeded the latency limits.
Two configurations changed the large model's prediction at step 34.

The 4000 µs candidate caught all delayed arrivals and scored 622.20
weighted ms versus 689.93 ms for static mixed placement. After reopening,
the largest measured gap across all five schedules was 6.75 ms.
Use the exported plan and the earlier 1500 µs plan for an HTTP replay.
Confirm the plans differ only in the wait. Run ten pairs for each
schedule in the listed order, with 96 large-model predictions and five
small-model predictions. Start the small client first for both offsets,
delay the large client relative to the small request's monotonic start
and record both actual start times. Client start separation includes
scheduling jitter and can differ from server arrival separation.

Launch with waits in the order 1500, 4000, 4000, 1500 µs. Pool the
last eight pairs per group and launch for medians. Count switches and
peak gaps over all pairs including the first two. The two exported
plans differed only in the wait. All 400 texts matched the prior
128-row reference for the same prompts. All launches staged zero ANE
input bytes.

| Wait, µs | Isolated small first text, ms | Host switches at 700 µs | Host switches at 2400 µs | Peak large gap at 2400 µs, ms | Median pair at 2400 µs, ms |
|---:|---:|---:|---:|---:|---:|
| 1500 | 67.71 | 20/20 | 14/20 | 13.41 | 579.80 |
| 4000 | 70.86 | 20/20 | 20/20 | 6.83 | 579.79 |

The longer offset produced a median client separation near 2.99 ms.
Every missed switch there had a gap above 10 ms. The HTTP worker
registers peers before prompt preparation and checks for overlap at
prefill. The probe starts from prepared tokens, so its switch frequency
need not match HTTP. The longer window protected peer latency at a cost
of 3.15 ms to isolated small requests in this replay. Choose traffic
weights and latency limits for the deployment before calibrating.

For the opposite order add another scenario with `first=1`,
`delay_us=60000` and weight 1. The immediate guard samples whether
a peer is inside a decode forward. Sampling between forwards missed
one of three switches in this replay and the peak reached 13.33 ms.
The 4000 µs plan won again at 619.82 weighted ms against 665.74 ms
for static mixed placement. Its export matched the five-scenario plan
byte for byte. Reopened validation peaked at 6.89 ms across six
schedules, including 6.82 ms for the reverse offset.

#### Host projections during ANE prefill

The fused CPU projection uses the AArch64 8×4 NEON kernel when four
decoded weight rows fit the worker's 4096-float stack buffer. Wider
Float32 banks in a fused multi-projection can borrow unused output
staging from the admitted workspace. Each available slot holds four
rows for one worker. Outputs that need staging have priority, and
workers without slots continue with the original column loop. This
does not increase the workspace request. The worker borrows up to 64
tokens at a time, reuses the decoded rows and writes into its assigned
columns. A single decode row keeps the original path.

For Qwen2.5-0.5B on the same M5 Ultra, run the GGUF probe with
`--ane-fp16 --ane-timing --benchmark 1 6 4 --prompt-len 379 --last-logits`
and a fresh output prefix per build. Median warm prefill fell from
158.03 to 111.45 ms. Median decode step time was 12.82 and 12.97 ms.
All 35 last-logit vectors including warmup matched byte for byte.
Both builds reported 1176 ANE calls and zero staged input bytes.

Replaying the 50 HTTP pairs above with the same saved window plan,
median small-model time to first text fell to 160.21 ms during decode,
160.76 ms for simultaneous small-first and 161.25 ms for large-first.
The simultaneous groups took 560.44 and 562.99 ms for both requests,
with a 6.82 ms median worst large-stream gap in each. The largest gap
in the final isolated group reached 11.32 ms. All 100 texts matched
the Drift control. The guard used mixed prefill on 30 overlapping
prompts and zero isolated prompts. Recalibrate before deploying since
the saved plan uses costs measured before this kernel change.

On M5 Ultra with Qwen2.5-1.5B Q4_0, the wider path reduced 84-token
prefill from 122.27 to 91.00 ms and 379-token prefill from 459.17 to
290.85 ms. Run the probe with `--ane-fp16 --ane-timing --fixed-attention
--benchmark 2 6 1 --prompt-lens 84,379 --last-logits --greedy-feedback`,
context 512, seed IDs 100 200 300 and eight Rayon threads. These are
pooled warm medians in ABBA process order. All 96 measured last-logit
vectors matched across runs at the same length and step.

In a separate two-request pipeline run with those prompt lengths and
four decode steps, overlapping a four-layer prefix with the Drift suffix
took 340.40 ms per pair versus 402.73 ms before. Whole Drift still won
at 301.84 ms. Measure the actual serving workload before choosing a cut.

Standalone Float32 block projections on AArch64 can use the same
8×4 kernel for exact shapes with at least eight rows, four columns and
nonzero input width. Workers write disjoint columns into the destination,
saving a full column-major intermediate and its transpose. Wide weights
use four decoded rows per worker in the planned workspace. The usual
output staging rules still apply for aliasing and layout constraints.

Repeating the ABBA probe above on Qwen2.5 Q4_0 gave the following
warm CPU + ANE prefill medians on M5 Ultra. All 192 measured last-logit
vectors matched their references byte for byte at each length and step.

| Parameters | Prompt tokens | Previous (ms) | Direct writes (ms) |
| --- | ---: | ---: | ---: |
| 0.5B | 84 | 36.40 | 33.85 |
| 0.5B | 379 | 123.02 | 114.69 |
| 1.5B | 84 | 89.23 | 84.86 |
| 1.5B | 379 | 288.65 | 263.48 |

#### Borrowed attention masks

Accelerate SDPA adds the mask to each score row in place. The Host
Attention kernel resolves broadcast indexing, padding and the causal
frontier once per row. It borrows contiguous boolean bytes and aligned
contiguous FP32 masks. Strided masks still need gathering and narrower
floating-point inputs still need widening.

The same direct 379-token probe measured 111.61 ms prefill and 12.95 ms
per decode step with all 35 saved vectors identical to the preceding
build. There was no measurable direct improvement in that run.

Repeating the six-way 60/20/20 search after both Host changes selected
the same 1500 µs window plan byte for byte. It scored 617.85 weighted ms
against 678.17 ms for the static mixed route. Whole Drift and the
immediate guard exceeded the large-model gap limit. Both candidates
that placed the large model on Host + ANE changed prediction 34.

Two independent 50-pair HTTP replays with the newly exported plan
gave the following warm medians in milliseconds. The baseline is
the four-column projection build above.

| Arrival | Baseline small first text | New small first text | New pair | New large worst text gap |
|---|---:|---:|---:|---:|
| During decode | 160.21 | 137.36 / 137.29 | 560.94 / 564.59 | 6.85 / 6.86 |
| Together, small submitted first | 160.76 | 138.84 / 137.73 | 566.33 / 560.58 | 6.87 / 6.82 |
| Together, large submitted first | 161.25 | 140.08 / 137.58 | 565.32 / 564.28 | 6.86 / 6.76 |

The small stream started earlier while pair completion showed no
consistent gain. All 200 texts matched whole Drift. Each launch had
2232 ANE calls with zero staged input bytes. In each final isolated
group the maximum large-stream gap reached 10.39 ms despite a median
below 7 ms. The calibration limit applies to medians.

#### Four-row projections and ANE tile selection

The Host NEON path computes complete four-feature by eight-token tiles
with the existing eight-row kernel and transposes the result in registers.
It keeps both input layouts, the original K order and separate multiply
and add rounding. This also covers a tile with up to three extra feature
rows, which follow the usual tail path.

On M5 Ultra, bracket the 379-token probe above with builds before and
after this change. With 128-row ANE procedures, warm prefill medians
were 110.75 and 112.59 ms on the old build and 109.59 and 107.87 ms
on the new one. The saved plan gave 133.53, 134.38 and 133.41 ms to
first small-model text in the three overlap scenarios above. All 100
HTTP texts matched whole Drift. The final isolated group included a
15.98 ms large-stream gap. Pair time remained around 560–563 ms.

For a separate sweep, vary `--ane-tile-rows` with the new build. Each
row below is a fresh process. The ANE column averages synchronous time
per prefill including warmup, excluding compilation. The prefill column
is the end-to-end warm median. All 35 vectors per run matched the old
build byte for byte, including decode. Input staging was zero.

| Tile rows | Calls per prefill | ANE ms | Prefill ms |
|---:|---:|---:|---:|
| 128 | 72 | 33.81 | 110.74 |
| 96 | 96 | 35.81 | 110.17 |
| 64 | 144 | 47.96 | 121.49 |
| 256 | 48 | 38.13 | 114.82 |
| 384 | 24 | 35.71 | 107.46 |
| 192 | 48 | 33.33 | 105.99 |
| 128 | 72 | 34.08 | 109.35 |

Repeat with `--benchmark 1 4 1 --prompt-lens 32,84,128,144,182,256,320,379,448`
in 128/192/192/128 tile order. All four runs produced identical sets of
90 last-logit vectors. Pooled warm medians for 128 vs 192 were 24.48 vs
27.65 ms at 84 tokens, 62.04 vs 54.61 ms at 182 and 77.27 vs 80.52 ms at
256. Keep the default at 128. Fewer launches alone do not predict the
fastest width for a given prompt mix.

#### Calibrating the tile width per model

The serving probe accepts a fixed `ane_tile_rows` per model (default
128) and optional extra widths in `ane_tile_candidates`. To extend the
six-way arrival-window example, set these fields before saving the
search input.

```python
plan["models"][0].update(ane_tile_rows=128, ane_tile_candidates=[192])
plan["drift_search"]["max_candidates"] = 10
```

Widths must be distinct positive signed 32-bit integers, including
the baseline. Extra widths require `drift_search`. They combine across
models, input modes and weight formats under the same candidate limit.
Whole Drift skips that model's alternatives. In the example, four of
six placements have a Host path for model zero, adding four trials.

The probe recomputes region savings using the candidate's launch count
and padded tail. It then ranks complete requests under the same latency,
prediction and residency checks as the baseline. With a traffic mix,
the default score measures weighted pair completion. Use `max_first_token_ms`
to constrain a smaller request that finishes before its peer. The
`tile_rows` list in candidate logs contains model index and override
pairs. The exported plan records the resolved `ane_tile_rows` on every
Host-capable assignment. The server uses that width for eligibility,
funding and execution. Older plans without a width retain 128 rows.

On M5 Ultra the ten-way search selected the 1500 µs window at 128
rows with a score of 615.13 ms. The same route at 192 scored 618.74 ms.
The static mixed routes scored 679.85 and 674.75 ms respectively.
Three trials missed a latency limit and three changed prediction 34.

Replay the exported plan, then use a separate control copy that changes
only the small assignment's width to 192. Both contained 24 funded
regions. The same 50 HTTP pairs per launch gave these warm medians.

| Tile rows | ANE calls including startup | Small first text during decode, ms | Small first text together, ms | Pair together, ms | Large worst gap together, ms |
|---:|---:|---:|---:|---:|---:|
| 128 | 2232 | 134.28 | 133.82 | 559.15 | 6.75 |
| 192 | 1488 | 133.16 | 133.77 | 559.30 | 6.76 |

Together uses small-first submission. All 200 texts matched whole Drift.
Both launches staged zero input bytes and used the alternate only for
the 30 overlapping requests. The lower dispatch count did not produce
a clear HTTP latency win. Maximum gaps in the final isolated group
reached 11.03 and 17.19 ms despite passing the median constraint.

#### Streaming checks and observed gaps

Repeat the preceding search with only the 128-row width and replace
the large model's median gap limit with `max_observed_decode_gap_ms`
set to 10. Across three trials per schedule, whole Drift peaked at
13.35 ms during peer decode and 13.30 ms for simultaneous arrivals.
The immediate guard reached 13.45 ms for simultaneous arrivals.
Two placements changed prediction 34. The 1500 µs guard scored
617.57 weighted ms versus 692.86 ms for static mixed placement.
Reopening the guard gave peaks of 6.93, 6.99 and 6.80 ms in isolated,
during-decode and simultaneous trials. Its exported plan was identical
to the previous width search result.

Streaming token verification now borrows the declared aggregate or row
and compares the entire Int64 prefix to the committed IDs in place.
Appends borrow both inputs but still allocate the combined snapshot.
Replaying the same 50 pairs at 128 rows matched all 100 whole-Drift
texts, with 2232 ANE calls and zero staged input bytes. Simultaneous
small-first pairs took 562.15 ms versus 559.15 ms before the change.
This removes copies without a measured throughput win.

For a separate replay with `timings_per_token=true`, increase each
group to 18 pairs. Record the monotonic arrival of each text event
and the preceding timing event's cumulative `predicted_ms`. All 180
texts matched the previous build. Across the 90 large responses the
median request maximum changed from 6.86 to 6.87 ms. The largest
wall interval rose from 11.67 to 15.90 ms between events 64 and 65,
while the generation clock advanced 5.62 ms in that latter interval.

Repeat with 192 large-model predictions. In a separate diagnostic
build, time materialized state capture and the following journal push
individually. At publication 65 the push took 6.116 ms of the 6.26 ms
outside the generation clock. At publication 129 it took 3.534 ms of
3.63 ms. Capture took 1 µs in each case. Both pushes grew the vector of
264-byte envelopes. An earlier 96-token diagnostic run did not reproduce
the delay, so compare multiple runs and check individual positions.

Native streaming now reserves one envelope per requested token up to
256 KiB before the first forward. The HTTP worker serializes borrowed
publications and drops all payloads even on encoding failure. The next
request can reuse empty storage up to the same cap. Additional outputs
and longer responses can still grow the journal. Keep the HTTP replay
as a separate check on any calibrated plan.

The uninstrumented release replay matched all 360 texts across both
lengths. Each launch made 3960 ANE calls including warmup and staged
zero input bytes. The table includes every large response, including
the first two pairs of each group. The 96-token baseline was a release
build and the 192-token baseline had the diagnostic timers above.

| Predictions | Peak HTTP gap before / after, ms | Peak after token 64, ms after change | Peak after token 128, ms after change | Median request maximum before / after, ms |
|---:|---:|---:|---:|---:|
| 96 | 15.90 / 7.15 | 5.63 | n/a | 6.87 / 6.86 |
| 192 | 11.57 / 7.00 | 5.64 | 5.81 | 6.81 / 6.87 |

Across 25,740 post-change text intervals the largest excess over the
corresponding generation clock delta was 0.382 ms. This addresses the
observed outliers without establishing a sustained throughput gain
or a worst-case latency guarantee.

#### Guard startup cost

The server now exercises the selected alternate at its calibrated row
count during plugin warmup. This allocates its program surfaces before
readiness. Synthetic tokens never cross the KV handoff. The Host decoder
resets after the probe, including after a failed forward. A failed reset
stops startup. `ONNX_GENAI_SKIP_WARMUP=1` skips the entire plugin warmup,
including this step. A lazy catalog pays startup cost at model load.

For the dense FP16 path, Q4_0 conversion decodes one 32-value block at
a time using the shared codec and vectorized narrowing. Other formats
retain the tiled conversion. The signed blockwise MIL option is unchanged.

Using the same exported plan, start a fresh server twice per build.
Run five isolated pairs, five arrivals during decode, then five isolated
pairs. Measure from process launch to the first successful models listing
and sample process RSS with `ps -o rss=` at that point and after the
overlap phase. Times below are ranges across the two launches.

| Build | Ready s | Ready RSS MiB | Guard warmup ms | First overlap small text ms | After overlap RSS MiB |
|---|---:|---:|---:|---:|---:|
| Original | 1.77–1.90 | 2129–2130 | — | 1121–1128 | 3359–3366 |
| Warmup | 2.86–3.73 | 2797–2801 | 1079–1121 | 219–221 | 3354–3356 |
| Warmup and block conversion | 2.65–3.60 | 2766–2772 | 876–929 | 217–218 | 3337–3338 |

Readiness includes polling and model load. RSS includes mapped pages
and does not isolate device allocations. Both final launches matched
all original response texts and measured 6.83–6.86 ms median worst
peer gaps during decode.

### Accounting for first use and weight encoding

For a deployment with a known request horizon, update the search JSON
above before running the probe. This example keeps one whole Drift slot.
The 4.2 s estimate approximates the 0.5B server's first blockwise request
divided by 24 regions. Supply estimates from the intended serving binary
and its cache state. A fresh build or OS update can invalidate them.

```python
plan["drift_search"].update(amortize_setup=True, compare_literal=True,
                            max_candidates=5)
plan["models"][0].update(ane_blockwise=True, setup_us_per_region=4200000,
                          expected_requests=20)
```

With `amortize_setup`, each candidate runs two serial requests per model
before timed calibration. For each model, take the nonnegative difference
in service time between those requests. Include prefill, handoff and
decode, excluding time waiting for other models. Use the larger of that
difference and the configured setup estimate times the number of funded
regions. Divide by the model's `expected_requests` and sum across models.
The search adds this sum to the warm round cost. Output includes
`median_ms` (or `weighted_ms` for mixed arrivals), `amortized_setup_ms`
and `score_ms`. The score estimates
amortized work. It excludes model opening and does not predict first-token
latency or overlap between simultaneous compilations. Without the option,
warm round cost alone ranks candidates.

A decode guard retains all whole-model decoders. Its primary warmup has
already run before the two serial observations. The guard therefore carries
forward the whole fleet's original setup charge and adds the alternate's
charge for the guarded model. The warmed peers incur no second charge.
For combined cuts the owner pays the configured per-region floor once.
Each compatible shorter cut contributes its own measured first-use excess
divided by expected requests. This conservatively retains all measured
first-use work because the trials do not distinguish program compilation
from other initialization. Resident replay uses the original estimates.

A model's optional `setup_us_per_region` overrides the fleet estimate for
admission and scoring. `compare_literal` adds independent FP16 alternatives
for models marked `ane_blockwise`, using the fleet estimate for these
alternatives. Each variant reruns residency planning. Whole Drift routes
skip duplicate variants. All combinations count toward `max_candidates`
before any checkpoint opens. The validated plan carries the chosen storage
policy through to the HTTP workers. Both encodings reserve FP16 bytes.
Adaptive alternatives requested after primary selection are validated
separately and do not contribute to the primary score.

On M5 Ultra, the 84-token two-model example used one Drift slot,
a 3 GiB ANE budget, 100 expected 1.5B requests and three calibration
rounds. With 20 expected 0.5B requests and blockwise storage fixed, the
setup estimate ruled out all 24 small regions. The winning candidate
kept 0.5B on CPU and 1.5B on Drift. Adding literal alternatives changed
the winner to 24 literal 0.5B regions and 1.5B on Drift. At 2000 expected
requests both encodings qualified. Blockwise measured 192.34 ms plus
51.87 ms amortized setup and literal measured 180.76 plus 1.85 ms.
Both five-candidate searches exported the same literal plan.

HTTP replay used 12 pairs per plan, two simultaneous SSE clients, 13
completions per request and the median of the last six pairs. With 1.5B
on Drift, pair times were 581.94 ms with 0.5B on CPU, 210.21 ms with
the selected literal plan and 204.10 ms with blockwise forced for the
long horizon. The two mixed plans each issued 3744 ANE calls. Allowing
two Drift slots took 124.66 ms. All 96 responses matched a prior control.
The improvement over CPU applies to the constrained scenario. Warm
measurements alone do not establish which encoding wins across runs.

### Replay the deployment

For a second run using the original search configuration without encoding
alternatives, set `max_sessions=2` and `max_candidates=4`, regenerate
the placement and restart. This client sends one SSE request per model.
The first prediction is produced by prefill, so 13 completions correspond
to the example's 12 decode steps.

```python
import concurrent.futures, json, statistics, time, urllib.request

with open("search.json") as source:
    models = json.load(source)["models"]

def complete(model):
    data = dict(model=model["id"], prompt=model["prompt"], temperature=0,
                stream=True, return_progress=True, max_tokens=model["decode_steps"]+1)
    request = urllib.request.Request("http://127.0.0.1:8080/v1/completions",
        data=json.dumps(data).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=90) as response:
        chunks = [json.loads(line[6:]) for line in response
                  if line.startswith(b"data: ") and line.strip() != b"data: [DONE]"]
    timings = next(c["timings"] for c in reversed(chunks) if c.get("timings"))
    assert timings["predicted_n"] == data["max_tokens"]
    return "".join(v["text"] for c in chunks for v in c.get("choices", []) if "text" in v)

samples = []
with concurrent.futures.ThreadPoolExecutor(len(models)) as clients:
    for i in range(12):
        start = time.monotonic()
        answers = list(clients.map(complete, models))
        samples.append(time.monotonic() - start)
        print(json.dumps(answers))
tokens = sum(m["decode_steps"] + 1 for m in models)
print("pair ms", 1000 * statistics.median(samples[6:]),
      "aggregate tok/s", statistics.median(tokens / t for t in samples[6:]))
```

M5 Ultra, Qwen2.5 Instruct Q4_0, 84 prompt tokens and 13 completions
per model, one worker each, medians over the final six of twelve pairs.
The 1.5B decoder used whole Drift in all four runs.

| Policy | 0.5B placement | Pair ms | Aggregate E2E tok/s |
|---|---|---:|---:|
| Global fixed Drift control | Drift | 124.28 | 209.21 |
| Search with two slots | Drift | 124.29 | 209.19 |
| Search with one slot | ANE + CPU | 196.47 | 132.34 |
| Forced phase diagnostic, two slots | ANE + CPU prefill, Drift decode | 142.13 | 182.93 |

Both search results and the forced split matched all control texts on
these prompts. The forced split handed off shared state in 12–16 µs.
Separate checks reversed catalog order, lazily loaded the mixed model,
and restricted the mixed route to 12 of its 24 regions. The latter
compiled 12 programs and admitted 313786368 bytes. These diagnostics
exercise the deployed routes independently of the search winner.

### Adaptive prefill under cross-model load

To retain both prefill routes for live selection, replace the
`drift_search` object in the HTTP example with the following object.
Regenerate the plan and restart the same server. Keep the model IDs.

```json
{
  "library": "target/release/libnxrt_ep_drift_plugin.dylib",
  "eligible": [0, 1],
  "max_sessions": 2,
  "max_candidates": 9,
  "include_split": true,
  "adaptive_prefill": [0, 1]
}
```

The list uses unique zero-based indices of eligible models with positive
decode steps. Only models awarded a Drift session can become adaptive.
The probe verifies the winning assignment, opens the requested alternatives
with the same Drift slot count, ranks all mixed regions under the shared
FP16 cap and checks greedy tokens again. Additional Host executors require
memory even before any ANE program compiles. Compare against ordinary
whole Drift first. Omit `adaptive_prefill` to keep static routing.

The plan records the median of three warm serial measurements per
alternative, including state handoff. On eligible fresh prompts the
server samples other in-flight forwards in the same catalog. Multi-row
primary work takes precedence over single-row work. Idle, single-row
and multi-row calls have separate histories per worker, row count and
output mode. The counters measure overlapping software calls and include
other workers of the same model. They do not see unrelated applications.

For greedy or final-logits requests, skip the first primary call and
compare successive groups of three primary calls against the measured
alternate. Scale its cost in proportion to rows when prompt length changes.
This rough estimate can miss opportunities on tiled or nonlinear workloads.
It only decides when to start a live comparison. The primary remains in
use until the estimate beats the median by more than 5%. Full-logits
requests start live comparison directly. Before the first Host call,
the EP checks whether any funded region has positive estimated savings
for this shape. If none qualify, the decoder stays on Drift for that
entry. This avoids running the entire alternate prefill on CPU.

The live comparison alternates both routes for eight calls on the exact
shape and pressure class. Each path discards one cold call and contributes
three timed calls. A Host win needs more than 5% median savings. The
result stays until its entry in the 16-entry table is replaced or the
owner unloads. A busy Host executor forces the primary without charging
the comparison. Only one adaptive Host prefill can hold the shared slot
at a time. Cancellation releases it. Fixed Host work can start at any time.
Each prompt runs once. Continued generation stays on the owning Drift
decoder. Live trials can incur initial compilation latency and change
greedy output through mixed precision.

Set `RUST_LOG=nxrt_engine::native_decode::split_prefill=debug,nxrt_engine=info`
to inspect `shared prefill route` and `prefill cost comparison` by model.
The policy optimizes individual prefill time. It cannot predict an entire
queue's completion time or migrate an already populated decode cache.

#### Cross-model replay

For the two-model example, use the client above with 16 pairs per
phase and a single server process. Keep the same two prompts. Add an
optional `started=None` argument to `complete` and replace its SSE list
comprehension with the following loop inside the response context.

```python
chunks = []
for line in response:
    if line.startswith(b"data: ") and line.strip() != b"data: [DONE]":
        chunk = json.loads(line[6:])
        chunks.append(chunk)
        if started and any(v.get("text") for v in chunk.get("choices", [])):
            started.set()
```

Replace the pair timing loop with the following. The offset and
first-token event control the client arrival pattern. Check the server
logs for actual overlap.

```python
import threading
with concurrent.futures.ThreadPoolExecutor(2) as clients:
    for phase in ["serial", "offset", "first-token", "together", "serial-again"]:
        times = []
        for _ in range(16):
            start = time.monotonic()
            if phase.startswith("serial"):
                answers = list(map(complete, models))
            elif phase == "together":
                answers = list(clients.map(complete, models))
            else:
                ready = threading.Event()
                large = clients.submit(complete, models[1], ready)
                if phase == "offset":
                    time.sleep(0.008)
                else:
                    assert ready.wait(10)
                answers = [complete(models[0]), large.result()]
            times.append(time.monotonic() - start)
            print(json.dumps(answers))
        print(phase, "pair ms", 1000 * statistics.median(times[8:]))
```

On M5 Ultra with the two 84-token Q4_0 prompts and 13 completions per
request, the nine-candidate search assigned both models a Drift session.
Both adaptive alternatives fit the 3 GiB shared FP16 budget. Measured
warm prefill plus handoff costs were 58.30 ms for 0.5B and 137.73 ms
for 1.5B. The following pair times include both prefills and SSE delivery.

| Arrival pattern | Whole Drift ms | Adaptive ms |
|---|---:|---:|
| Serial | 173.25 | 172.60 |
| Small starts 8 ms after large | 123.37 | 123.93 |
| Small starts at first large token | 118.22 | 116.86 |
| Together | 124.59 | 124.57 |
| Serial again | 173.97 | 172.26 |

All 160 adaptive texts matched the control. No ANE programs compiled
during this HTTP replay. These small differences do not establish a
throughput win. Both simultaneous arrivals can observe an idle primary
before either begins execution. In the offset and first-token phases
all 16 small requests per phase observed the intended multi-row and
single-row work respectively.

As a diagnostic, changing just the small model's estimated Host cost to
22 ms triggered eight mixed prefills. Both completed comparisons returned
to Drift. Under multi-row contention the live medians were 27.89 ms on
Drift and 92.01 ms on Host. The slowest offset pair reached 1071 ms
with compilation. All 160 texts matched the control again. Separate
5- and 464-token shape checks matched all 124 control texts. The 5-token
shape had no profitable admitted regions, so the server skipped the CPU
fallback trial. Recheck with the actual deployment workload.

### Split prefill and decode in the placement search

Set `include_split` to true inside `drift_search`. A model with decode
steps then has three options. It can keep its original mixed graph,
use Drift for the whole request, or prefill on ANE and CPU with fixed
attention and use Drift from the first autoregressive step. The split
uses one Metal slot and two decoder sessions. Each gets half the model's
Host ceiling. The split disables the optional standalone projection
plugin because the entire decode graph runs on Metal. Two eligible
models with two slots require nine candidates including the baseline.

For one model, keep its entry from the example above, set `decode_steps`
to 24 and `runs` to 3, and add the following field at the root.

```json
{
  "drift_search": {
    "library": "target/release/libnxrt_ep_drift_plugin.dylib",
    "eligible": [0],
    "max_sessions": 1,
    "max_candidates": 3,
    "include_split": true
  }
}
```

The prefill worker binds replacement outputs to the decode plugin's
Host-accessible shared allocator. Handoff exchanges exclusively owned
tensor maps, including the backing allocation credits, and moves the
cursor and conditioning output. It checks the pre-optimization program
and checkpoint identity, context, state ports, layout and ownership
before committing. It refuses active destinations, retained snapshots,
request overlays and unrepresented node state. Both programs stay
resident. The handoff avoids serializing KV or replaying prompt tokens.

On the same M5 Ultra with an 84-token prompt, 24 decode steps and no
profiling, these are medians of three warm trials for each placement.
The probe includes greedy selection and finite-logit checks. The 1.5B mixed
baseline uses the projection plugin.

| Model | Placement | Prefill ms | Handoff µs | Decode tokens/s | Total ms |
|---|---|---:|---:|---:|---:|
| 0.5B | Mixed | 39.2 | — | 84.7 | 322 |
| 0.5B | Drift | 24.3 | — | 270.5 | 113 |
| 0.5B | Split | 59.1 | 12.9 | 243.9 | 160 |
| 1.5B | Mixed | 112.5 | — | 33.6 | 825 |
| 1.5B | Drift | 57.3 | — | 192.8 | 182 |
| 1.5B | Split | 139.3 | 13.4 | 168.7 | 286 |

Both searches selected whole-graph Drift for isolated requests. Validation
after reopening took 121 and 183 ms. All 25 greedy choices matched the
mixed baseline across placements in each run. The split prefill uses
fixed capacity, which can cost more than the dynamic mixed prefill.

With `NXRT_DRIFT_METAL_TIMING=1` on the 0.5B split, inspect the first
`drift-metal` record after the `decode_only` marker. Binding shared outputs
increased `shared_inputs` from 0 to 48. Host input bytes dropped from
12848664 to 265752, exactly the 12582912 bytes occupied by this context's
F32 KV. This covers the handoff boundary only. ANE activation staging
and Metal graph-internal state updates still incur traffic.

### Split execution in the HTTP server

With the same native build and Metal backend environment, combine
`--ane prefill` and `--drift-metal` on the fixed-attention graph.

```sh
RAYON_NUM_THREADS=8 RUST_LOG=nxrt_engine=info,nxrt_server=info \
target/release/nxrt serve target/ane-eval/qwen.gguf \
  --addr 127.0.0.1:8080 --cpu-cores 8 --parallel 1 \
  --host-ram-limit 8GiB --ctx-size 512 --fixed-attention \
  --drift-metal "$PWD/target/release/libnxrt_ep_drift_plugin.dylib" \
  --ane prefill --ane-prefill-min-tokens 2 --calibrate-prefill
```

Both executors use the same imported graph source, external mapping
admission and memory governor. Only fresh, unpadded prompts meeting the
length threshold (default 2) are candidates. Existing prefixes and decode
stay on the plugin. Use a single sequence, immutable weights, no state
files and no speculative decoding. The Host prefill worker retains its
own workspace and shares fixed KV outputs with the plugin.

Omit `--calibrate-prefill` to force eligible prompts through the Host
prefill worker. With calibration enabled, each worker alternates primary
and Host prefill on eight successful live requests per exact prompt length
and output mode. Each prompt runs once. Exclude the first call on each
path and choose Host only if the median of the remaining three is over
5% faster, including the handoff. The worker retains 16 decisions or
in-progress trials in insertion order. New shapes can evict old decisions.
The decision covers prefill latency only. Both executors stay resident.
Cold compilation affects the real requests that exercise each path.
Use `prefill calibration` and `transferred shared prefill state` logs to
inspect selection and ownership transfer.

On M5 Ultra, use the HTTP prompts above with letters A through L, 182
input tokens and 24 output tokens. The following medians cover requests
9–12 after eight calibration requests, one worker and the default 2 GiB
ANE weight cap. Both models selected whole-graph Drift.

| Model | Drift prefill ms during trial | Mixed prefill ms during trial | Selected decode tokens/s | Selected end-to-end ms |
|---|---:|---:|---:|---:|
| 0.5B | 57.4 | 182.3 | 270.8 | 154 |
| 1.5B | 129.3 | 789.7 | 190.5 | 255 |

All 12 completions from the 0.5B run matched standalone Drift. Fixing
the split for five 0.5B requests yielded 296 ms median end-to-end after
warmup. Setting the threshold to 200 on these prompts compiled zero ANE
programs and made zero ANE calls. The same forced split with streaming
sampling at temperature 0.8, top-k 40, top-p 0.95 and min-p 0.05 produced
128 tokens per request at 257 tokens/s warm median decode.

Raising the 1.5B cap to 3 GiB admitted all 28 regions instead of 26.
The mixed prefill median during calibration fell to 494.3 ms. Drift
still won at 130.1 ms. A separate 0.5B test varied prompt lengths across
ten requests using a 96-token threshold. Exactly the five eligible prompts
used the shared handoff and all ten completions matched standalone Drift.

### Partition one decoder across two workers

The Apple Silicon checkpoint probe can compare two simultaneous greedy
requests on a single fixed-attention GGUF. Copy the first model from
`serving.json` above and generate the two-prompt configuration with

```sh
python3 - <<'PY'
import json
with open("serving.json") as source:
    model = json.load(source)["models"][0]
prompt = model["prompt"]
plan = dict(path=model["path"], context=model["context"],
            host_bytes=model["host_bytes"], runs=5, decode_steps=24,
            library="target/release/libnxrt_ep_drift_plugin.dylib",
            prompts=[prompt, prompt.replace(
                "A small research team has three laptops and one server.",
                "I have a Mac.")], cuts=[3, 5, 7], min_gain_percent=3,
            compare_replicas=True)
with open("pipeline.json", "w") as dest:
    json.dump(plan, dest)
PY
RAYON_NUM_THREADS=8 target/release/examples/native_checkpoint_probe --pipeline-plan pipeline.json
```

The whole-graph reference (cut 0) serves the two prompts sequentially on
one mapped Drift decoder. Set `compare_replicas` to also measure two
whole Drift workers concurrently under one shared Host allowance.
The Native worker factory shares the prepared model and weight mappings.
Each replica needs its own session and KV. Both replicas must match the serial predictions. The faster
unsplit median becomes the baseline for the cut margin. For cut 0,
`overlap=true` selects two replicas. An exact tie keeps one worker.
The benchmark, serving and pipeline probes use Native greedy selection,
including the lowest ID on ties, and reject nonfinite logits.

Each interior cut counts original blocks assigned
to the mixed CPU/ANE prefix. Drift compiles the remaining blocks and head
as a single partition. Each worker has half the Host allowance. Both
workers independently prepare the same source and verify program identity
at handoff. Only fixed, unpadded, batch-one attention is supported.

Each stream keeps its own in-place KV on each worker. Additional invariant
replacement state must declare a layer and an initializer. Each stage
borrows the stream's history and writes the next history into separate
buffers shared across successive invocations of that stage. A successful
step swaps buffer ownership with that stream. Restarting at position zero
restores the declared initial values. A suffix with no position-dependent
operations consumes only its live inputs.

Drift allocates a shared FP32 residual for each stream and chunk shape.
The Host writes
directly to this allocation and receives ownership back after consumption.
Each invocation checks for zero Session upload/download bytes on the KV,
history output and residual bindings. The reported residual bytes count
logical payload, including prefill. Check `staged_bytes` for ANE input copies. Logits
and token selection stay local to the suffix.

The probe alternates serial and overlapped execution order after warmup.
One credit per stream lets the prefix process the next available token while
the suffix handles the other stream. The first stream can now begin its
decode prefix as soon as its own prefill reply arrives, without waiting
for the second prefill reply. `early_decode_ms` counts the portion of
that first decode prefix completed before the suffix finished the second
prefill. The decode clock starts at that suffix completion. Front busy
time includes the early work, so use pair wall time to compare schedules.
Round zero includes first-use costs
and is excluded from medians. Each prompt produces one prediction at
prefill plus one per decode step. The selector rejects a cut if either
greedy sequence differs from whole Drift. A mismatch between repeated runs
of one placement fails the probe. Up to 16 supplied cuts compete on median
two-request wall time, including prefill and excluding tokenization and
model loading. By default a split must beat the unsplit median by more than
3%. Without a model ID this is an offline placement experiment.

#### Deploy a measured worker configuration

With the `ane` feature, add a catalog `id` and set `compare_replicas` to
`true` to export a plan. The optional `cpu_cores` sets the Native thread
budget during calibration and is carried into the server plan.

```sh
python3 - <<'PY'
import json
with open("pipeline.json") as source:
    config = json.load(source)
config.update(id="small", compare_replicas=True, cpu_cores=8)
with open("paired.json", "w") as dest:
    json.dump(config, dest)
with open("single.json", "w") as dest:
    json.dump(dict(models=[dict(id="small", path=config["path"], eager=True)]), dest)
PY
target/release/examples/native_checkpoint_probe --pipeline-plan paired.json \
  > paired.jsonl && tail -1 paired.jsonl > placement.json
target/release/nxrt serve --models-config single.json --apple-plan placement.json \
  --drift-metal "$PWD/target/release/libnxrt_ep_drift_plugin.dylib" \
  --host-ram-limit 16GiB --addr 127.0.0.1:8080
```

Set `ane_linear` to true to include eligible linear projections in prefill
costing. Set `ane_tile_rows` to choose a positive procedure width. The
defaults retain SwiGLU only and use the provider's default tile. The
standalone `ane_timings` arrays cover multi-row and single-row work in
that order, including warmup. Each reports dispatch count followed by
input preparation, synchronous evaluation and output publication in ns.
`staged_bytes` includes both input and output copies.

For an optional prefill width trial, set `"ane_tile_search_max": 480` in
the paired pipeline configuration. Use a positive multiple of 32.
The probe keeps the configured `ane_tile_rows` baseline and can add one
alternative per prefill scope and cut. The EP considers observed prompt
lengths and aligned widths where the number of calls or padded work can
fall. It scores only banks eligible at the longest prompt. A proposal
must improve aggregate estimated savings without reducing estimated
savings for any prompt in that scope. The exact-length route therefore
prices only the requests it will run. Single-token decode stays on Drift.

These estimates shortlist trials. Each distinct width gets its own
optimized prefix graph and region IDs. The probe measures the two-worker
plans against whole Drift and checks greedy tokens before exporting the
winner. Inspect each `candidate_plan` for its `ane_tile_rows` and scope.
Each split must beat whole Drift by `min_gain_percent`. With tile search
enabled, keep trials within that margin of the fastest pair wall time,
then within the same margin of the lowest `mean_prefill_ms` among those
trials. This is the median of the two requests' average time to the first
greedy token per round, excluding warmup. Prefer the configured width
when both metrics are close, breaking remaining ties by pair wall time.
Without tile search the fastest qualifying pair still wins. A cost
estimate cannot guarantee a latency bound for an individual request.

The offline `selected` result compares separate stage threads. For HTTP,
each worker owns both stages and its own KV. The probe replays matching
cuts through two Native workers with a shared program pool. For multi-row
prompts it also prices each prefill-only cut on its own optimized graph,
even if the mixed decode path failed the token comparison. Each candidate
needs funded regions. Prefill-only workers keep all single-row forwards
on whole Drift and skip decode pairing. If the two prompts have distinct
multi-row lengths, the probe also tests splitting only the longer one.
A pipeline scope of `"all"` splits both phases, `"prefill"` splits every
multi-row call and `{"exact":460}` splits only 460-row calls. The exact
length must match the calibrated prompt length. Other sizes use the
whole decoder. Regenerate pipeline plans that used `prefill_only`.
Each replica round includes `scope` and per-request `timings` in prompt
order. Prefill includes reset and first-token selection. Decode covers
the remaining steps.
Both token sequences and the whole and split forward counts for each
worker must match the candidate's contract. A replay failure stops export.
The `deployment` result compares these pair medians against
the faster of one and two whole Drift workers using the same gain margin.
Timing excludes HTTP and queueing. Only the final line after successful
completion is the selected plan. A conflicting explicit `--parallel`
is rejected. Older plans without `workers` retain server defaults.

A Qwen2.5 1.5B GGUF HTTP replay on M5 Ultra used two workers, eight CPU
threads, 512 context positions and simultaneous 460- and 11-token prompts.
Each request generated six greedy tokens with prompt caching disabled.
The calibrated cut used 13 blocks, linear prefill and a 460-row tile.
Launch the three configurations in table order and then reverse order.
These medians cover the last eight of twelve pairs per launch. First text
is measured by the streaming client from the start of each request.

| Route | Pair wall ms | Long first text ms | Short first text ms |
|---|---:|---:|---:|
| Whole Drift | 305.15 | 271.50 | 31.24 |
| Both prefills split | 258.95 | 231.24 | 206.67 |
| Only 460 rows split | 250.30 | 223.08 | 11.35 |

All 72 pairs matched the whole decoder's texts. The exact plan recorded
12 split forwards per launch across the two workers. These numbers apply
to this workload. Recalibrate for other prompt lengths and generation budgets.

On M5 Ultra, Qwen2.5 Instruct Q4_0 with 84/78 prompt tokens and 25
generated tokens per request chose two whole Drift workers for both
models. These are pair wall times in ms with eight CPU threads.
The probe uses five timed rounds. HTTP uses the last six of twelve
pairs, including prefill, with the selected plan and the fastest matching
partitioned candidate replayed separately.

| Model | Cut | Probe whole pair | Probe split pair | HTTP whole pair | HTTP split pair |
|---|---:|---:|---:|---:|---:|
| 0.5B | 3 | 120.6 | 175.0 | 122.5 | 174.2 |
| 1.5B | 1 | 217.7 | 263.2 | 220.7 | 272.5 |

The 0.5B cut after layer one diverged on prediction 22 of the second
prompt and was excluded. The 1.5B cut after layer four matched but took
380.1 ms in the worker probe. For each model all 12 HTTP pairs matched
the selected plan's text and the partitioned replay logged 602 split
forwards including startup, with zero whole or ineligible calls.

#### Combining single-row decode calls across workers

Add `"decode_pair_us": 300` to `paired.json` to compare each cut with
and without pairing. The value is an optional per-bank wait in microseconds.
The default is disabled. The probe requires exact greedy output, at least
one combined dispatch after warmup and a reduction in median pair time
above `min_gain_percent` against the unpaired cut. The split still has
to clear the margin against whole Drift.

Only two workers executing the same model's single-row prefixes can
participate. The first owner normalizes directly into row zero of the
shared input. If the other owner reaches the same weight bank in time,
it writes row one and runs a two-row procedure. Both owners consume
their own residual directly from the shared output. The bank remains
reserved until both reads finish. No worker lends its KV, tensors or
scratch to the other worker. On timeout the first owner runs the original
one-row procedure on the populated view. The wait bounds the rendezvous,
excluding lock acquisition, device execution and OS scheduling. A failed
two-row execution wakes the first owner with an error.

Sum `calls` and `paired_dispatches` across both owners in the server
logs. A combined dispatch increments both counters once on the issuing
worker. The probe summary excludes warmup. The server totals include
startup and prefill.

On the same M5 Ultra HTTP workload, enabling a 300 µs window yielded
the following paired-request medians over the last six of twelve pairs.
Call totals cover all twelve pairs.

| Qwen2.5 | Cut | Disabled ms | Enabled ms | Disabled calls | Enabled calls |
|---|---:|---:|---:|---:|---:|
| 0.5B | 3 | 163.32 | 174.73 | 1806 | 1668 |
| 1.5B | 1 | 273.67 | 270.88 | 602 | 532 |
| 1.5B | 4 | 395.29 | 428.08 | 2408 | 1956 |

All measured prefixes reported zero staged activation bytes. The largest
dispatch reduction was 18.8%, but that configuration increased pair
latency by 8.3%. The small improvement at cut 1 was below the 3% gate.
Keep pairing off unless the target workload demonstrates a benefit.

#### Earlier stage-thread measurements

In the original single-worker baseline experiment on M5 Ultra, using
Qwen2.5 Instruct Q4_0 and 84/78 prompt tokens
with 24 decode steps apiece, the following are medians of five timed
rounds per schedule. The 1.5B run used the second checkpoint and cuts
[2, 4]. All five cuts reproduced both whole-model greedy sequences.

| Model | Cut | Two requests, ms | Aggregate decode tokens/s |
|---|---:|---:|---:|
| 0.5B | Whole Drift | 233.0 | 267.7 |
| 0.5B | 3 | 200.7 | 290.7 |
| 0.5B | 5 | 221.3 | 266.2 |
| 0.5B | 7 | 301.0 | 202.7 |
| 1.5B | Whole Drift | 371.6 | 191.7 |
| 1.5B | 2 | 364.0 | 183.8 |
| 1.5B | 4 | 340.1 | 198.2 |

For two streams and one worker per stage, the ideal overlap limit at
fixed service times is 48 steps divided by the slower worker's busy time.
At cut 3, the 0.5B workers spent 99.0 and 162.7 ms on decode, giving
about 295 aggregate tokens/s. The 1.5B cut 4 spent 237.4 and 224.7 ms,
giving about 202. These limits describe the measured stage implementations.
Faster kernels move the limit. A single stream still pays both stage times.
Individual sweeps vary with contention. A previous 0.5B run at cut 3
measured 223.5 ms against 230.8 ms whole Drift, close to the 3% threshold.

#### Checking the recommendation against two replicas

With the same prompts, 16 GiB total Host allowance, five measured
rounds and 24 decode steps, all five cuts and both replica pairs matched
the serial token IDs. The split workers reported zero staged ANE input
bytes. The updated probe selected cut 0 with overlap for both models.

| Qwen2.5 | Serial whole ms | Two replicas ms | Best split ms | Cut | Early decode ms |
|---|---:|---:|---:|---:|---:|
| 0.5B | 205.36 | 113.42 | 187.71 | 3 | 2.40 |
| 1.5B | 336.33 | 212.17 | 332.09 | 4 | 5.20 |

For 0.5B the split beats the serial reference by 8.6% and would have
cleared the 3% margin. Two replicas finished 39.6% sooner than the
split. Early decode measures overlap and cannot by itself establish
a wall-time gain. The updated probe also changed greedy selection.

Check the ranking with the two-worker HTTP example below, 16 GiB
Host limit and `max_tokens=25` to include the prefill prediction.
Take the last six of twelve pairs per launch. Whole Drift versus the
forced cut measured 122.84 vs 166.31 ms on 0.5B and 216.47 vs 384.42 ms
on 1.5B. All 96 responses matched the corresponding whole-model text.
Both forced cuts staged zero ANE input bytes. Online workers each own
both stages, while the probe uses one worker per stage.

### Online placement with concurrent HTTP requests

Explicit worker counts now admit independent strict mapped plugin sessions
for fixed, single-sequence decoders. Automatic worker selection keeps the
existing conservative policy. Each worker owns its decoder, KV, allocator
loans and residual slots under the server memory authority. Workers share
the prepared source, immutable ANE programs and their admission reservation.
The whole-graph decoder remains resident even with a cut, so allow room
for the additional executors and first-use compilation.

```sh
# Use the same Metal library and CLI build as above.
RAYON_NUM_THREADS=8 RUST_LOG=nxrt_engine=info,nxrt_server=info \
target/release/nxrt serve target/ane-eval/qwen.gguf \
  --addr 127.0.0.1:8080 --cpu-cores 8 --parallel 2 \
  --host-ram-limit 8GiB --ctx-size 512 --fixed-attention \
  --drift-metal "$PWD/target/release/libnxrt_ep_drift_plugin.dylib" \
  --ane both --ane-cut 3 --calibrate-pipeline
```

* For whole Drift, omit all three options on the last line. For the
  separate prefill experiment replace them with
  `--ane prefill --calibrate-prefill`.
* Supply the number of leading blocks with `--ane-cut`. Choose candidates
  with the offline probe, then compare against the same number of whole
  Drift workers online. Include `compare_replicas` for a two-worker baseline.
* Each worker executes a mixed prefix followed by a mapped suffix.
  Independent requests can overlap these stages. The original transaction
  retains the KV append journal, token selection, SSE publication and
  cancellation. A shared snapshot or an input outside the validated
  contiguous append contract uses the ordinary whole decoder.
* Without calibration, every eligible forward uses the supplied cut.
  With calibration, workers share a bounded table of 16 trials keyed by
  invocation rows, last-row versus full logits and whether another
  forward is active at entry. Decisions apply to individual forwards.
  Each trial alternates whole and split execution, excludes one cold call
  per path, and requires a median improvement over 5% across the next three
  samples per path. Concurrent observations of one trial count only once.
  Interrupted forwards release the measurement reservation. Look for
  `layer pipeline calibration` and `fixed pipeline forwards` in the logs.
* This policy optimizes latency and runs mixed-precision work on live
  requests. Greedy equality is workload-dependent. During a separate
  phase-split test on 0.5B, the 78-token prompt ended differently from
  whole Drift. One and two workers reproduced the same mixed result.
  Keep whole Drift when exact reference behavior is required.

#### Two-worker SSE measurements

M5 Ultra, Qwen2.5 Instruct Q4_0, settings above with
`ONNX_GENAI_PREFILL_LADDER=0` to keep exact prompt lengths. Send two
concurrent POST requests to `/v1/completions` per round with 84 and 78
input tokens, `temperature=0`, `stream=true`, `return_progress=true` and
`max_tokens=24`. Take medians over the last 10 of 20 rounds. Decode uses
the server's per-request rate for 23 steps after the first prediction.
Aggregate throughput counts 48 generated tokens divided by pair wall
time including both prefills and streaming.

| Model | Placement | Pair ms | Decode tok/s per request | Aggregate tok/s |
|---|---|---:|---:|---:|
| 0.5B | Whole Drift | 119.4 | 262.2 | 402.1 |
| 0.5B | Cut 3 | 192.4 | 158.5 | 249.4 |
| 0.5B | Calibrate cut 3 | 131.7 | 239.5 | 364.5 |
| 1.5B | Whole Drift | 217.1 | 181.1 | 221.1 |
| 1.5B | Cut 4 | 393.1 | 88.0 | 122.1 |
| 1.5B | Calibrate cut 4 | 235.4 | 167.0 | 203.9 |

All completed trials selected whole Drift. Calibration still costs time,
especially for infrequent shapes. All 160 forced-cut and calibrated
responses matched their whole-graph text on this prompt pair. Two early
SSE disconnects on cut 3 were followed by six matching completions.

In separate 0.5B traces the shared output pool removed 607744 bytes of
logits and 3584 bytes of hidden state from each decode step's host
downloads. All 145 cut and 141 whole Drift graph invocations reported
`host_download_bytes=0`. Dynamic KV aliases require a proven contiguous
write and exclusive storage. Input mapping fallback and tiled ANE staging
can still move data.

#### Fixed KV append rollback

The decoder records one undo entry per aliased tensor. An append beyond
the dirty high-water mark of a fixed attention cache with a scalar zero
seed needs no backup payload. On failure, restore only those provisional
rows to zero in every head. Unknown history, dirty rows and other seeds
retain exact pre-write bytes. The state table and its allocation credit
stay with the decoder when every state is bound exclusively and there
are no snapshot or weak version observers. Mixed ownership or unbound
outputs still use a separate publication table.

Use `RUST_LOG=nxrt_engine::native_decode::cpu=trace` to inspect
`fixed KV append journal`. The `saved_bytes` field counts rollback payload
only. For Qwen2.5-0.5B each full append previously copied 48 tensors ×
2 heads × 64 F32 values per token (24 KiB), or 4,472,832 bytes for a
182-token prefill. This accounting excludes driver traffic and attention
reads. Disable tracing for timing.

With exact prompt lengths, three requests of 182 prompt and 25 generated
tokens per placement, 77 traced forwards each (including startup) reported
`reuse_past=true` and `saved_bytes=0` on 0.5B whole Drift, 0.5B cut 3 and
1.5B cut 1. Enabling the prefill ladder on 0.5B whole Drift gave the same
result across 92 forwards. This covers fixed, unshared state. The rollback
tests separately exercise nonzero seeds, multiple heads, a dirty tail and
unknown history.

A separate M5 Ultra SSE comparison used one worker, eight CPU threads,
context 512, 182 input tokens, 64 greedy predictions and exact prompt
lengths. For each placement start four servers sequentially in old,
new, new, old order. Send the same seven prompts per launch and discard
the first two for timing. Median decode rates over ten samples per
version exclude prefill. The baseline is commit `88837b7dc`.

| Qwen2.5 Q4_0 | Placement | Baseline tok/s | Reusing KV table tok/s |
|---|---|---:|---:|
| 0.5B | Whole Drift | 257.65 | 257.26 |
| 0.5B | Cut 3 | 180.29 | 178.54 |
| 1.5B | Whole Drift | 183.77 | 184.92 |
| 1.5B | Cut 1 | 147.60 | 148.67 |

Across 112 completions all texts matched their placement's original
binary. Rate changes were within 1% in either direction. The reduction
in backup traffic did not produce a consistent speedup.

#### HTTP replay

Run this client once per placement with the two prompts in `pipeline.json`
above. Save the printed texts from the whole decoder for comparison.

```python
import concurrent.futures, json, statistics, time, urllib.request

base = "http://127.0.0.1:8080/v1/"
with urllib.request.urlopen(base + "models") as response:
    model = json.load(response)["data"][0]["id"]
with open("pipeline.json") as source:
    prompts = json.load(source)["prompts"]
assert len(prompts) == 2

def complete(prompt):
    payload = dict(model=model, prompt=prompt, temperature=0, stream=True,
                   return_progress=True, max_tokens=24)
    request = urllib.request.Request(base + "completions",
        data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=60) as response:
        chunks = [json.loads(line[6:]) for line in response
                  if line.startswith(b"data: ") and line.strip() != b"data: [DONE]"]
    timings = next(c["timings"] for c in reversed(chunks) if c.get("timings"))
    assert timings["predicted_n"] == 24
    text = "".join(v["text"] for c in chunks for v in c.get("choices", []) if "text" in v)
    return text, timings["predicted_per_second"]

wall, rates = [], []
with concurrent.futures.ThreadPoolExecutor(2) as clients:
    for i in range(20):
        start = time.monotonic()
        results = list(clients.map(complete, prompts))
        elapsed = time.monotonic() - start
        print(json.dumps([text for text, _ in results]))
        if i >= 10:
            wall.append(elapsed)
            rates.extend(rate for _, rate in results)
print("pair ms", 1000 * statistics.median(wall), "decode", statistics.median(rates),
      "aggregate", statistics.median(48 / t for t in wall))
```
