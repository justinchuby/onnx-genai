# ONNX decoder validation

The validation executable uses `SessionBuilder::dimension_override` to fix
the model's batch, query and cache dimensions before provider compilation.
Each binding names a model port and axis. The Session applies the supplied
extent throughout the graph wherever that ONNX dimension symbol occurs.

The Session benchmark compares standalone CPU with the ML Drift plugin on one
multi-token prefill and one cached, single-token decode. Each Session receives
its own prefill-produced key/value tensors. The benchmark compares all logits
and caches, checks greedy token agreement, and requires a trace event for each
compiled Drift partition. Remaining nodes run on the native CPU provider and
are reported separately. Use the strict Session integration test to verify
that unsupported graph operations are rejected when CPU fallback is disabled.

## Reproduce on macOS Metal

This standard-operator Llama export has random weights and a real
decoder-with-past graph. The benchmark pins the revision and ONNX file digest.

```sh
model_dir=/tmp/nxrt-drift-decoder
mkdir -p "$model_dir"
curl --fail --location --output "$model_dir/model.onnx" \
  https://huggingface.co/julienkay/tiny-random-LlamaForCausalLM-onnx/resolve/1675db936b735d669df5a25bb238179b110486e2/model.onnx
printf '%s  %s\n' \
  0e32c88a1ecadbaaf0b2633a6b0b84d8d645b49c86f48e42fb7bdb99f232bebb \
  "$model_dir/model.onnx" | shasum --algorithm 256 --check
python crates/onnx-runtime-ep-drift-plugin/native/decoder_prepare.py "$model_dir/model.onnx" "$model_dir/model-inferred.onnx"
cargo build -p onnx-runtime-ep-drift-plugin
NXRT_ML_DRIFT_BACKEND_LIBRARY=/absolute/path/libnxrt_drift_metal.dylib \
  cargo bench -p onnx-runtime-session --bench ml_drift_decoder -- \
  "$model_dir/model-inferred.onnx" \
  target/debug/libonnx_runtime_ep_drift_plugin.dylib 1,42,314 8
```

Preparation uses the Python ONNX package. It adds type and shape annotations
because the original export omits intermediate value information. The benchmark
specializes input/output sequence and cache extents independently for prefill
and decode to exercise the plugin's current static shape support. The command
takes explicit token IDs so it does not require a tokenizer or text sampling.

## Apple M1 Max result

For the pinned Llama export, prefill and cached decode each ran all 10
compiled Metal partitions, with 572 host nodes remaining in each plan. The maximum absolute
difference across logits and caches was approximately 0.000005 for prefill
and 0.000003 for decode. CPU and the mixed path selected token IDs 38513 and
3419 for the two respective phases. These are parity and placement results
for this shape and host-staged implementation. The benchmark reports Session
construction time and median execution separately for each device and
phase.

### Trained SmolLM2

The same command also exercised the pretrained FP32 [SmolLM2-135M-Instruct
ONNX export](https://huggingface.co/onnx-community/SmolLM2-135M-Instruct-ONNX).
Use the following model file in place of the tiny Llama file, run the same
annotation step, and pass `3` repeats for the recorded case.

```sh
model_dir=/tmp/nxrt-drift-smollm2
mkdir -p "$model_dir"
curl --fail --location --output "$model_dir/model.onnx" \
  https://huggingface.co/onnx-community/SmolLM2-135M-Instruct-ONNX/resolve/b8a5c0f183b78c55955a5364f610c36668b5e681/onnx/model.onnx
printf '%s  %s\n' \
  7a3eafc5fb6caed38b8a7176186791cd4424f2bdff6be2edbb485572d38d2f2b \
  "$model_dir/model.onnx" | shasum --algorithm 256 --check
```

| Stage | CPU median | Mixed median | Metal calls | Host nodes in plan | Max absolute error | Greedy token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Three-token prefill | 3,258 ms | 4,790 ms | 150 / 150 | 2,664 | 0.000043 | 357 |
| Cached one-token decode | 4,224 ms | 4,322 ms | 150 / 150 | 2,664 | 0.000025 | 253 |

These are development-build measurements on the Apple M1 Max. The
host-staged mixed path was slower than CPU for both measured stages. The
timings exclude Session construction and host preparation of the feeds,
include Session execution and output allocation, and do not establish
release-build throughput.

### MLX comparison with expanded Drift lowering

On the same M1 Max and pinned FP32 ONNX model, the nxrt development-build
harness ran the two plugin configurations serially with token IDs
`1,42,314` and three timed repeats per phase. Each configuration carried
its own prefill KV to the cached single-token decode. Session build and
first traced inference were excluded from the medians. The installed MLX EP
binary had SHA-256
`36e220a902da83fc6cc3bfd538c4a5c81b5f4c6b07e22f0a3e1442993946880f`.

| Plugin | Prefill median | Cached decode median | Executed partitions per stage | Host nodes per stage |
| --- | ---: | ---: | ---: | ---: |
| ML Drift Metal | 5,706.539 ms | 5,118.127 ms | 274 | 1,510 |
| MLX | 76.932 ms | 14.886 ms | 4 | 7 |

The maximum absolute logits/KV errors against nxrt CPU were 7.3e-5
(prefill) and 3.4e-5 (decode) for Drift, and 6.9e-5 and 3.4e-5 for MLX.
Both configurations returned the same greedy tokens as CPU. These are
mixed-plan latency measurements with different operator coverage and
partitioning. They do not measure equivalent full-GPU plans.

The prior build before adding broadcast/layout/reductions took 3,240.205 ms
prefill and 3,149.031 ms decode, with 396 Drift partitions and 2,238 host
nodes per stage. Offloading more of this graph increased end-to-end
latency with the current host-staged kernel routing.

### Strict placement

Set `NXRT_DECODER_REQUIRE_FULL_EP=1` to run with basic compile-time
optimization and reject any Session node outside the selected EP. The
benchmark checks that all planned partitions run and compares logits, KV
cache tensors, and greedy token IDs against standalone nxrt CPU. Pass
`mlx` as the device label and an MLX EP library to run the same procedure
with MLX. Use the same build profile, model, tokens, and repeat count for
a direct comparison.

The benchmark prints the first traced Session-call duration and the ordered,
untraced warm samples for each phase. `NXRT_DECODER_COLD_ONLY=1` requires
strict placement and runs one prefill without a CPU oracle or warm repeats.
It reports model-load time, Session construction, the first traced call, and
elapsed time from entry to `main` through that call's return. This is a fresh
process measurement, not a cold disk-cache measurement; run the normal path
separately to check CPU parity.

Bounded constant evaluation resolves integer shape and mask construction.
When constant indices prove that a ScatterND overwrites every element
with the corresponding update, optimization bypasses the scatter.
Runtime nodes such as embedding lookup, rotary position-ID casts, dynamic
mask selection, and KV concatenation execute in the selected EP.

### Full EP comparison on Apple M1 Max

The pinned FP32 SmolLM2 export ran with input IDs `1,42,314` and one
cached decode token on both EPs. The same release nxrt binary ran the EPs
serially, with five timed iterations per stage after the first traced
inference. Session construction was excluded. Each EP used the KV cache it
produced during its own prefill.

| Stage | ML Drift Metal | MLX | Drift / MLX latency |
| --- | ---: | ---: | ---: |
| Three-token prefill | 5,188.440 ms | 14.238 ms | 364.4× |
| Cached one-token decode | 5,244.805 ms | 8.850 ms | 592.6× |

Each EP executed one nxrt partition per stage, and each plan reported
`host_nodes=0`. Both returned greedy tokens 357 and 253. Maximum absolute
logits/KV error versus standalone nxrt CPU was 7.3e-5 and 3.4e-5 for Drift,
and 6.9e-5 and 3.8e-5 for MLX. Timings include host staging and GPU
synchronization. In this baseline the Drift partition dispatched and staged data for each
of its operators. One nxrt partition therefore entailed many individual GPU
submissions and transfers.

Separately, a 32-token prefill followed by one decode also passed on Metal
with one EP partition and zero host nodes in each stage. Maximum absolute
logits/KV error was 1.37e-4 for prefill and 4.6e-5 for decode.

The sequential-token prompts `1..64` and `1..128` reached prefill output
with zero host nodes in the Drift plan and exceeded the unchanged
CPU-reference tolerance. The 64-token case kept the reference's greedy
token. Its maximum absolute logits/KV deviation against nxrt CPU was
0.052266 for Drift and 0.023746 for MLX. On the 64-token logits alone,
the maximum deviations from ONNX Runtime CPU were 0.005927 for Drift
and 0.046339 for nxrt CPU. These prompts did not pass the parity gate
and are excluded from the timing table.

A repeat with the later fused Metal backend, shared KV bindings and two
cached decode steps used the same sequential prompts. Both prefill runs
kept the CPU greedy token and had zero host nodes. The unchanged parity
check still failed against nxrt CPU at 64 and 128 tokens, with maximum
absolute errors of 0.053843 and 0.010327 respectively. The trace confirmed
60 device-written KV outputs per step with zero host binding transfers.

A separate 64-token diagnostic exposed intermediate values and compared
Metal and nxrt CPU with ONNX Runtime CPU. Through layer 10, all sampled
Metal values met the tolerance. The first sampled nxrt CPU deviation was
in the layer 10 MLP output projection. In layer 11, the post-attention
normalization outputs differed from ONNX Runtime CPU by at most 4.19e-5
(Metal) and 4.89e-5 (nxrt CPU). The gated MLP amplified those differences,
reaching 0.5601 and 0.7314 at the output projection. Each inspected operator
passed the unchanged tolerance when recomputed in FP64 using that provider's
own captured inputs. The tolerance is `3e-4 + 3e-4 * abs(reference)`.

```sh
cargo build --release --locked -p onnx-runtime-ep-drift-plugin --lib
NXRT_DECODER_REQUIRE_FULL_EP=1 \
  NXRT_ML_DRIFT_BACKEND_LIBRARY=/absolute/path/libnxrt_drift_metal.dylib \
  cargo bench --locked -p onnx-runtime-session --bench ml_drift_decoder -- "$model_dir/model-inferred.onnx" \
  target/release/libonnx_runtime_ep_drift_plugin.dylib 1,42,314 5 metal
NXRT_DECODER_REQUIRE_FULL_EP=1 \
  cargo bench --locked -p onnx-runtime-session --bench ml_drift_decoder -- "$model_dir/model-inferred.onnx" \
  /absolute/path/libonnxruntime_mlx_ep.dylib 1,42,314 5 mlx
```

### Release comparison after GPU region compilation

The same M1 Max, model, token IDs and five-repeat serial procedure were
used after adding multi-output Drift regions and resident initializer
bindings. Metal copies host-visible packed inputs directly into shared
buffers and encodes other buffer uploads in the graph's command buffer.

| Stage | Drift before | Drift with regions | Drift speedup | MLX rerun | Drift / MLX latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Three-token prefill | 5,188.440 ms | 395.290 ms | 13.1× | 13.988 ms | 28.3× |
| Cached one-token decode | 5,244.805 ms | 383.355 ms | 13.7× | 8.215 ms | 46.7× |

Both EPs reported zero host nodes and returned the same greedy tokens
as nxrt CPU. Drift's maximum absolute logits/KV differences were
7.8e-5 and 3.5e-5. The 32-token prefill and its cached decode also passed
with zero host nodes and maximum absolute differences of 1.64e-4 and
4.9e-5. A separate instrumented three-token run compiled six Drift
region graphs across both Sessions, covering 3,882 ONNX operations and
embedding 562 immutable initializer bindings.

Each region keeps intermediates on the device, including a KV result
consumed by another operation inside the same region. That benchmark used ordinary host cache tensors at the Session boundary.

### Reusing KV buffers across Metal Session runs

`NXRT_DRIFT_SHARED_KV=1` uses caller-owned, host-accessible Metal shared
buffers for the `present.*` outputs and passes their addresses to the
next step's `past_key_values.*` input bindings. The pack and unpack passes
run on Metal in the same command buffer as the graph. The cache is never
materialized on the CPU before the next decoder step consumes it. The
harness reads completed buffers afterward to compare them to nxrt CPU.

On Apple M1 Max, the pinned model wrote 60 bound caches at prefill and
read all 60 previous caches in each of two subsequent decode steps. Each
step executed with zero host nodes and zero requested host transfers in
the cache bindings. The Metal probe also checked a shared-cache handoff
between two graphs with padded channels and a nontrivial batch/spatial
layout. A separate three-step decode run and a 32-token prefill followed
by two decode steps passed the same placement, transfer and output checks.

| Stage | Shared Metal KV | Ordinary host KV |
| --- | ---: | ---: |
| Three-token prefill | 408.988 ms | 413.942 ms |
| First cached decode | 407.919 ms | 407.988 ms |
| Second cached decode | 408.733 ms | 433.623 ms |

Each figure uses five timed release runs after the traced run. The
cache transfer change gives no material latency improvement for this
short workload, where the caches are small. Shared cache allocation is
currently a capability of the Metal backend.

```sh
NXRT_DECODER_REQUIRE_FULL_EP=1 NXRT_DRIFT_SHARED_KV=1 \
  NXRT_DRIFT_DECODE_STEPS=2 \
  NXRT_ML_DRIFT_BACKEND_LIBRARY=/absolute/path/libnxrt_drift_metal.dylib \
  cargo bench --locked -p onnx-runtime-session --bench ml_drift_decoder -- "$model_dir/model-inferred.onnx" \
  target/release/libonnx_runtime_ep_drift_plugin.dylib 1,42,314 5 metal
```

### Release comparison after removing repeated packing

Metal timing with `NXRT_DRIFT_METAL_TIMING=1` isolated the main cost in
the previous run. Each embedding lookup spent about 364 ms packing and
uploading its immutable table, with about 0.02 ms of GPU execution. A
32-token run also spent about 15 ms unpacking logits on the CPU. These
instrumented runs are separate from the benchmark below.

The backend compiles immutable embedding tables and projection weights
once per specialized graph. It keeps dynamic `Gather` and `MatMul`
operands as runtime inputs. Graph lowering fuses last-axis RMS
normalization, short masked attention, broadcast compare/select, and
INT64 views followed by FP32 casts. Metal uses a serial compute encoder
for the graph and unpacks large outputs on the GPU into reusable
contiguous staging buffers before copying into ordinary Session outputs.

The benchmark used the same FP32 SmolLM2-135M-Instruct ONNX export on
an Apple M1 Max for both EPs. Each stage reports the median of nine
Release runs after one warmup. The timed interval covers
`Session::run`, including logits readback, and excludes Session
construction, warmup, and output comparison. Drift used Metal shared
KV bindings. MLX used its ordinary Session cache bindings. Both EPs
ran with CPU fallback disabled.

Use `NXRT_DRIFT_DECODE_STEPS=2` and nine repeats with the full-EP
commands above. Use `NXRT_DRIFT_SHARED_KV=1` for Metal and leave it
unset for MLX. The prompt IDs were `1,42,314` and
`1,42,314,209,15,7,91,12,813,23,45,99,107,32,77,93,41,122,583,41,21,7,11,44,18,23,91,437,16,71,202,51`.
Rebuild the native backend library together with the Rust plugin since
the internal Gather symbol changed.

The standalone probes passed on Metal, OpenCL, WebGPU (Dawn on Metal),
and OpenGL ES (ANGLE SwiftShader). They include masked attention with a
separately exposed Softmax result and a broadcast CompareSelect. The
full-model timing comparison uses Metal and MLX on the M1 Max.

| Prompt tokens | Stage | Drift Metal | MLX | Drift / MLX latency |
| ---: | --- | ---: | ---: | ---: |
| 3 | Prefill | 9.189 ms | 14.070 ms | 0.65× |
| 3 | Cached decode 1 | 9.700 ms | 7.891 ms | 1.23× |
| 3 | Cached decode 2 | 10.074 ms | 7.937 ms | 1.27× |
| 32 | Prefill | 16.793 ms | 15.329 ms | 1.10× |
| 32 | Cached decode 1 | 10.288 ms | 8.078 ms | 1.27× |
| 32 | Cached decode 2 | 10.292 ms | 10.066 ms | 1.02× |

Every stage ran one GPU partition with zero host nodes. Both EPs
matched the nxrt CPU greedy token at every stage. Maximum absolute
Drift error across logits and KV was 7.0e-5 at three-token prefill
and 1.63e-4 at 32-token prefill. Cached decode errors were at most
5.1e-5. Session construction across the measured stages took
411–540 ms for Drift and
463–561 ms for MLX.

### Repeat after FP32 Einsum and FP16 Det integration

On the same M1 Max and FP32 export, the Release harness ran the eight-token
package prompt and the recorded 32-token prompt serially. Both EPs used one
partition and zero host nodes in each stage. Drift kept its shared Metal KV
bindings, and MLX used its ordinary bindings. Each cell is the median of nine
runs after one warmup and excludes Session construction.

| Prompt tokens | Stage | Drift Metal | MLX |
| ---: | --- | ---: | ---: |
| 8 | Prefill | 12.221 ms | 16.282 ms |
| 8 | Cached decode 1 | 10.535 ms | 9.274 ms |
| 8 | Cached decode 2 | 10.380 ms | 10.599 ms |
| 32 | Prefill | 17.841 ms | 17.226 ms |
| 32 | Cached decode 1 | 10.615 ms | 9.798 ms |
| 32 | Cached decode 2 | 10.639 ms | 9.352 ms |

The eight-token run matched native CPU tokens 4093, 198 and 1780. The
recorded 32-token run matched 44, 18 and 23. A separate sequential prompt
`1..32` matched the CPU greedy token on both EPs, but both exceeded the
unchanged prefill tolerance. Its max absolute errors against nxrt CPU were
0.053688 for Drift and 0.049275 for MLX. It is excluded from the timing table.

### Eight-token package workload

On Apple M1 Max, both EPs ran one partition per stage with CPU fallback
disabled. The prompt was `1,42,314,209,15,7,91,12`, and both matched the CPU
tokens `4093,198,1780`. The fixed-shape Release medians use nine runs after
warmup, exclude Session creation, and use shared KV for Drift and ordinary
cache bindings for MLX.

| Stage | Drift Metal | MLX |
| --- | ---: | ---: |
| Prefill | 10.627 ms | 16.473 ms |
| Cached decode 1 | 9.481 ms | 10.625 ms |
| Cached decode 2 | 9.361 ms | 9.586 ms |

Session creation took 467–634 ms per Drift shape and 479–517 ms per MLX
shape. The MLX plugin SHA-256 was
`dcf63a0d57db9e9bdd5af3106f9bb3205459634928d4c74fc5b3de4b12a8564f`.

Set `NXRT_ML_DRIFT_TEST_MLX_PLUGIN` alongside the SmolLM2 Engine test
environment in the [native README](README.md) to check the same package's
ordinary dynamic-shape Engine route with strict MLX placement. The tested
MLX plugin declined the dynamic `/model/Trilu` node at load. An earlier
installed MLX image declined `/model/Range_1`. Drift generated the expected
tokens using its shared KV shape profiles. The fixed-shape table measures
the execution of admitted profiles. A standard Engine request also pays
for creating its exact profiles and compiling their native graphs.

With the optional three-profile cache enabled, the standard Drift Engine test
also repeats the same request with a fresh KV prefix. In one M1 Max Debug run,
the first request took 19.75 s and the repeat took 185.7 ms. Both matched
`4093,198,1780` and reported zero reused prompt tokens. These request timings
include Engine overhead and are Debug measurements. New shapes still need
their own exact profiles.

Three separate Release runs on the M1 Max used the same eight-token prompt
and a three-profile cache. The timed interval starts after Engine package
load and covers the complete `Engine::generate` request. The second request
in each process starts with an empty KV prefix.

| Request | Median | Observed range |
| --- | ---: | ---: |
| First request, empty profile cache | 8.325 s | 7.894–8.530 s |
| Second request, three resident profiles | 75.878 ms | 63.473–80.292 ms |

Both requests matched CPU tokens `4093,198,1780` in every run. The second
request's median prefill time was 21.836 ms and its median combined time
for two decode forwards was 53.022 ms. The tested MLX build did not admit
the dynamic Engine graph under strict placement, so the fixed-shape
MLX numbers above use a different timing boundary.

### Direct FP32 initializer packing

A 5 ms process sample of the first Release Engine request on the M1 Max
found repetitive layout conversion in `GpuModelBuilder::AddConstantTensor`.
It accounted for 652 of the 1,249 stack samples under the standard generation
workflow in that capture. Profile construction in the Session builder also
remained visible. Native Metal dispatch timing for the three large regions
was about 13.4, 9.2 and 12.3 ms on the sampled cold request.

Drift now writes constant FP32 bytes directly in the buffer descriptor's
slice-major layout, including zero-filled tail channels. It uses the
generic Drift packer when the backend cannot use the requested buffer
descriptor. The same code prepares constants for fused regions and row Gather.

With the same Release Engine binary, package, machine, and eight-token
prompt as above, changing only the native backend library produced:

| Backend run, in order | First request | Second request, resident profiles |
| --- | ---: | ---: |
| Direct packing, first run | 3.526 s | 57.789 ms |
| Previous packing | 8.004 s | 74.619 ms |
| Direct packing, second run | 3.514 s | 68.031 ms |

All six requests matched the CPU tokens. The first-request reduction was
about 56% on this workload. The short resident-profile timings overlap
the earlier observed range.

The packing regression uses a two-batch tensor with multiple spatial rows and
a partial last slice. The full strict Session test passed 262 checks on
macOS Metal and the iPhone 17 simulator, and 261 each on OpenCL, Dawn WebGPU,
and ANGLE SwiftShader OpenGL ES.

An immutable matrix consumed only by the fused projection no longer gets a
second packed buffer in the region. The fully connected kernel still prepares
its own layout. The strict regression also exercises a matrix read by both a
projection and a separate elementwise operation.

On the same eight-token Release Engine workload, removing the duplicate
packing gave first-request samples of 3.193 s and 2.889 s, with a 3.452 s
control run between them using direct packing alone. All requests matched the
same CPU tokens. Warm timings varied from 65.851 to 101.026 ms across the
three runs.

### Metal and MLX repeat after packed DeformConv

On M1 Max, both EPs ran one full GPU partition per phase, matched CPU
greedy tokens, and used the same FP32 export and prompts as above. The
Release medians cover nine runs after warmup. Drift used shared Metal KV
bindings and MLX used ordinary ones. The MLX rerun used the original
plugin and native libraries with the Metal library from the official
MLX 0.32.4 wheel.

| Prompt tokens | Stage | Drift Metal | MLX |
| ---: | --- | ---: | ---: |
| 8 | Prefill | 11.141 ms | 16.220 ms |
| 8 | Cached decode 1 | 10.017 ms | 10.172 ms |
| 8 | Cached decode 2 | 11.917 ms | 9.454 ms |
| 32 | Prefill | 16.530 ms | 17.339 ms |
| 32 | Cached decode 1 | 10.053 ms | 9.778 ms |
| 32 | Cached decode 2 | 10.963 ms | 9.730 ms |

### Batched Metal KV copies

On M1 Max, two runs of each copy mode on the same Metal build used the
32-token prompt above and one strict GPU partition per phase. Each result
is the range of the two nine-run medians after warmup. The serial runs
bracketed the batched runs. Both modes matched CPU tokens 44, 18 and 23.

| Phase | Serial copy | Batched copy |
| --- | ---: | ---: |
| Prefill | 16.878–17.334 ms | 16.740–17.186 ms |
| Cached decode 1 | 10.104–10.953 ms | 9.127–9.925 ms |
| Cached decode 2 | 10.149–10.223 ms | 9.734–9.792 ms |

Timing traces for the eight-token prompt showed that batching reduced
shared-buffer copy dispatches in each cached step from 121 to 3.

### Release comparison on `ea0e32cdb`

On M1 Max, the FP32 export and 32-token prompt above produced greedy tokens
44, 18, and 23 on both providers. Each phase ran as one GPU partition with
CPU fallback disabled. Drift used shared Metal KV bindings. MLX used ordinary
bindings and the Metal library from MLX 0.32.4. The medians cover nine timed
runs per phase after warmup.

| Phase | Drift Metal | MLX |
| --- | ---: | ---: |
| Prefill | 16.684 ms | 17.380 ms |
| Cached decode 1 | 9.367 ms | 9.603 ms |
| Cached decode 2 | 9.772 ms | 9.678 ms |

### Release comparison on `ec530cd7f`

A repeat used the same M1 Max, FP32 model, 32-token prompt, and nine
timed runs per phase. Both EPs reached each phase as one GPU partition
with zero host nodes and returned tokens 44, 18 and 23. Drift wrote 60
shared KV tensors per phase with zero host binding transfers.

| Phase | Drift Metal | MLX |
| --- | ---: | ---: |
| Prefill | 17.083 ms | 17.182 ms |
| Cached decode 1 | 10.231 ms | 9.370 ms |
| Cached decode 2 | 10.019 ms | 10.854 ms |

### Release comparison on `b78bcfa84`

The same 32-token prompt ran on the M1 Max in Drift, MLX, MLX, Drift order.
Each entry gives the range of two medians of nine runs, excluding Session
construction. Every phase ran in one GPU partition with zero host nodes
and matched the nxrt CPU greedy tokens 44, 18 and 23. Drift used shared Metal
KV bindings and MLX used ordinary KV bindings.

| Phase | Drift Metal | MLX |
| --- | ---: | ---: |
| Prefill | 16.308–17.607 ms | 17.239–17.290 ms |
| Cached decode 1 | 9.540–10.371 ms | 9.287–9.362 ms |
| Cached decode 2 | 9.807–10.593 ms | 9.341–10.169 ms |

### 128-token comparison on `75eee4ac8`

The 128-token prompt repeated the recorded 32-token prompt four times.
Two nine-run medians per phase reversed the order of the EPs. Both
ran one GPU partition with zero host nodes and matched the CPU greedy
tokens 1, 42 and 314.

| Phase | Drift Metal | MLX |
| --- | ---: | ---: |
| Prefill | 23.377–24.675 ms | 23.824–23.833 ms |
| Cached decode 1 | 11.197–12.266 ms | 9.572–9.756 ms |
| Cached decode 2 | 10.361–10.725 ms | 10.373–11.136 ms |

A separate run with `NXRT_DRIFT_METAL_TIMING=1` measured 7.079 and
8.255 ms of GPU time for the main command buffer in cached decode 1 and 2.
Each main buffer used one dispatch to pack 60 input KV tensors and one to
unpack the outputs. CPU readback of the main buffer took under 0.01 ms
at the median. A trace with native graph labels identified four smaller
command buffers per decode in the same nxrt partition: embedding Gather,
two INT64-to-FP32 casts, and a float binary graph with a Tile. Direct
broadcast indexing in the float binary kernel removed that Tile dispatch
from prefill and both cached decode stages. The same three greedy tokens
and logit errors were reproduced. The instrumented timing describes the
Drift command-buffer breakdown separately from the cross-EP latency above.

### Metal command-buffer count after cast fusion

On `eeb4060d7`, a private INT64-to-FP32 view feeding a MatMul is
compiled into the consuming GPU region. The same 128-token prompt and
Metal instrumentation recorded five to four command-buffer submissions
per invocation in prefill and both cached decode stages, or 60 to 48
across 12 invocations. All three stages still used one nxrt GPU partition
with zero host nodes and matched the CPU greedy tokens `1, 42, 314`.
The maximum absolute logit errors were 0.000122, 0.000071 and 0.000055.
The instrumented replay establishes the submission count. The cross-EP
latencies above are from the earlier revision.

### Metal command-buffer count after Pow fusion

On `75dcbe3a6`, a private FP32 Pow feeding ReduceMean can join the
consuming region across an independent node. The instrumented 128-token
run reduced each phase from four to three submissions, or 48 to 36 across
12 invocations. The standalone Pow command buffer disappeared. Each phase
kept one GPU partition with zero host nodes. Greedy tokens matched nxrt
CPU at `1, 42, 314` with maximum absolute logit errors of 0.000118,
0.000074 and 0.000055. The remaining small submissions are embedding Gather
and a separate INT64-to-FP32 conversion.

The uninstrumented M1 Max comparison used the same FP32 model and
128-token prompt in Drift, MLX, MLX, Drift order. Each range contains
two medians of nine executions with Session construction excluded.
Both EPs ran one GPU partition with zero host nodes per phase. Drift
used shared KV bindings and MLX used ordinary KV bindings.

| Phase | Drift Metal | MLX |
| --- | ---: | ---: |
| Prefill | 22.569–22.789 ms | 23.617–23.889 ms |
| Cached decode 1 | 10.260–11.017 ms | 10.195–10.434 ms |
| Cached decode 2 | 10.372–10.480 ms | 10.078–10.102 ms |

### Metal command-buffer count after the second cast fusion

On `fc486ee83`, a private INT64 CastView feeding a supported FP32 Add
can use the same typed GPU input as the earlier MatMul case. In the
instrumented 128-token replay, each stage fell from three to two Metal
submissions. Only the embedding Gather and the main graph submitted
command buffers. Each stage still had one GPU partition and zero host
nodes, and CPU parity preserved the three tokens and logit errors above.

The uninstrumented comparison repeated the same alternating order and
nine-run medians. The ranges overlapped after the second cast fusion.
The replay establishes the submission reduction, while the observed
latency difference depended on the run.

| Phase | Drift Metal | MLX |
| --- | ---: | ---: |
| Prefill | 22.595–24.308 ms | 23.708–23.984 ms |
| Cached decode 1 | 9.192–10.549 ms | 9.797–10.136 ms |
| Cached decode 2 | 10.541–10.563 ms | 9.494–10.948 ms |

### Native GenAI validation after the matrix operator batch

The native GenAI acceptance test used the pinned FP32 SmolLM2 ONNX export
and the eight-token package prompt. On the Apple M1 Max, Metal, OpenCL, and
Dawn WebGPU each ran one GPU partition per stage with CPU fallback disabled.
ANGLE SwiftShader also ran one partition per stage through OpenGL ES. All
four returned greedy tokens `4093, 198, 1780` and matched the native CPU
reference within `1.4e-4` maximum absolute logit error across the three stages.
The Metal package test used `Engine::from_dir` and `Engine::generate`,
wrote 60 shared KV outputs per stage, and verified zero host binding transfers
and reuse across requests.

A rebuilt native GenAI Engine also passed this Metal test after the
model-local function loader changed. A repeat at `b78bcfa84` returned the
same three greedy tokens through `Engine::generate` and reproduced the
maximum absolute logit errors of 0.000132, 0.0000610 and 0.0000534.

### Browser WebGPU decoder

Chrome 158 on an Apple Metal GPU ran the same FP32 SmolLM2 export with
external initializer data. The Release fixture built one Drift partition
for each fixed-shape profile with CPU fallback disabled. An independent
nxrt CPU Session processed the same eight-token prompt and generated
tokens. The test compared every score at the last token of each profile.

| Stage | Greedy token, both EPs | Maximum absolute logit error |
| --- | ---: | ---: |
| Eight-token prefill | 4093 | 0.000051498413 |
| Cached decode 1 | 198 | 0.00009536743 |
| Cached decode 2 | 1780 | 0.000036239624 |

All errors were below the native decoder regression's unchanged 0.005
limit. Each stage returned 60 KV tensors through ordinary Session host
bindings, and the next decoder stage reused those tensors. Chrome
recorded 271 GPU queue submissions and 198 asynchronous buffer maps across
the three stages. A repeat on `d939700e8` with hardware WebGPU also
matched all three expected tokens, returned 60 caches per stage, and kept
the same submission and readback counts. A rebuild at `b78bcfa84` repeated
the independent CPU comparison and reproduced all three maximum errors in
the table on the hardware Metal adapter. With the cast and Pow fusions
through `fc486ee83`, the same hardware fixture passed again with one Drift
partition and 60 KV tensors per phase. It recorded 253 queue submissions
and 189 asynchronous buffer maps. The three greedy tokens stayed the same
and the maximum absolute logit error across phases fell within 0.000085.

The embedded-weight protobuf failed while reading the original 514 MiB
file into the Wasm heap. The verified browser host used external weights
and a 4 GiB maximum Wasm heap. The [browser decoder fixture](../tests/browser/README.md#real-decoder-regression)
records how to prepare the external model, build the browser host, and
enable the independent CPU comparison.

### Packed GatedDeltaNet prefill on Metal

The FP16 packed recurrent benchmark uses one sequence, 16 value heads,
eight query/key heads, and key and value widths of 128. The fixture creates
deterministic activations and nonzero FP32 state, then runs one nxrt Session
with CPU fallback disabled. Timings include host transfers. Each column
reports the range of two nine-run medians after warmup. The two runs reverse
baseline and candidate order on the same Apple M1 Max.

| Tokens | Production baseline | SIMD recurrence and GPU input packing |
| ---: | ---: | ---: |
| 1 | 4.08–4.11 ms | 1.13–1.14 ms |
| 64 | 12.53–12.97 ms | 1.72–1.74 ms |
| 256 | 29.23–29.75 ms | 2.51–2.60 ms |
| 1024 | 108.98–115.71 ms | 6.64–6.69 ms |
| 2048 | 220.98–226.36 ms | 13.58–13.74 ms |

Paired validation compared every FP16 output and FP32 state element.
Maximum absolute differences were 0.00001526 and 0.0000000447 respectively.
At 2,048 tokens, the SIMD recurrence reduced GPU execution to roughly
16–18 ms before the host transfer change. Reusable GPU input packing
brought median host encoding to 0.46–0.47 ms and GPU execution to
12.34–12.51 ms. The portable recurrence
also handles Metal decode, small key dimensions, and raw gates.

Set `NXRT_ML_DRIFT_TEST_PLUGIN` and `NXRT_ML_DRIFT_BACKEND_LIBRARY` to
matched libraries and run
`cargo test -p onnx-runtime-ep-drift-plugin --release --test gated_delta_prefill -- --ignored --nocapture`.
Set `NXRT_DRIFT_METAL_TIMING=1` for dispatch and transfer timing.
`NXRT_GDN_OUTPUTS` writes paired baseline tensors into an existing directory
and `NXRT_GDN_REFERENCE` reads them for comparison.

A temporal tile can express its updates as a lower-triangular solve over
within-tile key dot products, with direct products of intervening decay
factors. The direct products allow zero decay and preserve compact replay
records. This factorization matched the reference recurrence in an
independent FP32 check for tile lengths 4, 8, 16 and 32. A tiled GPU
implementation remains a separate performance investigation.
