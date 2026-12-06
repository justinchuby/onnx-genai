# ONNX decoder validation

The Session example compares standalone CPU with the ML Drift plugin on one
multi-token prefill and one cached, single-token decode. Each Session receives
its own prefill-produced key/value tensors. The example compares all logits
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
  cargo run -p onnx-runtime-session --example ml_drift_decoder -- \
  "$model_dir/model-inferred.onnx" \
  target/debug/libonnx_runtime_ep_drift_plugin.dylib 1,42,314 8
```

Preparation uses the Python ONNX package. It adds type and shape annotations
because the original export omits intermediate value information. The example
specializes input/output sequence and cache extents independently for prefill
and decode to exercise the plugin's current static shape support. The command
takes explicit token IDs so it does not require a tokenizer or text sampling.

## Apple M1 Max result

For the pinned Llama export, prefill and cached decode each ran all 10
compiled Metal partitions, with 572 host nodes remaining in each plan. The maximum absolute
difference across logits and caches was approximately 0.000005 for prefill
and 0.000003 for decode. CPU and the mixed path selected token IDs 38513 and
3419 for the two respective phases. These are parity and placement results
for this shape and host-staged implementation. The example reports Session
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

```sh
cargo build --release --locked -p onnx-runtime-ep-drift-plugin --lib \
  -p onnx-runtime-session --example ml_drift_decoder
NXRT_DECODER_REQUIRE_FULL_EP=1 \
  NXRT_ML_DRIFT_BACKEND_LIBRARY=/absolute/path/libnxrt_drift_metal.dylib \
  target/release/examples/ml_drift_decoder "$model_dir/model-inferred.onnx" \
  target/release/libonnx_runtime_ep_drift_plugin.dylib 1,42,314 5 metal
NXRT_DECODER_REQUIRE_FULL_EP=1 \
  target/release/examples/ml_drift_decoder "$model_dir/model-inferred.onnx" \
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
  target/release/examples/ml_drift_decoder "$model_dir/model-inferred.onnx" \
  target/release/libonnx_runtime_ep_drift_plugin.dylib 1,42,314 5 metal
```
