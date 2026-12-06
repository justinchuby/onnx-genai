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
