# ML Drift execution provider

ML Drift runs ONNX graphs on a GPU through the nxrt Session plugin. Rust owns
[operator implementations](src/operators), graph rewrites, and shader generation.
The [native bridge](native) exposes ML Drift primitives through
[`mldrift.h`](../nxrt-mldrift-sys/include/mldrift.h).

## Build on macOS

Use the ML Drift revision pinned in the [build workflow](../../.github/workflows/drift-ep.yml).
Build and deploy the backend and plugin from the same nxrt revision.

```sh
crates/nxrt-ep-drift-plugin/native/build-backend.sh \
  /path/to/ml-drift metal "$PWD/libnxrt_drift_metal.dylib"
cargo build --locked --release -p nxrt-ep-drift-plugin --lib
```

The build workflow also covers OpenCL, OpenGL ES, and WebGPU.

## Load the plugin

Set `NXRT_ML_DRIFT_BACKEND_LIBRARY` to the backend library and register the
Rust plugin as `ml_drift:metal` through `PluginExecutionProvider`.
For native GenAI applications using environment configuration, set:

```sh
export NXRT_ML_DRIFT_BACKEND_LIBRARY="$PWD/libnxrt_drift_metal.dylib"
export ONNX_GENAI_EP="plugin:$PWD/target/release/libnxrt_ep_drift_plugin.dylib|name=ml_drift:metal|device=GPU"
export ONNX_GENAI_ORT_SESSION_OPTIONS='session.disable_cpu_ep_fallback=1'
```

Use `HostPluginPlacement::Exclusive` in `NativePluginSpec::host` for the same strict
placement policy in Rust.

Drift's whole-graph compiler can fuse a retained, verified dequantization
call into `GroupedMatMul` when that closed projection is the entire partition,
its packed bank and routes fit the GPU layout, and the backend supports
host-visible buffers and thread transfer. A larger source graph does not
become a whole-graph candidate just because it contains this pair.

On backends with subgroup support, Drift can fold a private trailing-axis
`Transpose` on the right operand of FP32 `MatMul` into its internal
`pkg.nxrt._private.drift::FusedMatMul`. It leaves shared transposes and packed
projection candidates intact; direct `com.microsoft::FusedMatMul` ingress is unchanged.

Standard ONNX `Add` accepts FP16 and BF16 operands with matching dtypes
and checked broadcasting. Arithmetic is performed in FP32, then rounded to
the original dtype at each `Add` output in both partition and per-node
execution. This preserves intermediate rounding for ingress-lowered `BiasAdd`.
Whole-graph execution requires a statically verified, nonempty broadcast;
per-node execution also checks concrete broadcasts but only claims outputs whose
element count is bounded by the declared shape. A static zero axis proves an
empty output even when other extents are dynamic.

## Verify on Metal

Run the [strict Session integration test](tests/strict_session.rs) with CPU
fallback disabled.

```sh
NXRT_ML_DRIFT_BACKEND_LIBRARY="$PWD/libnxrt_drift_metal.dylib" \
  NXRT_ML_DRIFT_TEST_PLUGIN="$PWD/target/release/libnxrt_ep_drift_plugin.dylib" \
  NXRT_ML_DRIFT_TEST_DEVICE=metal \
  cargo test --locked --release -p nxrt-ep-drift-plugin \
    --test strict_session -- strict_session --exact --ignored --nocapture
```

Use the `strict_cdist_and_inverse` test filter to run just the matrix fixture.
Drift runs real FP32 `pkg.torch.aten::linalg_inv`, emitted by ingress lowering
of `Inverse`, with the same GPU kernel as the unlowered operator.
Its pivoted elimination uses an extended exponent and seven extra
significand bits internally. Before publishing the rounded FP32 output, it
checks a conservative infinity-norm bound on the right-inverse residual
on the host. A bound below one proves nonsingularity, not correct rounding.
A failed certificate is not a singularity diagnosis and can reject invertible
inputs. The check is limited to 2^24 dot-product terms per invocation; split
large batches or select a different EP for larger matrices. Drift declines
shapes whose known dimensions exceed that limit for every nonempty feed.
A nonfinite GPU result does not establish that the exact inverse overflows.
Any failure leaves the entire output unchanged.

### Single-query attention and mapped inputs on Metal

For eligible single-query attention with more than 256 keys, Drift
partitions unpacked FP32 KV across 16 workgroups per query head. The
merge combines their partial results, so changing split boundaries can
change floating-point rounding. Packed caches keep their capacity-based
split counts to limit rounding drift through later cache writes.

Rebuild both the Rust plugin and the native Metal backend when testing
this path. On unified memory, even a small read-only input can borrow an
existing mapping if its physical layout matches and the graph cannot
overwrite it. Use a separate `NXRT_DRIFT_METAL_TIMING=1` run to compare
`mapped_fallback_bytes` after warmup. This counts mapped inputs copied
on the host. The `in_copies` and `out_copies` counters alone cannot
establish that all weights stayed mapped.

For host inputs requiring layout conversion, `direct_pack_bytes` counts the
logical bytes within `repacked_bytes` written directly into shared Metal
storage. Eligible single-batch FP32 and INT32 planes below the staging
threshold use four-word channel slices with zero-filled tail lanes. The
logical input still needs a layout conversion. This path skips the temporary
packed descriptor and its subsequent copy.

### Packed SwiGLU on Metal

For a closed pair of Q4_0 or Q8_0 projections with a common input, matching
formats and dimensions, and unit-alpha Swish on the gate, Drift can consume
both banks in one shader. The Q4_0 path reads the original 18-byte blocks
directly and shares activation vectors across both banks. A single-row
projection schedules each four-column slice independently. Multi-row
projections can group four slices together. Mixed formats retain separate
projections and the fused router still requires Q8_0.

Set `NXRT_DRIFT_METAL_TIMING=1` for a separate trace and inspect
`drift-q4_0-fusions swiglu=` and `graph_nodes=` for the decode graph.
With the backend library configured as above, run the packed pair and
router tests with `cargo test --locked -p nxrt-ep-drift-plugin --lib swiglu -- --ignored --test-threads=1`.
