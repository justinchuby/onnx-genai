# Whole-layer MLX MoE correctness qualification

This is a correctness and partition qualification, not a performance study.
The test `executor::native_graph_tests::mlx_whole_packed_moe_matches_unfused_reference`
uses the production plugin as the primary provider, disables CPU fallback, and
requires one actual compiled plugin region. Its retained source must contain
TopK, both standard GroupedMatMul projections and ReduceSum. The original
reverse-router Slice and expert-ID subtraction remain in the source graph.

The fixture has three token rows, three experts, two selected experts per row,
64-wide hidden/intermediate geometry, and GGUF Q4_0 banks. Three successive runs
change X, router membership and encoded bank bytes. Each complete output is
compared with an unfused CPU reference, with finite/nonzero checks and tolerance
`2e-5 * max(1, abs(reference))`. All bank blocks contain valid little-endian f16
scales and packed nibble payloads. Basic optimization folds literal constants;
it does not replace the runtime banks with constants.

Recorded result on M1 Max / Rust 1.100.1: **1 test passed**, with all **30/30**
post-folding source nodes in **one** plugin partition. The plugin summary records
**three outer eager executions**, zero outer general/decode/prefill paths.
The same raw trace also records six internal general regions: six cold MISS
and twelve warm HIT events, with zero captured packed nodes in those regions.
Outer path counters therefore do not establish absence of internal capture.
Neither set of counts measures GPU synchronization.

Run on an Apple GPU with a resource-enabled production MLX plugin:

```sh
NXRT_MLX_PLUGIN_PATH=/absolute/path/libonnxruntime_mlx_ep.dylib \
ONNXRUNTIME_EP_MLX_TRACE=/absolute/path/fresh-trace.json \
cargo test --release -p onnx-runtime-session --no-default-features \
  --features cuda-13000 --lib \
  executor::native_graph_tests::mlx_whole_packed_moe_matches_unfused_reference \
  -- --ignored --exact --nocapture
```

`cuda-13000` selects the existing binding API version; this test uses MLX and
requires no CUDA device. Serialize the run with the shared host lock. The recorded
Darwin run used the stable fcntl adapter rather than Linux-only `hostlock.sh`.

The raw test log, plugin trace and manifest record the actual result, compiler,
plugin fingerprint and source fingerprint. `python3 verify.py` checks hashes,
the selected test's nonempty successful result, complete claim, and execution
path counts.

One plugin region is not a single GPU kernel or proof of zero host reads. This
fixture does not qualify capture, persistent encoded-weight residency, bounded
whole-layer capacity, asynchronous overlap, OOM replay, a full model, other
encodings or CUDA. It does not change Cached expert placement or its CPU misses.
The external MLX source snapshot is not claimed to reproduce the plugin binary.
