# Fixed encoded banks in a whole-layer MLX partition

Two GPU tests share one implementation, plugin and coarse resource configuration:
a governed 256 MiB Host domain and 16 MiB scopes for Weights, SessionWorkspace
and StepWorkspace. Both require one actual plugin partition, with no CPU fallback,
retaining TopK, two DequantizePacked nodes, two GroupedMatMul nodes and ReduceSum.
Basic constant folding does not expand the Q4_0 banks into decoded initializers.

The mutable control changes encoded bank inputs every Run. The fixed arm stores
the original two encoded banks as immutable initializers and supplies only X and
router at runtime. X and routing membership change over three runs in both arms.
Each complete output is checked against the unfused CPU graph using the existing
MoE tolerance, with a negative control that a zero output cannot satisfy.

On M1 Max / Rust 1.100.1, both selected tests passed. Each trace claims 30/30 nodes
in one partition and records three outer eager executions. Both also contain six
internal general regions: six cold MISS and twelve warm HIT events, with zero
captured packed nodes. This corrects interpreting an outer `path_general=0` as
absence of internal compilation. The remaining whole-layer capture question is
about the eager gaps, including routed packed projections, not every operation.

The fixed arm records six scoped runtime input wraps (X/router over three runs),
versus twelve in the mutable control (X/router/two banks). Its managed-wrap byte
counter is zero, versus 62,208 for the mutable control. These counters describe
runtime wrapping through these code paths: they do not include all cold initializer
setup or prove zero copies, physical GPU residency, PCIe/DRAM traffic, bounded
process RSS or speedup. The fixed source bank payload totals 20,736 encoded bytes.
Both runs copy out 2,304 output bytes. No performance timing is claimed.

Run the two tests in separate processes, serially under the shared host lock,
using a resource-enabled plugin and fresh trace filenames:

```sh
NXRT_MLX_PLUGIN_PATH=/absolute/path/libonnxruntime_mlx_ep.dylib \
ONNXRUNTIME_EP_MLX_TRACE=/absolute/path/fresh-trace.json \
cargo test --release -p onnx-runtime-session --no-default-features \
  --features cuda-13000 --lib \
  executor::native_graph_tests::mlx_whole_packed_moe_reuses_fixed_encoded_banks \
  -- --ignored --exact --nocapture
```

For the mutable control replace the test name with
`executor::native_graph_tests::mlx_whole_packed_moe_matches_unfused_reference`.
The binding API feature selects no CUDA device for these MLX tests.
`python3 verify.py` verifies the archived raw logs/traces and both path counters.
The manifest fingerprints the exact test binary, source and plugin. This is a
fixture qualification, not full-model, external-mmap, capacity-exhaustion,
async-overlap, safe replay or CUDA qualification. Cached expert placement is
unchanged. The external MLX snapshot is not claimed to reproduce this binary.
