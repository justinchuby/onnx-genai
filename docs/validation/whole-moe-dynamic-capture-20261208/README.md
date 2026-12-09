# Dynamic whole-MoE capture recovery on M1 Max

The actual nxrt Session test keeps one dynamic graph and one MLX session alive
across token-row counts `3, 3, 5, 3, 5, 3`. Router inputs, activations and valid
Q4_0 encoded-bank bytes change between runs. Every output shape and every
nonzero output value is compared against the unfused CPU reference; the target
plugin has CPU fallback disabled. This is a correctness and capture-structure
qualification, not a performance measurement.

The dynamic graph is formed by comparing otherwise identical three-row and
five-row fixtures. Only dimensions that change become token or token*top-k
symbols. Expert and bank extents remain static, and Reshape shape operands
already derive token counts at runtime. The source-retention assertions require
both GroupedMatMul/DequantizePacked nodes, TopK and ReduceSum in one EP partition.

With MLX #189, internal regional events are exactly:

| Rows | Cache | Result |
| --- | --- | --- |
| 3 | MISS | Capture the 30-node packed region |
| 3 | HIT | Reuse capture with new data |
| 5 | NA | Typed Host-data deferral; execute eagerly on MLX |
| 3 | RETRACE | Rebuild the retired native closure family |
| 5 | NA | Previously declined signature skips capture |
| 3 | HIT | Healthy small signature still reuses capture |

The first deferral prints an MLX C closure error because the trace callback
returns nonzero; the regional event retains its typed Host-data cause and the
Session run succeeds through the existing permitted eager path. The second
five-row call skips that failed trace. Genuine native errors are not covered by
this deferral permission. No global error handler or retry policy was changed.

This dynamic source has 31 claimed nodes, with the 30-node packed internal
region and a runtime Shape tail outside it. The fixed-shape fixtures instead
fold Shape and capture their entire 30-node source. The outer dispatcher still
reports eager; neither result means one GPU kernel, bounded physical residency,
safe OOM replay, or full-model speedup. Cached expert placement is unchanged.

Validation used Rust 1.100.1, the serialized Darwin host lock and the plugin
fingerprint in manifest.json. Strict release Clippy passed. All three exact
ignored GPU tests ran in separate fresh processes, with the fixed and mutable
three-row cases also checking MISS/HIT/HIT. Run `python3 verify.py` to check
archived hashes, non-vacuous test outcomes, partition claims and capture events
without a GPU. Reproduce with NXRT_MLX_PLUGIN_PATH pointing to the rebuilt
#189 library and ONNXRUNTIME_EP_MLX_TRACE set to a fresh path per process; run
the exact test names recorded in each log with `--ignored --exact --nocapture`.
