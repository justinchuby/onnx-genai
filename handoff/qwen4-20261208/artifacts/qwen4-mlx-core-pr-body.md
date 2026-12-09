### Summary

Support complete packed routed-expert regions, standard LinearAttention with grouped value heads, and exact ScatterElements ADD across the admitted numeric dtypes.

### Motivation

Qwen4-35B-A3B GGUF graphs use TopK-selected packed expert banks, LinearAttention-29 with more value heads than query/key heads, and integer scatter accumulation. Splitting a packed decode from its GroupedMatMul can expose a very large logical dense bank; rejecting the recurrent/scatter operators also prevents the Native graph from staying on the GPU. These changes support the underlying operator and topology patterns without model dimensions or model-name dispatch.

### Decisions made

- Certify packed decode/view/GroupedMatMul regions atomically after partition refinement, including lexical captures and shared outputs. Decline broken regions rather than materializing expert banks across a partition boundary.
- Carry a device-route proof only from the actual same-scope TopK indices and supported views. Keep full-width bounds validation for unproved routes; unsupported geometry retains its existing checked path.
- Implement standard grouped value-head LinearAttention with FP32 working state and the declared output/state dtypes. Preserve the supported older operator revisions.
- Implement exact INT64 scatter accumulation with bounded integer limbs, avoiding float conversion and premature index narrowing. Reject unsupported update extents clearly and preserve healthy retry.

### Examples or additional notes

Local validation: 26 selected tests covering atomic partitions, actual packed GPU execution, mixed recurrent dtypes/state continuation, and integer/float scatter edge cases; strict Rust lint, release build, and the build without the Native resource SDK pass. The original full Qwen4 checkpoint passed 52 complete-vocabulary output comparisons against Native CPU with ORT unavailable (maximum absolute difference 4.57e-5). This PR does not claim that a weight-bandwidth roof has been reached.

Device-state retention, regional-compilation experiments and kernel tuning are separate work and are not included here.

----

- [ ] Check this box if a human author has reviewed the PR (optional)
