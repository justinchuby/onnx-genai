# Independent Qwen4 text reference

This is a synthetic two-layer H4/stream2/F32 text trunk with seven tokens. It is not a public checkpoint. The GGUF uses the pinned qwen4exp source roles and effective coefficients; the independent implementation reads original tensor bytes with `gguf.GGUFReader` and evaluates the equations with NumPy, without Rust/Native intermediates, ONNX or Torch as expected values.

The two actual Native exports (manually composed backbone and public GGUF Task) used identical original GGUF bytes:

- GGUF SHA-256: `4f2512cd1024717bb0db1a1c9442433a457a7e932cec921dc15f60081a4b353c` (11024 bytes).
- Independent reference SHA-256: `103aaf428fad3962dc59ef0cdbb019f90af2267d64e0a5a3e8a9a563fc47473c`.
- Expected JSON SHA-256: `89060b5aefbe30e542d965444491121f12cfafe5ee34483b3e36c15d6146576a`.
- Each export compared 50 complete arrays: logits, hidden and all eight state tensors over whole prefill and four cached chunks. I64 history is exact; F32 tolerance is `2e-4 * (1 + abs(expected))`.
- Nine independently perturbed controls distinguish EOS, integer wrap, convolution dilation, value-head order, gate activation, rotary grouping, selected-expert normalization and shared-expert gating/output.

`expected.json` contains independently generated values, not a copy of the Native export. The Rust Task test checks the complete output keys, dtype, shape, array length and every value against this data. The committed GGUF pins the actual source of those values.

Use fresh output directories. Export the two Native tests with `NXRT_HYBRID_ORACLE_EXPORT_DIR` and `NXRT_QWEN4_TASK_ORACLE_EXPORT_DIR`, then run `finalize_export.py RAW EXPORT`, `reference.py --gguf SOURCE --native EXPORT --out NEW_DIR`, and `verify_exports.py RUN_DIR`. The independent tools require NumPy and the canonical `gguf` Python package; Native inference does not require ORT. `test_transport.py` checks malformed dtype/value/shape carriers separately.

Native intermediate diagnostics are not exported or claimed compared. Full checkpoints, GPU execution, task-level padding/packing, vision, MTP and a non-rotary tail in this tiny trunk remain separate acceptance scopes. Partial rotary and packed boundaries have their own Native module tests.
