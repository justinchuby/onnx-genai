# Real original mixed-quant GPT-2 acceptance

One pinned community conversion of pretrained GPT-2 124M is loaded directly from the original 111285760-byte GGUF, without external ONNX conversion or an ORT runtime. Exact source revisions, complete model SHA and official tokenizer asset Git hashes are in download-source.json. The 149 source tensors contain 98 F32, 31 Q4_K, 12 Q5_K, 7 Q6_K and 1 F16 roles. Geometry is read from the source: 12 layers, hidden width 768, 12 heads of width 64, FFN width 3072, vocabulary 50257 and original context 1024; runtime cap 64 preserves the original position table. The explicit Q6_K output head is distinct from Q4_K embeddings, so actual HF strictly loads untied same-source decoded arrays rather than replacing them with upstream F32 weights.

Eighteen actual HTTP tokenize/detokenize cases match pinned official tokenizer assets, including whitespace, Unicode and both special-token parsing policies. The measured prompt is `The capital of France is`, IDs [464, 3139, 286, 4881, 318]. Actual Native CPU consumes that prefix and then teacher-forces 318, producing two complete 50257-value vocabulary rows. Same-source independent NumPy and actual HF compare every value. The frozen rule is `abs(error) <= 2e-4 + 2e-4*abs(reference)`; every path has zero failed values and argmax 262 on both rows. Native/NumPy maximum absolute errors are 0.0001144409 and 0.0002822876: the latter passes the predeclared relative term, not an invented absolute-only bound. Full observations are in reference-summary.json and the published F32 rows.

Actual raw greedy CLI and Native HTTP buffered/SSE agree for 8 and 16 output tokens. Both HTTP modes consume the measured five-token prompt; SSE emits exactly one final stop=true and closes at EOF, as native protocol specifies. Only the first generated token is independently compared to a full reference row; later trajectory agreement is between the actual product paths, not an independent full 16-token oracle. Captured bodies and CLI output are included.

The actual binary/source/command/exit join is separate from numerical comparison. The reference script deliberately retains native_source_identity_verified=false because supplied rows alone cannot establish execution provenance; acceptance.json joins the actual captured Native process, model FD/SHA and source-fenced build. R1 gitlink preflight and R2 CLI16 local 180-second timeout remain failed records; the bounded R3 continuation reuses only exact-hash-verified successful stages. All processes are cleaned up and source bytes remain unchanged.

The compiled graph still has 48 DequantizePacked plus 48 FusedMatMulBias nodes, one packed output matmul and one packed embedding gather. These measurements do not establish throughput, process RSS ceilings, GPU, browser, media or whole-family support. The run uses a dev Native CPU-only build and one CPU thread; this is correctness evidence, not a benchmark.

## Reproduce

Use the source revisions and asset hashes in `download-source.json`; weights and tokenizer assets are not copied into this repository. The actual Native CPU-only build commands were:

```sh
cargo +1.98.0 build --locked --offline -j1 -p onnx-genai-cli --no-default-features --features native-backend --bin onnx-genai
cargo +1.98.0 build --locked --offline -j1 -p onnx-genai-engine --no-default-features --features native-backend --example native_checkpoint_probe
```

Run the probe against the original model with a fresh output prefix, conservative 4 GiB backing admission and context 64:

```sh
native_checkpoint_probe MODEL FRESH_PREFIX 4294967296 64 464 3139 286 4881 318
```

Capture its stdout, then run `reference-runner/full_gpt2_reference.py` with `--model MODEL --repo-root REPO --inputs-json measured-inputs.json --out FRESH --native-prefix PREFIX --native-stdout STDOUT`. The reviewed Python sources and versions are checked by `source-pins.json`. The runner never downloads replacement F32 weights. The complete measured build, server and generation commands are retained in `acceptance.json`; recorded temporary paths are measurement locations.

The committed numerical observations can also be checked without model execution. From the repository root, run the following with a fresh output path, then repeat with `--reference-dir` pointing to the `hf` directory:

```sh
python scripts/compare_checkpoint_logits.py \
  --reference-dir docs/validation/2026-12-06-gpt2-full/numpy \
  --native-prefix docs/validation/2026-12-06-gpt2-full/native \
  --native-stdout docs/validation/2026-12-06-gpt2-full/native.stdout \
  --atol 0.0002 --rtol 0.0002 --out FRESH_COMPARISON.json
```

This comparator checks complete rows and histories. Actual execution/source provenance is established by the separate process and build records, not by matching rows alone.
