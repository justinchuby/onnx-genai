# Phi-2 original GGUF graph validation

The Rust frontend now builds Phi-2 from original separate Q/K/V, fused QKV with fused bias, or fused QKV with separate biases. Shared typed projection and residual modules preserve original parameters, partial split-half RoPE, the unrotated tail, a shared LayerNorm for parallel attention/MLP branches, and declared FFN widths.

The actual gate passed formatting, strict all-target Mobius Clippy and 78 Native test definitions, including four new Phi-2 definitions and selected dense, Qwen2/3, Gemma, StarCoder2, window, NN and SafeTensors regressions. The F32 fixtures export actual Native cached and whole-prefix arrays with the admitted original GGUF digest. Independent NumPy compares every logits, hidden and KV value, and actual HF compares cached and whole-prefix outputs. Each of the three layouts checked 24 complete Native arrays and 24 HF arrays; maximum absolute error was 4.77e-7. The fixed tolerances were unchanged.

Python Mobius numerically passes the separate and fused-bias layouts. Its exact preflight refusal is retained for fused weights with separate biases; this third layout has successful HF/NumPy and Native/NumPy comparisons. Full-rotary and sequential-residual counterfactuals differ materially. Half/BFloat16 KV and non-fourfold FFN are separate Native/scalar cases, without an HF/Python claim. These are original miniature GGUF graph tests, without tokenizer, public package, real-checkpoint, hosted, GPU or Phi-2 quantization acceptance claims.

From the repository root, use a fresh export directory and the development Python Mobius environment:

```sh
NXRT_PHI2_ORACLE_DIR=/absolute/fresh/phi2 cargo test -p onnx-genai-mobius --test phi2_native -- --test-threads=1
python crates/onnx-genai-mobius/tests/fixtures/phi2_reference.py /absolute/fresh/result --gguf /absolute/fresh/phi2/phi2-separate.gguf --native /absolute/fresh/phi2/phi2-separate-native.json
```

Repeat the Python command with fresh result directories for `fused` and `fused-separate-bias`. `validation.json` and the per-layout receipts record actual counts, same-source hashes, complete-array comparisons, counterfactual sensitivity and the pinned Python Mobius commit. Python is development validation only; production GGUF loading builds the graph directly in Rust.
