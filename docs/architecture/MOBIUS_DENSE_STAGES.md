# Typed Dense stages and original DECI schedules

The shared Dense builder represents each layer with a residual policy, an attention stage and a finish stage. Attention is causal, a plain projection, or absent. Causal and projection payloads own their normalization and actual geometry; absent attention has no dangling attention fields. Finishing is a complete FFN or preserved input. Large payloads use owning boxes. Parallel residual policies still require their existing complete causal/FFN topology; incompatible combinations fail during resolution. There is no runtime architecture branch or legacy layer-weight alias.

For the supported original DECI profile, let `x` be incoming hidden, `A` causal attention including its output affine, `P` the original plain output matrix, and `F` the SiLU gated FFN including pre-FFN RMS normalization:

| Query/KV heads | FFN width | Hidden result | Cache effect |
| --- | --- | --- | --- |
| both positive | positive | `r+F(r)`, `r=x+A(norm(x))` | append real K/V |
| query positive, KV zero | positive | `r+F(r)`, `r=x+P(norm(x))` | none |
| both zero | positive | `x+F(x)` | none |
| both positive | zero | original `x` | append real K/V |
| query positive, KV zero | zero | original `x` | none |
| both zero | zero | original `x` | none |

The projection-only branch does not apply an output bias. A causal zero-FFN stage preserves hidden while keeping real K/V outputs; its unused output projection is not emitted. The logical original tensor inventory remains complete, while each emitted coefficient retains its original mapped identity and extent. The initial cold profile refuses present inactive optional biases with source context rather than ignoring arbitrary roles.

Typed state ports carry original semantic layer ordinals. Causal layers 0 and 3 therefore expose states 0 and 3 even when physical cache storage is compact. Canonical contracts retain actual cache dtype, symbolic batch, literal empty seed, prefix reuse, recurrence, update, snapshot/fork and forbidden aliasing. Runtime code does not infer layer IDs from tensor names.

The initial DECI frontend reads scalar-or-array head/FFN schedules, original canonical adjacent-pair Q/K rows, equal global key/value/rotary width, ordinary none/linear RoPE and a full-vocabulary or genuinely tied output head. Its first query head count must establish primary global geometry. Static/LongRoPE factor banks, unsupported window/topology facts and inactive optional biases remain outside this profile.

[Actual validation](../validation/2026-12-06-deci/) records 126 Native definitions across 20 binaries, 306 complete independent original-GGUF NumPy comparisons (maximum absolute difference `5.245208740234375e-6`), and 11 prepared Native Engine wrappers producing 51 cases. Three DECI sources retain cache ordinals `[0,1,2]`, `[0,3]` and `[0]`, giving 136, 102 and 68 arrays. Finite controls test wrong rotary layout, FFN-only residual, zero-FFN hidden updates and live cache-only K/V where applicable; compacted IDs are a structural negative, not a logit sensitivity claim.

The shared optional-stage wrapper covers F32/F16/BF16 cache, dynamic batch, TokenIds/InputsEmbeds and whole/cached execution. Additional DECI dynamic-batch half-cache checks propagate the unchanged independent pre-cast F32 error interval through RNE storage conversion, including exact representability and signed-zero checks. No new half-precision atol is introduced; rounded scalar attention and F32 comparisons remain unchanged. These internal combinations are not separate test definitions. Actual HF/custom sparse-cache compatibility is N/A, with zero HF arrays. Tiny authored-source evidence does not establish full checkpoints, arbitrary DECI extensions, quantized-family, GPU or performance acceptance.
