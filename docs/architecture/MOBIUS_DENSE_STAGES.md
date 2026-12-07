# Typed Dense stages, normalization and QKV clipping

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

## Typed normalization and complete-affine QKV clipping

A normalization stage and its affine parameters are separate facts. Optional pre/post slots use `Option<NormalizationWeights>`: `None` skips that normalization stage; `Some(NonAffine)` executes centered LayerNorm without original gamma or beta; `Some(Affine { scale, bias })` consumes the actual original scale and optional bias. The final `DenseWeights.output_norm` uses the same enum and validator, without a separate final-bias field. In this API, NonAffine is admitted for `NormalizationKind::Layer`; RMS still requires its original scale and rejects an additive normalization bias.

```rust
use onnx_genai_mobius::models::dense::NormalizationWeights;

let skipped_stage: Option<NormalizationWeights> = None;
let centered_stage = Some(NormalizationWeights::NonAffine);
let final_norm = NormalizationWeights::Affine {
    scale: "output_norm.weight".into(), // Must name an actual admitted tensor.
    bias: None,
};
```

NN non-affine LayerNorm uses the standard `LayerNormalization` operator with one shared Inline unit scalar, cast to the actual computation dtype when required. The unit is an IR literal, not an original parameter, a source binding, or an H-sized host coefficient vector. Existing head-specific LayerNorm reuses this standardization and applies its original two-dimensional scale. Declared rank/type and known zero feature extent fail before unit emission. Symbolic feature extent remains valid; an actual runtime zero normalization width is rejected by the standard operator, while empty outer groups remain valid.

`CausalAttentionDefinition.qkv_clip: Option<f32>` expresses a symmetric elementwise clip on all three complete Q/K/V affine results. The order is original projection plus bias, optional Clip, optional Q/K normalization, optional rotary, then cache storage and attention. Learned position embeddings, when selected, are applied before the blocks. This consumes fused and separate coefficient layouts without repacking. `None` emits no Clip. Generic `Some(0)` means actual zero clipping; finite nonnegative limits are valid, while negative or nonfinite limits fail during resolution with layer/value context. Projection and absent stages have no QKV clip field.

The original OLMo GGUF frontend uses non-affine LayerNorm for attention pre-norm, FFN pre-norm and final hidden, original gated SiLU FFN roles, canonical adjacent-pair full rotary and a full-vocabulary or genuinely tied original output table. A tied table remains active as the output head for InputsEmbeds. Source `olmo.attention.clamp_kqv` is a different cold contract from the generic Clip option: parse numeric metadata, convert to the actual F32 hparam, reject nonfinite/overflow, then enable clipping only when that converted value is positive. Source zero, finite negative and positive-F64-underflow-to-zero therefore map to None; they must not be mapped to generic Some(0). No original normalization tensors are fabricated.

[Actual OLMo validation](../validation/2026-12-07-olmo1/) records a fresh R165
run: 83 Native passes across seven binaries, 306 complete independent
original-GGUF NumPy comparisons (maximum absolute difference
`1.6689300537109375e-6`), and two prepared Native Engine wrappers covering 11
cases. All ten steps and the owned guard completed successfully; source and
modes were preserved. Shared NN tests cover F32/F16/BF16 and symbolic feature
extent; the three original OLMo sources are F32. Actual HF/custom compatibility
is N/A (zero arrays). R164's cleanup failure and R162's pre-Cargo failure remain
failed attempts, with no partial-pass inheritance. Existing DECI validation
above is historical evidence for its recorded revision. Tiny authored-source
checks do not establish a pretrained checkpoint/tokenizer, arbitrary scaling or
quantization extension, GPU, or performance claim.

## Original Command-R shared normalization and head scales

Command-R maps its original attention pre-norm to affine centered LayerNorm with
the original gamma and no beta. The same normalized incoming hidden feeds both
causal attention and the SiLU gated FFN under `ParallelSharedNorm`; there is no
separate FFN norm. The final hidden norm also consumes its original scale. The
original token table is always the tied full-vocabulary output head and remains
active when requests supply InputsEmbeds. No original normalization parameter
is fabricated, and complete original QKV affines, including optional bias, stay
mapped without a second row permutation.

Optional Q/K centered head normalization is a structural source contract: every
layer supplies both original scale matrices with logical axes `[Q,D]` and
`[KV,D]`, or every layer omits both. Incomplete, mixed or wrongly shaped pairs
are rejected. Each head uses its own centered statistics and scale before
canonical adjacent-pair rotary; a valid explicit even rotary prefix may be
smaller than the head width. This frontend does not infer head normalization
from model depth. Ordinary none/linear rotary is supported; unsupported scaling
or topology facts are refused with source context.

`command-r.logit_scale` is parsed as numeric metadata and converted to finite
F32 before applying the source sentinel. Converted zero, including negative
zero and finite underflow to zero, selects identity. Other finite signed values
multiply only the tied-head logits, leaving hidden states and K/V unchanged.
This differs from the generic Dense API, where an explicit zero logits gain is
an actual zero multiplier.

The authored paired-head fixture has 64 real tiny blocks, matching the upstream
positive paired loading branch; malformed-file admission equivalence is not
claimed. It has a separate source-derived Q/K bias conditioning certificate. It retains the same original
matrices, per-head scales, geometry and fixed comparison interval; this is
candidate-data conditioning, not a runtime normalization change or pretrained
checkpoint evidence. Actual HF/custom compatibility remains unverified. Initial
validation is limited to authored original F32 sources and does not establish
pretrained tokenizer/checkpoint quality, arbitrary Cohere extensions,
quantized-family, GPU or performance coverage.

[Actual Command-R validation](../validation/2026-12-07-command-r/) records 17
selected definitions across five Native binaries, including one source-only
roundtrip/proof test, 2414 complete Native/independent original-GGUF NumPy
comparisons (maximum absolute difference `1.3113021850585938e-5`), and two exact
prepared Native Engine wrappers covering three Command-R and eight retained
dense cases. The source arrays split as 102, 102 and 2210; the 64-layer case
checks hidden/logits plus all 128 real K/V outputs at each of 17 steps. Five,
eight and seven applicable finite controls use the unchanged per-value interval
`0.00015*(1+abs(reference))`. Three head-normalization controls compare the union
of all 64 real key caches; other controls compare logits, and gain controls
require hidden/K/V to remain exactly unchanged. Source generation, independent
raw-payload certification and all-suite NumPy selfchecks were completed before
new Native observations. Tiny authored F32 evidence does not establish arbitrary
coefficient conditioning, bitwise expression identity or actual HF/custom
compatibility; HF comparison count is zero.

## Position-order causality and shared integer history

`CausalAttentionDefinition.mask` selects `CausalMaskPolicy::AppendOrder` or
`PositionOrder`. Append order retains chronological causal masking and its
optional window. Position order admits a key when its actual coordinate is no
greater than the query coordinate. Its optional chronological local window is
intersected with that position mask. It
supplies that mask to Attention with `is_causal=0`, so an additional append-order
triangle does not incorrectly remove equal-coordinate or nonmonotonic keys.
Optional per-head slopes add `-slope*abs(query_position-key_position)` to scaled
attention scores. Generic finite zero or signed slopes are coefficients;
source-specific sentinel rules are resolved by the cold frontend.

Position-order inputs and their single shared history have Int32 elements.
Distance calculation widens both coordinates to Int64 before subtraction and
absolute value, then converts the distance once to F32. This preserves nearby
large coordinates without Float32 coordinate rounding or Int32 subtraction
overflow. Declared Int32 Engine positions are checked before conversion or
generation; out-of-range values are refused rather than silently narrowed.
`PositionEncoding::None` omits position embeddings and rotary transformation.
Learned absolute positions are applied to embeddings before the blocks; rotary
encoding, when selected, follows Q/K normalization within each causal block.

The task exposes `past_position_history` and `present_position_history` as one
global `RecurrentBoundedReplace` state pair, bounded along its sequence axis.
It is not a fake K/V port or a separate history per layer. Its actual length
matches physical cached token count, which is independent of coordinate values
and may lag selected logical tokens. History and K/V form complete atomic state
for commit, cancellation rollback, snapshots, forks and reset. KV-only prefix
restoration and partial rewind are refused because they cannot restore the history.
A named session may retain its complete existing prefix together with the
owned position history; this does not reconstruct state from K/V alone.
The current Native CPU route uses bounded whole replacement; this does not claim
an optimized inplace K/V path, a hard process RSS bound or GPU coverage.

The original MPT cold frontend uses whole original QKV affines, optional original
projection and centered LayerNorm biases, ungated tanh-GELU FFN, optional learned
position embeddings and full or genuinely tied output tables. Source ALiBi
maximum bias and QKV clamp are parsed as finite numeric metadata, converted to
finite F32, and enabled only if that converted value is positive. Converted zero,
finite negative values and positive underflow-to-zero disable them; generic
explicit zero clip still means clipping to zero. Source geometry and head counts
determine the per-head slopes, including the non-power-of-two head tail.
Flattened affine Q/K norms and AWQ activation-scale extensions remain explicit
initial refusals. [Validation](../validation/2026-12-07-mpt/) records 94 Mobius
definitions, 357 same-source independent Native/NumPy arrays (306 F32 and 51 exact
Int32 history arrays), 15 Engine definitions and one Session definition. Engine
checks include complete snapshots, forks, named-session cancellation and healthy
retry against an independent uncancelled session. Three prepared MPT and eight
retained Dense cases cover whole/cache/reset/context refusal and retry. Authored
original F32 sources do not establish pretrained checkpoint/tokenizer quality,
quantized-family, GPU or performance acceptance.
