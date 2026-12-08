# onnx-genai-mobius

Shared model graph construction in Rust, with GGUF as the first input frontend.
The crate builds the existing `onnx-runtime-ir::Graph` and canonical inference
contracts in memory. The caller owns source admission, weight mappings and
execution-provider selection.

Executable GGUF construction starts from `AdmittedGgufGroup`, the canonical
complete group of retained original source mappings. `gguf::resolve(&group,
options, companion)` resolves structural roles and checks declared cold numeric
source requirements against those same mappings. Its `build` method binds the
actual task graph; `gguf::build(&group, options)` is the no-companion convenience.
No path is reopened and no ONNX file or copied coefficient tensor is generated.

`gguf::inspect_headers(&index, options, companion)` is explicitly separate: it
returns `HeaderInspection`, not an executable resolved decoder or `BuiltModel`.
Its graph/facts accessors support structural tooling, and
`unvalidated_source_values()` reports original factor roles whose finite-positive
F32 values cannot be certified from offsets/header facts. `graph_mut()` permits
explicit inspection-only IR rewriting; it does not grant payload admission.

```rust,ignore
use onnx_genai_mobius::{builder::Limits, gguf::{self, BuildOptions, BuiltModel}};
use onnx_runtime_loader::{AdmittedGgufGroup, AdmittedWeightSource, KeyedWeightFile};

fn original_graph(
    sources: &[AdmittedWeightSource], options: BuildOptions,
    max_members: usize, max_header_bytes: usize,
) -> Result<(BuiltModel, Vec<KeyedWeightFile>), Box<dyn std::error::Error>> {
    // sources are existing read-only admitted grants, not header prefixes.
    let group = AdmittedGgufGroup::from_sources(
        sources, max_members, max_header_bytes, || Ok(()),
    )?;
    let module = gguf::resolve(&group, options, None)?;
    let graph = module.build(options.sequence_source, Limits {
        max_nodes: options.max_nodes, max_inline_bytes: options.max_inline_bytes,
    })?;
    // Bind this graph with these same retained original grants at session build.
    Ok((graph, group.keyed_files()))
}
```

`models::dense::resolve` validates shared structural geometry. `DenseDecoder`
retains positional specifications; `lower(effective_context)` produces a borrowed
`DenseForward` module with any context-selected rotary bank fixed once before
nodes are emitted. `CausalLMTask` computes that capacity from its source context
and options and binds public IO. Shared builders accept arbitrary initializer
keys and have no GGUF field or filename conventions. Original factor banks and
whole concatenated gate/up matrices retain their source bindings; only selected
factor roles and actual coefficient consumers become graph initializers.

Granite and original MiniCPM use shared Dense gains: embeddings are scaled once,
each complete sequential attention/FFN branch is scaled before its residual add,
and complete output logits are scaled before any softcap. Original coefficients,
affine biases and tied token/output tables retain their source mappings. Finite
signed gains are supported; generic zero is literal zero. Their GGUF embedding
and residual zero sentinels instead select identity, and Granite's zero attention
scale selects the default attention scale. Logit divisors must have a finite
Float32 reciprocal; invalid or missing required facts are refused explicitly.
Signed attention coefficients lower through standard operations: negative values
negate Q and use their positive magnitude, while explicit generic zero zeros Q
before unit-scale Attention. Positive/default attention and original K/V remain
unchanged, preserving the [ONNX Attention](https://onnx.ai/onnx/operators/onnx__Attention.html)
square-root scaling contract.

MiniCPM's absent historical scalar defaults remain distinct from explicit modern
source values: embedding gain is 12, residual gain is `1.4 / sqrt(original_layers)`,
and logits gain is `original_hidden / 256`. An explicitly authored logit divisor
instead produces its reciprocal. These cold profiles initially cover sequential
pre-RMS SwiGLU, supported original separate/contiguous fused QKV, full conventional
rotary geometry and none/linear scaling. Deepstack, experts, disabled rotary and
other unrepresented topology facts are refused.
[Validation](../../docs/validation/2026-12-06-scaled-dense/) records 113 actual
Native definitions across 15 selected binaries, 510 complete Native/NumPy arrays
(maximum absolute error `1.8358230590820312e-5`) and five Engine source/cache/reset/
context-refusal/retry cases. The 56 freshly re-exported identity artifacts remain
byte-identical; 60 other pinned artifacts are inherited evidence, not rerun.
Actual HF is N/A (zero arrays); full checkpoints, GPU and performance are not claimed.

Original JAIS-2 reuses the shared sequential Dense decoder with affine
pre-attention/pre-FFN/final LayerNorm, plain affine up→ReLU²→affine down, full
split-half RoPE and original MHA/GQA projections. Required norm, attention-output
and FFN biases remain original mapped parameters; optional complete QKV biases
and a genuinely tied token/output table are preserved without Q/K permutation.
The initial profile admits conventional none/linear rotary scaling and refuses
partial/unequal rotary extents, factors, experts, gated FFNs and unrepresented
source facts. [Validation](../../docs/validation/2026-12-06-jais2/) records six
actual Native definitions across JAIS2, Arcee and Orion, 306 complete independent
Native/NumPy arrays (maximum absolute error `2.1569430828094482e-6`) and three
Engine source-owner/whole/cache/reset/context-refusal/healthy-retry cases.
Actual HF custom-source compatibility remains N/A (zero arrays); full-checkpoint,
quantized-family, GPU and performance acceptance are not claimed.

Original DECI uses shared closed attention/finish stages for causal, plain
projection and absent attention, with FFN or preserved input. Per-layer original
head/FFN schedules retain sparse semantic cache ordinals. A zero-FFN causal layer
preserves hidden while still appending real K/V; projection-only attention applies
its original matrix without an output bias. Original separate/whole fused QKV,
complete mapped source extents and genuine tied output tables are preserved.
The initial profile supports pre-RMS SiLU gated FFNs and ordinary none/linear
adjacent-pair rotary. Static/LongRoPE banks, unsupported inactive optional biases,
window/topology extensions and a first zero-query-head global-width schedule are
refused. [Stage design](../../docs/architecture/MOBIUS_DENSE_STAGES.md) explains the
six source cases and explicit typed cache contracts.
[Validation](../../docs/validation/2026-12-06-deci/) records 126 actual Native
definitions across 20 selected binaries, 306 complete independent Native/NumPy
arrays (maximum absolute error `5.245208740234375e-6`) and 11 prepared Native Engine
wrappers with 51 source/cache/reset/context-refusal/retry cases. The additional
DECI dynamic-batch half-cache checks propagate the same independent pre-cast F32
error interval through RNE; no new half-precision atol is introduced, and F32
comparisons remain unchanged. Actual HF/custom sparse-cache compatibility is N/A
(zero arrays); full checkpoints, arbitrary DECI extensions, quantized-family, GPU
and performance acceptance are not claimed.

Original StarCoder uses the existing shared learned-position Dense builder with
centered affine LayerNorm, plain tanh-GELU FFN and sequential residuals. Original
whole fused QKV+bias rows are sliced directly into actual query and KV widths;
learned absolute table indices remain distinct from chronological causal cache
append. Required norm, QKV, attention-output and FFN biases, complete mapped parameter
extents and genuine tied token/output tables remain active, including tied heads
with InputsEmbeds. Unsupported source facts, unused roles and inconsistent
geometry are refused. Shared Dense and existing GPT2 mathematics are unchanged;
generic Linear errors now identify original parameter names, actual shapes and
the required bias output extent.
[Validation](../../docs/validation/2026-12-06-starcoder/) records 16 actual Native definitions across four selected binaries, 306 complete
independent Native/NumPy arrays (maximum absolute error `1.0728836059570312e-06`), and two
exact prepared Native Engine wrappers with three new StarCoder and eight retained
dense source-owner/whole/cache/reset/context-refusal/healthy-retry cases.
Only authored original F32 MQA sources are covered. Actual HF/custom compatibility
is N/A (zero arrays); pretrained checkpoint/tokenizer, additional GQA cohort,
quantized-family, GPU and performance acceptance are not claimed.

Original OLMo (`olmo`) uses typed non-affine LayerNorm for attention/FFN pre-norm
and final hidden, original SiLU gated FFN roles, canonical adjacent-pair full
rotary and complete or genuinely tied original output tables. Declared positive
QKV clipping applies after the complete original affine and before Q/K
normalization or optional rotary. Generic Some(0) means actual clipping to zero; the cold
OLMo source contract instead enables clipping only for a positive F32-converted
hparam, so source zero and underflow-to-zero disable it. No original normalization
parameters are fabricated. [Typed stage details](../../docs/architecture/MOBIUS_DENSE_STAGES.md)
explain final norm slots, scalar units, source ownership and clipping order.
[Actual validation](../../docs/validation/2026-12-07-olmo1/) records 83 Native
passes across seven binaries, 306 complete independent original-GGUF NumPy
comparisons (maximum absolute difference `1.6689300537109375e-6`), and two
prepared Native Engine wrappers covering 11 cases. Three authored F32 sources
cover MHA/defaults, biased fused GQA with positive clipping and linear scaling,
and genuinely tied GQA with source-zero clipping disabled. Actual HF/custom
compatibility is N/A (zero arrays); pretrained checkpoint/tokenizer,
quantized-family, GPU and performance acceptance are not claimed.

Original Command-R (`command-r`) reuses scale-only centered LayerNorm, one
normalized input shared by parallel causal attention and SwiGLU, and a genuinely
tied token/output table, including InputsEmbeds. Optional original Q/K head
normalization requires complete two-dimensional scale pairs in every layer or
none; admission follows the source roles, not a layer-count heuristic. Original
separate or whole fused QKV and optional QKV biases stay source mapped. Adjacent
rotary supports an explicit even prefix and ordinary none/linear scaling. Source
logit scale converts to finite F32 first: zero, including signed or underflow
zero, selects identity; a nonzero signed value scales logits only. Other Cohere
families and advanced rotary/topology extensions are outside this cold profile.
Evidence is limited to authored F32 sources; pretrained checkpoint/tokenizer,
quantized-family, GPU and performance acceptance are not established.

[Actual validation](../../docs/validation/2026-12-07-command-r/) records 17
selected definitions across five Native binaries, including one source-only
roundtrip/conditioning-proof definition; 2414 complete Native/independent NumPy
array comparisons (maximum absolute difference `1.3113021850585938e-5`); and two
prepared Native Engine wrappers covering 11 cases. Three authored F32 sources
cover default MHA with source-zero gain, biased fused GQA with partial rotary,
linear scaling and negative gain, and 64-layer paired-head GQA with a separately
certified conditioned original Q/K bias source. Independent raw-payload
certification and all-suite NumPy selfchecks preceded the new Native
observations. Actual HF/custom compatibility is N/A (zero arrays).

Original MPT (`mpt`) maps its whole original QKV, optional projection and
LayerNorm biases, ungated tanh-GELU FFN, optional learned position table and full
or genuinely tied output head through the shared Dense builder. Position-order
causality uses actual Int32 coordinates; optional ALiBi uses their absolute
distance after widening to Int64, with one conversion of the distance to F32.
Source ALiBi and QKV clipping enable only for positive converted F32 metadata;
source zero, finite negative values and underflow-to-zero disable them.

One bounded Int32 position history is shared across layers and committed with
K/V as complete state. Its length counts physical cached tokens, independently
of coordinate values. Complete snapshots, forks, reset and cancellation preserve
that state together; KV-only prefix reuse or partial rewind cannot reconstruct
it and are refused. Native CPU uses bounded whole replacement, with no optimized
inplace KV or GPU claim. Flattened affine Q/K norms and AWQ activation-scale
extensions remain explicitly unsupported in this initial cold profile.
Authored F32 sources do not establish pretrained checkpoint/tokenizer quality,
quantized-family, GPU or performance acceptance.
[Validation](../../docs/validation/2026-12-07-mpt/) records 94 Mobius definitions
across seven test programs, 357 independent Native/NumPy comparisons (306 F32 and
51 exact Int32 history arrays), 15 Engine definitions and one Session definition.
The prepared Engine wrappers cover three MPT and eight retained Dense cases.
Named-session cancellation restores complete state; an existing complete prefix
may be retained together with its history. The archive distinguishes completed
Native evidence from the disk-interrupted run and the separately completed
Engine/Session checks.

Modeling uses graph-owned `Value` handles with automatic intermediate names,
graph-independent `Parameter` descriptors and composable Rust `Module::forward`
methods. Tasks alone bind external IO names. `nn` supplies Linear, norms,
activations, non-residual MLPs and routed expert-bank composition; repeated
calls and cross-graph realization reuse descriptors without stale SSA values.

GGUF routing uses explicit typed architecture frontends, declared per-layer
geometry, normalization and activation topology, source-preserving projection
layouts and state contracts. Detailed family evidence and limitations appear
below; an unrecognized architecture is never treated as another family by name.
Packed weights retain their physical encoding for Native operators. Unsupported
architecture, source fields and tensor semantics fail explicitly. Other GGUF architectures,
additional input frontends and full companion-component coverage remain work.
Shared CLIP + two-affine MLP and embedding modules also execute through paired
Engine and HTTP/Hub paths. Complete source groups preserve a metadata-only first
shard and original per-file tensor storage; read-only sources need no generated
ONNX or metadata artifact.

The previous `graph_recipe` implementation is a transitional regression oracle.
Engine direct GGUF loading uses typed builders and the admitted source; it needs
no writable conversion cache or generated graph/metadata files.

The tests include independent scalar full-output checks, authored Q4 levels,
actual Python Mobius/NumPy golden data and an explicit SafeTensors consumer of
shared semantic roles. Fixtures and provenance are inside the crate archive.
Qwen2 tests compare all logits, hidden and KV over full prefill and cached
decode, F32 and representative Q4 weights, and F32/F16/BF16 KV. The same original
GGUF also has independently executed Python Mobius/NumPy references; see
[Qwen2 provenance](tests/fixtures/QWEN2_PROVENANCE.md). Public Engine tests cover
read-only source/no-Disk loading and real-forward cancellation with owner-local
rollback and healthy retry. These are small authored CPU cohorts, not arbitrary
real-weight, CLI, device or complete-family acceptance.

Qwen3 has separate full-output Native scalar/Q4 tests, a same-original-GGUF
Python/NumPy comparison and public Engine owner/cancellation acceptance. Its
[provenance](tests/fixtures/QWEN3_PROVENANCE.md) distinguishes the exported
primitive fixture with biases from the separate bias-free Engine fixture.
Neither is evidence of arbitrary Qwen3-family, CLI or device parity.

The SafeTensors case supplies its structural definition explicitly; automated
checkpoint configuration import is separate work.

Run `cargo test -p onnx-genai-mobius` in the workspace. Prepublication standalone
archive checks use exact local dependency patches when workspace development
versions are not yet in the registry; those checks do not publish a package.

Port reference: [Microsoft Mobius](https://github.com/onnxruntime/mobius), source
revision `a311ab3f00462ad49c1f57228b145c5851fe369e`. See NOTICE for its MIT
license and Copyright (c) 2026 Microsoft Corporation.

Plain F16 and BF16 weight storage has separate Native scalar acceptance in
`plain_float_weights_native`: actual GGUF tensor types 1/30, mixed tensor roles,
nonuniform norm scales and tied output. These cases keep KV in F32 so they
measure weight storage independently of the KV dtype tests. They check original
storage bytes and mappings as well as full logits, hidden states and cached K/V.
This is small-fixture CPU evidence, not arbitrary real-weight/device parity.

GGUF `F8_E4M3` (type 43) is supported for selected-row embedding lookups.
The table stays in its original one-byte-per-element storage; only selected
rows are converted to the compute dtype. FP8 projection weights, including
a tied FP8 output head, are not supported.

Gemma has independent full-output scalar/Q4 controls, a same-original-GGUF
Python/NumPy golden and public Engine owner/cancellation/no-Disk tests. The
[provenance](tests/fixtures/GEMMA_PROVENANCE.md) scopes the actual Python fixture
to hidden64 (exact gain8). A separate hidden32 Native/IR control requires the
unrounded sqrtf32 gain bits rather than Python's rounded5.66. This is not
Python parity for non-square hidden widths or evidence for Gemma2/Gemma3.
Gemma2 has separate acceptance below; broader architecture and mmproj coverage remain unfinished.


Qwen3MoE adds actual expert-major gate/up/down banks and F32 router computation:
full softmax, TopK, selected-probability renormalization and weighted expert
outputs. Its Q/K RMS, split-half RoPE, GQA and KV precision reuse the shared
causal decoder. Packed banks preserve original encoded storage. Modeling uses standard
`DequantizePacked` with `GroupedMatMul`/`Gather`; execution-provider fusion
selects optimized kernels from those structural operations. Shared experts and unconsumed topology facts reject
explicitly. This is a bounded routed profile, not all MoE families.

An earlier source-primitive cohort passed all 86 Native crate tests with ORT
unavailable and no ignored tests. This includes actual parameter geometry,
standard-op routed MoE, grouped residual F16/BF16 stage rounding, stateful n-gram
lookup, causal convolution and grouped selection, as well as the earlier dense,
CLIP and embedding primitives and four
[Qwen3MoE primitive tests](tests/qwen3moe_native.rs). Independent pinned Python
Mobius checked the same original authored F32 GGUF on 15 logits/full-KV arrays
(maximum absolute error `1.1920928955078125e-6`); independent NumPy supplies all
18 arrays including hidden state. The same-original-GGUF
[Native reference test](tests/python_dense_native.rs) also passed in that
86-test cohort, comparing the committed logits/hidden/KV arrays. Its
[provenance](tests/fixtures/QWEN3MOE_PROVENANCE.md) records source/NPZ identities,
all shapes/chunks and the distinction between Python observations and NumPy
hidden references. The fixture has four authored experts and no tokenizer;
it is a tensor/model reference, not an end-to-end checkpoint or HTTP claim.

Default graph construction targets ONNX opset 29. `nn` modeling authors standard
operators and explicit original-storage decoding, rather than provider-fused
operators; optimized selection belongs to execution-provider structural fusion.

Qwen4's `qwen4exp` frontend builds the dense-valid B1/F32 text trunk using
shared conditioned n-gram, gated-delta, QSA indexer/selection, routed/shared FFN
and hyper-connection modules. Actual Native backbone and public GGUF Task
exports were independently compared to NumPy on the same original synthetic
GGUF: 50 complete arrays per export across whole prefill and four cached
chunks, including all eight state tensors. See
[the reproducible reference](tests/fixtures/qwen4/PROVENANCE.md). The Task test
also checks the committed independent arrays on ordinary Cargo runs.

Canonical state carries actual I64/nonzero seeds and bounded whole replacement;
Native Engine tests cover cached execution, original-mapping ownership and
cancellation after a real forward with healthy retry. Hub tests cover a missing
shard followed by complete download, load and buffered/SSE generation. The IQ4
ngram test validates selected-row fusion under a limit that rejects a genuinely
observable full decoded table; this is not a process RSS ceiling.

Qwen4 vision, MTP, task-level padding/packing and GPU acceptance remain open.
Full-checkpoint Native CPU acceptance is recorded separately below. Other GGUF architectures, arbitrary companion formats and multimedia remain work. The
earlier 86-test receipt is scoped historical evidence; later code requires its
own tests. No architecture aliases or unsupported-declaration fallback imply
support.

StarCoder2 now reuses LayerNorm, plain GELU MLP and a portable local causal mask. Its explicit-window profile has independent same-source HF/NumPy comparison on24 full Native arrays and public Engine text/cache/cancellation acceptance. The committed [reference](tests/fixtures/starcoder2/PROVENANCE.md) is exercised by ordinary Cargo tests. LLAMA's explicitly declared uniform window reuses this mask and has scalar Native coverage with nonconsecutive RoPE positions and three KV dtypes. Missing StarCoder2 window metadata is refused; full checkpoint, GPU and broader architecture coverage remain work.

A separate [mixed-storage Qwen4 reference](tests/fixtures/qwen4_mixed/PROVENANCE.md) executes original Q4_K, Q8_0, IQ4_NL, BF16 and F32 weights together. Independent NumPy validates50 complete Native output/state arrays; public Engine tests cover its tokenizer/template, cached execution and cancellation/retry. The frozen original source and full expected arrays are ordinary Cargo regressions. This remains a bounded synthetic CPU cohort with equal QSA/index/rotary widths; unequal-width geometry has the separate cohort below, and does not itself establish full-checkpoint acceptance.

The [unequal-width cohort](tests/fixtures/qwen4_unequal/PROVENANCE.md) independently checks60 Task arrays and3 observable indexer arrays for attention256/index128/rotary64 with GDN8, including cached group-phase boundaries and nontrivial ranking. Complete source-group interpretation also honors split-zero version/alignment for omitted member metadata while retaining strict standalone validation. The real pinned882-tensor Qwen4 Q4_K_M headers construct an11,686-node graph; full-weight execution is covered by the separate checkpoint evidence below.

Phi-2 uses original separate/fused QKV, partial split-half RoPE and a parallel shared-LayerNorm residual through the same dense decoder. Independent scalar/HF and applicable Python comparisons cover original F32 fixtures, complete states and cached execution; [validation](../../docs/validation/2026-12-05-phi2/) records the exact scope.

Gemma2 adds original folded RMS scales, attention/output softcaps and alternating local/global attention through shared typed NN modules. A selected `--hf-config FILE` may supply a missing attention scale only after validating original geometry, context, rotary, normalization, caps and schedule. No model-size guess or automatic config discovery is used. Config bytes/presence bind prepared and cache identity. [Validation](../../docs/validation/2026-12-05-gemma2/) distinguishes tiny actual Native/scalar/HF cohorts from original 9B/27B header-only graph construction. The two real-header configs are explicitly Google-derived fact fixtures, not downloaded official HF JSON; full-weight Gemma2 and GPU execution are not claimed.

The separate [full Qwen4 Native CPU acceptance](../../docs/validation/2026-12-05-qwen4-full-native/) executes the pinned original 35B-A3B Q4_K_M checkpoint, compares complete logits with an independent reference, and exercises CLI and server generation. Its arithmetic profile, exact prefixes and limits are scoped there; earlier synthetic cohorts and header-only probes remain separate evidence.

GPT-2 reuses the dense decoder with a typed learned-absolute position policy. Original fused QKV, affine norms, declared FFN width and tied/untied heads bind without a second Conv1D transpose or source rewrite. A load cap bounds live state while the complete original position table remains available; position IDs are independent of the KV append clock and negative wrapping is rejected. [Validation](../../docs/validation/2026-12-05-gpt2/) covers 92 Native regression definitions, whole/cached/InputsEmbeds complete arrays for four authored F32 sources, and direct HF comparisons for the two sources without optional output bias. The head-bias extension has Native/scalar/NumPy evidence only. F16/BF16 KV boundaries have separate Native/scalar coverage. No full-checkpoint, tokenizer/generated-text, quantized-GPT2, Python Mobius or GPU parity is claimed; the GELU-form wrong control is explicitly nondistinguishing at the existing tolerance.

Qwen3.5 dense/MoE GGUF uses a shared sequential backbone with original attention/Gated-Delta schedules, merged/separate projection pairs and routed/shared expert banks. State ports reuse the Qwen4 contract; kernel1 carries a genuinely empty convolution history. [Validation](../../docs/validation/2026-12-05-qwen35/) covers 108 Native definitions and five authored F32 cohorts, each with 204 complete Native/NumPy and direct actual-HF arrays across whole, cached and InputsEmbeds execution. The ratio3 value/key-head and nonperiodic schedule cases distinguish gate/layout/L2/rotary/norm wrong controls. Full Qwen3.5 checkpoints, quantized weights, tokenizer/generated-text, padding/packing and GPU acceptance remain separate work.
The same five Qwen3.5 profiles additionally pass real Native Engine load, metadata validation, whole/cached logits, committed lengths, actual recurrent snapshots (including kernel1 zero-length conv state), reset and healthy context-policy retry. A test-only WordLevel tokenizer header preserves every original tensor and default source hash; this is Engine admission/cache evidence, not production-tokenizer or generated-text acceptance.

Qwen3Next adds original per-key grouped QKVZ and beta/alpha rows alongside the already-converted separate QKV/Z layout. A shared GroupedProjection reads one original affine and rearranges activation fields; source coefficients are never repacked or permuted again. [Validation](../../docs/validation/2026-12-05-qwen3next/) covers 114 Native definitions, three authored F32 sources with 612 complete Native/NumPy and 612 direct HF arrays, plus actual Engine whole/cache/reset/retry and K1 zero-history snapshots. Existing Qwen3.5 sources and Native outputs remain byte-identical. This does not establish full-checkpoint, quantized-Next, production tokenizer/generated-text, multimedia or GPU parity; the Python default zero-L2-epsilon profile is not a positive numerical oracle.

GPT-NeoX imports original contiguous fused QKV coefficients with explicit dual-norm parallel or sequential residuals, original biases and partial/full rotary width. It uses the shared dense decoder; coefficients are not permuted again. [Validation](../../docs/validation/2026-12-05-gptneox/) records 118 Native definitions and three authored F32 MHA profiles with complete Native/NumPy and direct HF arrays. The reference explicitly uses tanh GELU (`gelu_new`), matching GGUF; default HF/Python ERF, Japanese NeoX and real checkpoints are not validated. GQA and half KV are separately scoped Native/scalar tests.

StableLM imports original sequential or shared-norm parallel residuals, separate/fused QKV and independent optional original per-head centered LayerNorm scales for query and key. `QueryKeyNorm::PerHeadLayer` takes both original tensor names; `PerHeadLayerSingle` takes one original tensor name and an explicit query or key side. A shared HeadLayerNorm preserves [heads,width] coefficients and emits bounded scalar/shape literals. [Validation](../../docs/validation/2026-12-06-stablelm/) records 122 Native definitions, eight authored F32 same-source NumPy/HF cohorts and a separately scoped missing-FFN-bias Native/scalar cohort; `stablelm_native` also tests query-only and key-only scales against the scalar oracle. This is not full-checkpoint, quantized-StableLM, tokenizer/generated-text, Engine/server or GPU validation.

Qwen2MoE reuses shared causal attention and routed/shared FFN modules, preserving unnormalized selected routing weights, absent Q/K normalization and the original scalar sigmoid shared-expert gate. Separate/fused original QKV and expert banks remain source-backed activation views. [Validation](../../docs/validation/2026-12-06-qwen2moe/) covers 126 Native definitions and four authored F32 sources with complete Native/NumPy and actual HF arrays; prior Qwen3.5/Next/NeoX/StableLM source and Native observations remain byte-identical. This does not validate full checkpoints, quantized Qwen2MoE, production tokenizers/generated text, Engine/server or GPU.

OLMo2 uses the shared dense decoder with explicit absent pre-norms, original branch post-norms and full-projection Q/K RMS before head reshaping. Four optional typed normalization slots replace the old split scale/bias fields in all callers, without aliases. [Validation](../../docs/validation/2026-12-06-olmo2/) records 130 Native definitions and separate/fused authored F32 sources with complete same-source NumPy/HF arrays and distinct Q/K widths. Prior source and Native output bytes remain identical. This does not establish OLMo3/SWA, real checkpoints, quantized OLMo2, production tokenizers/generated text, Engine/server or GPU parity.

[Original-source Engine acceptance](../../docs/validation/2026-12-06-dense-engine/) executes eight authored NeoX/StableLM/Qwen2MoE/OLMo2 cases and retains eight Qwen3.5/Next profiles through actual Native preparation, metadata, whole/cache/reset and typed context refusal followed by healthy retry. All 130 Mobius regressions and 54 prior source/Native output files remain unchanged. Tokenizers here are explicit seven-token test fixtures, not pretrained tokenizer or full-checkpoint evidence.

[Real GPT-2 Q4_K_M acceptance](../../docs/validation/2026-12-06-gpt2-full/) loads one pinned 111 MB original mixed F32/Q4_K/Q5_K/Q6_K/F16 checkpoint through Native CPU. Eighteen production tokenizer/HTTP round trips match official tokenizer assets; two complete vocabulary rows match same-source independent NumPy/HF under a frozen absolute-plus-relative rule, and actual CLI/HTTP buffered/SSE agree at 8/16 output tokens. The explicit Q6_K output head stays distinct from Q4_K embeddings. This is one checkpoint, not all-GPT2/GPU/performance coverage;48 graph DequantizePacked nodes remain, so not all coefficients are streamed.
