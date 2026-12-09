# Mobius architecture coverage

This is a source and evidence inventory at the revisions below, not a promise
that every GGUF using a listed architecture is executable. GGUF is an input
frontend; the Rust dense topology and semantic tensor roles are shared with
other keyed-weight formats. The goal remains complete GGUF architecture and
companion-component coverage, including newer upstream additions.

## Reference census

| Inventory | Canonical names | Meaning |
| --- | ---: | --- |
| Python Mobius `a311ab3f00462ad49c1f57228b145c5851fe369e` | 148 | Actual `iter_arch_specs()` results, plus 6 aliases (154 dispatch spellings) |
| Python's pinned llama.cpp census `8d9af256337d1a501250f9bbf4c0859a654bddd6` | 147 | The reference registry adds the separately pinned `qwen4exp` artifact route |
| llama.cpp `b12974`, `src/llama-arch.cpp::LLM_ARCH_NAMES` | 185 | Excludes the `UNKNOWN` sentinel; includes `clip`, a quant-only projector stub |

The newer [llama.cpp revision `aa16847d7c49`](https://github.com/ggml-org/llama.cpp/tree/aa16847d7c49c1094d076dc8e1cdd2413b485a98)
also declares architectures such as Gemma 4, DeepSeek 4.1, GLM5-Next and
LFM3. Their presence upstream is not evidence that Rust Mobius executes them.
In particular, the Rust text frontend does not currently dispatch these
architecture names.

The cached `ggml-org/Qwen4-35B-A3B-GGUF` revision
`a13293c9b6e09d4a3d767b3f5cad8e0b8491eb11` has a three-member Q2_K
text checkpoint. Its headers declare 882 tensors: 324 F32, 304 Q8_0,
80 Q2_K, 40 Q4_K, 133 BF16 and one IQ4_NL. This is a header inventory,
not an execution or accuracy result for that checkpoint. The IQ4_NL
per-layer token table alone has logical shape `[160003584, 128]`;
decoding it in full is not a viable substitute for selected-row execution.
A header-only CPU graph rewrite selects packed grouped matmuls for all
80 Q2_K and 40 Q4_K expert banks and selected-row gather for that IQ4_NL
table. It also retains 303 full-tensor Q8_0 `DequantizePacked` nodes with
about 8.4 GB of aggregate logical F32 outputs, including the output head.
Those are graph sizes, not measured peak memory; this plan neither validates
execution nor establishes an all-weights-packed execution path. The
header-only rewrite has no payload bytes, so it cannot establish which
additional fusions occur with mapped weights.

On macOS aarch64, one Native CPU run of that checkpoint used token IDs
`[1000, 1007]`, then teacher-forced `1007`, with context limit 32. The
compiled graph had 303 Q8_0 block matmuls, 80 Q2_K and 40 Q4_K grouped
matmuls, two packed gathers and no full `DequantizePacked`. The process
completed both forwards and reported 29,900,587,008 bytes maximum RSS
(`/usr/bin/time -l`; includes file-backed residency). This is one run,
not a performance benchmark.

The same histories evaluated by llama.cpp CPU build 12970 (`2d4f84836`,
four threads) produced the same greedy IDs, `77` and `220`. Comparing
llama.cpp's pre-sampling top-20 log probabilities with the softmax of the
Native complete logits gives maximum absolute differences of 0.451 and
0.547, with 18 of 20 top IDs shared at each position. A second llama.cpp
run reused the two-token prefix (`cache_n=2`) and produced the same
differences for cached decode. These observations do **not** establish
numerical parity. Subtracting the shared top token from each implementation's
values removes any softmax normalizer from the comparison: the maximum
absolute pairwise logit-gap differences are 0.481 and 0.578. The explicit
token IDs and this result rule out tokenization and a softmax offset; runtime
settings and the first divergent operation were examined separately below. Load
averages at Native startup were approximately 3.59/4.54/5.83.

A controlled rerun used the same original shards, token IDs and queried
positions, four CPU workers, context 256 and F32 KV. A CPU-only build of
llama.cpp `2d4f84836` (no Flash Attention, device offload, or weight
repacking) exported complete logits directly, without a sampler. Native
still selected `77` and `220`; it differed from the F32-KV reference by
0.172 and 0.185 RMSE over the complete vocabulary. Switching only llama.cpp
KV storage from F32 to F16 changed its own logits by 0.223 and 0.168 RMSE,
so the cache setting matters, but matching it does not remove the gap.
The Native compiled graph still had 303 Q8_0 block matmuls, 80 Q2_K and 40
Q4_K grouped matmuls, two packed gathers and no full `DequantizePacked`.

In the two-token prefill trace, token embedding and selected PLE rows
matched exactly, and the first attention stream normalization matched to
within `1.53e-5` maximum absolute error. The first material difference
observed was `blk.0.hc_attn_down_inject.weight`, a Q8_0 projection before
any cache read: after stream scaling its two rows differed by 0.0716 and
0.0506. An independent dot product over the original weight blocks matched
Native within `1.19e-4` using F32 activations and matched llama.cpp within
0.00150 using Q8_0 activations. This identifies a precision-policy difference,
not an incorrect Native unpack. Replacing only this projection's output in
llama.cpp with the independent F32-activation result lowered the full-logit
RMSE against Native to 0.165 and 0.157. The intervention changed the final
logits but did not close the gap.

For direct Native CPU execution of bare GGUF, dense packed Q8_0 projections
now default to GGML-style Q8_0 activations: per-block reciprocal
quantization, nearest-even integer codes, FP16 scales and scaled integer
dot products over the original weight bytes. If a finite activation block
would overflow its FP16 scale, the automatic mode uses a streamed F32
projection for that call. Explicit quantized modes still reject overflow.
The GGUF importer sets `pkg.nxrt.model_source=gguf` on the graph; the Native
CPU optimizer still requires the packed MatMul pattern. Untagged ONNX graphs,
expert-bank arithmetic, other devices, and imported parameter-overlay bases
keep their existing behavior. A GGUF tag never overrides the overlay F32
base contract.
The block reduction order can differ from llama.cpp's ISA-specific kernels;
this mode does not promise bitwise equality.

With the same macOS aarch64 checkpoint and four-worker F32-KV setup, all
303 dense Q8_0 projections selected this arithmetic. The plan retained
120 packed expert projections, two packed gathers and no full
`DequantizePacked`. Across all 248,320 logits per row, prefill RMSE against
llama.cpp fell from 0.1723 to 0.1169 and cached decode from 0.1849 to
0.1449. Maximum absolute error fell from 1.149 to 0.604 in prefill but
increased from 1.021 to 1.058 in cached decode. Both greedy IDs remained
77 and 220. The run held the shared host lock; load averages at its
boundaries were 3.33/3.90/3.45 and 5.56/4.81/3.86. This is a numerical
comparison, not a throughput measurement or evidence of full parity.

The first projection's post-scale maxima fell to `3.81e-6` and `0.001244`
in the two prefill rows. Feeding each runtime's captured normalization
output through the same pinned GGML quantizer changed zero packed bytes in
the first row and one byte in the second. The latter alone reproduced
`0.001243` of maximum post-scale error; running the same-input GGML dot
agreed with Native within `1.53e-5`. The larger residual after this
projection is therefore explained by upstream normalization rounding
crossing a quantization boundary, not by the weight unpack.

Same-input layer-zero controls found two more arithmetic differences.
For `ssm_beta_alpha`, using captured activations and original BF16 weights,
F32 activations differed from the llama.cpp output by up to `0.00532`;
its BF16 activation dot matched all 128 captured values exactly. Holding
reference activations and expert IDs fixed, 512 sampled outputs per routed
projection differed by up to `0.01280` (Q2_K gate), `0.01091` (Q2_K up)
and `0.02482` (Q4_K down) with F32 activations. The pinned Q8_K activation
dots matched all sampled outputs exactly. These controls isolate additional
differences, but do not establish their individual full-logit contributions.

GGML tensor type 43 (`F8_E4M3`) is scalar OCP E4M3, mapped to
`Float8E4M3FN` one byte per element. Mobius gathers token or n-gram rows
before widening them; it does not admit a whole-table cast for a tied
output head or other FP8 projection. The existing GGUF block format
declarations cover Q4_0/Q4_1, Q5_0/Q5_1, Q8_0/Q8_1, Q2_K through Q8_K,
IQ1/IQ2/IQ3/IQ4 variants, TQ1_0/TQ2_0, MXFP4, NVFP4, Q1_0 and Q2_0.
Format recognition and CPU kernels are not proof that every format, tensor
role, architecture or execution provider has been tested end to end.

The earlier 130-entry AST inventory counted constructor expressions, including
two generator templates. It was not an architecture census. Actual expansion
is 128 concrete declarations plus 20 generated deferred routes. Aliases are not
additional architectures.

Python declares graph verdicts of **105 supported / 41 deferred / 2 rejected**,
and runtime verdicts of **11 supported / 135 deferred / 2 rejected**. Its 12
runtime evidence records have artifact-specific parity and packaging scopes.
These declarations do not transfer Python implementation, ORT results, or
real-weight evidence to Rust. Configuration, tensor mapping, graph construction,
quantized import and runtime execution remain separate capabilities.

All 148 Python canonical names occur in the pinned `b12974` census. Its 37
additional names are:

`beam`, `clef`, `clef-omni`, `clover_moe`, `deepseek41`, `domynedge`, `ergo`,
`flint`, `gemma-embedding2`, `glm5-next`, `hrm_text`, `hy_v4`, `hy_v4_flash`,
`inkling2`, `inkling2_loop`, `k2-horizon`, `kimi-k31`, `kokoro`, `kolibri1`,
`lfm3`, `limite`, `maion-coder`, `maple`, `metis16`, `minicpm5_moe`,
`mistral-large4`, `moshi`, `muse-spark`, `raon1`, `ricursive`, `sensenova_u1`,
`spark2_5`, `tiny-voca`, `vllm-decision2`, `xing4_0`, `zaya1`, `zonos3`.

This difference is revision-specific. Neither 148 nor 185 is a fixed future
standard or a limit on the port's scope.

## Rust implementation and acceptance

| Product/profile | Current scope |
| --- | --- |
| LLAMA dense decoder | Direct typed IR: causal RMSNorm, full adjacent-pair RoPE, SwiGLU and GQA; declared geometry, optional bias/tied output, supported scale/frequency factors and source storage remain validated |
| StarCoder2 | Explicit-window sequential LayerNorm + biased affine/plain GELU MLP, shared GQA/split-half RoPE; original-source Native/HF/NumPy reference and public Engine cancellation/cache/no-Disk acceptance; missing window metadata refuses, no guessed 4096 default |
| Shared dense topology | Also exercised with arbitrary semantic bindings and SafeTensors; this demonstrates format-independent topology, not a completed Hugging Face frontend |
| Qwen2 dense decoder | Bounded full-causal split-half RoPE, actual optional Q/K/V biases and shared RMSNorm/SwiGLU/GQA; explicit field/tensor closure, original keyed backing, F32/representative Q4 weights and F32/F16/BF16 KV numeric acceptance |
| Qwen3 dense decoder | Bounded full-causal split-half profile with actual per-head Q/K RMS scales before RoPE, GQA and explicit field/tensor closure; full Native outputs, same-GGUF Python/NumPy comparison and separate Engine cancellation/read-only/no-Disk acceptance |
| Gemma dense decoder | Bounded full-causal split-half profile: tanh GeGLU, effective GGUF RMS scales without a second offset, exact sqrt(hidden) on lookup only and raw tied embedding logits; Native scalar/Q4, same-source hidden64 Python/NumPy and separate Engine acceptance |
| Qwen3MoE routed decoder | Shared causal/QK-RMS/split-half path with original expert-major gate/up/down banks, full-softmax TopK and selected normalization; standard-op routed construction, four Native primitive tests and executed same-original-GGUF Native/Python/NumPy tensor reference; no tokenizer/checkpoint or public product acceptance implied |
| Qwen4 experimental text trunk | Dense-valid B1/F32 `qwen4exp` frontend, conditioned n-gram, GDN/QSA and routed/shared FFN with canonical mixed state; synthetic Native/NumPy references and one full Q4_K_M Native CPU checkpoint acceptance; vision, MTP, task padding/packing and GPU remain unvalidated |
| CLIP + MLP / embedding components | Reusable Native modules plus paired original-source Engine/HTTP/Hub paths; source ownership, image-dependent scores, physical context and cancellation/retry are exercised |
| Shared generation/decision entries | Actual loaded backbone/head sources shared across named entries, with separate mutable state and RNG; Engine and HTTP acceptance |
| Other companion components | Remaining work; primitive CLIP/embedding coverage is not arbitrary mmproj/any-resolution/audio/video support |
| Other architectures/variants | Remaining work; no LLAMA fallback or family-name alias constitutes support |

Rust acceptance uses actual Native execution, including full logits, hidden
states and KV values across prefill and cached decode. See
[`direct_dense_native.rs`](../../crates/onnx-genai-mobius/tests/direct_dense_native.rs),
[`python_dense_native.rs`](../../crates/onnx-genai-mobius/tests/python_dense_native.rs)
(the same committed GGUF bytes as the Python oracle), and
[`shared_dense_safetensors_native.rs`](../../crates/onnx-genai-mobius/tests/shared_dense_safetensors_native.rs).
Qwen2 additionally has [split-half/bias Native tests](../../crates/onnx-genai-mobius/tests/qwen2_native.rs)
and [same-GGUF Python provenance](../../crates/onnx-genai-mobius/tests/fixtures/QWEN2_PROVENANCE.md).
Actual Python Mobius and independent NumPy agree on 15 logits/KV comparisons
(maximum absolute error `9.5367431640625e-7`); NumPy separately supplies hidden
states absent from that Python model output. Native tests compare every
logits/hidden/KV element across prefill and two decode steps. Public Engine
Qwen2 tests cover source-only read-only/no-Disk loading and owner-local
cancellation after actual forward, followed by healthy retry. This does not
claim Qwen2 CLI acceptance.

Their small numerical fixtures do not establish real-weight parity for every
LLAMA/Qwen2/Qwen3 variant or every quantization format. Unsupported architecture fields and
state/topology variants must continue to fail explicitly.

Qwen3's [Native primitive tests](../../crates/onnx-genai-mobius/tests/qwen3_native.rs)
exercise F32/representative Q4 and F32/F16/BF16 KV, including actual execution of
a structurally valid wrong-no-QK-normalization graph that must disagree. The
[same-GGUF Python/NumPy provenance](../../crates/onnx-genai-mobius/tests/fixtures/QWEN3_PROVENANCE.md)
records the exported source identity, all logits/hidden/KV arrays and scope.
The bias-bearing primitive fixture and bias-free public Engine fixture are
separate artifacts; do not transfer a same-byte claim between them. Public
Engine tests cover real-forward cancellation and owner-local healthy retry,
not CLI/device/complete-family parity. Qwen3MoE has its own routed evidence
below; other MoE families, state/rope layouts and paired mmproj product paths
remain separate capabilities.

## Reproducible source anchors

The Python reference sources below are at `a311ab3f00462ad49c1f57228b145c5851fe369e`.
Hashes are SHA-256 of exact source bytes, not runtime proof:

| Source | SHA-256 |
| --- | --- |
| `src/mobius/integrations/gguf/_arch_registry.py` | `fa0c897a304b8c1f55819860530d0283f1fccd5e384acf5fef99686943c112bb` |
| `src/mobius/integrations/gguf/_runtime_evidence.py` | `023173323d840f27c6a83713c2d7405290c14c82519006a175882c8de218ac92` |
| `src/mobius/integrations/gguf/_upstream_data/llamacpp_pin.json` | `112bff72cd721923689b54a599ea3535eae18da258f56d11792623b8efd812dd` |
| llama.cpp `b12974` `src/llama-arch.cpp` | `2447b4d21c11e7f379d3d53c4042f105f9f066ab219fa9e89295e622682f347b` |

Reproduce the Python count by importing the leaf registry and enumerating
`iter_arch_specs()`, preserving each capability verdict, aliases and evidence
IDs. Count the actual `LLM_ARCH_NAMES` map separately, excluding its sentinel.
Do not count AST factory templates or infer runtime support from either census.

Gemma's [primitive tests](../../crates/onnx-genai-mobius/tests/gemma_native.rs)
check all logits/hidden/KV, actual unrounded gain initializer bits, a real
wrong-gain graph and a hidden32 non-square gain control. Its
[Python provenance](../../crates/onnx-genai-mobius/tests/fixtures/GEMMA_PROVENANCE.md)
limits actual cross-implementation evidence to the same exported hidden64 GGUF
(exact gain8), preserving Python's rounded-gain difference for hidden32.
LLAMA/Qwen2/Qwen3 use SwiGLU; this Gemma profile uses tanh GeGLU. No result
implies Gemma2/Gemma3, arbitrary real-weight/device/CLI parity, companion mmproj
or completion of the full architecture scope.


## Value/Module and routed acceptance

The previous string-wired modeling API has been replaced by automatic SSA
`Value` handles, graph-independent parameters, reusable modules and task-owned
public IO. Dense, CLIP and embedding construction use the same canonical
operator inference registry. Original weight backing stays in the canonical
keyed loader and Native session. See the
[modeling contract](../architecture/MOBIUS_MODELING.md) and
[actual module tests](../../crates/onnx-genai-mobius/tests/nn_modules_native.rs).

An earlier source-primitive cohort passed all 86 Native crate tests with ORT
unavailable and no ignored tests, including four tests in
[`qwen3moe_native.rs`](../../crates/onnx-genai-mobius/tests/qwen3moe_native.rs),
its same-GGUF Native golden, parameter-geometry controls, standard-op routed
MoE, grouped residual half-stage rounding, stateful n-gram lookup, causal
convolution and grouped selection. Separately scoped results passed 567 metadata
and 94 preprocessing tests. These historical counts predate the Engine/HTTP acceptance described below.

Historical canonical inference evidence remains 397 tests and one compiled
doctest, excluding the newly proposed dynamic ConstantOfShape fallback. Two
CPU kernel tests independently passed explicit-missing Conv/ConvTranspose bias
plus invalid real-bias controls. These counts describe scoped validation
milestones, not a fixed coverage census or every runtime path.

Default modeling targets ONNX opset 29. Packed expert parameters are explicitly
decoded with standard `DequantizePacked` and composed through
`GroupedMatMul`/`Gather`; optimized provider fusion is selected from that graph.
Modeling math does not directly create a provider-fused operator.

Qwen3MoE's original F32 GGUF has four authored experts, two selected, non-unit
Q/K RMS scales and full logits/KV over `[1,3]`, then cached `[2]`, `[5]`.
Actual pinned Python Mobius and independent NumPy passed 15 logits/KV comparisons
(maximum absolute error `1.1920928955078125e-6`). NumPy separately supplies hidden
states: the frozen JSON preserves all 18 arrays and shapes from the actual NPZ.
Removing selected-weight normalization differs by `0.025756001472473145` in logits.
[Provenance](../../crates/onnx-genai-mobius/tests/fixtures/QWEN3MOE_PROVENANCE.md)
and the new case in
[`python_dense_native.rs`](../../crates/onnx-genai-mobius/tests/python_dense_native.rs)
provide reproducible repository inputs. The same-original-GGUF Native case
also passed in that earlier 86-test cohort, checking every committed reference
array; this is a distinct actual Native result alongside the Python comparison.
The source contains no tokenizer metadata and Python explicitly omitted its
tokenizer export, so this is not full checkpoint/tokenizer/package support.

Qwen4 work is anchored to the pinned
[official model config](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/849378c8db0d4537b7c6731738147378729d8920/config.json),
[Transformers implementation](https://github.com/huggingface/transformers/blob/08641c5b43aff7e606734299c606e3a62171bc5f/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py)
and [GGUF converter](https://github.com/ggml-org/llama.cpp/blob/230c2d5d65d04fcd95dcc2f8b389a2cdd60b137d/conversion/qwen4exp.py).
The GGUF route is `qwen4exp`. The current text trunk is a dense-valid B1/F32
profile. Shared backbone and public Task execute the same original synthetic
GGUF against an independent NumPy reference: 50 full arrays each across whole
and four cached steps, including all eight state tensors. See
[provenance and reproduction](../../crates/onnx-genai-mobius/tests/fixtures/qwen4/PROVENANCE.md).
Public Engine tests exercise actual cached decode, source mapping lifetime and
post-forward cancellation/retry; Hub HTTP tests exercise metadata-only shard
zero, missing-member recovery and real Native buffered/SSE generation.

A seven-token synthetic tokenizer is explicitly embedded HF BPE, not a claim to
be the full public Qwen4 vocabulary. The original 248k Native vocabulary/profile
proof is a separate artifact. Quantized source geometry, selected IQ4 table rows
and actual full-table allocation refusal have separate tests. These scoped
synthetic results do not claim every precision/device, vision, MTP, or
task-level padding/packing support. Separate
[full-checkpoint evidence](../validation/2026-12-05-qwen4-full-native/)
executes one original Q4_K_M text checkpoint on Native CPU against an
independent NumPy reference; it does not establish llama.cpp parity.

StarCoder2 now has bounded original-source Native and independent reference acceptance. Full GGUF architecture,
companion-component and multimedia coverage stays an active goal; this text
profile and paired CLIP product do not close it.

Explicit scalar `llama.attention.sliding_window` selects the same shared local mask; missing/zero remains full causal attention. Positive uniform windows preserve full retained KV. Native tests cross the window during prefill and decode in F32/F16/BF16 and with nonconsecutive RoPE positions. Alternating/nonuniform window declarations remain explicit unsupported profiles. This is explicit-field support, not a claim that the pinned upstream Mistral converter exports the field or that its llama.cpp path honors it. See the [StarCoder2 reference](../../crates/onnx-genai-mobius/tests/fixtures/starcoder2/PROVENANCE.md).

Qwen4 also has a separately authored original-storage cohort mixing Q4_K expert banks, Q8_0 affine/embedding weights, IQ4_NL PLE rows, BF16 weights and F32 norms/controls. Its complete Native Task passes50 independent NumPy output/state arrays across whole and EOS-crossing cached schedules; ordinary Cargo tests use the committed [reference](../../crates/onnx-genai-mobius/tests/fixtures/qwen4_mixed/PROVENANCE.md). Public Native Engine tests exercise this source's real tiny tokenizer/template, readonly/no-Disk loading and after-forward cancellation/retry. This closes the composed-storage proof gap for the bounded synthetic profile. Its equal QSA/index/rotary widths remain separately scoped from the unequal-width cohort below and full checkpoint/device support.

The unequal Qwen4 cohort uses QSA256/index128/rotary64 plus independent GDN8, preserving the nonrotary suffix and group-first phase across17 tokens and5 cached appends. Independent original-source NumPy validates60 complete Task arrays and3 separately observable Native indexer arrays;13 wrong-math controls distinguish ranking, attention scale, partial rotation and group phase. The committed [reference](../../crates/onnx-genai-mobius/tests/fixtures/qwen4_unequal/PROVENANCE.md) is checked by ordinary Cargo tests. This establishes three independent component widths; it does not execute the full public40-block weights.

Complete GGUF groups resolve actual split-zero quantization version and alignment before finalizing member offsets. Nonzero shards may omit shared encoding metadata, while standalone files remain strict. A private admitted-group proof survives keyed binding, workers and paired paths; discovery probes expose only split facts. Real pinned Q4_K_M headers (all882 tensors) now build an11,686-node graph with248,320 input/output vocabulary. This is actual header-only construction; no payload download/execution or checkpoint numeric parity is implied. Native synthetic32/64/128 alignment, source mapping, nonzero discovery, workers and cached roles have separate runtime tests.
