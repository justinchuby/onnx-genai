# Mobius graph construction and reusable modeling

`onnx-genai-mobius` uses graph-owned `Value` handles, automatic SSA naming,
graph-independent `Parameter` descriptors and ordinary Rust `Module` structs.
Dense, vision and embedding modeling now use this API; the old string-wired
construction API has been removed. Tasks own public IO names, while module
`forward` methods compose values through the canonical inference registry.

## Reference and Rust adaptation

The reference is the ONNXScript API actually used by Python Mobius:
`onnxscript.GraphBuilder`, `OpBuilder` and `onnxscript.nn.Module`.
Mobius's `components/_rms_norm.py` and `components/_mlp.py` compose values in
`forward(op, ...)`; `tasks/_causal_lm.py` creates graph inputs and registers
public outputs. The general ONNX IR Tape is not the modeling API to copy.
The reviewed PyPI reference is ONNXScript 0.7.2, with module realization in
`onnxscript/nn/_module.py` and operator construction in
`onnxscript/_internal/{builder,tape_builder}.py`.

Rust preserves that separation without reproducing Python reflection,
attribute interception, dynamic module registries or a tracing DSL.

## Layers

1. **Input frontends** resolve container facts into validated semantic geometry
   and parameter descriptors. Source keys, physical storage, decoded logical
   dimensions and declared tensor transforms remain explicit. They do not
   implement attention or duplicate graph math for each input format.
2. **Reusable modules** are ordinary Rust structs composed from other structs.
   A small `Module` trait with associated input/output types expresses
   `forward`. Linear projections, normalization, activation, attention pieces
   and feed-forward layers receive and return graph values. Modeling code does
   not invent intermediate names, look values up by strings, or register the
   graph's external input/output names.
3. **Operator construction** creates values and nodes, assigns unique names,
   promotes explicit scalar/shape literals, reuses constants and parameters,
   and propagates type/shape facts through the canonical inference registry.
   Common operators have Rust methods; a generic operator interface supports
   declared extensions. Optional operands and multiple results are explicit.
4. **Tasks and interface contracts** create public inputs, invoke modules and
   bind their returned values to external ABI roles. Stable names such as
   `input_ids`, `logits` and cache ports belong here, not inside model math.
   Decoder, vision and embedding tasks can reuse the same modules.
5. **Execution** remains in the existing loader/session/provider path. Building
   a graph does not instantiate a runtime, choose a model-specific kernel,
   serialize ONNX or copy original weight payloads. The default graph opset is
   ONNX 29. Modeling represents packed expert banks with standard
   `DequantizePacked` followed by `GroupedMatMul`/`Gather`; `nn` does not author
   provider-fused operators. Execution providers may fuse structural patterns
   after loading, preserving original source ownership and operator semantics.

## Parameter and value ownership

A module stores graph-independent parameter descriptors, not graph-bound
value handles. The same module can be built in different graphs. Realization
registers a parameter in the current builder and returns its graph value;
repeated calls within that graph share the original initializer. Storage
conversion is explicit and may be reused without changing original source
ownership or the raw matrix used for a tied output head.

Values have opaque identity. Wiring a value from another graph must fail
clearly before mutating the receiving graph. Favor a straightforward handle
and cold validation over complicated lifetime or type-level machinery.
Module parameters and child modules are explicit Rust fields; no runtime
reflection is required to discover them.

Task input `Shape` uses the canonical IR's graph-local symbol namespace.
`GraphBuilder::symbol` returns a local `Dim`, not an origin-bearing Value
handle. When moving a shape description between graphs, intern its semantic
dimension names in the destination builder; copying bare numeric SymbolIds
does not preserve their meaning. The builder rejects undeclared IDs but cannot
distinguish coincident IDs from two independent IR namespaces.

## Types, inference and limits

Use the existing operator inference registry rather than a second model-aware
shape system. Propagate shape-tensor data as well as tensor types. Unknown
rank stays unknown; it is not represented as a fabricated scalar. Unsupported
custom inference needs a declared operator rule or an explicit validated
contract, never a model-name guess.

Literal promotion is explicit about Rust scalar types. Inference must not
silently narrow tensor precision or cast incompatible operands. Casts and
storage decoding remain visible operations or declared parameter policies.

Retain coarse node expansion and inline-constant bounds. Do not add credits
for individual handles, wrappers, module fields or names. Graph/source
identity, actual backing ownership, cancellation and output commit semantics
remain separate correctness requirements.

## Implementation and acceptance

[`builder.rs`](../../crates/onnx-genai-mobius/src/builder.rs) owns Value identity,
automatic names, constant/source registration and canonical inference facts.
[`nn.rs`](../../crates/onnx-genai-mobius/src/nn.rs) provides Linear, norms,
activations and non-residual MLP composition; its
[routed modules](../../crates/onnx-genai-mobius/src/nn/routed.rs) compose explicit
expert-major parameter banks. A module can be called repeatedly in one graph
or realized in another graph without carrying old SSA values. Original keyed
payload binding remains in the loader/session; cloning a descriptor is not a
new executable or weight copy.

An earlier source-primitive cohort passed all 86 Native tests with ORT
unavailable and no ignored tests. It includes original parameter-geometry
controls, standard-op MoE, the same-GGUF MoE Native golden, grouped residual half
stage rounding, stateful n-gram lookup, causal convolution and grouped selection.
Separately scoped checks passed 567 metadata tests and 94 preprocessing tests.
That historical cohort alone does not establish Engine/HTTP integration or full Qwen4 support.

Historical canonical inference evidence is 397 executed tests and one compiled
doctest; that scope does not include a newly proposed dynamic ConstantOfShape
fallback. Independent CPU tests passed legal explicit-missing Conv and
ConvTranspose bias cases, including real invalid-bias rejection. These are
bounded source-specific results, not universal ONNX/operator or device proof.

[`nn_modules_native.rs`](../../crates/onnx-genai-mobius/tests/nn_modules_native.rs)
checks actual F32/F16/BF16 SafeTensors weights, full scalar module outputs,
non-residual geometry, repeated calls, cross-graph reuse and original backing.
A foreign-input refusal under a two-node construction bound must still permit
healthy Native Linear execution. Other builder tests cover optional/interior
slots, multiple outputs, literal reuse and source-preserving output naming.
Coarse construction guards do not claim atomic rollback of an arbitrary
multi-operation module after every possible geometry error.

Qwen3MoE has a same-original-GGUF Python/NumPy tensor reference: actual Python
checks 15 logits/full-KV arrays over prefill and two cached steps, maximum
absolute error `1.1920928955078125e-6`; independent NumPy supplies all 18 arrays,
including hidden state. The same-original-GGUF Native golden test also passed
within that historical 86-test cohort, checking all committed reference arrays. See
[provenance](../../crates/onnx-genai-mobius/tests/fixtures/QWEN3MOE_PROVENANCE.md).

The shared primitives follow pinned
[Qwen4 modeling equations](https://github.com/huggingface/transformers/blob/08641c5b43aff7e606734299c606e3a62171bc5f/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py)
and explicit source transforms; the
[GGUF converter](https://github.com/ggml-org/llama.cpp/blob/230c2d5d65d04fcd95dcc2f8b389a2cdd60b137d/conversion/qwen4exp.py)
is a separate source contract. The dense-valid B1/F32 `qwen4exp` text Task now
composes these modules with canonical I64/nonzero state seeds and bounded
replacement. Separate actual Native backbone and GGUF Task exports compare all
50 whole/chunk output arrays each against the same-source independent NumPy
reference. The committed Task golden checks dtype, full shape and every value;
see [provenance](../../crates/onnx-genai-mobius/tests/fixtures/qwen4/PROVENANCE.md).

Builder facts retain partially known shape vectors, integer truncating division
and unchanged Pad axes. Query shape relations use real graph operations; no
module supplies invented type annotations or weakens dimension guards. Original
merged and grouped parameter geometry is retained and reshaped only as a read
view during computation.

StarCoder2 has bounded original-GGUF Native CPU and Engine acceptance, with
same-source HF/NumPy output/cache comparisons; see its
[original-source receipt](../../crates/onnx-genai-mobius/tests/fixtures/starcoder2/receipt.json).
Later merged authored-F32 contracts include
[Phi-2 projection layouts](../validation/2026-12-05-phi2/),
[Gemma2 and explicit configuration companions](../validation/2026-12-05-gemma2/),
[GPT-2 learned positions](../validation/2026-12-05-gpt2/),
[Qwen3.5 dense/MoE](../validation/2026-12-05-qwen35/) and
[Qwen3Next grouped source layouts](../validation/2026-12-05-qwen3next/).
Qwen3.5/Next evidence includes complete same-source Native/NumPy and direct HF
arrays plus real Engine whole/cache, committed-state, zero-history and reset
checks. Gemma2's real 9B/27B header/config construction contains no weight
payload; it does not establish full-weight execution.

Separately, [original Qwen4 checkpoint validation](../validation/2026-12-05-qwen4-full-native/)
records Native CPU complete-logit comparisons for one pinned three-member
Q4_K_M checkpoint over short and EOS histories, with separately scoped HTTP
smoke checks. This does not establish all-checkpoint, model-quality, GPU,
multimedia or bitwise llama.cpp parity.

Paired CLIP/embedding, named generation/decision and complete GGUF source groups
have separate Engine/HTTP/Hub acceptance. Qwen4 vision/MTP, task padding/packing,
GPU execution and unvalidated architectures/checkpoints remain outside these
scoped results. Historical test counts do not transfer to later code.

The shared dense decoder now has four explicit optional typed normalization slots, so OLMo2 can declare absent pre-norms and real branch post-norms without a second decoder loop. Full-projection Q/K RMS and StableLM per-head centered LayerNorm are separate typed semantics. Original NeoX, StableLM, Qwen2MoE and OLMo2 source frontends have scoped Native/NumPy/HF evidence; [Engine acceptance](../validation/2026-12-06-dense-engine/) additionally executes their original sources through preparation, canonical metadata validation and Native lifecycle with explicit test tokenizers. These authored F32 cases do not establish full checkpoints, production tokenizers, quantized-family or GPU parity.
