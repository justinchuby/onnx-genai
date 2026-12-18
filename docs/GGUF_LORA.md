# Explicit GGUF LoRA factor storage

Schema `v1.19` adds `format: gguf` with loader capability
`onnx-genai.adapters.gguf@1`. A package declares the source beneath its adapter
root and explicitly selects `scale_encoding: alpha_over_rank` or `baked`.
No `config_location` is used.
Each `bindings[].weight_key` is the exact saved parameter prefix: the loader
selects only its standard `.lora_a` and `.lora_b` tensors. The existing target
manifest names the actual ONNX component, initializer, node/output and optional
output slice. It supplies rank and input/output geometry. There is no model,
architecture, layer-name or target discovery from GGUF names.

This implementation admits little-endian GGUF v2/v3, GGML F32, F16
(wire type 1), BF16 (wire type 30), and explicitly declared Q4_0/Q4_1/Q5_0/Q5_1/Q8_0 and Q2_K/Q3_K/Q4_K/Q5_K/Q6_K factors.
Without a binding storage override, both factors must exactly match the uniform
artifact storage dtype. Schema v1.20 adds explicit per-factor storage pairs for
GGUF-only artifacts; other formats reject this declaration.
F16/BF16 values widen to F32 using the same saved-factor classifier and
little-endian conversion as PEFT. Base weights, inputs, live normalized factors
and portable computation remain F32; JSON factors remain F32-only. The canonical
container reader resolves GGML contiguous-first dimensions into row-major
A `[rank, input_features]` and B `[output_width, rank]`; every factor must be
finite and every saved tensor must have an exact manifest binding. Embedding,
norm and other extra tensors cannot silently disappear.

Required typed metadata is `general.type: STRING = adapter`, `adapter.type:
STRING = lora`. For `alpha_over_rank`, `adapter.lora.alpha: FLOAT32`
is required. Alpha must be finite and nonzero, preserve its source sign,
and exactly agree with every effective manifest/binding alpha. Re-export or
correct the explicit manifest when these facts disagree; the runtime does not
infer or override numeric semantics. The existing portable overlay computes
`request_scale * alpha/rank * B(Ax)` using host F32 inputs, base outputs, factors
and arithmetic. Negative and zero request scales are supported.

For an upstream unity-scale source, `scale_encoding: baked` must be explicitly
declared: the header alpha must be missing or finite FLOAT32 zero (including
negative zero). The existing Baked contract applies no static alpha/rank factor;
finite nonzero manifest alpha/target policies remain validated but do not participate
in Baked arithmetic. For authored packages the loader never infers Baked from a
header or rewrites factors/manifest alpha. Nonzero alpha with Baked, zero/missing alpha with
AlphaOverRank and wrong wire types reject. Negative alpha requires explicit
schema v1.21 in both raw metadata and typed admission.

Missing, wrong-type and duplicate metadata are distinct errors. Other
`adapter.*` fields are rejected, including aLoRA activation semantics. General
provenance fields can be present; a `general.architecture` label does not choose
or construct an executable graph. The package author owns the exact source-to-
graph mapping, including feature ordering.
DoRA/aLoRA, other quantized formats, arbitrary embedding/norm
adapters, base-model architecture discovery and device-fused execution
remain unsupported. Ordinary Native CPU target discovery has its separate
[metadata/topology-backed contract](AUTOMATIC_LORA_TARGETS.md); unsupported
fused/composite targets still need an implemented explicit contract. This is not bare-GGUF model import.

Native unity-scale tests cover all three storage types, independently calculated
rank-two signed/zero row outputs, zero/missing header cache changes and rejection
recovery; HTTP tests cover actual generation and raw embedding without applying
the deliberately nonunity manifest alpha. These definitions still require fresh
execution on the final source revision.

The wire facts and suffix convention follow the upstream
[GGUF LoRA reader](https://github.com/ggml-org/llama.cpp/blob/master/src/llama-adapter.cpp)
and its [scale operation](https://github.com/ggml-org/llama.cpp/blob/master/src/llama-adapter.h).
The upstream [converter](https://github.com/ggml-org/llama.cpp/blob/master/convert_lora_to_gguf.py)
provides explicit F32/F16/BF16 output formats. These references describe the format;
they do not establish parity with every upstream model or its float rounding.

`nxrt-model-io` uses the same GGUF parser as graph initializer binding for both
header-only inspection and factor loading. It resolves saved metadata and
storage, while the pipeline supplies target geometry, binding, and memory
admission. Header parsing and normalized live factors are funded before allocation. Binary
factor vectors transfer into the cache without duplicating their backing. The loaded whole-container SHA-256 and byte length participate in
cache planning. Each cached activation rechecks the actual file with an 8 KiB
governed streaming scratch buffer; changing embedded alpha or factor bytes
requires restoring the immutable source or reloading a new adapter version.
Failure cannot publish a partial selection. No second binary parser is used.

The server catalogue and actual loader use one engine-owned supported-container
selector. It preserves declared source order and never retries another format
after the selected source fails. HF PEFT-only and GGUF-only artifacts therefore
need no JSON duplicate to be selectable; their paths are reported as declared.

The `gguf_lora` Native CPU tests use independently authored GGUF bytes and a
non-square ONNX MatMul, rank-two/multiple-row signed scales, cache metadata and
payload mutations, invalid metadata/shape/storage/truncation and initial staging
budget refusal with recovery. Independently specified half bit patterns cover
F16/BF16 rectangular rank-two row composition, finite-value and storage rejection,
same-length cached payload changes, initial staging denial and recovery. `lora_container_http` exercises actual Native
generation and raw embeddings for HF PEFT-only/GGUF-only F32/F16/BF16 sources, including
catalogue/default/request scales and invalid-selection recovery. These sources
are executable test definitions, not a fresh passing result or full GPU/model/
streaming acceptance claim. Cache-hit scratch-denial under external host pressure
is a separate acceptance case from initial container staging denial.

## Explicit mixed scalar/packed factors

The canonical loader remains `onnx-genai.adapters.gguf@1`. Schema `v1.20`
gates a binding's optional `factor_storage` pair; this is not another version
of the external GGUF binary format or a second loader compatibility path:

```yaml
schema_version: v1.20
# Within an explicitly bound GGUF artifact:
bindings:
  - target: projection
    weight_key: exact.saved.prefix
    factor_storage:
      a: gguf:q8_0
      b: float16
```

Both `a` and `b` must be authored. Supported values are exactly `float32`,
`float16`, `bfloat16`, `gguf:q4_0`, `gguf:q4_1`, `gguf:q5_0`, `gguf:q5_1`, `gguf:q8_0`, `gguf:q2_k`, `gguf:q3_k`, `gguf:q4_k`, `gguf:q5_k`, or `gguf:q6_k`; absent pairs keep `artifact.dtype` as the
uniform saved-storage default. Every saved type must match the declared factor
encoding. Mixed storage is explicit, never inferred from a filename, model
identity, byte count or a failed conversion. Overrides require GGUF-only source
artifacts; they cannot silently change JSON, PEFT or ORT adapter semantics.

Every admitted packed format requires `general.quantization_version: UINT32 = 2`.
For Q8_0, each contiguous
row has a multiple of 32 values, encoded as a little-endian F16 scale followed
by 32 signed i8 lanes per 34-byte block. A uses the binding's input feature
width; B uses its rank as contiguous width. Thus ordinary converter output may
use Q8_0 A and F16 B when the rank is not divisible by 32, or F16 A and Q8_0 B
when only the rank is divisible. The canonical parser preserves the original
decoded matrix geometry separately from the physical UINT8 initializer shape;
equal packed byte counts do not establish equal matrix layouts.

One shared, allocation-free block/row decoder normalizes the declared factors
into already-admitted F32 cache backing. CPU packed kernels use that same
scalar primitive. The neutral primitive preserves IEEE nonfinite behavior;
the LoRA consumer separately rejects nonfinite factors. Existing alpha/rank
and explicit Baked scaling, request scales, staging/live cache grants and
whole-container identity checks remain in force. Quantized activation arithmetic
in another backend may differ, so this is not a bitwise GGML execution claim.

Source-linked tests cover mixed A/B orientations and both-Q8 factors, analytical
signed/zero row outputs, same-byte-count wrong geometry, mismatched encodings,
wire version/span/nonfinite rejection, cache mutation and governed staging
failure/recovery. In-process HTTP tests execute actual Native CPU generation
and raw embeddings, including Baked zero/missing alpha. Fresh execution on the
final revision is required; these definitions do not establish device-fused,
all-quant-format or bare-GGUF base-model support.

Upstream source contracts: [LoRA converter output choices](https://github.com/ggml-org/llama.cpp/blob/8d60873dfb8619f2b5ed31adfbab07cccb40db5c/convert_lora_to_gguf.py#L290),
[per-tensor F16 fallback](https://github.com/ggml-org/llama.cpp/blob/8d60873dfb8619f2b5ed31adfbab07cccb40db5c/conversion/base.py#L1647),
and [Q8_0 scalar decoding](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-quants.c#L518).

### Q4/Q5 factor encodings

The same schema1.20 per-binding storage contract additionally admits ordinary
GGML Q4_0, Q4_1, Q5_0 and Q5_1 factors. Each contiguous row has a multiple of 32
values. Exact block sizes are 18, 20, 22, 24 bytes respectively: half scale, an
additional half minimum for affine `_1`, four high-bit bytes for Q5, and 16
low-nibble bytes. These are exact saved encodings, not automatic quantization.
The shared neutral scalar decoder is also used by the existing CPU
`DequantizePacked` path; CPU NaN/Inf semantics remain unchanged, while LoRA
normalization rejects nonfinite decoded values. A and B can independently be
scalar or supported packed factors. Other upstream-executable packed formats
remain required work; Q8_1/Q8_K storage or activation usage does not prove weight
matmul support.

Source-linked regression definitions include `gguf_blocks::tests::` in
`crates/nxrt-quantization/src/gguf_blocks.rs`,
`native_gguf_q4_q5_` in the engine GGUF suite and
`native_http_gguf_mixed_f16_q4_q5_factors_preserve_generation_and_raw_embedding_goldens`
in the server LoRA container suite. These are synthetic Native CPU fixture
contracts, not a claim of fresh full-matrix, device-fused or installed-artifact
acceptance. Existing cache integrity and admission-before-normalization guards
apply to all admitted formats.

### K-format superblocks

Explicit `gguf:q2_k`, `gguf:q3_k`, `gguf:q4_k`, `gguf:q5_k` and
`gguf:q6_k` saved factors share the same schema1.20 storage-pair contract and
single `onnx-genai.adapters.gguf@1` loader. Each contiguous row must contain a
multiple of 256 values; exact block sizes are 84, 110, 144, 176, 210 bytes respectively.
Per-subgroup scales, packed bitplanes and affine minima are decoded by the same
neutral scalar implementation used by CPU packed kernels. Matrix axes remain
authoritative: packing A constrains input_features; packing B constrains rank.
Mixed scalar/packed pairs avoid imposing a 256-wide rank on every adapter.

The [pinned upstream CPU traits and matrix path](https://github.com/ggml-org/llama.cpp/blob/8d60873dfb8619f2b5ed31adfbab07cccb40db5c/ggml/src/ggml-cpu/ggml-cpu.c)
provide actual weight dot kernels for these five encodings, with Q8_K activation
partners. Q8_K/Q8_1 activation conversion or parser support still does not admit
them as weight factor formats. Native normalization executes F32 computation;
no claim of bitwise equivalence to quantized GGML activation arithmetic follows.

The Q8_0 exact-block primitive now writes directly to the already-admitted
caller destination, including CPU and shared row-decoder paths. It returns no
intermediate array for a subsequent copy; this is an ownership/interface change,
not a measured throughput claim.

New `gguf_blocks::tests::` K-bitplane/scale/minimum cases and engine
`native_gguf_k_` cases define analytical mixed/both-packed matrix outputs,
cache integrity, exact geometry/encoding/version/span, nonfinite rejection and
real staging denial/retry. The Native HTTP K-factor case preserves catalogue,
selection, generation and independent raw embedding goldens. These definitions
require actual final-revision execution; other executable packed encodings,
device-fused computation, unproved target semantics and broader source/model
acceptance remain open.

### Signed static alpha

Schema v1.21 admits finite signed nonzero alpha consistently in the artifact,
binding override, target policy and output-slice policy. Older authored versions
retain their positive-only contract and reject negative values with the required
reader floor before typed parsing. The corresponding typed validation also
checks the floor, so constructing a metadata struct cannot bypass it. Source
FLOAT32 alpha must match every effective manifest declaration exactly; request
scale and source sign multiply normally, including two negatives producing a
positive delta. Factors are never negated or silently rewritten.

The [pinned/current upstream scale function](https://github.com/ggml-org/llama.cpp/blob/8d60873dfb8619f2b5ed31adfbab07cccb40db5c/src/llama-adapter.h)
retains signed alpha/rank for nonzero alpha, and the
[ordinary graph](https://github.com/ggml-org/llama.cpp/blob/8d60873dfb8619f2b5ed31adfbab07cccb40db5c/src/llama-graph.cpp)
applies it to the A/B product. This reader keeps the existing explicit Baked
representation for zero/missing source alpha rather than inferring unity from a
header. Even Baked manifest policy markers remain finite nonzero; zero request
scale is the explicit way to disable an adapter. NaN/Inf and wrong wire types
remain errors. The loader identity stays `onnx-genai.adapters.gguf@1`.

Signed source definitions include scalar F32/F16/BF16 rank2, packed Q8 rank32
and K rank256 Native matrix goldens, bad-source/base/corrected retry, and real
Native HTTP generation/raw embeddings. HF PEFT uses the same mathematical
finite signed nonzero metadata rule. These source fixtures require fresh final
execution and do not imply universal source/device/model acceptance.
