# Explicit PEFT LoRA loading

A package can supply `format: hf_peft`, loader capability
`onnx-genai.adapters.hf-peft@1`, `config_location` and `scale_encoding:
alpha_over_rank` in its existing adapter artifact manifest. The runtime selects
the first declared supported JSON/HF PEFT/GGUF source; it never retries another
format after a selected source fails validation.

For `targets.kind: explicit`, each `bindings[].weight_key` is the exact full module prefix in the saved PEFT
file. For example, `base_model.model.explicit.projection` selects
`base_model.model.explicit.projection.lora_A.weight` and the corresponding
`lora_B.weight`. This is an explicit source-to-target mapping: the existing
`targets.manifest` for explicit mappings owns the ONNX component, initializer, node/output,
input/output dimensions and any output slice. No architecture, layer count,
initializer naming convention or model family is inferred.

This implementation accepts ordinary linear LoRA saved as F32, F16 or BF16
SafeTensors. The artifact manifest `dtype` names factor storage, not the
base model activation or computation dtype; both A and B must match it exactly.
F16/BF16 values are widened to F32 using the existing IEEE half conversion
library before entering the governed F32 cache. Mixed storage, F64, quantized
factors and dtype guessing are rejected. Portable JSON remains F32-only.

The explicitly mapped portable overlay still requires host F32 inputs and base projection outputs;
its factor cache, arithmetic and output remain F32. Half storage support does
not itself imply half base computation or device-fused LoRA. The separate
[automatic ordinary Native CPU contract](AUTOMATIC_LORA_TARGETS.md) proves actual
floating base geometry and factorized execution without authored bindings. SafeTensors must have
A shape `[r, input_features]` and B shape `[output_width, r]`, contain finite
values, and all saved tensors must be bound. `peft_type` must be `LORA`, and
config `r`/`lora_alpha`, after resolving the independent `rank_pattern` and
`alpha_pattern` maps, must match the effective artifact/binding rank and alpha.
The existing overlay applies `request_scale * alpha / r * B(Ax)` to the actual
base projection. Bias must be `none`. Inference disables training dropout;
boolean/gaussian initialization descriptions and inference/training mode flags
do not alter saved factor inference. Other initialization variants are rejected.

Explicit `target_modules` name lists are checked against the saved module
prefixes; they do not discover graph targets. Regex or `all-linear` PEFT module-selection forms,
embedding/Conv factors, named-adapter tensor spellings,
modules-to-save, nonstandard bias, weight tying, DoRA/RSLoRA,
quantized/activated/routed/other numeric variants and
unrecognized configuration fields remain unsupported and produce errors.
Known disabled variant defaults are accepted only in their disabled form.
See the upstream [PEFT LoRA configuration](https://github.com/huggingface/peft/blob/v0.22.0/src/peft/tuners/lora/config.py).

`rank_pattern` and `alpha_pattern` are ordered JSON objects. Each is resolved
independently using PEFT's optional dotted-prefix/full-suffix regular expression:
the first matching key wins, not the longest key. If no expression matches,
an exact module-key lookup precedes the global default. This follows upstream
[pattern selection](https://github.com/huggingface/peft/blob/main/src/peft/utils/other.py)
and [independent rank/alpha resolution](https://github.com/huggingface/peft/blob/main/src/peft/tuners/lora/model.py).
The matcher uses the original module name: it removes the single
`base_model.model.` wrapper documented by the
[PEFT checkpoint format](https://huggingface.co/docs/peft/developer_guides/checkpoint)
from the saved prefix, while tensor lookup retains the exact saved prefix.
It strips no architecture-specific names. For example, `projection` matches
`explicit.projection`, while `^projection` does not; `^explicit\.projection`
matches that original module exactly. Pattern resolution never creates graph
targets or overrides an inconsistent explicit binding.

The supported Python/Rust regex common subset is deliberately bounded:
ASCII expressions and nonempty ASCII module names without control characters;
literal/escaped punctuation, fixed ASCII hex escapes, `.`, `^`, `$`, `\A`,
`\b`, `\B`, `\d`/`\w`/`\s` and their complements, simple bracket classes/ranges,
capturing and noncapturing groups, alternation and ordinary greedy/lazy
repetition. Rewrite `{,n}` as `{0,n}`. Keys are at most 4096 bytes, AST nesting
is bounded, and each compiled program and lazy DFA has a 64 KiB limit.
Lookaround, backreferences, inline flags, named groups, Unicode/property/POSIX
classes, octal/braced hex escapes, nested bracket classes and class set
operations reject explicitly. There is no backtracking-engine fallback.
Only nonempty maps impose these matching limits; absent or empty maps preserve
existing Unicode explicit-binding support. Unsupported expressions or names
require a supported suffix expression or resolved explicit binding values with
empty pattern maps. Rank overrides must be positive integers; alpha overrides
must be finite and nonzero, including the existing signed-alpha schema policy.
Pattern compilation and retained regex storage are admitted against the host
memory governor before allocation; large rule sets can require additional
capacity even when their saved factors are small.

Header-only discovery and factor loading share the configuration, pattern, and
saved storage checks in `nxrt-model-io` and the native ONNX loader's strict
SafeTensors parser. The engine retains source authorization, cache identity,
and target binding. File/config parsing staging and normalized factor buffers use
the model's existing host memory authority before allocating factor vectors.
Live factor leases charge four bytes per normalized element even for two-byte
source storage. Binary normalizers transfer that backing into the live cache
without a second factor-vector copy; bounded container/config parsing retains
its separate staging grant.
Both source paths must resolve under the package root. The configuration's
content SHA-256 participates in plan identity and is rechecked before a cached
PEFT activation. Changing any config bytes requires restoring the immutable
file or reloading the package with a new adapter version; a cached tensor hit
cannot conceal an `r`, alpha or variant change. Loaded factors retain their
existing immutable cache lifetime; in-place weight replacement is not a hot
reload API.

`peft_lora` contains synthetic real SafeTensors/Native CPU regressions with a
nonidentity ONNX MatMul, positive/negative/zero runtime scales, configuration
mutation after cache load, unsupported variants, malformed/unmapped/nonfinite
weights and subsequent base/valid-request recovery. Hand-authored half-bit
patterns have independent dyadic expected results for rank-two/multiple-row
Native inference, opposite and zero scales, declared/mixed/unsupported storage,
NaN/Inf, staging-budget refusal and cached-valid-adapter recovery. These fixtures do not prove
large-model, CUDA-fused, distributed or packaged importer acceptance.
Additional pattern cases exercise independently selected rank-two factors,
rule order, suffix/anchor/default/exact-key semantics, immutable configuration
identity, unsupported capability diagnostics, Unicode with empty maps and
pattern-memory refusal before malformed-factor decoding. The HTTP pattern case
checks actual Native generated tokens and independently expected raw embedding
coordinates. Source-linked cases require execution at the tested revision;
their presence alone is not a report of passing runs.

The HTTP catalogue shares the engine's portable container selector; a PEFT-only
artifact no longer needs a JSON duplicate. Explicit GGUF LoRA support and its
separate bounded F32 capability are described in [GGUF LoRA](GGUF_LORA.md).


Signed ordinary alpha requires inference metadata schema v1.21. Artifact,
binding, target and slice declarations use the same finite nonzero rule as
GGUF/JSON; PEFT configuration `lora_alpha` must retain and exactly match that
signed value. The [upstream ordinary LoRA layer](https://github.com/huggingface/peft/blob/main/src/peft/tuners/lora/layer.py)
uses alpha/rank scaling; this path does not implement rsLoRA or alter saved
factors to hide a sign. Positive legacy declarations remain valid; negative
ones authored below v1.21 reject. Zero/nonfinite configuration alpha is invalid
for this nonzero-alpha contract; use zero request scale to deactivate. The
HF PEFT loader capability remains `onnx-genai.adapters.hf-peft@1`.
