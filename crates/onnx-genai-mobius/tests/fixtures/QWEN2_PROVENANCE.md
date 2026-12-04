# Qwen2 direct-GGUF acceptance provenance

The actual Python Mobius/NumPy reference has executed successfully on the exact
committed GGUF. The separate source-bound Native acceptance also passed the
scoped tests described below; these do not establish complete Qwen2-family,
CLI, device or real-weight parity.

The shared topology takes explicit RotaryLayout; only the GGUF frontend selects the
source-declared Qwen2 split-half profile. LLAMA stays AdjacentPairs. The actual
qwen2 namespace is resolved directly with the authored semantic-field closure;
unknown fields reject rather than being silently interpreted as LLAMA. Optional
Q/K/V biases follow actual tensors. Public gguf::build and Engine dispatch are unchanged.

Native definitions cover complete logits, hidden and K/V over prefill+two decode
steps and full-prefill, F32/F16/BF16 cache, original admitted mapping lifetime,
representative Q4_0, and a deliberately wrong adjacent graph that must fail the
same full numeric tolerance. The same-GGUF Native golden test compares every
logits/hidden/KV value across all three steps with the committed arrays.

Public Engine Qwen2 tests separately exercise real prepared source-only loading
with no Disk conversion-cache allowance, a read-only source fixture, and
cancellation after actual Native forward with owner-local rollback, no output
publication and healthy retry. They do not constitute Qwen2 CLI acceptance.

The committed GGUF is generated deterministically by emit_qwen2_fixture.py using
only Python stdlib; qwen2_native verifies it is exactly the independent Rust
fixture's original bytes. qwen2_reference.py consumes precisely that file and
compares independent NumPy raw split-half equations with actual Python Mobius.
No key-basis permutation is applied. Hidden is independently computed, not
claimed as a Python model output when absent. The actual reference passed all
15 logits/KV comparisons across three steps; maximum absolute error was
9.5367431640625e-7. The committed JSON freezes all 18 NumPy arrays, including
independently computed hidden states.

To reproduce, use a Python development environment with the pinned Mobius, NumPy
and ORT reference dependencies, and a fresh output directory:

```sh
PYTHONPATH=/path/to/mobius/src python crates/onnx-genai-mobius/tests/fixtures/qwen2_reference.py /path/to/new-output
```
Verify local Mobius revision a311ab3f00462ad49c1f57228b145c5851fe369e before execution.

Source attribution: Python Mobius, Microsoft Corporation, MIT, above revision;
pinned llama.cpp b12974 qwen2.cpp and llama_model_rope_type NEOX declarations.
This extends the split-QKV dense Qwen2 profile only. Fused projections, sliding
attention, unsupported rope/normalization variants and the rest of the
full architecture inventory (148 canonical Python registry routes plus 6 aliases; 185 canonical primary b12974 names, all revision-specific) remain explicit later work, not name aliases.

## Explicit FFN geometry correction (r3)

The actual first Python oracle attempt failed before numerical comparison: the
source omitted qwen2.feed_forward_length, so Python selected its default128
while the actual authored matrices have width64. Both Rust and stdlib writers
now declare the real width64. Matrix bytes are unchanged; no Python model code
or production geometry rule is altered. The initial refusal named the expected128 and actual64 matrix widths. Actual
Python execution subsequently passed after both explicit geometry and RoPE facts.

## Explicit Python RoPE activation fact (r4)

The corrected FFN fixture reached Python execution, but position0 matched while
position1 differed (observed max absolute0.017568). Python _config_mapping.py
965–980 enables its RoPE configuration only when rope.freq_base or scaling.type
is present; absence is therefore a strong explanation for that run's NoRoPE
behavior, not a reason to alter Rust's GGUF default10000. The direct fixture
writers now explicitly encode qwen2.rope.freq_base F32=10000; all matrices remain
unchanged. The subsequent actual Python run passed, confirming this activation difference. The separate
Engine fixture intentionally retains the absent fact to test Rust's real GGUF
default. Neither prior failed attempt is relabeled as numeric acceptance.

The separately accepted bounded Qwen3 per-head Q/K RMS profile has its own
[provenance](QWEN3_PROVENANCE.md); Qwen2's same-source results do not establish
Qwen3 numerics or broader architecture support.
