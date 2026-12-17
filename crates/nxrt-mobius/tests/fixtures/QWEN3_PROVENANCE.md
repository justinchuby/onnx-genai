# Qwen3 direct-GGUF acceptance provenance

This covers the bounded dense full-causal split-QKV Qwen3 profile: actual
per-head Q/K RMS normalization with the declared epsilon and nonuniform scale
weights, followed by full split-half RoPE, GQA and shared RMSNorm/SwiGLU.
LLAMA's adjacent-pair profile and Qwen2's no-QK-normalization profile remain
separate semantic contracts. Missing scale tensors or unsupported namespace,
geometry and topology fields fail explicitly.

## Original source and independent reference

`qwen3_per_head_rms_f32.gguf` is the actual source exported by the Native
primitive test under `NXRT_QWEN3_ORACLE_SOURCE`; it is not produced by the
Qwen2 stdlib emitter and was not reverse-engineered from candidate output.
The original exported source is 74752 bytes, SHA-256
`8db9e5924b4e48c7737a952df3c006922727e27b8ee4977a284b58e6cd8bef65`.
It has two layers, width8, one KV head, seven input/output IDs and actual Q/K/V
bias tensors, plus distinct nonuniform per-head Q/K RMS scale weights.

`qwen3_reference.py` consumes those exact original bytes. Independent NumPy
uses split-half equations and explicit per-head RMS; actual Python Mobius
executes the same file. No Q/K basis permutation is applied. The frozen golden
JSON records all outputs for prefill `[1,3]` followed by decode `[2]` and `[5]`.
NumPy independently supplies hidden states when the Python model does not expose
them. Actual Python logits/KV comparisons and the committed full NumPy arrays
are source-bound evidence, not support inferred from matching architecture names.
Actual Python passed all 15 logits/KV comparisons, maximum absolute error
`9.5367431640625e-7`. Independent wrong-no-normalization controls differ by
`0.09447741508483887` in logits and `2.694183349609375` in the first key cache.
The primitive file intentionally lacks tokenizer metadata: this validates
token-ID graph execution, not an executable tokenizer/package front door.
The separately tokenized Engine fixture below requires its own acceptance.

The shared Native golden helper verifies source SHA, all logits/hidden/KV
names/shapes/elements across all three steps, original mapping identity/pointer
and initializer provenance, and no emitted ONNX or conversion-cache artifacts.

## Native primitive and public Engine scopes

The initial crate gate passed 36 actual Native tests, including unit27 and old
LLAMA/Qwen2/Python/SafeTensors regressions. The two Qwen3 primitive tests compare
full scalar outputs with F32 and representative Q4 weights and F32/F16/BF16 KV.
A deliberately wrong graph removes only Q/K normalization through canonical
consumer-edge mutation; actual execution must differ numerically. Structural
validation is not bypassed to make this negative control run.

Final acceptance additionally runs the new same-source Python golden test,
public Engine Qwen3 tests and affected Server/shared regressions against the
final source fence. The two Engine tests load a separate bias-free fixture,
with the actual tokenizer/contracts and source owner, check read-only/no-Disk
loading, and cancel after actual Native forward with no publication,
owner-local rollback and healthy retry. The primitive/Python fixture has actual
biases; these Engine bytes do not. Output agreement is not a same-byte or
mapping-sharing proof across those two artifacts.

No Qwen3 CLI, installed package, GPU/device, arbitrary real-weight or entire
family parity is claimed. Fused projections, MoE/recurrent/partial-RoPE and
other architectures/mmproj remain separate work.

Reference: Microsoft Mobius, MIT, revision
`a311ab3f00462ad49c1f57228b145c5851fe369e`; its notice is retained in the crate.
Pinned llama.cpp b12974 Qwen3 construction supplies source protocol context;
source review alone does not establish runtime acceptance.
