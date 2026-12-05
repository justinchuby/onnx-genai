# Qwen3MoE original-source tensor reference

`qwen3moe_routed_f32.gguf` is the unchanged original F32 GGUF actually exported
by Native and consumed by the independent Python run. SHA256:
`f99ffd42733e3ec3debdd4312e508f9fafb3c29baea9122c50caa8d77bc31f24`.
It has two layers, hidden width32, four query heads/one KV head, head width8,
four experts with two selected, expert intermediate width32, vocabulary7,
nonuniform per-head Q/K RMS scales, split-half RoPE with explicit base10000,
and separate original gate/up/down expert banks. Complete scalar facts are
copied from the actual original GGUF metadata into the golden JSON.

The actual run used Python Mobius commit
`a311ab3f00462ad49c1f57228b145c5851fe369e` and repository oracle
`qwen3moe_reference.py` SHA256
`6a6ea758be57963f67e388a32411be3ea7b3413302c590c966416b126751f93b`.
The pinned Python sources remained unchanged during that run. Python executes
logits and full KV for prefill `[1,3]`, then cached decode `[2]` and `[5]`:
15 comparisons passed, maximum absolute difference from independent NumPy
`1.1920928955078125e-6`. Removing selected-probability renormalization differs
by `0.025756001472473145` in logits. `qwen3moe_python_receipt.json` preserves
that actual run's compact receipt. It records its original local source path;
that path is provenance, not a dependency of the Rust test.

`qwen3moe_routed_f32_expected.npz` is a byte-for-byte copy of that run's
`actual-python/expected.npz`, SHA256
`a19ad32d241afd7fcb48e2cc8a03fb62ecacb373625323d96593b0ac8b102433`.
The golden JSON contains **all18 arrays and shapes** from that file, without
recomputing any reference value: three steps × logits, last hidden state,
and both complete key/value caches for both layers. F32 JSON roundtrip was
checked bit-for-bit. Hidden-state references are independent NumPy results;
the actual Python exported model does not expose hidden state, so those three
arrays are not claimed as direct Python observations.

The new Native test reuses the existing public direct-GGUF golden consumer:
canonical `gguf::build`, original admitted keyed source, explicit Native CPU,
all output names/shapes/elements for all three steps, actual cached state
continuation, source digest, original mapping identity/pointer and selected
initializer provenance, with no generated ONNX/cache files. It calls no Python
or ORT and performs no network downloads. Its new fixture test has not run
merely because the historical export/reference run passed; the final source
union must build/discover/execute it independently.

The source intentionally has **no tokenizer metadata**. The Python run emitted
`serialized-tokenizer-pipeline-incomplete` with tokenizer export omitted.
This validates a bounded token-ID model/tensor reference, not an end-to-end
Qwen3MoE checkpoint/tokenizer package, arbitrary expert variants, or the
Server/Engine public model-loading front door. Those claims need separate
properly tokenized product fixtures and actual endpoint acceptance.
