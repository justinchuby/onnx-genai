# onnx-genai-mobius

Shared model graph construction in Rust, with GGUF as the first input frontend.
The crate builds the existing `onnx-runtime-ir::Graph` and canonical inference
contracts in memory. The caller owns source admission, weight mappings and
execution-provider selection.

`gguf::build` resolves container facts and tensor names into semantic roles.
`models::dense::resolve` validates structural geometry once and returns a sealed
resolved model; `models::dense::build` constructs its complete topology. Shared
builders accept arbitrary initializer keys and have no GGUF field or filename
conventions. The canonical runtime loader binds original keyed weight sources;
conversion does not copy model weights or emit an ONNX file.

The current GGUF routes are bounded full-causal dense profiles: LLAMA uses full
adjacent-pair RoPE; Qwen2 uses full split-half RoPE and actual optional Q/K/V
bias tensors. Qwen3 adds actual per-head Q/K RMS normalization before full
split-half RoPE. LLAMA/Qwen2/Qwen3 use SwiGLU. Gemma uses tanh GeGLU,
converter-effective GGUF RMS scales directly (no second +1), exact sqrt(hidden)
only on embedding lookup and the original unscaled embedding for tied logits.
The profiles share explicit norm/gated-activation topology, split projections,
GQA, per-layer geometry and declared F32/F16/BF16 KV storage.
Packed weights retain their physical encoding for Native operators. Unsupported
architecture, source fields and tensor semantics fail explicitly. Other GGUF architectures,
mmproj components and additional input frontends remain work.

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

Gemma has independent full-output scalar/Q4 controls, a same-original-GGUF
Python/NumPy golden and public Engine owner/cancellation/no-Disk tests. The
[provenance](tests/fixtures/GEMMA_PROVENANCE.md) scopes the actual Python fixture
to hidden64 (exact gain8). A separate hidden32 Native/IR control requires the
unrounded sqrtf32 gain bits rather than Python's rounded5.66. This is not
Python parity for non-square hidden widths or support for Gemma2/Gemma3 and
other variants. Full architecture and mmproj coverage remain unfinished.
