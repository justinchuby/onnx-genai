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

The current GGUF route is the LLAMA dense causal RMS/full adjacent-pair
RoPE/SwiGLU profile with split Q/K/V projections, GQA, per-layer geometry,
optional biases, tied output weights and declared F32/F16/BF16 KV storage.
Packed weights retain their physical encoding for Native operators. Unsupported
architecture, source fields and tensor semantics fail explicitly. Other GGUF
architectures, mmproj components and additional input frontends remain work.

The previous `graph_recipe` implementation is a transitional regression oracle.
Engine direct GGUF loading uses typed builders and the admitted source; it needs
no writable conversion cache or generated graph/metadata files.

The tests include independent scalar full-output checks, authored Q4 levels,
actual Python Mobius/NumPy golden data and an explicit SafeTensors consumer of
shared semantic roles. Fixtures and provenance are inside the crate archive.
The SafeTensors case supplies its structural definition explicitly; automated
checkpoint configuration import is separate work.

Run `cargo test -p onnx-genai-mobius` in the workspace. Prepublication standalone
archive checks use exact local dependency patches when workspace development
versions are not yet in the registry; those checks do not publish a package.

Port reference: [Microsoft Mobius](https://github.com/onnxruntime/mobius), source
revision `a311ab3f00462ad49c1f57228b145c5851fe369e`. See NOTICE for its MIT
license and Copyright (c) 2026 Microsoft Corporation.
