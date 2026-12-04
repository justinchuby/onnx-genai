# Rust Mobius: direct GGUF compilation

Status: implementation in progress. This document defines the requested end state;
it does not assert that the existing importer already provides it.

## Product contract

`Engine` accepts a GGUF file and executes it with the Native backend without a
Python installation, an ahead-of-time export, or generated ONNX files. The Rust
port lives in a separate `onnx-genai-mobius` crate. Input frontends are separate
from shared structural graph builders, so
GGUF is one supported input format rather than the definition of the crate.
The current port prioritizes architectures and companion components represented
by GGUF, including mmproj integration; additional input frontends can reuse the
same builders without duplicating model topology.

The previous importer rendered a dense decoder recipe and published generated
ONNX and metadata into a disk cache. The direct path replaces that publication
with a sealed in-memory graph/source product. One dense profile is a milestone;
the full architecture and companion-component port remains open.

## Boundaries

- The existing runtime loader owns GGUF parsing, tensor ranges and original
  admitted weight mappings. Reuse those capabilities rather than reopening the
  filename, copying all weights, or creating another GGUF parser.
- Mobius resolves architecture declarations into explicit structural parameters
  and builds the existing `onnx-runtime-ir` graph in memory. Geometry comes from
  GGUF metadata and tensor contracts. Architecture names belong to the converter
  registry, never to generic kernels, execution providers or session dispatch.
- The conversion product contains graphs, canonical inference contracts and
  bindings to original weight owners. It does not create an Engine or select an
  execution provider. The crate must not depend on Engine or the ORT facade.
- Engine compiles the in-memory product through the existing Native session
  machinery. Tokenization, cancellation, model identity, named state and output
  publication retain their existing owners and semantics.
- Quantized tensors retain their original representation when the selected
  Native operators support it. Unsupported semantics produce an actionable
  capability error; no implicit Python/ORT fallback, lossy conversion, or dense
  whole-model materialization.

## Implementation order

1. Establish the independent crate and typed conversion contracts. Move reusable
   conversion logic out of the ORT facade with all callers updated; do not leave
   compatibility reexports. Existing authored recipes may supply regression
   oracles during migration, but are not the architecture-building API.
2. Build a complete first structural decoder directly as runtime IR. Compare its
   actual numeric outputs and prefill/decode trajectory against the Python
   Mobius path using the same tiny GGUF source and an independent numeric oracle.
3. Route Engine/Server bare-GGUF loading through the in-memory product, preserving
   original source and weight ownership across worker creation. Prove loading
   from a read-only source with no generated ONNX/metadata files or import-cache
   requirement, and run actual Native generation with ORT unavailable.
4. Migrate the Python GGUF architecture registry by structural capability cohorts:
   decoder variations, routed experts, recurrent/hybrid models, task heads and
   GGUF projector/companion products. Maintain separate declared, constructed and
   executed coverage; one dense decoder is not the complete port.

## Acceptance

Use source-bound Native tests, positive test discovery, and the canonical host
file lock. Verify actual weight-backing sharing, nonconstant logits, prefill and
incremental decoding, quantized tensor execution, malformed/missing tensor
diagnostics, cancellation and a healthy retry. Exercise the public Engine and
Server paths rather than accepting only graph construction. Audit all old
disk-cache consumers before removal and update documentation and packaging.

Resource controls remain coarse admission guardrails for input size, graph
expansion and major allocations. Ordinary converter structures do not receive
per-string, per-node or header accounting credits.

## Integration findings

The session builder already accepts an in-memory graph, but its graph branch
currently bypasses keyed-weight resolution. Passing a graph and GGUF files to
that branch is therefore not evidence of a bound executable product. Add a
canonical loader bridge that resolves the graph's declared initializers through
existing keyed-source validation and the original admitted source. Use the
configured session builder, preserving execution resources and load limits,
rather than the convenience graph constructor's defaults.

Prepared-model execution must also stop requiring path-based ONNX metadata hints,
filesystem graph-size probes, graph-path canonicalization and import-cache
verification. Keep source identity, display paths and package resolution separate
from an executable graph capability. The original GGUF mapping remains alive
through workers and all retained weight references.

Python conversion provenance: Mobius revision
`a311ab3f00462ad49c1f57228b145c5851fe369e`, MIT license, Copyright (c) 2026
Microsoft Corporation. Preserve the applicable notices in the conversion crate.

## Current layering

The GGUF frontend owns wire fields, defaults, semantic-field closure and original
source keys. `models::dense` owns semantic tensor roles, the single structural
resolver and complete causal dense topology. Its resolved type has private
fields, so another frontend uses the same validation rather than constructing
an unchecked executable configuration. Primitive IR construction is shared below
that layer. Actual weight ranges remain authoritative in the admitted source
index and canonical loader.

Engine retains the graph, typed metadata, tokenizer and original source mapping.
Native planning and execution consume the same admitted source through the
configured session builder. Server reads prepared metadata directly, including
context limits; source-directory sidecars are not implicit input to an imported
product. Compiler source identity normalizes only Rust CRLF line endings, while
metadata uses canonical object ordering and real payload bytes retain their
original identity.
