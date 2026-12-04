# Gemma same-original-source numerical reference

The committed GGUF is the actual F32 hidden64 container exported by the Rust
Native gemma_native test, not a separately regenerated Python input. It uses
primary Gemma semantics: effective GGUF RMS weights (converter already added1),
split-half RoPE, tanh GeGLU, lookup-only sqrt64=8 and raw tied embedding logits.
No biases, learned Q/K norms or independent output.weight are added.

Python Mobius revision a311ab3f00462ad49c1f57228b145c5851fe369e (Microsoft/MIT)
and independent NumPy equations actually executed the same bytes offline using
gemma_reference.py. The receipt and golden retain source/reference/NPZ hashes,
actual errors and the independently observed missing-gain counterexample. All
exposed Python logits and K/V were compared; hidden is independent NumPy only
when Python does not expose it. Source SHA:14eaefa9d470789aad04d84fec88bde1fa10d5e82d2e9e8b73c1745e97ce87f9.

Reproduce in the existing pinned environment without downloads:
PYTHONPATH=/path/to/mobius/src python gemma_reference.py NEW_OUTPUT --gguf gemma_effective_norm_f32.gguf
The output directory must not exist. The Rust shared python_dense_native wrapper
is a separate Native acceptance gate against the frozen complete golden.

The actual cross-implementation fixture has hidden64, whose exact gain is8.
The primitive hidden32 regression separately requires the unrounded sqrtf32
bits (not Python's rounded5.66) in the actual IR. This does not claim Python
parity for non-square hidden widths. General Gemma variants, arbitrary real
weights/devices, mmproj and the rest of the architecture inventory remain open.
