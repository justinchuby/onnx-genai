# Mutable execution-state decoder oracle

This authored test decoder preserves the ordinary tiny-native-engine declared
KV/input ABI and replaces only its constant two-token logits with seeded ONNX
RandomUniform(seed=7, shape=[1,1,2], dtype=FLOAT). The graph name is explicit for
the independent official ONNX checker. Seed/geometry are fixture facts, never
runtime model rules. The exact independent Python counter permutation gives
pairwise argmax IDs [0,1,0,1,0,0,0,0,0,1]; oracle.json records the raw f32 values.

After the first forward, a complete capture must preserve the next random word
counter as well as external KV/history. A fresh-worker file restore that omits
that counter restarts at pair0 rather than pair1. Likewise, restoring after a
continuation in the same worker must rewind the stream. This tests a physical
ONNX Session's stream progression; it does not justify implicitly reseeding on
an unrelated request or ignoring named-conversation ownership.
