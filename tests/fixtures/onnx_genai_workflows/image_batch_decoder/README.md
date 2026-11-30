# Ordered image-batch decoder fixture

This tiny fixture executes one or more encoded images and audio features through
the actual Native workflow. Its image adapter declares
`onnx-genai.image-preprocess@3`: `encoded` holds the original ordered files
concatenated byte-for-byte, and `offsets` holds one int64 start per file plus the
final byte extent. No delimiter or image-format signature separates the files.

The authored preprocessing program resizes each file to 2x2 RGB and produces four
patches per image. Shared outputs belong to the single logical request; they do
not grant permission to broadcast a shared tensor between independent requests.
Image placeholder expansion uses the actual per-file preprocessing summaries.

For black/white witnesses, each white image contributes `2^index` to an ordered
binary code. Actual graph logits select ID `4 + code`, with an additional eight
for nonsilent audio. Reversing a black/white pair selects a different token.
Actual carried KV stores the same joint image/audio identity; stale KV from a
different condition selects `tok21` instead. The existing authored KV initializer
and sequence-input graphs determine cache geometry, masks and positions.

The fixture's 16-token context admits one, two or three four-patch images with
the output lengths used by its tests. This witness does not impose a production
image-count or geometry limit. Adapter admission uses the explicit byte budget,
preprocessor image-count/decoded-byte budgets and package context.

Reproduce the seven runtime assets with `python generate.py` in an environment
containing ONNX and NumPy. Generated ONNX checking and reference execution alone
do not establish Native, preprocessing, HTTP or browser acceptance; those require
actual source-bound runtime tests.
