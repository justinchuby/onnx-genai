# onnx-genai-mobius

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 7: Separation of Responsibility).

## Owns
- Typed ONNX opset-29 model graph construction, architecture recipes, and GGUF-to-ONNX frontend lowering into `Graph` + `InferenceMetadata`.
- Declaring explicit `StateAliasing` on fixed-capacity KV groups emitted into `InferenceMetadata` (checked by `.github/scripts/verify_hotpath_invariants.py`).

## Does not own
- Inference execution, decode loops, KV scheduling, EP kernels, or emitting `com.microsoft` ops (Rule 2).

## Dependency boundary
- Model-graph builder/importer; production dependencies flow downward to `onnx-runtime-ir`, `onnx-runtime-loader`, `onnx-runtime-shape-inference`, and `onnx-genai-metadata`. Must not add production dependencies on `onnx-runtime-session` or EPs (`[dev-dependencies]` may use them for end-to-end tests).
