# onnx-runtime-loader

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 12: Separation of Responsibility).

## Owns
- Model and weight ingress: ONNX protobuf/external-data loading, memory-mapped weights, SafeTensors/GGUF container indexing and header scanning, and function inlining into `onnx-runtime-ir`.

## Does not own
- Graph execution, EP kernels, KV caching, HTTP/Hub networking, or GenAI generation policies.

## Dependency boundary
- Graph ingress layer; depends downward on `onnx-runtime-ir`, `onnx-runtime-shape-inference`, and foundation crates. Owns container byte parsing so higher layers stay format-free.
