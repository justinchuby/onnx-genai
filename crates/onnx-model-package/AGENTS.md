# onnx-model-package

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 12: Separation of Responsibility).

## Owns
- Pure-Rust parsing, variant selection, path resolution, and validation of model-package directories and manifests.

## Does not own
- Model execution, HTTP downloading, EP probing, or inference policies.

## Dependency boundary
- Package-format ingress crate; minimal dependencies, free of `onnx-runtime-session`, EPs, and `onnx-genai-engine`.
