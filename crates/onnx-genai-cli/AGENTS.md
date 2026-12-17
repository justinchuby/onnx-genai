# onnx-genai-cli

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 12: Separation of Responsibility).

## Owns
- Unified CLI and interactive REPL (`serve`, `generate`, `show`, `list`, `transcribe`, `profile`) mapping CLI arguments to engine/server APIs.

## Does not own
- Duplicated inference loops, tokenizer/template logic, container parsing, or EP/hardware execution logic.
- Protocol logic that diverges from `onnx-genai-server` or `onnx-genai-engine`.

## Dependency boundary
- Top-level surface; depends downward on `onnx-genai-engine`, `onnx-genai-server`, and GenAI policy crates. Nothing in the workspace depends on it.
