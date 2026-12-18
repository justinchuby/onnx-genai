# nxrt-cli

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 7: Separation of Responsibility).

## Owns
- Unified CLI and interactive REPL (`serve`, `generate`, `show`, `list`, `transcribe`, `profile`) mapping CLI arguments to engine/server APIs.
- Opt-in `onnx-torch-importer` binary (`pt2` feature) mapping inspect, convert, and run commands to the PT2 importer and native CPU session APIs.

## Does not own
- Duplicated inference loops, tokenizer/template logic, container parsing, or EP/hardware execution logic.
- Protocol logic that diverges from `nxrt-server` or `nxrt-engine`.

## Dependency boundary
- Top-level surface; depends downward on `nxrt-engine`, `nxrt-server`, and GenAI policy crates. Nothing in the workspace depends on it.
- The `pt2` binary calls `onnx-torch-importer` for ingestion and `nxrt-session` for execution; it does not parse archives itself.
