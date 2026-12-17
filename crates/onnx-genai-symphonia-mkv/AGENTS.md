# onnx-genai-symphonia-mkv

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 12: Separation of Responsibility).

## Owns
- Maintained upstream Symphonia Matroska/WebM demuxer fork with explicit bounded Opus presentation.

## Does not own
- Audio preprocessing policy or runtime/GenAI dependencies.

## Dependency boundary
- Isolated vendored media demuxer; zero dependencies on runtime/GenAI crates.
