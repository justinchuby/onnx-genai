# onnx-genai-symphonia-ogg

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 12: Separation of Responsibility).

## Owns
- Maintained upstream Symphonia Ogg demuxer fork with exact Opus packet/granule clocks.

## Does not own
- Audio preprocessing policy or runtime/GenAI dependencies.

## Dependency boundary
- Isolated vendored media demuxer; zero dependencies on runtime/GenAI crates.
