# onnx-genai-symphonia-isomp4

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 12: Separation of Responsibility).

## Owns
- Maintained upstream Symphonia ISO MP4 demuxer fork with bounded sample-exact Opus presentation.

## Does not own
- Audio preprocessing/resampling policy (lives in `onnx-genai-preprocess`) or runtime/GenAI dependencies.

## Dependency boundary
- Isolated vendored media demuxer; zero dependencies on runtime/GenAI crates.
