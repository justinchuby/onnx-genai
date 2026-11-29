# onnx-genai-symphonia-ogg

Workspace-owned MPL-2.0 derivative of Symphonia Ogg 0.6.1. Public core, common
and metadata crates remain the published exact 0.6.1 packages. Only the private
GenAI content probe prefers this reader; global format registration is unchanged.

The Opus mapper reads the RFC 6716 six-bit code-3 frame count. Its declared
initial-timestamp policy enforces RFC 7845 section 4.5: non-EOS initial granules
cannot precede raw packet duration, short EOS data begins at zero and cannot
precede pre-skip, and larger granules imply a nonzero coded origin even for
single-EOS streams. Generic FLAC/Vorbis timing retains its upstream behavior.

The preprocessing layer clips raw PCM relative to that coded origin, applies
pre-skip once and enforces the exact final granule. It concatenates valid audio;
it does not insert silence to render absolute A/V time. Page loss/discontinuity
remains an explicit error rather than a fabricated waveform.

`UPSTREAM.json`, the packaged original `.crate` archive and `verify_upstream.py`
identify all copied files. `CHANGES.md` records the modifications. `build.rs`
stages the canonical covered source into OUT_DIR for Python/CLI wheel inclusion;
`verify_distribution.py` inspects wheel/sdist source availability without extraction.

Tests contain actual libopus 1.6.1 encoded CELT packets with 32/40/48 frames and
independent reference PCM, including positive-origin, single-EOS, cropped
multi-page and tail-trimmed recordings. `tests/generate_opus.py` regenerates
fixtures using libopus; normal tests use only checked-in data. Manifest hashes
and exact sample geometry are recorded in `tests/fixtures/manifest.json`.

```sh
python3 crates/onnx-genai-symphonia-ogg/verify_upstream.py
cargo test -p onnx-genai-symphonia-ogg
cargo test -p onnx-genai-preprocess --test audio_ogg_presentation
```
