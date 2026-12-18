# Cache execution qualification fixtures

Exact copies of the repository's real Mobius fixtures, used to exercise bounded canonical GGUF header framing and original cached file selection. These tests do not claim full decoder, tokenizer, image-chat, or remote inference execution. Success controls are complete GGUF files, not magic-only stubs.

- `clip_mlp_legacy_f32.gguf`: copied from `crates/onnx-genai-mobius/tests/fixtures/clip_mlp_legacy_f32.gguf`; SHA256 `f4291db8f81cbf20f02a83cbd0655b9b5446a24eaf39e023706b65d5d87fe7fe`.
- `python_llama_f32.gguf`: copied from `crates/onnx-genai-mobius/tests/fixtures/python_llama_f32.gguf`; SHA256 `f423c4b47723fa5a229508373d0bca20d13e37363a86ce744dd39166a21c0e4c`.

Source and licensing remain those of the original Mobius fixtures and their committed provenance. The projector is the real legacy-converter tiny CLIP+MLP fixture; it is a role/path selection control here. Payload tensors are deliberately not decoded during cold cache qualification. Architecture, tokenizer, geometry, original mapping admission, and selected companion execution remain PreparedModel responsibilities.
