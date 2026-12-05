//! `onnx-genai` binary entry point for local development.
//!
//! All logic lives in the library crate ([`_onnx_genai_server::run`]) so it can
//! be shared with the `onnx-genai-server` wheel's PyO3 entry point. The
//! published nxrt wheel invokes the same entry point. Native execution does
//! not require ONNX Runtime; its optional reference backend resolves ORT only
//! when explicitly selected.
fn main() -> anyhow::Result<()> {
    _onnx_genai_server::run(std::env::args().collect())
}
