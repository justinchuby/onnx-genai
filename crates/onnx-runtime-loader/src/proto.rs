//! ONNX protobuf decoding (§19.1).
//!
//! The `onnx` submodule contains the `prost`-generated types compiled from the
//! vendored `onnx-runtime-ir/proto/onnx.proto3` by that crate's build script.
//! [`decode_model`] parses a
//! serialized `ModelProto` from bytes.

use prost::Message;

use crate::LoaderError;

/// The `prost`-generated ONNX protobuf types (package `onnx`).
pub use onnx_runtime_ir::onnx;

pub use onnx::ModelProto;

/// Encoded `FileDescriptorSet` for the exact vendored ONNX schema used to
/// generate [`onnx`]. Textual codecs use this descriptor so every present and
/// future field in the bound proto is handled from one source of truth.
pub const FILE_DESCRIPTOR_SET: &[u8] = onnx_runtime_ir::ONNX_FILE_DESCRIPTOR_SET;

/// Admit serialized ONNX structure without allocating its decoded messages.
/// Inspection/projection readers must call this before their own protobuf decode.
pub fn admit_model(bytes: &[u8], limits: &crate::OnnxLoadLimits) -> Result<(), LoaderError> {
    crate::limits::admit_wire(bytes, limits)
}

/// Decode a [`ModelProto`] from serialized protobuf bytes after admission.
pub fn decode_model(
    bytes: &[u8],
    limits: &crate::OnnxLoadLimits,
) -> Result<ModelProto, LoaderError> {
    admit_model(bytes, limits)?;
    ModelProto::decode(bytes).map_err(|e| LoaderError::ProtobufParse(e.to_string()))
}

/// Convert an ONNX protobuf **TextFormat** (`.textproto`) document into the
/// binary protobuf wire encoding of a `ModelProto`.
///
/// Parsing is descriptor-driven from the exact vendored ONNX schema (via
/// [`FILE_DESCRIPTOR_SET`]), so every bound message, field, oneof, and enum is
/// covered — the same source of truth used to generate the prost types. The
/// returned bytes are byte-for-byte loadable by [`decode_model`] and the
/// weight/graph build path, so a textproto fixture flows through the identical
/// binary-decode pipeline as a real `.onnx` model.
///
/// This conversion preserves external-data descriptors. Path-based loader
/// entry points resolve them relative to the TextFormat file's directory.
pub fn textproto_to_binary(
    text: &str,
    limits: &crate::OnnxLoadLimits,
) -> Result<Vec<u8>, LoaderError> {
    crate::limits::admit_text(text, limits)?;
    use prost_reflect::{DescriptorPool, DynamicMessage};
    use std::sync::OnceLock;

    static POOL: OnceLock<DescriptorPool> = OnceLock::new();
    let pool = POOL.get_or_init(|| {
        DescriptorPool::decode(FILE_DESCRIPTOR_SET)
            .expect("the generated ONNX descriptor set must be valid")
    });
    let descriptor = pool
        .get_message_by_name("onnx.ModelProto")
        .expect("the ONNX descriptor set must define onnx.ModelProto");
    let dynamic = DynamicMessage::parse_text_format(descriptor, text)
        .map_err(|e| LoaderError::TextProtoParse(e.to_string()))?;
    crate::limits::check(
        "binary_bytes",
        dynamic.encoded_len(),
        limits.binary_bytes.get(),
    )?;
    let binary = dynamic.encode_to_vec();
    admit_model(&binary, limits)?;
    Ok(binary)
}
