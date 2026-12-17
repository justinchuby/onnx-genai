//! Declaration-only inspection. No graph lowering, shape inference or weight I/O.
use std::{collections::HashSet, path::Path};

use prost::Message;

use crate::{LoaderError, OnnxLoadLimits, proto::onnx};

/// The model's top-level input/output declarations, in source order.
/// Initializer inputs remain present; callers decide which inputs they expose.
#[derive(Clone, Debug, PartialEq)]
pub struct DeclaredGraphPorts {
    pub inputs: Vec<DeclaredPort>,
    pub outputs: Vec<DeclaredPort>,
}

/// A source declaration, without an execution provider's type restrictions.
/// Generated ONNX types preserve non-tensor types, unrecognized dtype codes,
/// symbolic/unset dimensions, and unknown rank (`shape: None`) versus scalars.
#[derive(Clone, Debug, PartialEq)]
pub struct DeclaredPort {
    pub name: String,
    pub declared_type: Option<onnx::TypeProto>,
    /// Whether a dense or sparse initializer has this name. This does not
    /// remove the declaration or decide whether callers may override its value.
    pub has_initializer: bool,
}

/// Read declarations without opening external weights or copying binary inline
/// payloads. The whole input still undergoes canonical load-limit admission.
///
/// Like runtime weight mappings, binary model files must remain immutable for
/// the duration of this call. The mapping uses the admitted metadata length,
/// rather than implicitly including bytes appended after the size check.
pub fn read_declared_graph_ports(
    path: impl AsRef<Path>,
    limits: &OnnxLoadLimits,
) -> Result<DeclaredGraphPorts, LoaderError> {
    let path = path.as_ref();
    if crate::is_textproto_path(path) {
        let bytes = crate::read_model_binary(path, limits)?;
        return declared_graph_ports(&bytes, limits);
    }
    let io = |source| LoaderError::Io {
        path: path.to_path_buf(),
        source,
    };
    let file = std::fs::File::open(path).map_err(io)?;
    let length = usize::try_from(file.metadata().map_err(io)?.len()).map_err(|_| {
        LoaderError::LoadLimit {
            limit: "binary_bytes",
            requested: usize::MAX,
            maximum: limits.binary_bytes.get(),
        }
    })?;
    crate::limits::check("binary_bytes", length, limits.binary_bytes.get())?;
    if length == 0 {
        return Err(LoaderError::ProtobufParse(format!(
            "ONNX declaration model '{}' is empty; supply a nonempty serialized ONNX model",
            path.display()
        )));
    }
    // SAFETY: The caller keeps the model file immutable during inspection. The
    // map is read-only, has the admitted extent, and no borrowed storage escapes.
    let bytes = unsafe { memmap2::MmapOptions::new().len(length).map(&file) }.map_err(io)?;
    declared_graph_ports(&bytes, limits)
}

/// Inspect serialized binary ONNX declarations. Admission precedes selective
/// decoding, including for skipped nodes and initializer payloads. Missing type
/// metadata is preserved; this API does not infer or validate execution support.
pub fn declared_graph_ports(
    bytes: &[u8],
    limits: &OnnxLoadLimits,
) -> Result<DeclaredGraphPorts, LoaderError> {
    crate::proto::admit_model(bytes, limits)?;
    let model =
        PortModel::decode(bytes).map_err(|error| LoaderError::ProtobufParse(error.to_string()))?;
    let graph = model.graph.ok_or_else(|| {
        LoaderError::GraphBuild(
            "cannot inspect ONNX port declarations: model has no graph; supply an ONNX model with a graph".into(),
        )
    })?;
    let initializers: HashSet<_> = graph
        .initializer
        .into_iter()
        .map(|tensor| tensor.name)
        .chain(
            graph
                .sparse_initializer
                .into_iter()
                .filter_map(|tensor| tensor.values.map(|value| value.name)),
        )
        .collect();
    let project = |port: PortValue| DeclaredPort {
        has_initializer: initializers.contains(&port.name),
        name: port.name,
        declared_type: port.declared_type,
    };
    Ok(DeclaredGraphPorts {
        inputs: graph.input.into_iter().map(project).collect(),
        outputs: graph.output.into_iter().map(project).collect(),
    })
}

// A single private projection owns the few top-level field tags we inspect.
// TypeProto is the canonical generated schema, not an application-specific type
// or a dense-tensor-only conversion. Unlisted protobuf fields are skipped.
#[derive(Clone, PartialEq, Message)]
struct PortModel {
    #[prost(message, optional, tag = "7")]
    graph: Option<PortGraph>,
}
#[derive(Clone, PartialEq, Message)]
struct PortGraph {
    #[prost(message, repeated, tag = "5")]
    initializer: Vec<InitializerName>,
    #[prost(message, repeated, tag = "11")]
    input: Vec<PortValue>,
    #[prost(message, repeated, tag = "12")]
    output: Vec<PortValue>,
    #[prost(message, repeated, tag = "15")]
    sparse_initializer: Vec<SparseInitializerName>,
}
#[derive(Clone, PartialEq, Message)]
struct PortValue {
    #[prost(string, tag = "1")]
    name: String,
    #[prost(message, optional, tag = "2")]
    declared_type: Option<onnx::TypeProto>,
}
#[derive(Clone, PartialEq, Message)]
struct InitializerName {
    #[prost(string, tag = "8")]
    name: String,
}
#[derive(Clone, PartialEq, Message)]
struct SparseInitializerName {
    #[prost(message, optional, tag = "1")]
    values: Option<InitializerName>,
}

#[cfg(test)]
mod tests;
