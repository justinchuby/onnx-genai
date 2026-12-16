//! Actionable error types for the PT2 archive importer.

use std::fmt;
use std::path::PathBuf;

use thiserror::Error;

/// One ATen / PyTorch operator call that Phase 1 lowering does not support yet.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnsupportedOp {
    /// Fully-qualified operator target (for example `torch.ops.aten.fft_rfft.default`).
    pub target: String,
    /// Optional FX node name in the ExportedProgram graph.
    pub node_name: Option<String>,
    /// Input operand dtype/rank summary for diagnosis.
    pub input_summary: String,
}

impl fmt::Display for UnsupportedOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.node_name {
            Some(name) => write!(
                f,
                "{} (node '{name}', inputs: {})",
                self.target, self.input_summary
            ),
            None => write!(f, "{} (inputs: {})", self.target, self.input_summary),
        }
    }
}

/// Errors produced while reading, lowering, or validating a PyTorch PT2 archive.
#[derive(Debug, Error)]
pub enum ImportError {
    #[error("I/O error{}: {source}; verify that the file exists and is readable", path.as_ref().map(|p| format!(" on '{}'", p.display())).unwrap_or_default())]
    Io {
        path: Option<PathBuf>,
        #[source]
        source: std::io::Error,
    },

    #[error("invalid PT2 archive: {reason}. {suggestion}")]
    InvalidArchive { reason: String, suggestion: String },

    #[error(
        "unsupported PT2 archive version '{found}' (supported: {supported}); re-export the model with a compatible PyTorch version or update onnx-torch-importer"
    )]
    UnsupportedArchiveVersion {
        found: String,
        supported: &'static str,
    },

    #[error("model '{requested}' was not found in the PT2 archive (available models: {}); pass one of the listed model names via ImportOptions::model_name", available.join(", "))]
    ModelNotFound {
        requested: String,
        available: Vec<String>,
    },

    #[error("PT2 archive contains multiple models ({}) and no default 'model' entry; specify the target model via ImportOptions::model_name or --model", available.join(", "))]
    AmbiguousModelSelection { available: Vec<String> },

    #[error(
        "failed to parse ExportedProgram JSON for model '{model_name}' at '{path}': {source}; ensure the archive was created by torch.export.save() / package_pt2() with schema v8.x"
    )]
    SchemaParse {
        model_name: String,
        path: String,
        #[source]
        source: serde_json::Error,
    },

    #[error("unsupported PT2 payload '{fqn}' at '{path}': {reason}. {suggestion}")]
    UnsupportedPayload {
        fqn: String,
        path: String,
        reason: String,
        suggestion: String,
    },

    #[error(
        "invalid tensor payload for '{fqn}': {detail}; verify that the archive tensor bytes match its TensorMeta sizes, strides, storage_offset, and dtype"
    )]
    InvalidTensorData { fqn: String, detail: String },

    #[error(
        "unsupported PyTorch ScalarType ({scalar_type}) in {context}; cast the tensor to a standard numeric or boolean dtype before exporting"
    )]
    UnsupportedDtype { context: String, scalar_type: i32 },

    #[error(
        "invalid ExportedProgram graph signature: {detail}; re-export with torch.export.export().run_decompositions() if the graph contains unsupported calling conventions"
    )]
    InvalidSignature { detail: String },

    #[error("failed to lower node '{node}' ({target}): {detail}")]
    Lowering {
        node: String,
        target: String,
        detail: String,
    },

    #[error("{}", format_unsupported_ops(.0))]
    UnsupportedOps(Vec<UnsupportedOp>),

    #[error(
        "shape inference failed on lowered ONNX graph: {0}; check that symbolic inputs and operator ranks are consistent"
    )]
    ShapeInference(String),

    #[error("graph optimization failed on lowered ONNX graph: {0}")]
    Optimization(String),

    #[error(
        "lowered ONNX graph failed IR validation: {0}; this indicates a lowering invariant violation in onnx-torch-importer"
    )]
    GraphValidation(String),

    #[error(
        "failed to synthesize or validate InferenceMetadata: {0}; verify ImportOptions::state_hints and stateful I/O contracts"
    )]
    MetadataSynthesis(String),

    #[error("failed to encode ONNX model: {0}")]
    Encode(String),
}

fn format_unsupported_ops(ops: &[UnsupportedOp]) -> String {
    let mut out = format!(
        "ExportedProgram contains {} unsupported operator(s) in onnx-torch-importer Phase 1:\n",
        ops.len()
    );
    for op in ops {
        out.push_str("  - ");
        out.push_str(&op.to_string());
        out.push('\n');
    }
    out.push_str(
        "Hint: try running `ep.run_decompositions()` in PyTorch before saving the `.pt2` archive, \
         or implement lowering for these targets in `onnx-torch-importer`.",
    );
    out
}

/// Convenience result alias for importer operations.
pub type Result<T> = std::result::Result<T, ImportError>;
