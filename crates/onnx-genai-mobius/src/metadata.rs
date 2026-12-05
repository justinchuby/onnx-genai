//! Canonical typed decoder/workflow contracts, independent of rendering.
use crate::{MobiusError, ModelGraphInfo, Result};
use onnx_genai_metadata::{
    BatchLayout, DecoderAbi, InferenceMetadata, TensorContract, TensorDimension, TokenFacts,
    decoder_workflow::{DecoderFacts, decoder_workflow},
};
use std::collections::{BTreeMap, BTreeSet};
fn invalid(detail: impl std::fmt::Display) -> MobiusError {
    MobiusError::InvalidArgument(format!(
        "declared graph metadata product: {detail}; repair its typed decoder contract or source facts"
    ))
}
/// A canonical generated document and its validated typed interpretation.
/// Both are immutable until the caller consumes the product.
pub struct MetadataProduct {
    document: serde_json::Value,
    metadata: InferenceMetadata,
}
impl MetadataProduct {
    pub fn document(&self) -> &serde_json::Value {
        &self.document
    }
    /// Stop serialization at the configured document bound without allocating
    /// a second JSON buffer. This is an expansion guard, not memory accounting.
    pub fn check_json_size(&self, maximum: usize) -> Result<()> {
        struct LimitedSize {
            written: usize,
            maximum: usize,
        }
        impl std::io::Write for LimitedSize {
            fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
                if bytes.len() > self.maximum.saturating_sub(self.written) {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::WriteZero,
                        "constructed metadata exceeds the configured JSON output size",
                    ));
                }
                self.written += bytes.len();
                Ok(bytes.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        serde_json::to_writer(&mut LimitedSize { written: 0, maximum }, &self.document)
            .map_err(|error| invalid(format!(
                "constructed metadata exceeds metadata_bytes={maximum} or cannot be serialized: {error}; raise the explicit metadata output limit or repair its document"
            )))
    }
    pub fn into_metadata(self) -> InferenceMetadata {
        self.metadata
    }
}
/// Build ordinary executable metadata from the real graph I/O and authored ABI.
/// This function neither renders templates nor opens a model/weight file.
/// The caller retains allocation/source authority for construction and execution.
pub fn decoder_metadata(
    decoder: DecoderAbi,
    batch_axis: usize,
    graph: &ModelGraphInfo,
    implementation: onnx_genai_metadata::ComponentImplementation,
    metadata: serde_json::Map<String, serde_json::Value>,
    special_tokens: &TokenFacts,
) -> Result<MetadataProduct> {
    if special_tokens.eos_token_id.is_empty() {
        return Err(invalid(
            "policy.special_tokens.eos_token_id must contain the actual resolved end-of-generation inventory",
        ));
    }
    if metadata.contains_key("pipeline") {
        return Err(invalid(
            "decoder contract and pipeline are both present; supply one authoritative ABI",
        ));
    }
    let max_sequence_length = metadata
        .get("model")
        .and_then(|model| model.get("max_sequence_length"))
        .and_then(serde_json::Value::as_u64)
        .and_then(|value| usize::try_from(value).ok())
        .filter(|value| *value > 0)
        .ok_or_else(|| {
            invalid("model.max_sequence_length requires a positive platform-sized integer")
        })?;
    let mut contracts = BTreeMap::new();
    for port in graph.inputs.iter().chain(&graph.outputs) {
        if batch_axis >= port.dimensions.len() {
            return Err(invalid(format_args!(
                "port {:?} rank {} does not contain declared batch axis {}",
                port.name,
                port.dimensions.len(),
                batch_axis
            )));
        }
        let contract = TensorContract {
            dtype: port.dtype.clone(),
            shape: port
                .dimensions
                .iter()
                .map(|dimension| match dimension {
                    None => Ok(TensorDimension::Any),
                    Some(value) => {
                        i64::try_from(*value)
                            .map(TensorDimension::Fixed)
                            .map_err(|_| {
                                invalid(format_args!(
                                    "port {:?} dimension {value} exceeds i64",
                                    port.name
                                ))
                            })
                    }
                })
                .collect::<Result<Vec<_>>>()?,
            optional: false,
            batch_layout: BatchLayout::RequestAligned { axis: batch_axis },
            padding: Vec::new(),
        };
        if let Some(previous) = contracts.insert(port.name.clone(), contract.clone())
            && previous != contract
        {
            return Err(invalid(format_args!(
                "input/output port {:?} has conflicting actual graph contracts",
                port.name
            )));
        }
    }
    let workflow = decoder_workflow(
        &decoder,
        implementation,
        &DecoderFacts {
            max_sequence_length: Some(max_sequence_length),
            port_contracts: contracts,
        },
    )
    .map_err(invalid)?;
    workflow_metadata(
        workflow,
        graph,
        onnx_genai_metadata::decoder_workflow::DECODER_COMPONENT,
        metadata,
        special_tokens,
    )
}
/// Publish a complete authored multi-component workflow against the actual
/// decoder graph ports. No ONNX path, template graph or fabricated input port.
pub fn workflow_metadata(
    mut workflow: onnx_genai_metadata::WorkflowSpec,
    graph: &ModelGraphInfo,
    decoder_component: &str,
    mut metadata: serde_json::Map<String, serde_json::Value>,
    special_tokens: &TokenFacts,
) -> Result<MetadataProduct> {
    if special_tokens.eos_token_id.is_empty() || metadata.contains_key("pipeline") {
        return Err(invalid(
            "complete workflow metadata needs actual EOS facts and no competing pipeline document",
        ));
    }
    // This renderer authors a new current-schema product, rather than an
    // offline migration that may retain pre-publication-protocol defaults.
    workflow.publication_mode_authored = true;
    for output in workflow.outputs.values_mut() {
        output.family_authored = true;
    }
    // The canonical builder accepts a partial fact set for offline migration.
    // An executable import has the actual graph and must not invent a missing
    // input or silently omit a graph port from its companion product.
    let component = workflow.components.get(decoder_component).ok_or_else(|| {
        invalid("canonical workflow builder did not produce its declared decoder component")
    })?;
    for (direction, actual, declared) in [
        (
            "input",
            graph
                .inputs
                .iter()
                .map(|port| port.name.as_str())
                .collect::<BTreeSet<_>>(),
            component
                .ports
                .inputs
                .keys()
                .map(String::as_str)
                .collect::<BTreeSet<_>>(),
        ),
        (
            "output",
            graph
                .outputs
                .iter()
                .map(|port| port.name.as_str())
                .collect::<BTreeSet<_>>(),
            component
                .ports
                .outputs
                .keys()
                .map(String::as_str)
                .collect::<BTreeSet<_>>(),
        ),
    ] {
        if actual != declared {
            return Err(invalid(format_args!(
                "{direction} inventory disagrees with actual graph: actual={actual:?}, companion={declared:?}"
            )));
        }
    }
    metadata.insert("pipeline".into(), serde_json::json!({"workflow": workflow}));
    let document = serde_json::Value::Object(metadata);
    let metadata: InferenceMetadata = serde_json::from_value(document.clone())
        .map_err(|error| invalid(format_args!("decode normal inference metadata: {error}")))?;
    onnx_genai_metadata::validate_metadata(&metadata)
        .map_err(|errors| invalid(errors.join("; ")))?;
    Ok(MetadataProduct { document, metadata })
}
