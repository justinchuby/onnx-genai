//! Convert an authored foreign-container metadata product into the canonical
//! workflow. This does not repair or infer an existing package's missing ABI.
use super::{Output, render_graph_recipe_into};
use crate::{GraphIo, OrtError, Result};
use onnx_genai_metadata::{
    BatchLayout, DecoderAbi, InferenceMetadata, TensorContract, TensorDimension,
    decoder_workflow::{DecoderFacts, decoder_workflow},
};
use serde::Deserialize;
use std::{
    collections::{BTreeMap, BTreeSet},
    num::NonZeroU64,
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Product {
    decoder: DecoderAbi,
    /// Explicit alignment from the recipe, never guessed from a tensor rank.
    batch_axis: usize,
    metadata: serde_json::Map<String, serde_json::Value>,
}

fn invalid(detail: impl std::fmt::Display) -> OrtError {
    OrtError::InvalidArgument(format!(
        "declared graph metadata product: {detail}; repair its companion recipe or source facts"
    ))
}

/// Generate normal inference metadata for the actual rendered graph.
///
/// Both output buffers are caller-owned, pre-admitted scratch. Rendering and
/// serialization cannot grow them. JSON/ABI/workflow construction retains the
/// existing explicitly opaque constructor allocation boundary; byte limits are
/// not a claim about allocator usable bytes or complete process Host coverage.
/// On failure neither partially written buffer may be published. On success
/// `output[..written]` is the ordinary validated inference-metadata document.
#[allow(clippy::too_many_arguments)]
pub fn render_decoder_metadata_into(
    source: &str,
    facts: &serde_json::Value,
    max_operations: NonZeroU64,
    graph: &dyn GraphIo,
    artifact: &str,
    recipe_scratch: &mut [u8],
    output: &mut [u8],
) -> Result<(InferenceMetadata, usize)> {
    let special = facts
        .get("policy")
        .and_then(|policy| policy.get("special_tokens"))
        .ok_or_else(|| {
            invalid(
                "policy.special_tokens requires the actual tokenizer's resolved numeric TokenFacts",
            )
        })?;
    let special: onnx_genai_metadata::TokenFacts = serde_json::from_value(special.clone())
        .map_err(|error| {
            invalid(format_args!(
                "policy.special_tokens must be typed TokenFacts: {error}"
            ))
        })?;
    if special.eos_token_id.is_empty() {
        return Err(invalid(
            "policy.special_tokens.eos_token_id must contain the actual resolved end-of-generation inventory",
        ));
    }
    let written = render_graph_recipe_into(source, facts, max_operations, recipe_scratch)?;
    let mut product: Product = serde_json::from_slice(&recipe_scratch[..written])
        .map_err(|error| invalid(format_args!("decode companion JSON: {error}")))?;
    if product.metadata.contains_key("pipeline") {
        return Err(invalid(
            "companion declares both a decoder ABI and a pipeline; emit one authoritative ABI",
        ));
    }
    let max_sequence_length = product
        .metadata
        .get("model")
        .and_then(|model| model.get("max_sequence_length"))
        .and_then(serde_json::Value::as_u64)
        .and_then(|value| usize::try_from(value).ok())
        .filter(|value| *value > 0)
        .ok_or_else(|| {
            invalid("model.max_sequence_length requires a positive platform-sized integer")
        })?;
    let mut contracts = BTreeMap::new();
    for port in graph.inputs().iter().chain(graph.outputs()) {
        if product.batch_axis >= port.shape.len() {
            return Err(invalid(format_args!(
                "port {:?} rank {} does not contain declared batch axis {}",
                port.name,
                port.shape.len(),
                product.batch_axis
            )));
        }
        let dtype =
            onnx_std::ir::DataType::from_onnx(port.dtype.to_onnx() as i32).ok_or_else(|| {
                invalid(format_args!(
                    "port {:?} has an unsupported ONNX dtype",
                    port.name
                ))
            })?;
        let contract = TensorContract {
            dtype: crate::pipeline_admission::dtype_name(dtype).into(),
            shape: port
                .shape
                .iter()
                .map(|dimension| {
                    if *dimension < 0 {
                        TensorDimension::Any
                    } else {
                        TensorDimension::Fixed(*dimension)
                    }
                })
                .collect(),
            optional: false,
            batch_layout: BatchLayout::RequestAligned {
                axis: product.batch_axis,
            },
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
    let mut workflow = decoder_workflow(
        &product.decoder,
        artifact,
        &DecoderFacts {
            max_sequence_length: Some(max_sequence_length),
            port_contracts: contracts,
        },
    )
    .map_err(invalid)?;
    // This renderer authors a new current-schema product, rather than an
    // offline migration that may retain pre-publication-protocol defaults.
    workflow.publication_mode_authored = true;
    for output in workflow.outputs.values_mut() {
        output.family_authored = true;
    }
    // The canonical builder accepts a partial fact set for offline migration.
    // An executable import has the actual graph and must not invent a missing
    // input or silently omit a graph port from its companion product.
    let component = workflow
        .components
        .get(onnx_genai_metadata::decoder_workflow::DECODER_COMPONENT)
        .ok_or_else(|| {
            invalid("canonical workflow builder did not produce its declared decoder component")
        })?;
    for (direction, actual, declared) in [
        (
            "input",
            graph
                .inputs()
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
                .outputs()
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
    product
        .metadata
        .insert("pipeline".into(), serde_json::json!({"workflow": workflow}));
    let mut sink = Output {
        storage: output,
        written: 0,
    };
    serde_json::to_writer(&mut sink, &product.metadata).map_err(|error| {
        invalid(format_args!(
            "serialize into admitted metadata output: {error}"
        ))
    })?;
    let written = sink.written;
    let metadata: InferenceMetadata = serde_json::from_slice(&output[..written])
        .map_err(|error| invalid(format_args!("decode normal inference metadata: {error}")))?;
    onnx_genai_metadata::validate_metadata(&metadata)
        .map_err(|errors| invalid(errors.join("; ")))?;
    Ok((metadata, written))
}
