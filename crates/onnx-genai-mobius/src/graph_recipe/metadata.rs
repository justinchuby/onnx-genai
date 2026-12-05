//! Convert an authored foreign-container metadata product into the canonical
//! workflow. This does not repair or infer an existing package's missing ABI.
use super::{Output, render_graph_recipe_into};
use crate::{MobiusError, ModelGraphInfo, Result};
use onnx_genai_metadata::{DecoderAbi, InferenceMetadata};
use serde::Deserialize;
use std::num::NonZeroU64;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Product {
    decoder: DecoderAbi,
    /// Explicit alignment from the recipe, never guessed from a tensor rank.
    batch_axis: usize,
    metadata: serde_json::Map<String, serde_json::Value>,
}

fn invalid(detail: impl std::fmt::Display) -> MobiusError {
    MobiusError::InvalidArgument(format!(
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
    graph: &ModelGraphInfo,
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
    let product: Product = serde_json::from_slice(&recipe_scratch[..written])
        .map_err(|error| invalid(format_args!("decode companion JSON: {error}")))?;
    let metadata = crate::metadata::decoder_metadata(
        product.decoder,
        product.batch_axis,
        graph,
        onnx_genai_metadata::ComponentImplementation::Onnx {
            artifact: (artifact).into(),
        },
        product.metadata,
        &special,
    )?;
    let mut sink = Output {
        storage: output,
        written: 0,
    };
    serde_json::to_writer(&mut sink, metadata.document()).map_err(|error| {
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
