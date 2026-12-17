//! Authored foreign-container recipe selection. Architecture-specific facts
//! and defaults live in the bundled data, not generic model/session dispatch.
use super::gguf_facts::{FactLimits, FactSelection, gguf_graph_facts};
use super::{LLAMA_DENSE_GRAPH_RECIPE, LLAMA_DENSE_METADATA_RECIPE};
use crate::{MobiusError, Result};
use onnx_runtime_loader::{GgufIndex, GgufMetadataValue};
use serde::Deserialize;
use std::collections::BTreeSet;

/// Immutable recipe manifest included in content identity by import callers.
pub const GRAPH_RECIPE_CATALOG: &str = include_str!("recipes/catalog.json");

// This is an embedded resource table, not architecture dispatch. Manifest
// records reference these exact authored assets and supply their selectors.
const ASSETS: [(&str, &str); 2] = [
    ("llama-dense.textproto.jinja", LLAMA_DENSE_GRAPH_RECIPE),
    (
        "llama-dense.metadata.json.jinja",
        LLAMA_DENSE_METADATA_RECIPE,
    ),
];

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Catalog {
    version: u32,
    entries: Vec<Descriptor>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Descriptor {
    id: String,
    selector_key: String,
    selector_value: String,
    semantic_prefix: String,
    graph: String,
    metadata: String,
    facts: Vec<Dependency>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Dependency {
    key: String,
    #[serde(default)]
    required: bool,
}

fn invalid(detail: impl std::fmt::Display) -> MobiusError {
    MobiusError::InvalidArgument(format!(
        "GGUF recipe catalog: {detail}; select an explicitly supported conversion recipe or export a complete ONNX package"
    ))
}

/// One selected authored converter. It grants no payload, cache or publication
/// authority. Its standard metadata containers retain their opaque allocation
/// boundary; callers separately admit output scratch and original mappings.
pub struct SelectedGraphRecipe {
    descriptor: Descriptor,
    graph: &'static str,
    metadata: &'static str,
}
impl SelectedGraphRecipe {
    pub fn id(&self) -> &str {
        &self.descriptor.id
    }
    pub fn graph_source(&self) -> &'static str {
        self.graph
    }
    pub fn metadata_source(&self) -> &'static str {
        self.metadata
    }

    /// Copy declared facts and the **complete** tensor inventory. Omitting
    /// unknown tensors would hide additional execution semantics from the
    /// authored graph recipe's consumption checks.
    pub fn facts(&self, index: &GgufIndex<'_>, limits: FactLimits) -> Result<serde_json::Value> {
        if index.tensors.len() > limits.max_values
            || self.descriptor.facts.len() > limits.max_values
        {
            return Err(invalid(format_args!(
                "recipe {:?} inventory has {} tensors and {} declared facts, exceeding max_values={}; raise the explicit logical fact limit before constructing selections",
                self.id(),
                index.tensors.len(),
                self.descriptor.facts.len(),
                limits.max_values
            )));
        }
        let allowed = self
            .descriptor
            .facts
            .iter()
            .map(|fact| fact.key.as_str())
            .collect::<BTreeSet<_>>();
        for key in index.metadata.keys() {
            if key.starts_with(self.descriptor.semantic_prefix.as_str()) && !allowed.contains(key) {
                return Err(invalid(format_args!(
                    "recipe {:?} does not declare architecture fact {key:?}; unknown graph-affecting metadata cannot be discarded",
                    self.id()
                )));
            }
        }
        let metadata = self
            .descriptor
            .facts
            .iter()
            .map(|fact| FactSelection {
                key: &fact.key,
                required: fact.required,
            })
            .collect::<Vec<_>>();
        let tensors = index
            .tensors
            .keys()
            .map(|key| FactSelection {
                key,
                required: true,
            })
            .collect::<Vec<_>>();
        gguf_graph_facts(index, &metadata, &tensors, limits)
    }
}

/// Select by source-declared metadata and the bundled manifest, never a model
/// filename or a shape-based family guess. Multiple matching recipes are an
/// error until the manifest declares an unambiguous selector.
pub fn select_graph_recipe(index: &GgufIndex<'_>) -> Result<SelectedGraphRecipe> {
    let catalog: Catalog = serde_json::from_str(GRAPH_RECIPE_CATALOG)
        .map_err(|error| invalid(format_args!("decode bundled manifest: {error}")))?;
    if catalog.version != 1 {
        return Err(invalid(format_args!(
            "unsupported manifest version {}",
            catalog.version
        )));
    }
    let mut selected = None;
    let mut ids = BTreeSet::new();
    let mut rejected_selectors = Vec::new();
    for descriptor in catalog.entries {
        if !ids.insert(descriptor.id.clone()) {
            return Err(invalid(format_args!(
                "duplicate recipe identity {:?}",
                descriptor.id
            )));
        }
        let matches = matches!(index.metadata.get(descriptor.selector_key.as_str()), Some(GgufMetadataValue::String(value)) if *value == descriptor.selector_value.as_str());
        if !matches {
            let actual = match index.metadata.get(descriptor.selector_key.as_str()) {
                None => "<absent>".to_owned(),
                Some(GgufMetadataValue::String(value)) => format!(
                    "{:?}{}",
                    value.chars().take(128).collect::<String>(),
                    if value.chars().nth(128).is_some() {
                        " (truncated)"
                    } else {
                        ""
                    }
                ),
                Some(_) => "<non-STRING value>".to_owned(),
            };
            rejected_selectors.push(format!(
                "{} expected {:?}, received {}",
                descriptor.selector_key, descriptor.selector_value, actual
            ));
            continue;
        }
        if selected.is_some() {
            return Err(invalid(
                "source metadata matches multiple bundled recipe records",
            ));
        }
        selected = Some(descriptor);
    }
    let descriptor = selected.ok_or_else(|| {
        invalid(format!(
            "source metadata matches no declared executable recipe: {}",
            rejected_selectors.join("; ")
        ))
    })?;
    let asset = |name: &str| -> Result<&'static str> {
        ASSETS
            .iter()
            .find_map(|(key, source)| (*key == name).then_some(*source))
            .ok_or_else(|| {
                invalid(format_args!(
                    "manifest references absent embedded asset {name:?}"
                ))
            })
    };
    let graph = asset(&descriptor.graph)?;
    let metadata = asset(&descriptor.metadata)?;
    Ok(SelectedGraphRecipe {
        descriptor,
        graph,
        metadata,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    mod wire {
        include!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/support/build_gguf_lora.rs"
        ));
    }
    fn source(architecture: &str, eos: bool, future_semantics: bool) -> Vec<u8> {
        let mut metadata = vec![
            ("general.architecture".into(), 8, wire::string(architecture)),
            (
                "tokenizer.ggml.seperator_token_id".into(),
                4,
                1u32.to_le_bytes().to_vec(),
            ),
            ("llama.block_count".into(), 4, 3u32.to_le_bytes().to_vec()),
            (
                "llama.embedding_length".into(),
                4,
                24u32.to_le_bytes().to_vec(),
            ),
            (
                "llama.context_length".into(),
                4,
                128u32.to_le_bytes().to_vec(),
            ),
            (
                "llama.attention.head_count".into(),
                4,
                4u32.to_le_bytes().to_vec(),
            ),
            (
                "llama.attention.layer_norm_rms_epsilon".into(),
                6,
                0.00001f32.to_le_bytes().to_vec(),
            ),
        ];
        if eos {
            metadata.push((
                "tokenizer.ggml.eos_token_id".into(),
                4,
                2u32.to_le_bytes().to_vec(),
            ));
        }
        if future_semantics {
            metadata.push((
                "llama.attention.future_mode".into(),
                4,
                1u32.to_le_bytes().to_vec(),
            ));
        }
        wire::container(
            &metadata,
            &[
                (
                    "token_embd.weight".into(),
                    0,
                    vec![3, 24],
                    vec![0; 3 * 24 * 4],
                ),
                ("unused.extra.weight".into(), 0, vec![1], vec![0; 4]),
            ],
        )
    }
    fn limits() -> FactLimits {
        FactLimits {
            max_values: 4096,
            max_text_bytes: 16384,
        }
    }
    #[test]
    fn catalog_uses_declared_selector_and_keeps_the_complete_tensor_inventory() {
        let bytes = source("llama", true, false);
        let index = onnx_runtime_loader::gguf_index(&bytes, bytes.len() as u64).unwrap();
        let recipe = select_graph_recipe(&index).unwrap();
        assert_eq!(recipe.id(), "gguf.llama.dense@1");
        assert_eq!(recipe.graph_source(), LLAMA_DENSE_GRAPH_RECIPE);
        assert_eq!(recipe.metadata_source(), LLAMA_DENSE_METADATA_RECIPE);
        let facts = recipe.facts(&index, limits()).unwrap();
        assert_eq!(facts["tensors"].as_object().unwrap().len(), 2);
        assert!(facts["tensors"].get("unused.extra.weight").is_some());
        assert_eq!(facts["metadata"]["tokenizer.ggml.eos_token_id"], 2);
    }
    #[test]
    fn catalog_rejects_unknown_architecture_semantics_and_missing_required_facts() {
        let bytes = source("unsupported-conversion", true, false);
        let index = onnx_runtime_loader::gguf_index(&bytes, bytes.len() as u64).unwrap();
        assert!(
            select_graph_recipe(&index)
                .err()
                .unwrap()
                .to_string()
                .contains("no declared executable recipe")
        );
        let bytes = source("llama", true, true);
        let index = onnx_runtime_loader::gguf_index(&bytes, bytes.len() as u64).unwrap();
        assert!(
            select_graph_recipe(&index)
                .unwrap()
                .facts(&index, limits())
                .unwrap_err()
                .to_string()
                .contains("llama.attention.future_mode")
        );
        let bytes = source("llama", false, false);
        let index = onnx_runtime_loader::gguf_index(&bytes, bytes.len() as u64).unwrap();
        // Raw EOS may be absent when the actual tokenizer algorithm supplies
        // defaults; the companion consumes its complete resolved TokenFacts.
        assert!(
            select_graph_recipe(&index)
                .unwrap()
                .facts(&index, limits())
                .is_ok()
        );
    }
    #[test]
    fn catalog_refuses_tiny_logical_inventory_before_collecting_selections() {
        let bytes = source("llama", true, false);
        let index = onnx_runtime_loader::gguf_index(&bytes, bytes.len() as u64).unwrap();
        let recipe = select_graph_recipe(&index).unwrap();
        let error = recipe
            .facts(
                &index,
                FactLimits {
                    max_values: 1,
                    max_text_bytes: 16384,
                },
            )
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("max_values=1") && error.contains("before constructing selections"),
            "{error}"
        );
    }

    #[test]
    fn catalog_reads_the_upstream_seperator_key_and_does_not_invent_a_corrected_alias() {
        let bytes = source("llama", true, false);
        let index = onnx_runtime_loader::gguf_index(&bytes, bytes.len() as u64).unwrap();
        let facts = select_graph_recipe(&index)
            .unwrap()
            .facts(&index, limits())
            .unwrap();
        assert_eq!(facts["metadata"]["tokenizer.ggml.seperator_token_id"], 1);
        let mut wrong = bytes.clone();
        let key = b"tokenizer.ggml.seperator_token_id";
        let offset = wrong
            .windows(key.len())
            .position(|window| window == key)
            .unwrap();
        wrong[offset..offset + key.len()].copy_from_slice(b"tokenizer.ggml.separator_token_id");
        let index = onnx_runtime_loader::gguf_index(&wrong, wrong.len() as u64).unwrap();
        let facts = select_graph_recipe(&index)
            .unwrap()
            .facts(&index, limits())
            .unwrap();
        assert!(
            facts["metadata"]
                .get("tokenizer.ggml.seperator_token_id")
                .is_none()
        );
    }
}
