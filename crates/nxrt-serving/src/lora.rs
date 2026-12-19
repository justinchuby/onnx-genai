//! Model-bound adapter defaults; every generation receives an immutable selection.
use anyhow::Context;
use nxrt_engine::{AdapterActivation, AdapterSelection, GenerateOptions};
use nxrt_metadata::AdapterServiceContract;
use serde::{Deserialize, Serialize};
use std::sync::{Arc, RwLock};

#[derive(Debug, thiserror::Error)]
#[error("invalid LoRA selection")]
pub struct InvalidSelection;

pub fn api_error(error: anyhow::Error) -> crate::prompt::InputError {
    let message = format!("{error:#}");
    if error.is::<InvalidSelection>() {
        crate::prompt::InputError::invalid_request(message)
    } else {
        crate::prompt::InputError::internal(message)
    }
}

fn scale_or_zero<'de, D: serde::Deserializer<'de>>(deserializer: D) -> Result<f32, D::Error> {
    let value = serde_json::Value::deserialize(deserializer)?;
    if let Some(value) = value.as_f64() {
        Ok(value as f32)
    } else {
        if !value.is_null() {
            tracing::warn!("lora.scale must be numeric; using the upstream default 0");
        }
        Ok(0.0)
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Activation {
    pub id: usize,
    #[serde(default, deserialize_with = "scale_or_zero")]
    pub scale: f32,
}
#[derive(Debug, Clone, Serialize)]
pub struct ListedAdapter {
    pub id: usize,
    pub path: String,
    pub scale: f32,
}
#[derive(Debug)]
struct Entry {
    id: usize,
    alias: String,
    path: String,
    default_scale: f32,
}
#[derive(Debug, Clone, Copy)]
pub struct AdapterCapabilities {
    pub generation: bool,
    pub sessions: bool,
    pub embeddings: bool,
}
#[derive(Debug)]
pub struct LoraState {
    entries: Vec<Entry>,
    max_active: usize,
    pub capabilities: AdapterCapabilities,
    defaults: RwLock<Vec<AdapterActivation>>,
}
impl LoraState {
    pub fn new(
        contract: &AdapterServiceContract,
        capabilities: AdapterCapabilities,
        startup: Option<&AdapterSelection>,
        runtime_max_entries: Option<usize>,
    ) -> anyhow::Result<Arc<Self>> {
        let mut entries = Vec::new();
        for (alias, artifact) in &contract.artifacts {
            let weight = nxrt_engine::select_portable_adapter_source(artifact)
                .with_context(|| format!("select catalogue source for adapter {alias:?}"))?;
            entries.push(Entry {
                id: artifact.index,
                alias: alias.clone(),
                path: weight.location.clone(),
                default_scale: startup
                    .and_then(|selection| selection.rows.first())
                    .and_then(|row| row.iter().find(|activation| activation.adapter == *alias))
                    .map_or(if startup.is_some() { 0.0 } else { 1.0 }, |activation| {
                        activation.scale
                    }),
            });
        }
        entries.sort_by_key(|e| e.id);
        let authored_max = contract.selection.max_adapters();
        let max_active = runtime_max_entries.map_or(authored_max, |cap| authored_max.min(cap));
        Ok(Arc::new(Self {
            entries,
            capabilities,
            max_active,
            defaults: RwLock::new(Vec::new()),
        }))
    }
    pub fn initialize(&self, without_apply: bool) -> anyhow::Result<()> {
        let activations = self
            .entries
            .iter()
            .map(|e| Activation {
                id: e.id,
                scale: if without_apply { 0.0 } else { e.default_scale },
            })
            .collect::<Vec<_>>();
        self.set(&activations).context("initialize LoRA defaults; use --lora-init-without-apply when all declared adapters cannot be active together")
    }
    fn resolve(&self, activations: &[Activation]) -> anyhow::Result<Vec<AdapterActivation>> {
        self.normalize(activations).context(InvalidSelection)
    }
    fn normalize(&self, activations: &[Activation]) -> anyhow::Result<Vec<AdapterActivation>> {
        // llama.cpp parses this array as an ID-sorted map, with the last value
        // winning for repeated IDs. Display fields from GET may be echoed back.
        let mut selected = std::collections::BTreeMap::new();
        for activation in activations {
            let index = self
                .entries
                .binary_search_by_key(&activation.id, |entry| entry.id)
                .map_err(|_| {
                    anyhow::anyhow!(
                        "lora adapter ID {} is undeclared; list /lora-adapters for this model",
                        activation.id
                    )
                })?;
            selected.insert(activation.id, (&self.entries[index], activation.scale));
        }
        let mut result = Vec::new();
        for (entry, scale) in selected.into_values() {
            anyhow::ensure!(
                scale.is_finite(),
                "lora adapter {} scale must be finite",
                entry.id
            );
            if scale != 0.0 {
                result.push(AdapterActivation::new(&entry.alias, scale));
            }
        }
        anyhow::ensure!(
            result.len() <= self.max_active,
            "lora selects {} active adapters, exceeding this model's composition/cache capacity {}; disable some adapters or update the declared capacities",
            result.len(),
            self.max_active
        );
        Ok(result)
    }
    pub fn set(&self, activations: &[Activation]) -> anyhow::Result<()> {
        let resolved = self.resolve(activations)?;
        *self
            .defaults
            .write()
            .map_err(|_| anyhow::anyhow!("LoRA defaults lock is poisoned; reload the model"))? =
            resolved;
        Ok(())
    }
    pub fn selection(
        &self,
        activations: Option<&[Activation]>,
    ) -> anyhow::Result<AdapterSelection> {
        let row = match activations {
            Some(values) => self.resolve(values)?,
            None => self
                .defaults
                .read()
                .map_err(|_| anyhow::anyhow!("LoRA defaults lock is poisoned; reload the model"))?
                .clone(),
        };
        Ok(AdapterSelection::default().with_row(row))
    }
    pub fn list(&self) -> anyhow::Result<Vec<ListedAdapter>> {
        let defaults = self
            .defaults
            .read()
            .map_err(|_| anyhow::anyhow!("LoRA defaults lock is poisoned; reload the model"))?;
        Ok(self
            .entries
            .iter()
            .map(|entry| ListedAdapter {
                id: entry.id,
                path: entry.path.clone(),
                scale: defaults
                    .iter()
                    .find(|a| a.adapter == entry.alias)
                    .map_or(0.0, |a| a.scale),
            })
            .collect())
    }
}

pub fn apply_request(
    request: &crate::types::ChatCompletionRequest,
    handle: &crate::registry::ModelHandle,
    options: &mut GenerateOptions,
    has_session: bool,
) -> Result<(), crate::prompt::InputError> {
    use crate::prompt::InputError as ApiError;
    if has_session
        && handle
            .engine
            .adapters
            .as_ref()
            .is_some_and(|state| !state.capabilities.sessions)
    {
        return Err(ApiError::invalid_request(
            "LoRA requests cannot reuse this model's session-scoped tensors; send the full conversation stateless, or use a workflow that replays token history",
        ));
    }
    options.adapter_selection = resolve_request(request.extensions.get("lora"), handle)?;
    if options
        .adapter_selection
        .as_ref()
        .is_some_and(|selection| selection.rows.iter().any(|row| !row.is_empty()))
        && handle
            .engine
            .adapters
            .as_ref()
            .is_some_and(|state| !state.capabilities.generation)
    {
        return Err(ApiError::invalid_request(
            "this model admits adapters only for embedding workflows; select an adapter-aware generation workflow or send lora: []",
        ));
    }
    Ok(())
}

pub fn resolve_request(
    value: Option<&serde_json::Value>,
    handle: &crate::registry::ModelHandle,
) -> Result<Option<AdapterSelection>, crate::prompt::InputError> {
    use crate::prompt::InputError as ApiError;
    let requested = value
        .map(|value| serde_json::from_value::<Vec<Activation>>(value.clone()))
        .transpose()
        .map_err(|e| {
            ApiError::invalid_request(format!(
                "invalid lora: {e}; use [{{\"id\":0,\"scale\":1.0}}] or [] to disable all adapters"
            ))
        })?;
    match &handle.engine.adapters {
        Some(state) => Ok(Some(
            state.selection(requested.as_deref()).map_err(api_error)?,
        )),
        None => {
            if requested.as_ref().is_some_and(|values| !values.is_empty()) {
                return Err(ApiError::invalid_request(format!(
                    "model '{}' has no admitted adapter service; select an adapter-aware package or omit lora",
                    handle.id
                )));
            }
            Ok(None)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn capacity_refusals_preserve_defaults_and_initialization_is_explicit() {
        let mut contract: nxrt_metadata::InferenceMetadata = serde_yaml::from_str(include_str!(
            "../../../tests/fixtures/onnx_genai_workflows/adapter/inference_metadata.yaml"
        ))
        .unwrap();
        let contract = contract.adapters.take().unwrap();
        assert!(
            contract.selection.max_adapters() >= 2,
            "fixture must allow at least 2 adapters so the runtime cap is exercised"
        );
        let state = LoraState::new(
            &contract,
            AdapterCapabilities {
                generation: true,
                sessions: true,
                embeddings: false,
            },
            None,
            Some(1),
        )
        .unwrap();
        assert!(
            state
                .initialize(false)
                .unwrap_err()
                .to_string()
                .contains("--lora-init-without-apply")
        );
        state.initialize(true).unwrap();
        state.set(&[Activation { id: 3, scale: 0.5 }]).unwrap();
        let before = serde_json::to_value(state.list().unwrap()).unwrap();
        let error = state
            .set(&[
                Activation { id: 0, scale: 1.0 },
                Activation { id: 3, scale: 1.0 },
            ])
            .unwrap_err();
        assert!(error.is::<InvalidSelection>());
        assert_eq!(serde_json::to_value(state.list().unwrap()).unwrap(), before);
        assert!(
            state
                .set(&[Activation {
                    id: 3,
                    scale: f32::INFINITY
                }])
                .is_err()
        );
    }
}
