//! Explicit source identities, separate from SSA/display names and shape hints.
use super::*;
use std::sync::Arc;

/// Importer-supplied identity rule. The IR does not know exporter/model names.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum ParameterSource {
    /// Exact physical ONNX initializer identity, as used by explicit mappings.
    InitializerName(String),
    /// A source parameter name carried by a declared metadata property. An
    /// unchanged initializer name is eligible only when that property is absent.
    /// Annotated and unannotated candidates both count toward ambiguity.
    OriginalName { property: Arc<str>, name: String },
}

/// Resolve names only; this does not admit a provider or produce executable
/// graph IDs. The subsequent topology plan owns/validates the actual graph.
pub fn resolve_parameter_sources(
    graph: &Graph,
    requests: &[ParameterSource],
) -> Result<Vec<String>, ParameterOverlayError> {
    // Deduplicate shared policy owners before hashing their potentially large
    // property text. These addresses are ephemeral dedup keys only: requests
    // retain every Arc for this entire call; no semantic/cache identity uses
    // an address, and equal separately owned text still canonicalizes by value.
    let mut property_owners = HashSet::new();
    let mut properties = HashSet::new();
    for request in requests {
        if let ParameterSource::OriginalName { property, .. } = request
            && property_owners.insert(Arc::as_ptr(property))
        {
            properties.insert(property.as_ref());
        }
    }
    let mut names: HashMap<&str, Vec<ValueId>> = HashMap::new();
    let mut annotations: HashMap<(ValueId, &str), HashSet<&str>> = HashMap::new();
    let mut annotated: HashMap<(&str, &str), Vec<ValueId>> = HashMap::new();
    for &id in graph
        .initializers()
        .keys()
        .chain(graph.sparse_initializers().keys())
    {
        let value = graph.value(id);
        if let Some(name) = value.name.as_deref() {
            names.entry(name).or_default().push(id);
        }
        let initializer_metadata = graph
            .sparse_initializers()
            .get(&id)
            .and_then(|sparse| sparse.values.as_ref())
            .map_or(value.initializer_metadata_props.as_slice(), |tensor| {
                tensor.metadata_props.as_slice()
            });
        for entry in initializer_metadata.iter().chain(&value.metadata_props) {
            if properties.contains(entry.key.as_str()) {
                annotations
                    .entry((id, entry.key.as_str()))
                    .or_default()
                    .insert(entry.value.as_str());
                annotated
                    .entry((entry.key.as_str(), entry.value.as_str()))
                    .or_default()
                    .push(id);
            }
        }
    }
    let mut selected = HashSet::new();
    let mut result = Vec::with_capacity(requests.len());
    for request in requests {
        let (name, property) = match request {
            ParameterSource::InitializerName(name) => (name.as_str(), None),
            ParameterSource::OriginalName { property, name } => {
                (name.as_str(), Some(property.as_ref()))
            }
        };
        if name.is_empty() || property.is_some_and(str::is_empty) {
            return Err(refusal(
                name,
                "source identity",
                "initializer identity/property must be nonempty; supply the exact saved source identity contract",
            ));
        }
        let mut candidates = match property {
            None => names.get(name).cloned().unwrap_or_default(),
            Some(property) => {
                let mut candidates = annotated
                    .get(&(property, name))
                    .cloned()
                    .unwrap_or_default();
                if let Some(unchanged) = names.get(name) {
                    candidates.extend(
                        unchanged
                            .iter()
                            .copied()
                            .filter(|id| !annotations.contains_key(&(*id, property))),
                    );
                }
                for &id in &candidates {
                    if annotations
                        .get(&(id, property))
                        .is_some_and(|values| values.len() != 1)
                    {
                        return Err(refusal(
                            name,
                            format!("initializer {:?}", graph.value(id).name),
                            format!(
                                "source metadata property {property:?} has conflicting values; retain one unambiguous original parameter identity"
                            ),
                        ));
                    }
                }
                candidates
            }
        };
        candidates.sort_unstable_by_key(|id| id.0);
        candidates.dedup();
        let [id] = candidates.as_slice() else {
            return Err(refusal(
                name,
                "source identity",
                if candidates.is_empty() {
                    format!(
                        "no initializer has this exact source identity under {request:?}; preserve original name metadata or export an explicit source mapping, rather than matching dimensions"
                    )
                } else {
                    format!(
                        "multiple initializers {:?} have this source identity; publish unique source provenance",
                        candidates
                            .iter()
                            .map(|&id| graph.value(id).name.as_deref())
                            .collect::<Vec<_>>()
                    )
                },
            ));
        };
        if !selected.insert(*id) {
            return Err(refusal(
                name,
                "source identity",
                "the same physical initializer was selected through multiple source identities; select each parameter once",
            ));
        }
        result.push(graph.value(*id).name.clone().ok_or_else(|| refusal(name, "source identity", "the resolved initializer is anonymous; assign a physical ONNX name before runtime binding"))?);
    }
    Ok(result)
}
