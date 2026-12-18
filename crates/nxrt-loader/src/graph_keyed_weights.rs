//! Bind caller-built IR to canonical keyed containers without an ONNX roundtrip.
use std::{collections::BTreeMap, sync::Arc};

use nxrt_ir::{Attribute, Graph, TensorData, WeightRef};

use crate::{ExternalMappingAdmission, KeyedWeightFile, LoaderError, OnnxLoadLimits, WeightStore};

/// Resolve named `Unresolved` initializers against GGUF/SafeTensors using the
/// same parser, shape/dtype checks and original mapping owners as ONNX loading.
///
/// Every lexical graph may reference the same keyed name only with the same
/// dtype and physical shape. Such references retain the same original byte
/// window; graph-local ValueIds are never inserted into the root store table.
/// Explicit external windows must already belong to one supplied container.
/// Call nodes receive only the specializations verified against their
/// effective model-local function catalog.
/// This function owns its candidates: failure never publishes a partial graph
/// or mutates the caller's admitted sources. It does not compile/execute IR.
/// Limits bound graph traversal and inline bytes, not retroactive allocation.
pub fn bind_graph_keyed_weights(
    mut graph: Graph,
    files: &[KeyedWeightFile],
    admission: Option<Arc<dyn ExternalMappingAdmission>>,
    limits: &OnnxLoadLimits,
) -> Result<(Graph, Arc<WeightStore>), LoaderError> {
    let mut store = admission.map_or_else(WeightStore::new, WeightStore::with_mapping_admission);
    let keyed = crate::keyed_weights::KeyedWeights::load(files, &mut store)?;
    let mut binding = GraphBinding {
        store,
        keyed,
        shared: BTreeMap::new(),
        limits,
        nodes: 0,
        inline_bytes: 0,
    };
    binding.bind_body(&mut graph, 0, true)?;
    binding.keyed.finish()?;
    graph.refresh_model_function_specializations();
    Ok((graph, Arc::new(binding.store)))
}

struct GraphBinding<'a> {
    store: WeightStore,
    keyed: crate::keyed_weights::KeyedWeights,
    shared: BTreeMap<String, WeightRef>,
    limits: &'a OnnxLoadLimits,
    nodes: usize,
    inline_bytes: usize,
}
impl GraphBinding<'_> {
    fn bind_body(
        &mut self,
        graph: &mut Graph,
        depth: usize,
        root: bool,
    ) -> Result<(), LoaderError> {
        let limits = self.limits;
        crate::limits::check("nesting_depth", depth, limits.nesting_depth.get())?;
        self.nodes = self
            .nodes
            .checked_add(graph.nodes().len())
            .ok_or(LoaderError::LoadLimit {
                limit: "expanded_nodes",
                requested: usize::MAX,
                maximum: limits.expanded_nodes.get(),
            })?;
        crate::limits::check("expanded_nodes", self.nodes, limits.expanded_nodes.get())?;
        let mut ids = graph.initializers().keys().copied().collect::<Vec<_>>();
        ids.sort_unstable();
        for id in ids {
            let name = graph.values().get(id)
            .ok_or_else(|| LoaderError::GraphBuild(format!("typed initializer {id:?} has no graph value; correct the IR before binding weights")))?
            .name.clone();
            let weight = graph
                .initializer_mut(id)
                .expect("collected initializer remains present");
            if let WeightRef::Unresolved { dtype, dims } = weight {
                let name = name.as_deref().filter(|name| !name.is_empty()).ok_or_else(|| {
                LoaderError::GraphBuild(format!("unresolved typed initializer {id:?} has no keyed name; declare its exact container key or explicit rename"))
            })?;
                *weight = if let Some(existing) = self.shared.get(name) {
                    if existing.dtype() != *dtype || existing.dims() != dims.as_slice() {
                        return Err(LoaderError::GraphBuild(format!(
                            "typed initializer {name:?} uses different dtype/physical shape in another lexical graph; declare distinct keyed names and explicit source mappings"
                        )));
                    }
                    existing.clone()
                } else {
                    let resolved = self.keyed.resolve(name, *dtype, dims.clone())?;
                    self.shared.insert(name.to_owned(), resolved.clone());
                    resolved
                };
            }
            match &*weight {
                WeightRef::Inline(data) => {
                    self.inline_bytes = self
                        .inline_bytes
                        .checked_add(data.data.len())
                        .and_then(|n| {
                            data.strings
                                .iter()
                                .try_fold(n, |n, s| n.checked_add(s.len()))
                        })
                        .ok_or(LoaderError::LoadLimit {
                            limit: "inline_tensor_bytes",
                            requested: usize::MAX,
                            maximum: limits.inline_tensor_bytes.get(),
                        })?;
                    crate::limits::check(
                        "inline_tensor_bytes",
                        self.inline_bytes,
                        limits.inline_tensor_bytes.get(),
                    )?;
                }
                WeightRef::External {
                    dtype,
                    dims,
                    length,
                    ..
                } => {
                    let expected = TensorData::from_raw(*dtype, dims.clone(), Vec::new())
                    .checked_expected_bytes().ok_or_else(|| LoaderError::GraphBuild(format!("typed initializer {name:?} has invalid external dtype/shape; declare bounded numeric storage")))?;
                    let bytes = self.store.bytes(weight).filter(|_| *length == expected)
                        .ok_or_else(|| LoaderError::GraphBuild(format!(
                            "typed initializer {name:?} has invalid/unowned external window (expected {expected} bytes); bind its exact admitted keyed source and range before execution"
                        )))?;
                    crate::weights::validate_float6_tail(
                        *dtype,
                        dims,
                        bytes,
                        name.as_deref().unwrap_or("<unnamed>"),
                    )?;
                }
                WeightRef::Unresolved { .. } => {
                    unreachable!("unresolved initializer is replaced above")
                }
            }
            if root {
                if let Some(name) = name.filter(|name| !name.is_empty()) {
                    self.store
                        .insert_named_initializer(name, id, weight.clone())?;
                } else {
                    self.store.weights.insert(id, weight.clone());
                }
            }
        }
        let next_depth = depth.checked_add(1).ok_or(LoaderError::LoadLimit {
            limit: "nesting_depth",
            requested: usize::MAX,
            maximum: limits.nesting_depth.get(),
        })?;
        for child in graph.subgraph_values_mut() {
            self.bind_body(child, next_depth, false)?;
        }
        for mut node in graph.nodes_mut() {
            for attr in node.attributes_mut().values_mut() {
                match attr {
                    Attribute::Graph(child) => self.bind_body(child, next_depth, false)?,
                    Attribute::Graphs(children) => {
                        for child in children {
                            self.bind_body(child, next_depth, false)?;
                        }
                    }
                    _ => {}
                }
            }
        }
        Ok(())
    }
}
