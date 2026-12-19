//! Owned model type and ergonomic model I/O (ONNX_RS §3 / §4).
//!
//! `onnx-std` deliberately does **not** own an IR: the graph, node, value, tensor
//! and weight types all come from the shared [`nxrt_ir`] crate
//! (ONNX_RS §4.1 "Shared Crate"), and the protobuf parse/encode stack is reused
//! from [`nxrt_loader`] (ONNX_RS §3.4 "Built-in: Protobuf Format").
//!
//! What this module adds is an *owned, self-contained* [`Model`] — the loader's
//! [`nxrt_loader::Model`] only borrows a `Graph`, which is awkward to
//! pass around — plus the thin [`load_model`] / [`save_model`] entry points that
//! preserve model-level metadata (`ir_version`, producer, `metadata_props`, …)
//! across a round-trip. The loader's `load_model` drops that metadata, so we
//! decode it here from the same bytes.

use std::path::Path;
use std::sync::Arc;

use nxrt_ir::{Graph, WeightRef};
use nxrt_loader::proto::{ModelProto, decode_model};
use nxrt_loader::{
    Model as EncoderModel, ModelMetadata, WeightStore, encode_model_proto,
    load_model_ir_bytes_with_weights,
};
use prost::Message;

use crate::check::{OnnxChecker, ValidationResult};
use crate::error::{Error, Result};
use crate::text::{self, PrintOptions};

/// Generated ONNX IR v13 multi-device/sharding protobuf model types.
///
/// These are the wire-authoritative Rust types compiled from the vendored ONNX
/// schema. Re-exporting them here lets callers construct distributed annotations
/// without depending directly on the runtime loader's protobuf module.
pub use nxrt_loader::proto::onnx::{
    DeviceConfigurationProto, IntIntListEntryProto, NodeDeviceConfigurationProto, ShardedDimProto,
    ShardingSpecProto, SimpleShardedDimProto, simple_sharded_dim_proto,
};

/// ONNX-ML opaque type payload (`TypeProto.opaque_type`, field 7).
pub type OpaqueProto = nxrt_loader::proto::onnx::type_proto::Opaque;

/// An owned ONNX model: the shared-IR [`Graph`] plus the model-level metadata
/// and (optionally) the live weight store backing external initializers.
///
/// Unlike [`nxrt_loader::Model`], which borrows a `&Graph`, this type
/// owns its graph so it can be returned from [`load_model`], inspected, dumped
/// to text, validated, and written back out.
#[derive(Clone)]
pub struct Model {
    /// The computation graph, in the shared [`nxrt_ir`] IR.
    pub graph: Graph,
    /// Model-level metadata not carried by the [`Graph`] itself.
    pub metadata: ModelMetadata,
    /// Live weight store backing any `External` initializers, kept alive so the
    /// model can be re-saved without re-mmapping. `None` for models built in
    /// memory with only inline weights.
    weights: Option<Arc<WeightStore>>,
    /// Exact schema-level representation for models loaded from protobuf or a
    /// textual protobuf codec. The shared graph preserves source types,
    /// functions and initializers but not every model-level field; retaining
    /// the proto makes serialization lossless for the full bound schema.
    source_proto: Option<ModelProto>,
}

impl Model {
    /// Wrap an in-memory [`Graph`] as a model with default metadata.
    ///
    /// The metadata's `opset_import` is still taken from `graph.opset_imports`
    /// at save time; only the header fields (`ir_version`, producer, …) default.
    pub fn new(graph: Graph) -> Self {
        Self {
            graph,
            metadata: ModelMetadata::default(),
            weights: None,
            source_proto: None,
        }
    }

    /// Wrap a [`Graph`] together with explicit model-level metadata.
    pub fn with_metadata(graph: Graph, metadata: ModelMetadata) -> Self {
        Self {
            graph,
            metadata,
            weights: None,
            source_proto: None,
        }
    }

    /// Attach the live weight store backing external initializers.
    pub fn set_weights(&mut self, weights: Arc<WeightStore>) {
        self.weights = Some(weights);
    }

    /// The live weight store, if this model carries one.
    pub fn weights(&self) -> Option<&Arc<WeightStore>> {
        self.weights.as_ref()
    }

    /// Construct a model from the complete generated ONNX protobuf.
    ///
    /// The protobuf remains the serialization source of truth, while `graph`
    /// uses the source-preserving loader without execution lowering or lossy
    /// fallback. Malformed IR/function metadata returns an error.
    pub fn from_proto(proto: ModelProto) -> Result<Self> {
        let limits = nxrt_loader::OnnxLoadLimits::default();
        let requested = proto.encoded_len();
        if requested > limits.binary_bytes.get() {
            return Err(nxrt_loader::LoaderError::LoadLimit {
                limit: "binary_bytes",
                requested,
                maximum: limits.binary_bytes.get(),
            }
            .into());
        }
        let bytes = proto.encode_to_vec();
        let loaded = load_model_ir_bytes_with_weights(&bytes, ".", &limits)?;
        let metadata = metadata_from_proto(&proto);
        Ok(Self {
            graph: loaded.0,
            metadata,
            weights: Some(loaded.1),
            source_proto: Some(proto),
        })
    }

    /// Return the complete generated ONNX protobuf represented by this model.
    ///
    /// Models parsed from protobuf JSON/TextFormat return their exact retained
    /// schema representation. Programmatically-built models are encoded from the
    /// shared runtime graph.
    pub fn to_proto(&self) -> Result<ModelProto> {
        if let Some(proto) = &self.source_proto {
            return Ok(proto.clone());
        }
        let mut encoder = EncoderModel::new(&self.graph).with_metadata(self.metadata.clone());
        if let Some(weights) = self.weights() {
            encoder = encoder.with_weights(weights);
        }
        Ok(encode_model_proto(&encoder)?)
    }

    /// Discard the retained source protobuf and make the mutable runtime graph
    /// authoritative for future serialization.
    ///
    /// Full-spec fields that are not represented by the shared IR (such as
    /// training information and model-level device annotations) cannot survive
    /// this transition.
    pub fn make_graph_authoritative(&mut self) {
        self.source_proto = None;
    }

    pub(crate) fn replace_converted_graph(
        &mut self,
        graph: Graph,
    ) -> std::result::Result<(), nxrt_loader::LoaderError> {
        let original = std::mem::take(&mut self.graph);
        if let Err(error) = self.replace_converted_graph_from(&original, graph) {
            self.graph = original;
            return Err(error);
        }
        Ok(())
    }

    pub(crate) fn clone_without_graph(&self) -> Self {
        Self {
            graph: Graph::default(),
            metadata: self.metadata.clone(),
            weights: self.weights.clone(),
            source_proto: self.source_proto.clone(),
        }
    }

    pub(crate) fn replace_converted_graph_from(
        &mut self,
        original_graph: &Graph,
        mut graph: Graph,
    ) -> std::result::Result<(), nxrt_loader::LoaderError> {
        if self.source_proto.is_none() {
            self.graph = graph;
            return Ok(());
        }
        let mut changed = std::collections::HashSet::new();
        Self::initializer_changes(original_graph, &graph, &mut changed);
        let mut retained = Vec::new();
        if let Some(source) = &self.source_proto
            && let Some(raw_graph) = &source.graph
        {
            for tensor in &raw_graph.initializer {
                if (tensor.data_location
                    == nxrt_ir::onnx::tensor_proto::DataLocation::External as i32
                    || !tensor.external_data.is_empty())
                    && !changed.contains(&tensor.name)
                {
                    let id = graph
                        .values()
                        .iter()
                        .find(|(_, value)| value.name.as_deref() == Some(tensor.name.as_str()))
                        .map(|(id, _)| id);
                    if let Some(id) = id
                        && let Some(weight) = graph.remove_initializer(id)
                    {
                        retained.push((id, weight));
                    }
                }
            }
        }
        let mut encoder = EncoderModel::new(&graph).with_metadata(self.metadata.clone());
        if let Some(weights) = &self.weights {
            encoder = encoder.with_weights(weights);
        }
        let encoded = encode_model_proto(&encoder);
        for (id, weight) in retained {
            graph.set_initializer(id, weight);
        }
        let mut encoded = encoded?;
        if let Some(source) = &mut self.source_proto {
            if let (Some(original), Some(converted)) = (&source.graph, &encoded.graph) {
                Self::validate_sharding_graph(original, converted)?;
            }
            for converted in &encoded.functions {
                if let Some(original) = source.functions.iter().find(|function| {
                    function.domain == converted.domain
                        && function.name == converted.name
                        && function.overload == converted.overload
                }) {
                    Self::validate_sharding_nodes(&original.node, &converted.node)?;
                }
            }
            Self::merge_imports(&mut source.opset_import, encoded.opset_import);
            if let (Some(original), Some(converted)) = (&mut source.graph, encoded.graph.take()) {
                Self::merge_graph(original, converted, &changed);
            } else if source.graph.is_none() {
                source.graph = encoded.graph.take();
            }
            for converted in encoded.functions {
                if let Some(original) = source.functions.iter_mut().find(|function| {
                    function.domain == converted.domain
                        && function.name == converted.name
                        && function.overload == converted.overload
                }) {
                    Self::merge_imports(&mut original.opset_import, converted.opset_import);
                    Self::merge_nodes(&mut original.node, converted.node, &changed);
                } else {
                    source.functions.push(converted);
                }
            }
        }
        self.graph = graph;
        Ok(())
    }

    pub(crate) fn retained_proto(&self) -> Option<&ModelProto> {
        self.source_proto.as_ref()
    }

    pub(crate) fn replace_training_info(
        &mut self,
        training: Vec<nxrt_ir::onnx::TrainingInfoProto>,
    ) {
        if let Some(source) = &mut self.source_proto {
            source.training_info = training;
        }
    }

    /// Render this model as a human-readable textual dump (ONNX_RS §5).
    pub fn to_text(&self) -> String {
        text::to_text(self)
    }

    fn merge_imports(
        original: &mut Vec<nxrt_loader::proto::onnx::OperatorSetIdProto>,
        converted: Vec<nxrt_loader::proto::onnx::OperatorSetIdProto>,
    ) {
        for import in converted {
            if let Some(old) = original.iter_mut().find(|old| {
                nxrt_ir::normalize_domain(&old.domain) == nxrt_ir::normalize_domain(&import.domain)
            }) {
                old.version = import.version;
            } else {
                original.push(import);
            }
        }
    }

    fn validate_sharding_graph(
        original: &nxrt_ir::onnx::GraphProto,
        converted: &nxrt_ir::onnx::GraphProto,
    ) -> std::result::Result<(), nxrt_loader::LoaderError> {
        Self::validate_sharding_nodes(&original.node, &converted.node)
    }

    fn validate_sharding_nodes(
        original: &[nxrt_ir::onnx::NodeProto],
        converted: &[nxrt_ir::onnx::NodeProto],
    ) -> std::result::Result<(), nxrt_loader::LoaderError> {
        for old in original {
            let new = if old.name.is_empty() {
                None
            } else {
                let mut matches = converted.iter().filter(|node| node.name == old.name);
                let first = matches.next();
                if matches.next().is_some() {
                    None
                } else {
                    first
                }
            }
            .or_else(|| {
                old.output
                    .iter()
                    .filter(|name| !name.is_empty())
                    .find_map(|output| converted.iter().find(|node| node.output.contains(output)))
            });
            if !old.device_configurations.is_empty() {
                let Some(new) = new else {
                    return Err(nxrt_loader::LoaderError::GraphBuild(format!(
                        "node {:?} ({}) has sharding annotations but was removed; remap its device configuration or retain the source opset",
                        old.name, old.op_type
                    )));
                };
                for config in &old.device_configurations {
                    for spec in &config.sharding_spec {
                        if !spec.tensor_name.is_empty()
                            && !new.input.contains(&spec.tensor_name)
                            && !new.output.contains(&spec.tensor_name)
                        {
                            return Err(nxrt_loader::LoaderError::GraphBuild(format!(
                                "node {:?} ({}) sharding references tensor {:?}, which is not an input or output after conversion; remap the sharding to the converted ports or retain the source opset",
                                old.name, old.op_type, spec.tensor_name
                            )));
                        }
                    }
                }
            }
            if let Some(new) = new {
                for attr in &old.attribute {
                    if let Some(converted) = new
                        .attribute
                        .iter()
                        .find(|candidate| candidate.name == attr.name)
                    {
                        if let (Some(old), Some(new)) = (&attr.g, &converted.g) {
                            Self::validate_sharding_graph(old, new)?;
                        }
                        for (old, new) in attr.graphs.iter().zip(&converted.graphs) {
                            Self::validate_sharding_graph(old, new)?;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn initializer_changes(
        old: &Graph,
        new: &Graph,
        changed: &mut std::collections::HashSet<String>,
    ) {
        for (id, weight) in old.initializers() {
            let unchanged =
                new.initializer(*id)
                    .is_some_and(|candidate| match (weight, candidate) {
                        (WeightRef::Inline(old), WeightRef::Inline(new))
                            if Arc::ptr_eq(old, new) =>
                        {
                            true
                        }
                        _ => weight == candidate,
                    });
            if !unchanged && let Some(name) = old.value(*id).name.as_ref() {
                changed.insert(name.clone());
            }
        }
        for ((owner, key), body) in old.subgraphs() {
            if let Some(new_body) = new.subgraph(*owner, key) {
                Self::initializer_changes(body, new_body, changed);
            }
        }
        for (key, function) in &old.model_functions {
            if let Some(new_function) = new.model_functions.get(key) {
                Self::initializer_changes(&function.body, &new_function.body, changed);
            }
        }
    }

    fn merge_graph(
        original: &mut nxrt_loader::proto::onnx::GraphProto,
        mut converted: nxrt_loader::proto::onnx::GraphProto,
        changed: &std::collections::HashSet<String>,
    ) {
        use std::collections::HashMap;
        Self::merge_nodes(
            &mut original.node,
            std::mem::take(&mut converted.node),
            changed,
        );
        let old_initializers = std::mem::take(&mut original.initializer);
        let mut old_names = std::collections::HashSet::new();
        for tensor in old_initializers {
            old_names.insert(tensor.name.clone());
            if !changed.contains(&tensor.name) {
                original.initializer.push(tensor);
            }
        }
        for tensor in converted.initializer {
            if !old_names.contains(&tensor.name) || changed.contains(&tensor.name) {
                original.initializer.push(tensor);
            }
        }
        let mut sparse = original
            .sparse_initializer
            .drain(..)
            .filter_map(|tensor| {
                tensor
                    .values
                    .as_ref()
                    .map(|v| (v.name.clone(), tensor.clone()))
            })
            .collect::<HashMap<_, _>>();
        for tensor in &mut converted.sparse_initializer {
            if let Some(name) = tensor.values.as_ref().map(|v| v.name.clone())
                && let Some(old) = sparse.remove(&name)
            {
                *tensor = old;
            }
        }
        original.sparse_initializer = converted.sparse_initializer;
        for (old, new) in [
            (&mut original.input, &mut converted.input),
            (&mut original.output, &mut converted.output),
            (&mut original.value_info, &mut converted.value_info),
        ] {
            let entries = std::mem::take(old);
            let indexes = entries
                .iter()
                .enumerate()
                .map(|(index, entry)| (entry.name.clone(), index))
                .collect::<HashMap<_, _>>();
            let mut remaining = entries.into_iter().map(Some).collect::<Vec<_>>();
            for entry in new.iter_mut() {
                if let Some(previous) = indexes
                    .get(&entry.name)
                    .and_then(|&index| remaining[index].take())
                {
                    entry.doc_string = previous.doc_string;
                    entry.metadata_props = previous.metadata_props;
                    if entry.r#type.is_none() {
                        entry.r#type = previous.r#type;
                    }
                }
            }
            new.extend(remaining.into_iter().flatten());
            *old = std::mem::take(new);
        }
    }

    fn merge_nodes(
        original: &mut Vec<nxrt_loader::proto::onnx::NodeProto>,
        mut converted: Vec<nxrt_loader::proto::onnx::NodeProto>,
        changed: &std::collections::HashSet<String>,
    ) {
        let prior = std::mem::take(original);
        let mut matched = vec![false; prior.len()];
        for node in &mut converted {
            let by_output = node
                .output
                .iter()
                .filter(|name| !name.is_empty())
                .find_map(|output| {
                    prior
                        .iter()
                        .enumerate()
                        .find(|(_, old)| old.output.iter().any(|name| name == output))
                        .map(|(index, _)| index)
                });
            let by_name = if node.name.is_empty() {
                None
            } else {
                let mut matches = prior
                    .iter()
                    .enumerate()
                    .filter(|(_, old)| old.name == node.name);
                let found = matches.next().map(|(index, _)| index);
                if matches.next().is_some() {
                    None
                } else {
                    found
                }
            };
            let index = by_name.or(by_output).or_else(|| {
                prior
                    .iter()
                    .enumerate()
                    .find(|(index, old)| {
                        !matched[*index]
                            && old.name.is_empty()
                            && old.op_type == node.op_type
                            && old.input == node.input
                            && old.output == node.output
                    })
                    .map(|(index, _)| index)
            });
            if let Some(index) = index.filter(|&index| !matched[index]) {
                matched[index] = true;
                let old = &prior[index];
                node.metadata_props = old.metadata_props.clone();
                node.device_configurations = old.device_configurations.clone();
                if node.domain.is_empty() && old.domain == "ai.onnx" {
                    node.domain = old.domain.clone();
                }
                for attr in &mut node.attribute {
                    if let Some(previous) = old
                        .attribute
                        .iter()
                        .find(|previous| previous.name == attr.name)
                    {
                        Self::merge_attribute(attr, previous, changed);
                    }
                }
            }
        }
        if prior.len() == converted.len() && matched.iter().all(|&matched| matched) {
            let mut indexed = Vec::with_capacity(converted.len());
            let mut complete = true;
            for node in converted {
                let index = node
                    .output
                    .iter()
                    .filter(|name| !name.is_empty())
                    .find_map(|output| {
                        prior
                            .iter()
                            .enumerate()
                            .find(|(_, old)| old.output.iter().any(|name| name == output))
                            .map(|(index, _)| index)
                    })
                    .or_else(|| {
                        prior
                            .iter()
                            .position(|old| !node.name.is_empty() && old.name == node.name)
                    });
                complete &= index.is_some();
                indexed.push((index, node));
            }
            if complete {
                indexed.sort_by_key(|(index, _)| *index);
            }
            original.extend(indexed.into_iter().map(|(_, node)| node));
            return;
        }
        original.extend(converted);
    }

    fn merge_attribute(
        converted: &mut nxrt_loader::proto::onnx::AttributeProto,
        original: &nxrt_loader::proto::onnx::AttributeProto,
        changed: &std::collections::HashSet<String>,
    ) {
        converted.doc_string = original.doc_string.clone();
        if let (Some(old), Some(new)) = (converted.g.as_mut(), original.g.as_ref()) {
            let mut old_graph = new.clone();
            Self::merge_graph(&mut old_graph, std::mem::take(old), changed);
            *old = old_graph;
        }
        for (index, graph) in converted.graphs.iter_mut().enumerate() {
            if let Some(old) = original.graphs.get(index) {
                let mut old_graph = old.clone();
                Self::merge_graph(&mut old_graph, std::mem::take(graph), changed);
                *graph = old_graph;
            }
        }
    }

    /// Render this model as text with explicit [`PrintOptions`] (ONNX_RS §5.4).
    pub fn to_text_with(&self, opts: &PrintOptions) -> String {
        text::to_text_with(self, opts)
    }

    /// Parse a model previously rendered in the textual format (ONNX_RS §5.4).
    pub fn from_text(source: &str) -> Result<Self> {
        text::from_text(source)
    }

    /// Validate this model with the default [`OnnxChecker`] (ONNX_RS §8).
    pub fn validate(&self) -> ValidationResult {
        OnnxChecker::new().check(self)
    }
}

/// Load an ONNX model from a `.onnx` protobuf file (ONNX_RS §3.4).
///
/// This reuses the source-preserving loader (parse → build IR → resolve
/// weights, without shape inference or function lowering) and decodes the model-level metadata
/// (`ir_version`, producer, `doc_string`, `metadata_props`, graph name) so that
/// a subsequent [`save_model`] reproduces the header faithfully. External
/// initializer data is resolved relative to the model file's directory and the
/// backing memory maps are kept alive on the returned [`Model`].
pub fn load_model(path: impl AsRef<Path>) -> Result<Model> {
    let path = path.as_ref();
    let limits = nxrt_loader::OnnxLoadLimits::default();
    let bytes = nxrt_loader::read_model_binary(path, &limits)?;
    let proto = decode_model(&bytes, &limits)?;
    let metadata = metadata_from_proto(&proto);
    let model_dir = path.parent().unwrap_or_else(|| Path::new("."));
    let (graph, store) = load_model_ir_bytes_with_weights(&bytes, model_dir, &limits)?;
    Ok(Model {
        graph,
        metadata,
        weights: Some(store),
        source_proto: Some(proto),
    })
}

/// Save a [`Model`] to a `.onnx` protobuf file (ONNX_RS §3.4).
///
/// Models loaded from protobuf or a textual protobuf codec preserve and write
/// their complete source proto. Programmatically-built models serialize the
/// shared execution graph and metadata.
pub fn save_model(model: &Model, path: impl AsRef<Path>) -> Result<()> {
    let bytes = model.to_proto()?.encode_to_vec();
    let path = path.as_ref();
    std::fs::write(path, bytes).map_err(|source| Error::Write {
        path: path.to_path_buf(),
        source,
    })?;
    Ok(())
}

/// Project the header fields of a decoded [`ModelProto`] into [`ModelMetadata`].
///
/// The runtime loader keeps only `opset_imports` on the `Graph`; everything else
/// is recovered here so the round-trip is faithful.
fn metadata_from_proto(proto: &ModelProto) -> ModelMetadata {
    ModelMetadata {
        ir_version: proto.ir_version,
        producer_name: proto.producer_name.clone(),
        producer_version: proto.producer_version.clone(),
        domain: proto.domain.clone(),
        model_version: proto.model_version,
        doc_string: if proto.doc_string.is_empty() {
            None
        } else {
            Some(proto.doc_string.clone())
        },
        graph_name: proto
            .graph
            .as_ref()
            .map(|g| g.name.clone())
            .unwrap_or_default(),
        metadata_props: proto
            .metadata_props
            .iter()
            .map(|entry| (entry.key.clone(), entry.value.clone()))
            .collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ir::{DataType, Node, NodeId, static_shape};

    /// Build a tiny `Z = Add(X, Y)` model and round-trip it through disk.
    fn add_graph() -> Graph {
        let mut g = Graph::new();
        g.set_opset_import(String::new(), 21);
        let x = g.create_named_value("X", DataType::Float32, static_shape([2, 3]));
        let y = g.create_named_value("Y", DataType::Float32, static_shape([2, 3]));
        let z = g.create_named_value("Z", DataType::Float32, static_shape([2, 3]));
        g.add_input(x);
        g.add_input(y);
        // `insert_node` overwrites the id, so the placeholder `NodeId(0)` is fine.
        let mut node = Node::new(NodeId(0), "Add", vec![Some(x), Some(y)], vec![z]);
        node.name = "add0".to_string();
        g.insert_node(node);
        g.add_output(z);
        g
    }

    #[test]
    fn new_wraps_graph_with_default_metadata() {
        let model = Model::new(add_graph());
        assert_eq!(model.metadata, ModelMetadata::default());
        assert_eq!(model.graph.num_nodes(), 1);
    }

    #[test]
    fn save_then_load_round_trips_structure_and_metadata() {
        let meta = ModelMetadata {
            producer_name: "onnx-std-test".to_string(),
            graph_name: "g".to_string(),
            metadata_props: vec![("author".to_string(), "deckard".to_string())],
            ..Default::default()
        };
        let model = Model::with_metadata(add_graph(), meta.clone());

        let dir = std::env::current_dir().unwrap().join("target");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("onnx_std_roundtrip_test.onnx");
        save_model(&model, &path).unwrap();

        let loaded = load_model(&path).unwrap();
        assert_eq!(loaded.graph.num_nodes(), 1);
        assert_eq!(loaded.metadata.producer_name, "onnx-std-test");
        assert_eq!(loaded.metadata.graph_name, "g");
        assert_eq!(
            loaded.metadata.metadata_props,
            vec![("author".to_string(), "deckard".to_string())]
        );

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn load_missing_file_names_the_source_path() {
        let error = load_model("definitely-not-a-real-file.onnx")
            .err()
            .expect("missing model must fail");
        assert!(matches!(
            error,
            Error::Loader(nxrt_loader::LoaderError::Io { .. })
        ));
        assert!(
            error
                .to_string()
                .contains("definitely-not-a-real-file.onnx")
        );
    }
}
