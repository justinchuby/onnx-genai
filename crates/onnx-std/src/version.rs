//! Transactional ONNX opset conversion (ONNX_RS §10).

use std::collections::{BTreeSet, HashMap, HashSet};

use nxrt_ir::onnx::attribute_proto::AttributeType;
use nxrt_ir::{Attribute, Graph, GraphAttribute, ModelFunctionKey, Node, NodeId};

use crate::{Model, SchemaRegistry};

mod adapters;
#[cfg(test)]
mod production_tests;
mod revisions;

type AdapterKey = (String, String, u32);
type ModelCandidate = (
    Option<Graph>,
    Option<Vec<nxrt_ir::onnx::TrainingInfoProto>>,
    ConvertReport,
);

#[derive(Clone, Copy, PartialEq, Eq)]
enum ScopeKind {
    Model,
    Graph,
    Function,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum ScopeStep {
    Subgraph(NodeId, GraphAttribute),
    Function(ModelFunctionKey),
    Training,
}

#[derive(Clone)]
struct ConversionScope {
    label: String,
    steps: Vec<ScopeStep>,
}

impl ConversionScope {
    fn child(&self, label: String, step: ScopeStep) -> Self {
        let mut steps = self.steps.clone();
        steps.push(step);
        Self { label, steps }
    }
}

#[derive(Clone, Copy)]
struct VersionRange {
    source: u32,
    target: u32,
}

/// Latest standard ONNX opset understood by the converter and native importers.
pub const TARGET_OPSET: u32 = revisions::MAX_OPSET;

/// Converts one operator from a source schema version to a target version.
pub trait OpAdapter: Send + Sync {
    /// Source `(domain, op_type, version)`.
    fn source(&self) -> (&str, &str, u32);

    /// Target schema version.
    fn target_version(&self) -> u32;

    /// Adapt `node`, optionally mutating it through `graph`.
    fn adapt(&self, node: &Node, graph: &mut Graph) -> Result<AdaptResult, ConvertError>;

    /// Adapt for the final graph opset, which may admit newer replacement helpers.
    fn adapt_for_target(
        &self,
        node: &Node,
        graph: &mut Graph,
        _target: u32,
    ) -> Result<AdaptResult, ConvertError> {
        self.adapt(node, graph)
    }
}

/// Result of applying one [`OpAdapter`].
#[derive(Clone, Debug)]
pub enum AdaptResult {
    /// The node is compatible as-is.
    Compatible,
    /// The adapter rewrote the node in place.
    Rewritten,
    /// The node must be replaced by the supplied nodes.
    Decomposed { replacement_nodes: Vec<Node> },
    /// The source node cannot be represented at the target version.
    Incompatible { reason: String },
}

/// One node that prevented a complete conversion.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IncompatibleOp {
    pub node_name: String,
    pub domain: String,
    pub op_type: String,
    pub source_version: u32,
    pub target_version: u32,
    pub reason: String,
    /// Model, function, or nested graph attribute containing the rejected node.
    pub scope: String,
}

/// A node rewritten, introduced, or relabelled in a specific lexical scope.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChangedNode {
    pub scope: String,
    pub node_id: NodeId,
    pub domain: String,
    pub op_type: String,
    /// Effective standard source version for an existing node; `None` for a
    /// helper introduced by an adapter.
    pub source_version: Option<u32>,
    scope_steps: Vec<ScopeStep>,
}

impl ChangedNode {
    /// Resolve the exact lexical scope, rather than its non-unique diagnostic label.
    /// Training graphs belong to the model protobuf and cannot be resolved from its main graph.
    pub fn resolve_scope<'a>(&self, root: &'a Graph) -> Option<&'a Graph> {
        let mut scope = root;
        for step in &self.scope_steps {
            scope = match step {
                ScopeStep::Subgraph(owner, key) => scope
                    .subgraph(*owner, key)
                    .or_else(|| inline_subgraph(scope.try_node(*owner)?, key))?,
                ScopeStep::Function(key) => &scope.model_functions.get(key)?.body,
                ScopeStep::Training => return None,
            };
        }
        Some(scope)
    }
}

/// Summary of a conversion attempt.
///
/// Conversion is transactional: when `ops_rejected` is non-zero, the model is
/// left unchanged and the rejected nodes explain which adapters are missing.
#[derive(Clone, Debug, Default)]
pub struct ConvertReport {
    /// Nodes rewritten in place.
    pub ops_converted: usize,
    /// Nodes proven compatible without a rewrite.
    pub ops_unchanged: usize,
    /// Nodes replaced by adapter-provided subgraphs.
    pub ops_decomposed: usize,
    /// Nodes that could not be converted.
    pub ops_rejected: usize,
    /// Nested scopes whose declared default-domain import was upgraded.
    pub scopes_upgraded: usize,
    /// Nodes whose effective standard version changed or which an adapter introduced.
    pub changed_nodes: Vec<ChangedNode>,
    /// Details for rejected nodes.
    pub ops_incompatible: Vec<IncompatibleOp>,
    /// Human-readable conversion diagnostics.
    pub messages: Vec<String>,
    pub source_opset: u32,
    pub target_opset: u32,
}

impl ConvertReport {
    /// Whether conversion was applied without a rejected node.
    pub fn is_success(&self) -> bool {
        self.ops_rejected == 0
    }

    /// Actionable diagnostics for each rejected node, including its lexical scope.
    pub fn diagnostics(&self) -> String {
        self.messages.join("\n")
    }
}

/// Failure to execute a version conversion.
#[derive(Debug, thiserror::Error)]
pub enum ConvertError {
    #[error(
        "model has no default-domain opset import; declare ai.onnx (or the empty domain) before converting"
    )]
    MissingDefaultOpset,
    #[error(
        "opset downgrade from {source_version} to {target} is not supported; retain the source opset or use an explicit downgrade tool"
    )]
    DowngradeUnsupported { source_version: u32, target: u32 },
    #[error("invalid target opset {target}; supply a standard ONNX opset from 1 through {maximum}")]
    InvalidTargetOpset { target: u32, maximum: u32 },
    #[error(
        "invalid opset import {version} for domain {domain:?} in {scope}; declare a positive version representable as u32"
    )]
    InvalidOpset {
        scope: String,
        domain: String,
        version: u64,
    },
    #[error(
        "invalid adapter for {domain}::{op_type}: target version {target} must exceed source version {source_version}"
    )]
    InvalidAdapter {
        domain: String,
        op_type: String,
        source_version: u32,
        target: u32,
    },
    #[error("adapter for node '{node}' failed: {message}")]
    Adapter { node: String, message: String },
    #[error("adapter for node '{node}' returned an empty decomposition")]
    EmptyDecomposition { node: String },
    #[error(
        "converted graph is structurally invalid in {scope}: {message}; correct the source graph or adapter"
    )]
    Graph { scope: String, message: String },
    #[error(
        "converted model could not be serialized: {0}; correct the incompatible node or scope before exporting"
    )]
    Serialization(#[from] nxrt_loader::LoaderError),
    #[error("{diagnostics}")]
    Rejected { diagnostics: String },
}

/// Registry and executor for opset conversion adapters.
pub struct VersionConverter {
    adapters: HashMap<AdapterKey, Box<dyn OpAdapter>>,
    schemas: SchemaRegistry,
}

impl VersionConverter {
    /// Create a converter with the built-in adapters.
    pub fn new() -> Self {
        let mut converter = Self::empty();
        adapters::register(&mut converter);
        converter
    }

    /// Create a converter without operator-specific adapters.
    ///
    /// Known standard revision facts and schema-proven compatible bumps remain
    /// available.
    pub fn empty() -> Self {
        Self {
            adapters: HashMap::new(),
            schemas: SchemaRegistry::builtins(),
        }
    }

    /// Register or replace an adapter for its source tuple.
    pub fn register<A: OpAdapter + 'static>(&mut self, adapter: A) {
        let (domain, op_type, source) = adapter.source();
        self.adapters.insert(
            (
                normalize_domain(domain).to_string(),
                op_type.to_string(),
                source,
            ),
            Box::new(adapter),
        );
    }

    /// List registered `(source, target)` conversions for an operator.
    pub fn available_conversions(&self, domain: &str, op_type: &str) -> Vec<(u32, u32)> {
        let domain = normalize_domain(domain);
        let mut conversions = self
            .adapters
            .iter()
            .filter_map(|((candidate_domain, candidate_op, source), adapter)| {
                (candidate_domain == domain && candidate_op == op_type)
                    .then_some((*source, adapter.target_version()))
            })
            .collect::<Vec<_>>();
        conversions.sort_unstable();
        conversions
    }

    /// Convert the default ONNX domain to `target_opset`.
    ///
    /// A node without an adapter is accepted only when the schema registry has
    /// positive evidence or the standard revision history proves compatibility.
    /// Otherwise it is reported as incompatible and no changes are committed
    /// to `model`.
    pub fn convert(
        &self,
        model: &mut Model,
        target_opset: u32,
    ) -> Result<ConvertReport, ConvertError> {
        let (graph, training, report) = self.convert_model_graph(model, target_opset)?;
        if report.is_success() {
            if let Some(graph) = graph {
                model.replace_converted_graph(graph)?;
            }
            if let Some(training) = training {
                model.replace_training_info(training);
            }
        }
        Ok(report)
    }

    /// Return an independent converted model, cloning the graph only once.
    ///
    /// The input is never mutated. Rejected operators return their actionable
    /// diagnostics as an error instead of producing a partially converted copy.
    pub fn convert_copy(&self, model: &Model, target_opset: u32) -> Result<Model, ConvertError> {
        let (graph, training, report) = self.convert_model_graph(model, target_opset)?;
        if !report.is_success() {
            return Err(ConvertError::Rejected {
                diagnostics: report.diagnostics(),
            });
        }
        let mut copy = if let Some(graph) = graph {
            let mut copy = model.clone_without_graph();
            copy.replace_converted_graph_from(&model.graph, graph)?;
            copy
        } else {
            model.clone()
        };
        if let Some(training) = training {
            copy.replace_training_info(training);
        }
        Ok(copy)
    }

    fn convert_model_graph(
        &self,
        model: &Model,
        target_opset: u32,
    ) -> Result<ModelCandidate, ConvertError> {
        let (graph, mut report) = self.convert_graph_candidate(&model.graph, target_opset)?;
        let training = if let Some(source) = model.retained_proto() {
            self.convert_training(source, target_opset, &mut report)?
        } else {
            None
        };
        if !report.is_success()
            && !report
                .messages
                .iter()
                .any(|message| message.contains("conversion was not applied"))
        {
            report.messages.push(format!("conversion was not applied because {} node(s) were rejected; retain the source opset or correct the listed nodes", report.ops_rejected));
        }
        Ok((graph, training, report))
    }

    fn convert_training(
        &self,
        source: &nxrt_ir::onnx::ModelProto,
        target: u32,
        report: &mut ConvertReport,
    ) -> Result<Option<Vec<nxrt_ir::onnx::TrainingInfoProto>>, ConvertError> {
        if source.training_info.is_empty() {
            return Ok(None);
        }
        let mut training = source.training_info.clone();
        for (index, info) in training.iter_mut().enumerate() {
            for (field, graph) in [
                ("initialization", &mut info.initialization),
                ("algorithm", &mut info.algorithm),
            ] {
                let Some(raw) = graph.as_ref() else { continue };
                if raw.node.is_empty() {
                    continue;
                }
                let scope = format!("training_info[{index}].{field}");
                let proto = nxrt_ir::onnx::ModelProto {
                    ir_version: source.ir_version,
                    opset_import: source.opset_import.clone(),
                    graph: Some(raw.clone()),
                    ..Default::default()
                };
                let mut temp = Model::from_proto(proto).map_err(|error| ConvertError::Graph {
                    scope: scope.clone(),
                    message: format!("could not load training graph for conversion: {error}"),
                })?;
                let (converted, nested) = self.convert_graph_candidate(&temp.graph, target)?;
                if !nested.is_success() {
                    for mut rejected in nested.ops_incompatible {
                        rejected.scope = format!("{scope}/{}", rejected.scope);
                        report.messages.push(format!(
                            "{}/{}: {}",
                            rejected.scope, rejected.node_name, rejected.reason
                        ));
                        report.ops_incompatible.push(rejected);
                    }
                    report.ops_rejected += nested.ops_rejected;
                    continue;
                }
                if let Some(converted) = converted {
                    temp.replace_converted_graph(converted)?;
                    *graph = temp
                        .to_proto()
                        .map_err(|error| ConvertError::Graph {
                            scope: scope.clone(),
                            message: error.to_string(),
                        })?
                        .graph;
                }
                report.ops_converted += nested.ops_converted;
                report.ops_unchanged += nested.ops_unchanged;
                report.ops_decomposed += nested.ops_decomposed;
                report.scopes_upgraded += nested.scopes_upgraded;
                report.messages.extend(
                    nested
                        .messages
                        .into_iter()
                        .map(|message| format!("{scope}/{message}")),
                );
                report
                    .changed_nodes
                    .extend(nested.changed_nodes.into_iter().map(|mut node| {
                        node.scope = format!("{scope}/{}", node.scope);
                        node.scope_steps.insert(0, ScopeStep::Training);
                        node
                    }));
            }
        }
        Ok(Some(training))
    }

    /// Convert a runtime graph without requiring an owned model or protobuf.
    ///
    /// The graph is replaced only when every standard-domain node and lexical
    /// scope can be converted. Nonstandard domains retain their own imports.
    pub fn convert_graph(
        &self,
        graph: &mut Graph,
        target_opset: u32,
    ) -> Result<ConvertReport, ConvertError> {
        let (converted, report) = self.convert_graph_candidate(graph, target_opset)?;
        if let Some(converted) = converted {
            *graph = converted;
        }
        Ok(report)
    }

    /// Convert into an independent candidate, leaving `graph` untouched.
    ///
    /// Returns `None` when conversion is unnecessary or rejected; rejected
    /// operators are described in the report. The caller owns the original
    /// graph and can use it as the fallback while checking the candidate.
    pub fn convert_graph_candidate(
        &self,
        graph: &Graph,
        target_opset: u32,
    ) -> Result<(Option<Graph>, ConvertReport), ConvertError> {
        if !(1..=TARGET_OPSET).contains(&target_opset) {
            return Err(ConvertError::InvalidTargetOpset {
                target: target_opset,
                maximum: TARGET_OPSET,
            });
        }
        let source = scope_opset(graph, "model")?.ok_or(ConvertError::MissingDefaultOpset)?;
        if target_opset < source {
            return Err(ConvertError::DowngradeUnsupported {
                source_version: source,
                target: target_opset,
            });
        }
        let mut report = ConvertReport {
            source_opset: source,
            target_opset,
            ..ConvertReport::default()
        };
        if source == target_opset && !needs_conversion(graph, target_opset) {
            return Ok((None, report));
        }
        let mut converted = graph.clone();
        index_inline_subgraphs(&mut converted);
        validate_graph(&converted, "model")?;
        infer_scope(&mut converted, "model", &mut report);
        self.convert_scope(
            &mut converted,
            Some(source),
            target_opset,
            &ConversionScope {
                label: "model".into(),
                steps: Vec::new(),
            },
            ScopeKind::Model,
            &mut report,
        )?;
        if !report.is_success() {
            report.messages.push(format!("conversion was not applied because {} node(s) were rejected; retain the source opset or correct the listed nodes", report.ops_rejected));
            return Ok((None, report));
        }
        set_default_opset(&mut converted, target_opset);
        validate_graph(&converted, "model")?;
        Ok((Some(converted), report))
    }

    fn convert_scope(
        &self,
        graph: &mut Graph,
        inherited: Option<u32>,
        target: u32,
        scope: &ConversionScope,
        kind: ScopeKind,
        report: &mut ConvertReport,
    ) -> Result<(), ConvertError> {
        let label = scope.label.as_str();
        let declared = scope_opset(graph, label)?;
        let source = declared.or(inherited);
        if kind == ScopeKind::Function
            && declared.is_none()
            && graph
                .nodes()
                .values()
                .any(|node| is_default_domain(node.domain()))
        {
            return Err(ConvertError::Graph { scope: label.into(), message: "function body uses standard operators but declares no ai.onnx opset; add a default-domain import to the FunctionProto".into() });
        }
        if let Some(declared) = declared
            && declared > target
        {
            if kind == ScopeKind::Model {
                return Err(ConvertError::DowngradeUnsupported {
                    source_version: declared,
                    target,
                });
            }
            return Err(ConvertError::Graph {
                scope: label.into(),
                message: format!(
                    "scope imports opset {declared}, above target {target}; retain that scope's opset or choose a higher target"
                ),
            });
        }
        let ids = graph.nodes().keys().collect::<Vec<_>>();
        for id in ids {
            let node = graph.node(id).clone();
            self.convert_subgraphs(graph, id, source, target, scope, report)?;
            if is_default_domain(node.domain()) {
                let effective = if let Some(version) = node.version {
                    let Some(local) = node.local_opset() else {
                        reject(
                            report,
                            &node,
                            source.unwrap_or(0),
                            target,
                            label,
                            format!(
                                "invalid node-local opset {version}; remove it or declare a positive version"
                            ),
                        );
                        continue;
                    };
                    if local > u64::from(target) {
                        reject(
                            report,
                            &node,
                            source.unwrap_or(0),
                            target,
                            label,
                            format!(
                                "node-local opset {local} exceeds target {target}; retain the node's opset or use a higher target"
                            ),
                        );
                        continue;
                    }
                    u32::try_from(local).map_err(|_| ConvertError::InvalidOpset {
                        scope: label.into(),
                        domain: node.domain().into(),
                        version: local,
                    })?
                } else {
                    let Some(source) = source else {
                        reject(report, &node, 0, target, label, "standard node has no default-domain opset import; declare ai.onnx (or the empty domain)".into());
                        continue;
                    };
                    source
                };
                self.convert_node(
                    graph,
                    id,
                    VersionRange {
                        source: effective,
                        target,
                    },
                    scope,
                    report,
                    true,
                )?;
            }
        }
        let mut keys = graph.model_functions.keys().cloned().collect::<Vec<_>>();
        keys.sort();
        for key in keys {
            let function_scope = scope.child(
                format!(
                    "{label}/function {}::{} [{}]",
                    key.domain, key.name, key.overload
                ),
                ScopeStep::Function(key.clone()),
            );
            let Some(function) = graph.model_functions.get_mut(&key) else {
                continue;
            };
            let source = scope_opset(&function.body, &function_scope.label)?;
            // These protobuf defaults are bound after conversion, outside the body walk.
            if let Some(source) = source.filter(|&source| source < target)
                && let Some(default) = function.declaration.attribute_proto.iter().find(|default| {
                    matches!(
                        AttributeType::try_from(default.r#type),
                        Ok(AttributeType::Graph | AttributeType::Graphs)
                    )
                })
            {
                return Err(ConvertError::Rejected {
                    diagnostics: format!(
                        "{}: graph-valued default attribute {:?} cannot be converted from standard opset {source} to {target}; retain the source opset or rewrite the function so it no longer relies on this graph default",
                        function_scope.label, default.name
                    ),
                });
            }
            self.convert_scope(
                &mut function.body,
                source,
                target,
                &function_scope,
                ScopeKind::Function,
                report,
            )?;
            if report.is_success() && source.is_some() {
                if source != Some(target) {
                    report.scopes_upgraded += 1;
                }
                for import in &mut function.declaration.opset_import {
                    if is_default_domain(&import.domain) {
                        import.version = i64::from(target);
                    }
                }
                if !function
                    .declaration
                    .opset_import
                    .iter()
                    .any(|i| is_default_domain(&i.domain))
                {
                    function
                        .declaration
                        .opset_import
                        .push(nxrt_ir::onnx::OperatorSetIdProto {
                            domain: String::new(),
                            version: i64::from(target),
                        });
                }
            }
        }
        if declared.is_some() && declared != Some(target) && report.is_success() {
            if kind != ScopeKind::Model {
                report.scopes_upgraded += 1;
            }
            set_default_opset(graph, target);
        }
        if kind == ScopeKind::Function && report.is_success() && !graph.initializers().is_empty() {
            if target >= 11 {
                function_initializers(graph, label)?;
            } else {
                return Err(ConvertError::Graph { scope: label.into(), message: "a legacy adapter introduced an initializer, but FunctionProto cannot contain initializers; target opset 11 or newer so it can become a Constant node".into() });
            }
        }
        Ok(())
    }

    fn convert_subgraphs(
        &self,
        graph: &mut Graph,
        node_id: NodeId,
        inherited: Option<u32>,
        target: u32,
        scope: &ConversionScope,
        report: &mut ConvertReport,
    ) -> Result<(), ConvertError> {
        let node = graph.node(node_id).clone();
        let mut keys = graph
            .subgraphs()
            .keys()
            .filter(|(id, _)| *id == node_id)
            .map(|(_, key)| key.clone())
            .collect::<BTreeSet<_>>();
        for (name, attr) in &node.attributes {
            match attr {
                Attribute::Graph(_) => {
                    keys.insert(GraphAttribute::single(name));
                }
                Attribute::Graphs(bodies) => {
                    for index in 0..bodies.len() {
                        keys.insert(GraphAttribute::element(name, index));
                    }
                }
                _ => {}
            }
        }
        for key in keys {
            let inline = inline_subgraph(&node, &key);
            let indexed = graph.subgraph(node_id, &key);
            let Some(mut body) = indexed.or(inline).cloned() else {
                continue;
            };
            let nested = scope.child(
                format!(
                    "{}/node {}/attribute {key}",
                    scope.label,
                    display_node(&node)
                ),
                ScopeStep::Subgraph(node_id, key.clone()),
            );
            self.convert_scope(
                &mut body,
                inherited,
                target,
                &nested,
                ScopeKind::Graph,
                report,
            )?;
            if let Some(index) = key.index {
                if let Some(Attribute::Graphs(bodies)) =
                    graph.node_mut(node_id).attributes_mut().get_mut(&key.name)
                    && let Some(body_slot) = bodies.get_mut(index)
                {
                    *body_slot = body.clone();
                }
            } else if let Some(Attribute::Graph(body_slot)) =
                graph.node_mut(node_id).attributes_mut().get_mut(&key.name)
            {
                **body_slot = body.clone();
            }
            graph.set_subgraph(node_id, key, body);
        }
        Ok(())
    }

    fn convert_node(
        &self,
        graph: &mut Graph,
        node_id: NodeId,
        range: VersionRange,
        scope: &ConversionScope,
        report: &mut ConvertReport,
        count: bool,
    ) -> Result<(), ConvertError> {
        let label = scope.label.as_str();
        let original = graph.node(node_id).clone();
        let VersionRange {
            source: source_opset,
            target: target_opset,
        } = range;
        let mut current = source_opset;
        let mut rewritten = false;
        let mut decomposed = false;

        while current < target_opset {
            let node = graph.node(node_id).clone();
            if !is_default_domain(node.domain()) {
                break;
            }
            let domain = normalize_domain(node.domain());
            let key = (domain.to_string(), node.op_type.clone(), current);
            let adapter = self.adapters.get(&key).filter(|adapter| {
                let next = adapter.target_version();
                if next <= current {
                    return true;
                }
                next <= target_opset
            });
            let Some(adapter) = adapter else {
                if !known_standard(&node.op_type, current) {
                    if let Some(first) = revisions::standard_revisions(&node.op_type)
                        .and_then(|versions| versions.first())
                    {
                        reject(
                            report,
                            &original,
                            source_opset,
                            target_opset,
                            label,
                            format!(
                                "{} was introduced at opset {first}, but this node resolves to {current}; declare opset {first} or newer",
                                node.op_type
                            ),
                        );
                        return Ok(());
                    }
                    if self.schema_compatible(&node.op_type, domain, current, target_opset) {
                        break;
                    }
                    reject(
                        report,
                        &original,
                        source_opset,
                        target_opset,
                        label,
                        format!(
                            "no adapter from opset {current} to {target_opset}, and schemas do not prove compatibility for {}; register an explicit adapter or retain opset {source_opset}",
                            node.op_type
                        ),
                    );
                    return Ok(());
                }
                let next = current + 1;
                if revisions::standard_revisions(&node.op_type)
                    .is_some_and(|versions| versions.contains(&next))
                    && !revisions::compatible_revision(&node.op_type, next)
                {
                    reject(
                        report,
                        &original,
                        source_opset,
                        target_opset,
                        label,
                        format!(
                            "{} changed semantics at opset {next} and has no adapter from {current}; retain opset {source_opset} or provide an explicit adapter",
                            node.op_type
                        ),
                    );
                    return Ok(());
                }
                current = next;
                continue;
            };
            let next = adapter.target_version();
            if next <= current {
                return Err(ConvertError::InvalidAdapter {
                    domain: domain.into(),
                    op_type: node.op_type.clone(),
                    source_version: current,
                    target: next,
                });
            }
            let before = graph.nodes().keys().collect::<HashSet<_>>();
            match adapter
                .adapt_for_target(&node, graph, target_opset)
                .map_err(|error| match error {
                    ConvertError::Adapter { message, .. } => ConvertError::Adapter {
                        node: format!("{label}/{}", display_node(&original)),
                        message,
                    },
                    other => other,
                })? {
                AdaptResult::Compatible => {}
                AdaptResult::Rewritten => {
                    rewritten = true;
                    record_changed(graph, node_id, scope, report);
                    let inserted = graph
                        .nodes()
                        .keys()
                        .filter(|id| !before.contains(id))
                        .collect::<Vec<_>>();
                    for id in inserted {
                        record_changed(graph, id, scope, report);
                        if is_default_domain(graph.node(id).domain()) {
                            self.convert_node(
                                graph,
                                id,
                                VersionRange {
                                    source: next,
                                    target: target_opset,
                                },
                                scope,
                                report,
                                false,
                            )?;
                        }
                    }
                }
                AdaptResult::Decomposed { replacement_nodes } => {
                    if replacement_nodes.is_empty() {
                        return Err(ConvertError::EmptyDecomposition {
                            node: format!("{label}/{}", display_node(&original)),
                        });
                    }
                    validate_replacement(graph, &node, &replacement_nodes, label)?;
                    let primary = replacement_nodes
                        .iter()
                        .position(|replacement| {
                            (!node.name.is_empty() && replacement.name == node.name)
                                || replacement.op_type == node.op_type
                        })
                        .unwrap_or(0);
                    for (index, mut replacement) in replacement_nodes.into_iter().enumerate() {
                        if is_default_domain(replacement.domain()) && replacement.version.is_none()
                        {
                            replacement.version = Some(i64::from(next));
                        }
                        if index == primary {
                            graph.replace_node(node_id, replacement);
                            record_changed(graph, node_id, scope, report);
                        } else {
                            let helper_source = if is_default_domain(replacement.domain()) {
                                let Some(source) = replacement
                                    .local_opset()
                                    .and_then(|opset| u32::try_from(opset).ok())
                                    .filter(|&opset| opset <= target_opset)
                                else {
                                    reject(
                                        report,
                                        &original,
                                        source_opset,
                                        target_opset,
                                        label,
                                        format!(
                                            "replacement helper {} requires opset {:?}; choose a target that supports the helper or retain the source opset",
                                            replacement.op_type, replacement.version
                                        ),
                                    );
                                    return Ok(());
                                };
                                Some(source)
                            } else {
                                None
                            };
                            let inserted = graph.insert_node(replacement);
                            record_changed(graph, inserted, scope, report);
                            if let Some(source) = helper_source {
                                self.convert_node(
                                    graph,
                                    inserted,
                                    VersionRange {
                                        source,
                                        target: target_opset,
                                    },
                                    scope,
                                    report,
                                    false,
                                )?;
                            }
                        }
                    }
                    decomposed = true;
                }
                AdaptResult::Incompatible { reason } => {
                    reject(report, &original, source_opset, target_opset, label, reason);
                    return Ok(());
                }
            }
            current = next;
        }
        let node = graph.node(node_id);
        if is_default_domain(node.domain()) && node.version.is_some() {
            graph.node_mut(node_id).set_version(None);
        }
        if count && source_opset != target_opset {
            record_effective_change(graph, node_id, scope, source_opset, report);
        }
        if count {
            if decomposed {
                report.ops_decomposed += 1;
            } else if rewritten {
                report.ops_converted += 1;
            } else {
                report.ops_unchanged += 1;
            }
        }
        Ok(())
    }

    fn schema_compatible(&self, op_type: &str, domain: &str, source: u32, target: u32) -> bool {
        if is_default_domain(domain) && revisions::standard_revisions(op_type).is_some() {
            return false;
        }
        let Some(source_schema) = self.schemas.lookup(op_type, domain, u64::from(source)) else {
            return false;
        };
        let Some(target_schema) = self.schemas.lookup(op_type, domain, u64::from(target)) else {
            return false;
        };
        if source_schema.since_version != target_schema.since_version {
            return false;
        }

        let target = u64::from(target);
        source_schema
            .until_version
            .is_some_and(|until| target <= until)
            || self
                .schemas
                .iter()
                .filter(|schema| {
                    schema.name == op_type
                        && normalize_domain(&schema.domain) == normalize_domain(domain)
                        && schema.since_version > source_schema.since_version
                })
                .map(|schema| schema.since_version)
                .min()
                .is_some_and(|next_version| target < next_version)
    }
}

impl Default for VersionConverter {
    fn default() -> Self {
        Self::new()
    }
}

fn scope_opset(graph: &Graph, scope: &str) -> Result<Option<u32>, ConvertError> {
    graph
        .opset_import("")
        .map(|version| {
            if version == 0 || version > u64::from(u32::MAX) {
                return Err(ConvertError::InvalidOpset {
                    scope: scope.into(),
                    domain: "ai.onnx".into(),
                    version,
                });
            }
            u32::try_from(version).map_err(|_| ConvertError::InvalidOpset {
                scope: scope.into(),
                domain: "ai.onnx".into(),
                version,
            })
        })
        .transpose()
}

fn known_standard(op: &str, version: u32) -> bool {
    revisions::standard_revisions(op)
        .is_some_and(|versions| versions.first().is_some_and(|&first| first <= version))
}

fn inline_subgraph<'a>(node: &'a Node, key: &GraphAttribute) -> Option<&'a Graph> {
    match (node.attr(&key.name)?, key.index) {
        (Attribute::Graph(body), None) => Some(body),
        (Attribute::Graphs(bodies), Some(index)) => bodies.get(index),
        _ => None,
    }
}

fn record_changed(
    graph: &Graph,
    node_id: NodeId,
    scope: &ConversionScope,
    report: &mut ConvertReport,
) {
    let node = graph.node(node_id);
    let changed = ChangedNode {
        scope: scope.label.clone(),
        node_id,
        domain: node.domain().into(),
        op_type: node.op_type.clone(),
        source_version: None,
        scope_steps: scope.steps.clone(),
    };
    if !report
        .changed_nodes
        .iter()
        .any(|entry| entry.scope_steps == changed.scope_steps && entry.node_id == changed.node_id)
    {
        report.changed_nodes.push(changed);
    }
}

fn record_effective_change(
    graph: &Graph,
    node_id: NodeId,
    scope: &ConversionScope,
    source: u32,
    report: &mut ConvertReport,
) {
    record_changed(graph, node_id, scope, report);
    if let Some(entry) = report
        .changed_nodes
        .iter_mut()
        .find(|entry| entry.scope_steps == scope.steps && entry.node_id == node_id)
    {
        entry.source_version = Some(source);
    }
}

fn needs_conversion(graph: &Graph, target: u32) -> bool {
    graph.nodes().values().any(|node| {
        is_default_domain(node.domain())
            && node
                .version
                .is_some_and(|version| version != i64::from(target))
    }) || graph.nodes().values().any(|node| {
        node.attributes
            .iter()
            .any(|(name, attribute)| match attribute {
                Attribute::Graph(body) => {
                    graph
                        .subgraph(node.id(), &GraphAttribute::single(name))
                        .is_none()
                        && (body
                            .opset_import("")
                            .is_some_and(|version| version != u64::from(target))
                            || needs_conversion(body, target))
                }
                Attribute::Graphs(bodies) => bodies.iter().enumerate().any(|(index, body)| {
                    graph
                        .subgraph(node.id(), &GraphAttribute::element(name, index))
                        .is_none()
                        && (body
                            .opset_import("")
                            .is_some_and(|version| version != u64::from(target))
                            || needs_conversion(body, target))
                }),
                _ => false,
            })
    }) || graph.subgraphs().values().any(|body| {
        body.opset_import("")
            .is_some_and(|version| version != u64::from(target))
            || needs_conversion(body, target)
    }) || graph.model_functions.values().any(|function| {
        function.body.opset_import("").is_none()
            && function
                .body
                .nodes()
                .values()
                .any(|node| is_default_domain(node.domain()))
            || function
                .body
                .opset_import("")
                .is_some_and(|version| version != u64::from(target))
            || needs_conversion(&function.body, target)
    })
}

fn index_inline_subgraphs(graph: &mut Graph) {
    let ids = graph.nodes().keys().collect::<Vec<_>>();
    for id in ids {
        let node = graph.node(id).clone();
        for (name, attribute) in &node.attributes {
            match attribute {
                Attribute::Graph(body) => {
                    let key = GraphAttribute::single(name);
                    if graph.subgraph(id, &key).is_none() {
                        graph.set_subgraph(id, key.clone(), body.as_ref().clone());
                    }
                }
                Attribute::Graphs(bodies) => {
                    for (index, body) in bodies.iter().enumerate() {
                        let key = GraphAttribute::element(name, index);
                        if graph.subgraph(id, &key).is_none() {
                            graph.set_subgraph(id, key.clone(), body.clone());
                        }
                    }
                }
                _ => {}
            }
        }
    }
    let keys = graph.subgraphs().keys().cloned().collect::<Vec<_>>();
    for (owner, key) in keys {
        if let Some(body) = graph.subgraph_mut(owner, &key) {
            index_inline_subgraphs(body);
        }
    }
    for function in graph.model_functions.values_mut() {
        index_inline_subgraphs(&mut function.body);
    }
}

fn infer_scope(graph: &mut Graph, scope: &str, report: &mut ConvertReport) {
    let registry = nxrt_shape_inference::InferenceRegistry::default_registry();
    let mut inferred = graph.clone();
    match registry.infer_graph(&mut inferred, &graph.opset_imports().clone(), nxrt_shape_inference::MergePolicy::Permissive) {
        Ok(_) => *graph = inferred,
        Err(error) => report.messages.push(format!("{scope}: shape inference was skipped before conversion: {error}; annotate the affected types and shapes if an adapter needs them")),
    }
    for (key, function) in &mut graph.model_functions {
        infer_scope(
            &mut function.body,
            &format!(
                "{scope}/function {}::{} [{}]",
                key.domain, key.name, key.overload
            ),
            report,
        );
    }
}

fn validate_graph(graph: &Graph, scope: &str) -> Result<(), ConvertError> {
    graph.validate().map_err(|errors| ConvertError::Graph {
        scope: scope.into(),
        message: errors
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join("; "),
    })?;
    for (key, function) in &graph.model_functions {
        validate_graph(
            &function.body,
            &format!(
                "{scope}/function {}::{} [{}]",
                key.domain, key.name, key.overload
            ),
        )?;
    }
    Ok(())
}

fn validate_replacement(
    graph: &Graph,
    original: &Node,
    replacements: &[Node],
    scope: &str,
) -> Result<(), ConvertError> {
    let mut outputs = HashSet::new();
    for replacement in replacements {
        for value in replacement
            .input_values()
            .chain(replacement.output_values())
        {
            if graph.try_value(value).is_none() {
                return Err(ConvertError::Graph {
                    scope: scope.into(),
                    message: format!(
                        "adapter for {} references dangling value {value:?}",
                        display_node(original)
                    ),
                });
            }
        }
        for value in replacement.output_values() {
            if !outputs.insert(value)
                || graph
                    .value(value)
                    .producer()
                    .is_some_and(|producer| producer != original.id())
            {
                return Err(ConvertError::Graph {
                    scope: scope.into(),
                    message: format!(
                        "adapter for {} defines output {value:?} more than once or steals another node's output",
                        display_node(original)
                    ),
                });
            }
        }
    }
    for output in original.output_values() {
        if !outputs.contains(&output) {
            return Err(ConvertError::Graph {
                scope: scope.into(),
                message: format!(
                    "adapter for {} lost original output {output:?}; preserve every present output in the replacement graph",
                    display_node(original)
                ),
            });
        }
    }
    Ok(())
}

fn function_initializers(graph: &mut Graph, scope: &str) -> Result<(), ConvertError> {
    let values = graph.initializers().keys().copied().collect::<Vec<_>>();
    for value in values {
        let Some(nxrt_ir::WeightRef::Inline(tensor)) = graph.initializer(value).cloned() else {
            return Err(ConvertError::Graph { scope: scope.into(), message: "FunctionProto cannot contain non-inline initializers; move the constant into the function body or keep the source opset".into() });
        };
        graph.remove_initializer(value);
        let mut node = Node::new(NodeId(0), "Constant", Vec::new(), vec![value]);
        node.attributes
            .insert("value".into(), Attribute::Tensor(tensor.as_ref().clone()));
        graph.insert_node(node);
    }
    Ok(())
}

fn set_default_opset(graph: &mut Graph, target: u32) {
    graph.remove_opset_import("ai.onnx");
    graph.set_opset_import(String::new(), u64::from(target));
}

fn is_default_domain(domain: &str) -> bool {
    domain.is_empty() || domain == "ai.onnx"
}

fn normalize_domain(domain: &str) -> &str {
    if is_default_domain(domain) {
        "ai.onnx"
    } else {
        domain
    }
}

fn display_node(node: &Node) -> String {
    if node.name.is_empty() {
        format!("#{} ({})", node.id().0, node.op_type)
    } else {
        node.name.clone()
    }
}

fn reject(
    report: &mut ConvertReport,
    node: &Node,
    source_version: u32,
    target_version: u32,
    scope: &str,
    reason: String,
) {
    let detail = IncompatibleOp {
        node_name: node.name.clone(),
        domain: node.domain().to_owned(),
        op_type: node.op_type.clone(),
        source_version,
        target_version,
        reason,
        scope: scope.into(),
    };
    report
        .messages
        .push(format!("{scope}/{}: {}", display_node(node), detail.reason));
    report.ops_rejected += 1;
    report.ops_incompatible.push(detail);
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ir::{DataType, Node, static_shape};

    struct If13To14Adapter;

    impl OpAdapter for If13To14Adapter {
        fn source(&self) -> (&str, &str, u32) {
            ("", "If", 13)
        }

        fn target_version(&self) -> u32 {
            14
        }

        fn adapt(&self, _node: &Node, _graph: &mut Graph) -> Result<AdaptResult, ConvertError> {
            Ok(AdaptResult::Compatible)
        }
    }

    fn unary_model(op_type: &str, opset: u32) -> Model {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), u64::from(opset));
        let input = graph.create_named_value("X", DataType::Float32, static_shape([2, 3]));
        let output = graph.create_named_value("Y", DataType::Float32, static_shape([2, 3]));
        graph.add_input(input);
        graph.add_output(output);
        let mut node = Node::new(NodeId(0), op_type, vec![Some(input)], vec![output]);
        node.name = format!("{op_type}_0");
        graph.insert_node(node);
        Model::new(graph)
    }

    fn unary_graph(op_type: &str) -> Graph {
        let mut graph = Graph::new();
        let input = graph.create_named_value("branch_X", DataType::Float32, static_shape([2, 3]));
        let output = graph.create_named_value("branch_Y", DataType::Float32, static_shape([2, 3]));
        graph.add_input(input);
        graph.add_output(output);
        let mut node = Node::new(NodeId(0), op_type, vec![Some(input)], vec![output]);
        node.name = format!("{op_type}_branch");
        graph.insert_node(node);
        graph
    }

    fn if_model(branch_op: &str, include_root_reshape: bool) -> Model {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 13);

        if include_root_reshape {
            let input = graph.create_named_value("root_X", DataType::Float32, static_shape([2, 3]));
            let output =
                graph.create_named_value("root_Y", DataType::Float32, static_shape([2, 3]));
            graph.add_input(input);
            let mut reshape = Node::new(NodeId(0), "Reshape", vec![Some(input)], vec![output]);
            reshape.name = "Reshape_root".to_string();
            graph.insert_node(reshape);
        }

        let condition = graph.create_named_value("condition", DataType::Bool, static_shape([]));
        let output = graph.create_named_value("if_Y", DataType::Float32, static_shape([2, 3]));
        graph.add_input(condition);
        graph.add_output(output);

        let branch = unary_graph(branch_op);
        let mut if_node = Node::new(NodeId(0), "If", vec![Some(condition)], vec![output]);
        if_node.name = "If_0".to_string();
        if_node.attributes.insert(
            "then_branch".to_string(),
            Attribute::Graph(Box::new(branch.clone())),
        );
        let if_node_id = graph.insert_node(if_node);
        graph.set_subgraph(if_node_id, "then_branch", branch);

        Model::new(graph)
    }

    #[test]
    fn schema_compatible_bump_requires_a_known_later_boundary() {
        let mut model = unary_model("StableOp", 1);
        let before = model.graph.nodes().values().next().unwrap().clone();
        let mut converter = VersionConverter::empty();
        converter
            .schemas
            .load_yaml(
                r#"
domain: ""
name: StableOp
since_version: 1
"#,
            )
            .unwrap();
        converter
            .schemas
            .load_yaml(
                r#"
domain: ""
name: StableOp
since_version: 5
"#,
            )
            .unwrap();

        let report = converter.convert(&mut model, 4).unwrap();

        let after = model.graph.nodes().values().next().unwrap();
        assert_eq!(model.graph.opset_imports()[""], 4);
        assert_eq!(after.op_type, before.op_type);
        assert_eq!(after.inputs(), before.inputs());
        assert_eq!(after.outputs(), before.outputs());
        assert_eq!(report.ops_unchanged, 1);
        assert_eq!(report.ops_converted, 0);
        assert_eq!(report.ops_rejected, 0);
    }

    #[test]
    fn nested_subgraph_nodes_are_converted_and_indexes_stay_in_sync() {
        let mut model = if_model("Reshape", false);
        let mut converter = VersionConverter::new();
        converter.register(If13To14Adapter);

        let report = converter.convert(&mut model, 14).unwrap();

        assert_eq!(model.graph.opset_imports()[""], 14);
        assert_eq!(report.ops_converted, 1);
        assert_eq!(report.ops_unchanged, 1);
        assert_eq!(report.ops_rejected, 0);

        let if_node = model
            .graph
            .nodes()
            .values()
            .find(|node| node.op_type == "If")
            .unwrap();
        let Attribute::Graph(branch) = &if_node.attributes["then_branch"] else {
            panic!("then_branch must be a graph");
        };
        assert_eq!(
            branch.nodes().values().next().unwrap().attributes["allowzero"].as_int(),
            Some(0)
        );
        let indexed = &model.graph.subgraphs()[&(if_node.id(), "then_branch".into())];
        assert_eq!(
            indexed.nodes().values().next().unwrap().attributes["allowzero"].as_int(),
            Some(0)
        );
    }

    #[test]
    fn nested_rejection_rolls_back_root_rewrites_and_opset_bump() {
        let mut model = if_model("UnknownChangedOp", true);
        let mut converter = VersionConverter::new();
        converter.register(If13To14Adapter);

        let report = converter.convert(&mut model, 14).unwrap();

        assert_eq!(model.graph.opset_imports()[""], 13);
        assert_eq!(report.ops_rejected, 1);
        assert_eq!(
            report.ops_incompatible[0].node_name,
            "UnknownChangedOp_branch"
        );
        let root_reshape = model
            .graph
            .nodes()
            .values()
            .find(|node| node.name == "Reshape_root")
            .unwrap();
        assert!(!root_reshape.attributes.contains_key("allowzero"));
    }

    #[test]
    fn target_beyond_known_schema_history_is_rejected() {
        let mut model = unary_model("FutureStandardOp", 11);

        let report = VersionConverter::new().convert(&mut model, 22).unwrap();

        assert_eq!(model.graph.opset_imports()[""], 11);
        assert_eq!(report.ops_rejected, 1);
        assert_eq!(report.ops_incompatible[0].op_type, "FutureStandardOp");
        assert!(
            report.ops_incompatible[0]
                .reason
                .contains("schemas do not prove compatibility")
        );
    }

    #[test]
    fn known_dtype_only_revision_is_proven_compatible() {
        let mut graph = Graph::new();
        graph.set_opset_import("", 11);
        let x = graph.create_named_value("x", DataType::Float32, static_shape([1, 1, 2, 3]));
        let w = graph.create_named_value("w", DataType::Float32, static_shape([1, 1, 1, 1]));
        let y = graph.create_named_value("y", DataType::Float32, static_shape([1, 1, 2, 3]));
        graph.add_input(x);
        graph.add_input(w);
        graph.add_output(y);
        graph.insert_node(Node::new(
            NodeId(0),
            "Conv",
            vec![Some(x), Some(w)],
            vec![y],
        ));
        let mut model = Model::new(graph);
        let report = VersionConverter::new().convert(&mut model, 22).unwrap();
        assert!(report.is_success());
        assert_eq!(model.graph.opset_imports()[""], 22);
        assert_eq!(report.ops_unchanged, 1);
    }

    #[test]
    fn reshape_adapter_materializes_allowzero_default() {
        let mut model = unary_model("Reshape", 13);

        let report = VersionConverter::new().convert(&mut model, 14).unwrap();

        let node = model.graph.nodes().values().next().unwrap();
        assert_eq!(
            node.attributes.get("allowzero").and_then(Attribute::as_int),
            Some(0)
        );
        assert_eq!(model.graph.opset_imports()[""], 14);
        assert_eq!(report.ops_converted, 1);
        assert_eq!(report.ops_unchanged, 0);
        assert_eq!(report.ops_rejected, 0);
    }

    #[test]
    fn softmax_and_log_softmax_12_to_13_adapters_are_registered() {
        let converter = VersionConverter::new();
        assert_eq!(converter.available_conversions("", "Softmax"), [(12, 13)]);
        assert_eq!(
            converter.available_conversions("ai.onnx", "LogSoftmax"),
            [(12, 13)]
        );
    }

    #[test]
    fn softmax_last_axis_is_rewritten_without_decomposition() {
        let mut model = unary_model("Softmax", 12);

        let report = VersionConverter::new().convert(&mut model, 13).unwrap();

        let node = model.graph.nodes().values().next().unwrap();
        assert_eq!(node.attributes["axis"].as_int(), Some(-1));
        assert_eq!(model.graph.opset_imports()[""], 13);
        assert_eq!(report.ops_converted, 1);
        assert_eq!(report.ops_decomposed, 0);
        assert_eq!(report.ops_rejected, 0);
    }

    #[test]
    fn softmax_non_last_axis_uses_official_flatten_reshape_rewrite() {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 12);
        let input = graph.create_named_value("X", DataType::Float32, static_shape([2, 3, 4]));
        let output = graph.create_named_value("Y", DataType::Float32, static_shape([2, 3, 4]));
        graph.add_input(input);
        graph.add_output(output);
        let mut softmax = Node::new(NodeId(0), "Softmax", vec![Some(input)], vec![output]);
        softmax.name = "softmax".into();
        softmax.attributes.insert("axis".into(), Attribute::Int(1));
        graph.insert_node(softmax);
        let mut model = Model::new(graph);

        let report = VersionConverter::new().convert(&mut model, 13).unwrap();

        assert_eq!(model.graph.opset_imports()[""], 13);
        assert_eq!(report.ops_decomposed, 1);
        assert_eq!(report.ops_converted, 0);
        assert_eq!(report.ops_rejected, 0);
        assert_eq!(model.graph.num_nodes(), 4);
        model.graph.validate().unwrap();

        let shape = model
            .graph
            .nodes()
            .values()
            .find(|node| node.op_type == "Shape")
            .unwrap();
        let flatten = model
            .graph
            .nodes()
            .values()
            .find(|node| node.op_type == "Flatten")
            .unwrap();
        let converted = model
            .graph
            .nodes()
            .values()
            .find(|node| node.op_type == "Softmax")
            .unwrap();
        let reshape = model
            .graph
            .nodes()
            .values()
            .find(|node| node.op_type == "Reshape")
            .unwrap();

        assert_eq!(flatten.attributes["axis"].as_int(), Some(1));
        assert_eq!(converted.attributes["axis"].as_int(), Some(-1));
        assert_eq!(
            model.graph.value(flatten.inputs()[0].unwrap()).id(),
            shape.inputs()[0].unwrap()
        );
        assert_eq!(
            model.graph.value(converted.inputs()[0].unwrap()).producer(),
            Some(flatten.id())
        );
        assert_eq!(
            model.graph.value(reshape.inputs()[0].unwrap()).producer(),
            Some(converted.id())
        );
        assert_eq!(
            model.graph.value(reshape.inputs()[1].unwrap()).producer(),
            Some(shape.id())
        );
        assert_eq!(model.graph.value(output).producer(), Some(reshape.id()));
        let flattened_output = flatten.outputs()[0].expect("Flatten output must be present");
        let converted_output = converted.outputs()[0].expect("converted output must be present");

        crate::infer_shapes(&mut model).unwrap();
        assert_eq!(
            model.graph.value(flattened_output).shape(),
            static_shape([2, 12])
        );
        assert_eq!(
            model.graph.value(converted_output).shape(),
            static_shape([2, 12])
        );
        assert_eq!(model.graph.value(output).shape(), static_shape([2, 3, 4]));
    }

    #[test]
    fn missing_adapter_is_reported_and_model_is_unchanged() {
        let mut model = unary_model("UnknownChangedOp", 10);

        let report = VersionConverter::new().convert(&mut model, 11).unwrap();

        assert_eq!(model.graph.opset_imports()[""], 10);
        assert_eq!(report.ops_rejected, 1);
        assert_eq!(report.ops_incompatible.len(), 1);
        assert!(report.ops_incompatible[0].reason.contains("no adapter"));
        assert!(
            report
                .messages
                .iter()
                .any(|message| message.contains("not applied"))
        );
    }

    #[test]
    fn downgrade_returns_clear_error() {
        let mut model = unary_model("Relu", 14);

        let error = VersionConverter::new().convert(&mut model, 13).unwrap_err();

        assert!(matches!(
            error,
            ConvertError::DowngradeUnsupported {
                source_version: 14,
                target: 13
            }
        ));
        assert_eq!(model.graph.opset_imports()[""], 14);
    }
}
