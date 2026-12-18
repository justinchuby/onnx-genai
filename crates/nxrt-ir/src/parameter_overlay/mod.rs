//! Proven low-rank updates to ordinary matrix parameters.
//!
//! The source matrix remains immutable. Each selected linear use receives a
//! factorized delta on its activation path; unrelated SSA consumers retain the
//! original source. Factor orientation describes the actual stored matrix,
//! independently of artifact naming conventions or model architecture.
use crate::{Attribute, DataType, Graph, Node, NodeId, ValueId};
use std::collections::{HashMap, HashSet};

mod complete;
mod decoded;
mod identity;
mod lower;
mod quantized;
pub use complete::inspect_complete_linear_parameter;
pub use identity::{ParameterSource, resolve_parameter_sources};

pub use lower::{LoweredParameterGraph, ParameterInputLayout};

#[derive(Debug, thiserror::Error)]
#[error("parameter overlay '{parameter}' at {site}: {reason}")]
pub struct ParameterOverlayError {
    pub parameter: String,
    pub site: String,
    pub reason: String,
}
fn refusal(
    parameter: &str,
    site: impl Into<String>,
    reason: impl Into<String>,
) -> ParameterOverlayError {
    ParameterOverlayError {
        parameter: parameter.into(),
        site: site.into(),
        reason: reason.into(),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MatrixOperand {
    Left,
    Right,
}
impl MatrixOperand {
    fn index(self) -> usize {
        usize::from(self == Self::Right)
    }
}

/// A single algebraically proven linear use of an immutable source parameter.
#[derive(Debug, Clone)]
pub struct LinearParameterUse {
    node: NodeId,
    activation: ValueId,
    output: ValueId,
    operand: MatrixOperand,
    stored_transposed: bool,
    gemm: Option<GemmUse>,
}
impl LinearParameterUse {
    pub fn node(&self) -> NodeId {
        self.node
    }
    pub fn activation(&self) -> ValueId {
        self.activation
    }
    pub fn output(&self) -> ValueId {
        self.output
    }
    pub fn operand(&self) -> MatrixOperand {
        self.operand
    }
    pub fn stored_transposed(&self) -> bool {
        self.stored_transposed
    }
    pub fn coefficient(&self) -> f32 {
        self.gemm.map_or(1.0, |gemm| gemm.alpha)
    }
}
#[derive(Debug, Clone, Copy)]
struct GemmUse {
    version: u64,
    activation_transposed: bool,
    alpha: f32,
}

/// Logical coefficient axes of the source matrix. A packed initializer's blob
/// dimensions are a separate encoding contract, never adapter factor geometry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MatrixAxes {
    OutIn,
    InOut,
}

/// Proven coefficient geometry and computation type of an immutable parameter.
/// Dense parameters use their actual storage axes; packed parameters expose the
/// logical decoded coefficient matrix established by their operator contract.
#[derive(Debug, Clone)]
pub struct MatrixParameter {
    name: String,
    initializer: ValueId,
    output_dtype: DataType,
    required_axes: Option<MatrixAxes>,
    rows: usize,
    columns: usize,
    source_properties: std::sync::Arc<[crate::onnx::StringStringEntryProto]>,
    uses: Vec<LinearParameterUse>,
    streaming: Option<decoded::PackedSourceContract>,
}
impl MatrixParameter {
    pub fn name(&self) -> &str {
        &self.name
    }
    pub fn initializer(&self) -> ValueId {
        self.initializer
    }
    pub fn output_dtype(&self) -> DataType {
        self.output_dtype
    }
    /// Canonical DQP29 encoding whose private base must compile to a streamed
    /// operation. This is separate from affine MatMulNBits scale/code storage.
    pub fn decoded_format(&self) -> Option<crate::dequantize_packed::Format> {
        self.streaming.as_ref().map(|proof| proof.format)
    }

    /// Some encodings establish coefficient axes independently of the physical
    /// blob dimensions. An adapter source must explicitly agree with this proof.
    pub fn required_axes(&self) -> Option<MatrixAxes> {
        self.required_axes
    }
    /// Canonical factor arithmetic never narrows normalized F32 factors into
    /// a half-precision base. Double bases retain double activation precision.
    pub fn overlay_dtype(&self) -> DataType {
        if self.output_dtype.bit_size() < DataType::Float32.bit_size() {
            DataType::Float32
        } else {
            self.output_dtype
        }
    }
    pub fn rows(&self) -> usize {
        self.rows
    }
    pub fn columns(&self) -> usize {
        self.columns
    }
    /// Source properties captured from the exact initializer before lowering or
    /// optimizer rewrites. Layout clones share this immutable provenance owner;
    /// consumers must name a property explicitly rather than guess its meaning.
    pub fn source_property(&self, key: &str) -> Result<Option<&str>, ParameterOverlayError> {
        let mut found = None;
        for entry in self
            .source_properties
            .iter()
            .filter(|entry| entry.key == key)
        {
            if found.is_some_and(|previous| previous != entry.value.as_str()) {
                return Err(refusal(
                    &self.name,
                    "source metadata",
                    format!(
                        "property {key:?} has conflicting initializer/ValueInfo values; retain one unambiguous source contract before runtime target discovery"
                    ),
                ));
            }
            found = Some(entry.value.as_str());
        }
        Ok(found)
    }
    /// Resolve source coefficient axes from every proved linear consumer.
    pub fn coefficient_axes(&self) -> Result<MatrixAxes, ParameterOverlayError> {
        let mut resolved = self.required_axes;
        for usage in &self.uses {
            let axes = if (usage.operand == MatrixOperand::Right) ^ usage.stored_transposed {
                MatrixAxes::InOut
            } else {
                MatrixAxes::OutIn
            };
            if resolved.is_some_and(|prior| prior != axes) {
                return Err(refusal(
                    &self.name,
                    "coefficient axes",
                    "linear consumers require conflicting coefficient orientations; provide an explicit exporter source-storage contract instead of inferring from matrix dimensions",
                ));
            }
            resolved = Some(axes);
        }
        resolved.ok_or_else(|| refusal(&self.name, "coefficient axes", "no linear consumer proves coefficient orientation; supply the explicit source-storage contract"))
    }

    pub fn uses(&self) -> &[LinearParameterUse] {
        &self.uses
    }
}

/// Owns the graph that was proved, so lowering cannot consume another graph's
/// node/value ids. Planning itself does not admit an execution provider or bind
/// a WeightStore; the session factory must perform those separate checks.
pub struct ParameterOverlayPlan {
    graph: Graph,
    parameters: Vec<MatrixParameter>,
}
impl ParameterOverlayPlan {
    pub fn graph(&self) -> &Graph {
        &self.graph
    }
    pub fn parameters(&self) -> &[MatrixParameter] {
        &self.parameters
    }
    pub fn lower(self) -> Result<LoweredParameterGraph, ParameterOverlayError> {
        lower::lower(self)
    }
}

#[derive(Clone, Copy)]
struct MatrixView {
    source: ValueId,
    transposed: bool,
}

struct CoefficientAnalysis {
    parameters: Vec<MatrixParameter>,
    // The exact view classification used to prove coefficient uses. Strict
    // inspection consumes it rather than implementing another alias recognizer.
    views: HashMap<ValueId, MatrixView>,
    decoded_edges: HashMap<(ValueId, NodeId, u32), ValueId>,
}

/// Resolve requested exact initializer identities to their ordinary linear
/// uses. Names are source identities supplied by an importer/artifact contract;
/// no module suffix, model family or dimension-ratio inference is performed.
///
/// Identity and rank-two Transpose preserve a dense source view. MatMulNBits v1
/// establishes an explicit immutable decoded coefficient view of packed sources.
/// Private F32 DQP29 Q8_0/Q4_K chains additionally require actual compiled
/// streaming and original-owner proof before a session publishes their ports.
/// Other sliced, cast or fused uses need their own application contract.
pub fn plan_parameter_overlays(
    graph: Graph,
    initializer_names: &[String],
) -> Result<ParameterOverlayPlan, ParameterOverlayError> {
    let analysis = analyze_parameter_overlays(&graph, initializer_names)?;
    Ok(ParameterOverlayPlan {
        graph,
        parameters: analysis.parameters,
    })
}

// Borrowed coefficient recognition is shared by selective overlay planning and
// whole-source inspection. Inspection never clones or mutates a source graph.
fn analyze_parameter_overlays(
    graph: &Graph,
    initializer_names: &[String],
) -> Result<CoefficientAnalysis, ParameterOverlayError> {
    if !initializer_names.is_empty() && graph.ir_version.is_some_and(|version| version < 4) {
        return Err(refusal(
            "<graph>",
            "model IR version",
            "IR versions before 4 cannot override initializer-backed inputs; re-export the model with IR >= 4 before requesting runtime parameter overlays",
        ));
    }
    graph.validate().map_err(|errors| refusal("<graph>", "source graph", format!("invalid SSA structure {errors:?}; repair the graph before requesting parameter updates")))?;
    graph.topological_order().map_err(|error| {
        refusal(
            "<graph>",
            "source graph",
            format!("{error}; provide an acyclic source graph"),
        )
    })?;
    let mut names: HashMap<&str, Vec<ValueId>> = HashMap::new();
    for &source in graph
        .initializers()
        .keys()
        .chain(graph.sparse_initializers().keys())
    {
        if let Some(name) = graph.value(source).name.as_deref() {
            names.entry(name).or_default().push(source);
        }
    }
    let mut requested = HashSet::new();
    let mut selected = Vec::with_capacity(initializer_names.len());
    for name in initializer_names {
        if !requested.insert(name.as_str()) {
            return Err(refusal(
                name,
                "source selection",
                "the initializer is requested more than once; select each physical source parameter once",
            ));
        }
        let candidates = names.get(name.as_str()).ok_or_else(|| refusal(name, "source identity", "no exact initializer identity exists; preserve the original parameter identity or provide an explicit source identity contract"))?;
        let &[source] = candidates.as_slice() else {
            return Err(refusal(
                name,
                "source identity",
                "multiple initializers have this identity; publish an unambiguous source identity contract",
            ));
        };
        graph.initializers().get(&source).ok_or_else(|| refusal(name, "source initializer", "the source is sparse; ordinary low-rank application requires an explicit sparse operator/storage contract or a dense matrix initializer"))?;
        if !graph.is_constant_initializer(source) || graph.value(source).producer.is_some() {
            return Err(refusal(
                name,
                "source initializer",
                "the source is mutable or producer-backed; ordinary parameter overlays require an immutable base initializer",
            ));
        }
        selected.push((name.clone(), source));
    }
    let mut packed = quantized::analyze(graph, &selected)?;
    let mut decoded = decoded::analyze(graph, &selected)?;
    let mut decoded_edges = HashMap::new();
    let mut parameters = Vec::with_capacity(selected.len());
    for (name, source) in selected {
        let weight = &graph.initializers()[&source];
        let decoded = decoded.remove(&source);
        let streaming = decoded.as_ref().map(|proof| proof.contract.clone());
        let (rows, columns, output_dtype, required_axes, uses) = if let Some(proof) = decoded {
            decoded_edges.extend(proof.edges);
            (
                proof.contract.n,
                proof.contract.k,
                DataType::Float32,
                Some(MatrixAxes::OutIn),
                proof.uses,
            )
        } else if weight.dtype().is_float() {
            let &[rows, columns] = weight.dims() else {
                return Err(refusal(
                    &name,
                    "source initializer",
                    format!(
                        "stored shape {:?} is not a matrix; export an ordinary matrix parameter or supply its explicit composite layout contract",
                        weight.dims()
                    ),
                ));
            };
            (rows, columns, weight.dtype(), None, Vec::new())
        } else {
            let proof = packed.remove(&source).ok_or_else(|| refusal(&name, "source consumers", format!(
                "stored dtype {:?} and shape {:?} have no proven immutable decoded coefficient matrix; preserve the MatMulNBits v1 encoding contract or a private Q8_0/Q4_K DQP29 F32 coefficient chain; shared decoded, narrow, Gather and unproved packed contracts cannot be adapted", weight.dtype(), weight.dims())))?;
            (
                proof.rows,
                proof.columns,
                proof.output_dtype,
                Some(MatrixAxes::OutIn),
                proof.uses,
            )
        };
        parameters.push(MatrixParameter {
            name,
            initializer: source,
            output_dtype,
            required_axes,
            rows,
            columns,
            source_properties: graph
                .value(source)
                .initializer_metadata_props
                .iter()
                .chain(&graph.value(source).metadata_props)
                .cloned()
                .collect::<Vec<_>>()
                .into(),
            uses,
            streaming,
        });
    }
    let by_source = parameters
        .iter()
        .enumerate()
        .map(|(index, parameter)| (parameter.initializer, index))
        .collect::<HashMap<_, _>>();
    // Resolve source views once in topological order, rather than replaying a
    // parameter's full consumer history for each selected use.
    let mut views = HashMap::new();
    for parameter in parameters
        .iter()
        .filter(|parameter| parameter.required_axes.is_none())
    {
        let source = parameter.initializer;
        views.insert(
            source,
            MatrixView {
                source,
                transposed: false,
            },
        );
    }
    for node_id in graph
        .topological_order()
        .map_err(|error| refusal("<graph>", "source graph", error.to_string()))?
    {
        let node = graph.node(node_id);
        if !node.is_default_domain() {
            continue;
        }
        if matches!(node.op_type.as_str(), "Identity" | "Transpose") {
            if let (Some(Some(input)), [Some(output)]) = (
                node.inputs
                    .as_slice()
                    .first()
                    .filter(|_| node.inputs.len() == 1),
                node.outputs.as_slice(),
            ) && let Some(mut view) = views.get(input).copied()
            {
                let transpose = if node.op_type == "Identity" {
                    Some(false)
                } else {
                    match node.attr("perm") {
                        None => Some(true),
                        Some(Attribute::Ints(perm)) if perm.as_slice() == [1, 0] => Some(true),
                        Some(Attribute::Ints(perm)) if perm.as_slice() == [0, 1] => Some(false),
                        _ => None,
                    }
                };
                if let Some(transpose) = transpose {
                    view.transposed ^= transpose;
                    views.insert(*output, view);
                }
            }
            continue;
        }
        if !matches!(node.op_type.as_str(), "MatMul" | "Gemm") {
            continue;
        }
        let chosen = [MatrixOperand::Left, MatrixOperand::Right]
            .into_iter()
            .filter_map(|operand| {
                node.inputs
                    .get(operand.index())
                    .copied()
                    .flatten()
                    .and_then(|input| views.get(&input).copied())
                    .map(|view| (operand, view))
            })
            .collect::<Vec<_>>();
        if chosen.len() > 1 {
            let first = &parameters[by_source[&chosen[0].1.source]].name;
            return Err(refusal(
                first,
                format!("{} node #{}", node.op_type, node.id.0),
                "both matrix operands depend on selected parameters, introducing crossed/bilinear delta terms; provide an explicit composite application contract",
            ));
        }
        let Some((operand, view)) = chosen.first().copied() else {
            continue;
        };
        let parameter = &mut parameters[by_source[&view.source]];
        let site = format!("{} node #{}", node.op_type, node.id.0);
        let valid_arity = if node.op_type == "MatMul" {
            node.inputs.len() == 2
        } else {
            (2..=3).contains(&node.inputs.len())
        };
        if !valid_arity {
            return Err(refusal(
                &parameter.name,
                &site,
                "matrix projection input arity is invalid; export two MatMul operands or two/three Gemm operands",
            ));
        }
        let [Some(output)] = node.outputs.as_slice() else {
            return Err(refusal(
                &parameter.name,
                &site,
                "the projection does not have one tensor output; export its ordinary positional output contract",
            ));
        };
        let activation = node
            .inputs
            .get(1 - operand.index())
            .copied()
            .flatten()
            .ok_or_else(|| {
                refusal(
                    &parameter.name,
                    &site,
                    "the activation operand is absent; supply both matrix operands",
                )
            })?;
        if graph.value(activation).dtype() != parameter.output_dtype
            || graph.value(*output).dtype() != parameter.output_dtype
        {
            return Err(refusal(
                &parameter.name,
                &site,
                format!(
                    "activation/output types {:?}/{:?} differ from stored {:?}; supply an explicit mixed-dtype application contract",
                    graph.value(activation).dtype(),
                    graph.value(*output).dtype(),
                    parameter.output_dtype
                ),
            ));
        }
        let (stored_transposed, gemm) = if node.op_type == "Gemm" {
            let trans_a = int_attribute(node, "transA", &parameter.name)? != 0;
            let trans_b = int_attribute(node, "transB", &parameter.name)? != 0;
            let alpha = match node.attr("alpha") {
                None => 1.0,
                Some(Attribute::Float(value)) => *value,
                _ => {
                    return Err(refusal(
                        &parameter.name,
                        &site,
                        "Gemm alpha is not a resolved FLOAT; resolve its operator attributes before applying a delta",
                    ));
                }
            };
            let version = graph.effective_opset(node).ok_or_else(|| {
                refusal(
                    &parameter.name,
                    &site,
                    "the Gemm revision is unknown; declare its default-domain opset_import",
                )
            })?;
            let weight_transpose = if operand == MatrixOperand::Right {
                trans_b
            } else {
                trans_a
            };
            let activation_transposed = if operand == MatrixOperand::Right {
                trans_a
            } else {
                trans_b
            };
            (
                view.transposed ^ weight_transpose,
                Some(GemmUse {
                    version,
                    activation_transposed,
                    alpha,
                }),
            )
        } else {
            (view.transposed, None)
        };
        parameter.uses.push(LinearParameterUse {
            node: node.id,
            activation,
            output: *output,
            operand,
            stored_transposed,
            gemm,
        });
    }
    for parameter in &parameters {
        if parameter.uses.is_empty() {
            let consumers = graph
                .consumers(parameter.initializer)
                .into_iter()
                .map(|id| {
                    let node = graph.node(id);
                    format!("{}::{}#{}", node.domain, node.op_type, id.0)
                })
                .collect::<Vec<_>>();
            return Err(refusal(
                &parameter.name,
                "source consumers",
                format!(
                    "no supported linear coefficient use is proved (direct consumers: {consumers:?}); preserve an Identity/2-D Transpose matrix view or provide the missing fused/composite application contract"
                ),
            ));
        }
    }
    let mut applications = HashMap::new();
    for parameter in &parameters {
        for usage in &parameter.uses {
            if let Some(previous) = applications.insert(usage.node, parameter.name.as_str()) {
                return Err(refusal(
                    &parameter.name,
                    format!("coefficient application #{}", usage.node.0),
                    format!(
                        "the same operation also applies selected parameter {previous:?}; crossed/multiple source operands need one explicit composite update contract"
                    ),
                ));
            }
        }
    }
    Ok(CoefficientAnalysis {
        parameters,
        views,
        decoded_edges,
    })
}
fn int_attribute(node: &Node, name: &str, parameter: &str) -> Result<i64, ParameterOverlayError> {
    match node.attr(name) {
        None => Ok(0),
        Some(Attribute::Int(value)) => Ok(*value),
        _ => Err(refusal(
            parameter,
            format!("Gemm node #{}", node.id.0),
            format!(
                "{name} is not a resolved INT; resolve the transpose attribute before applying a delta"
            ),
        )),
    }
}
