use super::*;
use crate::{Dim, SymbolId, TensorData, WeightRef};
use std::sync::Arc;

/// Exact private factor inputs created together with their owning lowered graph.
/// The runtime factory attaches its own session-origin authority before exposing
/// any binding API; names alone are not an admission proof.
#[derive(Debug, Clone)]
pub struct ParameterInputLayout {
    parameter: MatrixParameter,
    active: String,
    left_factor: String,
    right_factor: String,
    output_mask: String,
    streaming_bases: Vec<decoded::StreamingBase>,
}
impl ParameterInputLayout {
    /// Inspect actual streamed base topology and return original/compiled byte
    /// references. The cold factory MUST additionally prove these pairs resolve
    /// to the same retained physical owner before publishing an adapter layout.
    pub fn compiled_packed_sources<'a>(
        &'a self,
        graph: &'a Graph,
    ) -> Result<Vec<(&'a WeightRef, &'a WeightRef)>, ParameterOverlayError> {
        self.streaming_bases
            .iter()
            .map(|base| base.inspect(graph, self.parameter.name()))
            .collect()
    }
    pub fn parameter(&self) -> &MatrixParameter {
        &self.parameter
    }
    pub fn factor_dtype(&self) -> DataType {
        self.parameter.overlay_dtype()
    }
    pub fn active(&self) -> &str {
        &self.active
    }
    pub fn left_factor(&self) -> &str {
        &self.left_factor
    }
    pub fn right_factor(&self) -> &str {
        &self.right_factor
    }
    pub fn output_mask(&self) -> &str {
        &self.output_mask
    }
}

pub struct LoweredParameterGraph {
    graph: Graph,
    inputs: Vec<ParameterInputLayout>,
}
impl LoweredParameterGraph {
    pub fn graph(&self) -> &Graph {
        &self.graph
    }
    pub fn inputs(&self) -> &[ParameterInputLayout] {
        &self.inputs
    }
    pub fn into_parts(self) -> (Graph, Vec<ParameterInputLayout>) {
        (self.graph, self.inputs)
    }
}

struct Names {
    used: HashSet<String>,
    next: usize,
}
impl Names {
    fn new(graph: &Graph) -> Self {
        let mut used = HashSet::new();
        fn collect(graph: &Graph, names: &mut HashSet<String>) {
            names.extend(
                graph
                    .values
                    .iter()
                    .filter_map(|(_, value)| value.name.clone()),
            );
            for body in graph.subgraphs.values() {
                collect(body, names);
            }
        }
        collect(graph, &mut used);
        Self { used, next: 0 }
    }
    fn fresh(&mut self, role: &str) -> String {
        loop {
            let candidate = format!("__nxrt.parameter.{}.{role}", self.next);
            self.next += 1;
            if self.used.insert(candidate.clone()) {
                return candidate;
            }
        }
    }
}
fn value(graph: &mut Graph, name: String, dtype: DataType, shape: Option<Vec<Dim>>) -> ValueId {
    let known = shape.is_some();
    let id = graph.create_named_value(name, dtype, shape.unwrap_or_default());
    if !known {
        graph.mark_value_shape_unknown(id);
    }
    id
}
fn boolean_default(graph: &mut Graph, name: String, default: bool, unknown_rank: bool) -> ValueId {
    let id = value(graph, name, DataType::Bool, Some(Vec::new()));
    if unknown_rank {
        graph.mark_value_shape_unknown(id);
    }
    graph.add_input(id);
    graph.set_initializer(
        id,
        WeightRef::Inline(Arc::new(TensorData::from_raw(
            DataType::Bool,
            vec![],
            vec![u8::from(default)],
        ))),
    );
    id
}
fn factor_default(
    graph: &mut Graph,
    name: String,
    dtype: DataType,
    rows: usize,
    columns: usize,
    shape: Vec<Dim>,
) -> ValueId {
    let id = value(graph, name, dtype, Some(shape));
    graph.add_input(id);
    graph.set_initializer(
        id,
        WeightRef::Inline(Arc::new(TensorData::from_raw(
            dtype,
            vec![rows, columns],
            Vec::new(),
        ))),
    );
    id
}

#[derive(Clone, Copy)]
struct ParameterPorts {
    active: ValueId,
    u: ValueId,
    v: ValueId,
    mask: ValueId,
}

pub(super) fn lower(
    plan: ParameterOverlayPlan,
) -> Result<LoweredParameterGraph, ParameterOverlayError> {
    let ParameterOverlayPlan {
        mut graph,
        parameters,
    } = plan;
    let mut names = Names::new(&graph);
    let mut inputs = Vec::with_capacity(parameters.len());
    for parameter in parameters {
        let active_name = names.fresh("active");
        let u_name = names.fresh("u");
        let v_name = names.fresh("v");
        let mask_name = names.fresh("output_mask");
        let active = boolean_default(&mut graph, active_name.clone(), false, false);
        let mask = boolean_default(&mut graph, mask_name.clone(), true, true);
        let rank = graph.create_symbol(None);
        let u = factor_default(
            &mut graph,
            u_name.clone(),
            parameter.overlay_dtype(),
            parameter.rows,
            0,
            vec![Dim::Static(parameter.rows), Dim::Symbolic(rank)],
        );
        let v = factor_default(
            &mut graph,
            v_name.clone(),
            parameter.overlay_dtype(),
            0,
            parameter.columns,
            vec![Dim::Symbolic(rank), Dim::Static(parameter.columns)],
        );
        let mut streaming_bases = Vec::new();
        for usage in &parameter.uses {
            let base_output_name = lower_use(
                &mut graph,
                usage,
                &parameter,
                ParameterPorts { active, u, v, mask },
                &mut names,
            );
            if let Some(contract) = &parameter.streaming {
                streaming_bases.push(decoded::StreamingBase {
                    contract: contract.clone(),
                    output_name: base_output_name,
                });
            }
        }
        inputs.push(ParameterInputLayout {
            parameter,
            active: active_name,
            left_factor: u_name,
            right_factor: v_name,
            output_mask: mask_name,
            streaming_bases,
        });
    }
    graph.validate().map_err(|errors| refusal("<lowered graph>","SSA publication",format!("parameter lowering produced invalid edges {errors:?}; report this lowering defect before executing the graph")))?;
    graph
        .topological_order()
        .map_err(|error| refusal("<lowered graph>", "execution order", error.to_string()))?;
    Ok(LoweredParameterGraph { graph, inputs })
}

// Graph-local symbol ids cannot be copied into a nested graph. Preserve their
// equality within this body through one explicit parent→child symbol map.
struct Body<'a> {
    graph: Graph,
    parent: &'a mut Graph,
    names: &'a mut Names,
    symbols: HashMap<SymbolId, SymbolId>,
}
impl<'a> Body<'a> {
    fn new(parent: &'a mut Graph, names: &'a mut Names) -> Self {
        let mut graph = Graph::new();
        graph.ir_version = parent.ir_version;
        graph.opset_imports = parent.opset_imports.clone();
        Self {
            graph,
            parent,
            names,
            symbols: HashMap::new(),
        }
    }
    fn shape(&mut self, parent_value: ValueId) -> Option<Vec<Dim>> {
        let shape = self.parent.value(parent_value).tensor_shape()?.clone();
        Some(
            shape
                .into_iter()
                .map(|dimension| match dimension {
                    Dim::Symbolic(source) => {
                        let target = *self.symbols.entry(source).or_insert_with(|| {
                            self.graph.create_symbol(
                                self.parent
                                    .symbol_constraints
                                    .get(&source)
                                    .and_then(|constraint| constraint.name.clone()),
                            )
                        });
                        Dim::Symbolic(target)
                    }
                    other => other,
                })
                .collect(),
        )
    }
    fn capture(&mut self, parent_value: ValueId) -> ValueId {
        let name = match self.parent.value(parent_value).name.clone() {
            Some(name) => name,
            None => {
                let name = self.names.fresh("capture");
                self.parent.value_mut(parent_value).name = Some(name.clone());
                name
            }
        };
        let shape = self.shape(parent_value);
        value(
            &mut self.graph,
            name,
            self.parent.value(parent_value).dtype(),
            shape,
        )
    }
    fn temporary(&mut self, role: &str, dtype: DataType) -> ValueId {
        value(&mut self.graph, self.names.fresh(role), dtype, None)
    }
    fn unary(&mut self, operator: &str, input: ValueId, dtype: DataType) -> ValueId {
        let result = self.temporary(operator, dtype);
        let mut node = Node::new(NodeId(0), operator, vec![Some(input)], vec![result]);
        node.version = Some(13);
        self.graph.insert_node(node);
        result
    }
    fn cast(&mut self, input: ValueId, dtype: DataType) -> ValueId {
        if self.graph.value(input).tensor_dtype() == Some(dtype) {
            return input;
        }
        let result = self.temporary("cast", dtype);
        let mut node = Node::new(NodeId(0), "Cast", vec![Some(input)], vec![result]);
        node.version = Some(13);
        node.attributes
            .insert("to".into(), Attribute::Int(dtype as i64));
        self.graph.insert_node(node);
        result
    }
    fn transpose_factor(&mut self, input: ValueId, dtype: DataType) -> ValueId {
        let result = self.temporary("transpose_factor", dtype);
        let mut node = Node::new(NodeId(0), "Transpose", vec![Some(input)], vec![result]);
        node.version = Some(13);
        node.attributes
            .insert("perm".into(), Attribute::Ints(vec![1, 0]));
        self.graph.insert_node(node);
        result
    }
    fn product(
        &mut self,
        a: ValueId,
        b: ValueId,
        dtype: DataType,
        gemm: Option<GemmUse>,
        first: bool,
        side: MatrixOperand,
    ) -> ValueId {
        let result = self.temporary("factor_product", dtype);
        let mut node = Node::new(
            NodeId(0),
            if gemm.is_some() { "Gemm" } else { "MatMul" },
            vec![Some(a), Some(b)],
            vec![result],
        );
        if let Some(gemm) = gemm {
            // New delta operations have their own explicit revision. This does
            // not upgrade the source Gemm or the model's imported semantics.
            node.version = Some(gemm.version.max(13) as i64);
            node.attributes.insert(
                "alpha".into(),
                Attribute::Float(if first { 1.0 } else { gemm.alpha }),
            );
            node.attributes.insert("beta".into(), Attribute::Float(0.0));
            node.attributes.insert(
                "transA".into(),
                Attribute::Int(i64::from(
                    first && side == MatrixOperand::Right && gemm.activation_transposed,
                )),
            );
            node.attributes.insert(
                "transB".into(),
                Attribute::Int(i64::from(
                    first && side == MatrixOperand::Left && gemm.activation_transposed,
                )),
            );
        } else {
            node.version = Some(13);
        }
        self.graph.insert_node(node);
        result
    }
    fn publish(mut self, output: ValueId) -> Graph {
        self.graph.add_output(output);
        self.graph
    }
}

fn lower_use(
    graph: &mut Graph,
    usage: &LinearParameterUse,
    parameter: &MatrixParameter,
    ports: ParameterPorts,
    names: &mut Names,
) -> String {
    let ParameterPorts { active, u, v, mask } = ports;
    // Keep the original output id, its consumers and graph-output position.
    // Only its producer changes: the base operation gets a fresh output.
    let output_shape = graph.value(usage.output).tensor_shape().cloned();
    let base_output_name = names.fresh("base");
    let base = value(
        graph,
        base_output_name.clone(),
        parameter.output_dtype,
        output_shape,
    );
    let mut original = graph.node(usage.node).clone();
    original.outputs[0] = Some(base);
    graph.replace_node(usage.node, original);
    let mut conditional = Node::new(NodeId(0), "If", vec![Some(active)], vec![usage.output]);
    conditional.version = Some(13);
    let conditional = graph.insert_node(conditional);

    let mut inactive = Body::new(graph, names);
    let base_capture = inactive.capture(base);
    let result = inactive.unary("Identity", base_capture, parameter.output_dtype);
    let inactive = inactive.publish(result);
    graph
        .subgraphs
        .insert((conditional, "else_branch".into()), inactive);

    let mut body = Body::new(graph, names);
    let base = body.capture(base);
    let activation = body.capture(usage.activation);
    let compute_dtype = parameter.overlay_dtype();
    let activation = body.cast(activation, compute_dtype);
    let u = body.capture(u);
    let v = body.capture(v);
    let mask = body.capture(mask);
    let (u, v) = if usage.stored_transposed {
        (
            body.transpose_factor(v, compute_dtype),
            body.transpose_factor(u, compute_dtype),
        )
    } else {
        (u, v)
    };
    let delta = match usage.operand {
        MatrixOperand::Right => {
            let low = body.product(
                activation,
                u,
                compute_dtype,
                usage.gemm,
                true,
                usage.operand,
            );
            body.product(low, v, compute_dtype, usage.gemm, false, usage.operand)
        }
        MatrixOperand::Left => {
            let low = body.product(
                v,
                activation,
                compute_dtype,
                usage.gemm,
                true,
                usage.operand,
            );
            body.product(u, low, compute_dtype, usage.gemm, false, usage.operand)
        }
    };
    let base_compute = body.cast(base, compute_dtype);
    let candidate = body.temporary("candidate", compute_dtype);
    let mut add = Node::new(
        NodeId(0),
        "Add",
        vec![Some(base_compute), Some(delta)],
        vec![candidate],
    );
    add.version = Some(14);
    body.graph.insert_node(add);
    let candidate = body.cast(candidate, parameter.output_dtype);
    let result = body.temporary("masked_result", parameter.output_dtype);
    let mut choose = Node::new(
        NodeId(0),
        "Where",
        vec![Some(mask), Some(candidate), Some(base)],
        vec![result],
    );
    choose.version = Some(16);
    body.graph.insert_node(choose);
    let body = body.publish(result);
    graph
        .subgraphs
        .insert((conditional, "then_branch".into()), body);
    base_output_name
}
