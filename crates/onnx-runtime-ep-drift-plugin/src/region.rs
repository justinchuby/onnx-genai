//! Compile static FP32 regions into one ML Drift graph.

pub(super) mod axis_layout;
pub(super) mod builder;
pub(crate) mod layout;
pub(crate) mod layout_shader;
pub(crate) mod matmul_shader;
mod plan;
mod projection;
mod rewrites;
pub(crate) mod spatial;
pub(crate) mod word_cast_shader;

use std::collections::{BTreeSet, HashMap, HashSet};
use std::ffi::c_void;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use onnx_runtime_ir::graph_rewrite::{OptimizationPass, PassContext};
use onnx_runtime_ir::{Attribute, DataType, Graph, Node, NodeId, ValueId, as_static_shape};

use super::{
    ADD_CODE, Backend, DeviceGraph, DriftNode, LayoutOp, Lowering, SUB_CODE, SelectOp, WordLayout,
    bhwc, concat_shape, diagnostic, expand_bhwc, is_expand, layout_shape, matmul_shape, opcode,
};

static COMPILED_REGIONS: AtomicUsize = AtomicUsize::new(0);
static COMPILED_OPERATIONS: AtomicUsize = AtomicUsize::new(0);
static RESIDENT_INITIALIZERS: AtomicUsize = AtomicUsize::new(0);

/// Monotonic count of successfully compiled Drift region graphs.
#[unsafe(no_mangle)]
pub extern "C" fn nxrt_drift_compiled_regions() -> usize {
    COMPILED_REGIONS.load(Ordering::Relaxed)
}

/// Monotonic count of original ONNX operations compiled into Drift regions.
#[unsafe(no_mangle)]
pub extern "C" fn nxrt_drift_region_operations() -> usize {
    COMPILED_OPERATIONS.load(Ordering::Relaxed)
}

/// Monotonic count of initializer bindings compiled into Drift device graphs.
#[unsafe(no_mangle)]
pub extern "C" fn nxrt_drift_resident_initializers() -> usize {
    RESIDENT_INITIALIZERS.load(Ordering::Relaxed)
}

pub(super) fn record_resident_initializers(count: usize) {
    RESIDENT_INITIALIZERS.fetch_add(count, Ordering::Relaxed);
}

use crate::drift::DRIFT_DOMAIN as DOMAIN;
const OP: &str = "Region";
const MATMUL: u32 = 9;
const RESHAPE: u32 = 10;
const TRANSPOSE: u32 = 11;
const SOFTMAX: u32 = 12;
const LOG_SOFTMAX: u32 = 57;
const HARDMAX: u32 = 58;
const LP_NORMALIZATION: u32 = 59;
const LRN_HEIGHT: u32 = 60;
const LRN_WIDTH: u32 = 61;
const LRN_CHANNELS: u32 = 62;
const MEAN_VARIANCE_NORMALIZATION: u32 = 63;
const SHRINK: u32 = 69;
const MEAN: u32 = 13;
const EXPAND: u32 = 14;
const CONCAT: u32 = 15;
const SLICE: u32 = 16;
const RMS: u32 = 17;
const SMALL_ATTENTION: u32 = 18;
const RECORD_WORDS: usize = 15;

const FP32_REGION_INPUT: u32 = 0;
const I64_CAST_REGION_INPUT: u32 = 1;

#[repr(C)]
pub(super) struct RegionInput {
    shape: [i32; 4],
    storage: u32,
}

impl RegionInput {
    fn float(shape: [i32; 4]) -> Self {
        Self {
            shape,
            storage: FP32_REGION_INPUT,
        }
    }

    fn dtype(&self) -> DataType {
        if self.storage == I64_CAST_REGION_INPUT {
            DataType::Int64
        } else {
            DataType::Float32
        }
    }
}

#[derive(Clone, Copy)]
#[repr(C)]
pub(super) struct RegionNode {
    node: DriftNode,
    output: [i32; 4],
    geometry: [i32; 8],
}

pub(super) fn is_region(node: &Node) -> bool {
    node.domain() == DOMAIN && node.op_type == OP && node.version == Some(1)
}

struct Instruction {
    op: u32,
    first_operand: usize,
    output: [i32; 4],
    geometry: [i32; 8],
}

impl Instruction {
    fn arity(&self) -> usize {
        if self.op == COMPARE_SELECT_CODE {
            4
        } else if self.op <= 3 || matches!(self.op, MATMUL | CONCAT | SUB_CODE) {
            2
        } else {
            1
        }
    }
}

fn constant_i64(graph: &Graph, parameter: ValueId) -> Option<Vec<i64>> {
    if !graph.is_constant_initializer(parameter) {
        return None;
    }
    let onnx_runtime_ir::WeightRef::Inline(tensor) = graph.initializers().get(&parameter)? else {
        return None;
    };
    if tensor.dtype != DataType::Int64 || !matches!(tensor.dims.as_slice(), [0..=5]) {
        return None;
    }
    let values = onnx_runtime_ir::read_vec_le::<i64>(&tensor.data).ok()?;
    (values.len() == tensor.dims[0]).then_some(values)
}

fn instruction(graph: &Graph, node: &Node) -> Option<Instruction> {
    if !node.overload.is_empty() || node.has_runtime_artifact() {
        return None;
    }
    let opset = graph.effective_opset(node)?;
    let fp32_shape = |id| {
        let value = graph.try_value(id)?;
        if value.dtype() != DataType::Float32 {
            return None;
        }
        as_static_shape(value.tensor_shape()?)
    };
    let output = fp32_shape(node.output_values().next()?)?;
    let geometry = expand_bhwc(&output)?;
    if node.domain() == DOMAIN && node.op_type == COMPARE_SELECT && node.version == Some(1) {
        let inputs = node
            .input_values()
            .map(fp32_shape)
            .collect::<Option<Vec<_>>>()?;
        let [a, b, t, f] = inputs.as_slice() else {
            return None;
        };
        let condition = onnx_runtime_ir::broadcast_shapes(a, b).ok()?;
        let result = onnx_runtime_ir::broadcast_shapes(t, f).ok()?;
        if onnx_runtime_ir::broadcast_shapes(&condition, &result).ok()? == output {
            return Some(Instruction {
                op: COMPARE_SELECT_CODE,
                first_operand: 0,
                output: geometry,
                geometry: [0; 8],
            });
        }
        return None;
    }
    if let Some(layout) = WordLayout::for_node(node, opset) {
        let (data, values) = match node.inputs() {
            [Some(data), Some(parameter)] => (*data, constant_i64(graph, *parameter)?),
            [Some(data)] => (*data, Vec::new()),
            _ => return None,
        };
        let input = fp32_shape(data)?;
        expand_bhwc(&input)?;
        return (layout.output_shape(&input, &values)? == output).then_some(Instruction {
            op: RESHAPE,
            first_operand: 0,
            output: geometry,
            geometry: [0; 8],
        });
    }
    if is_expand(node, opset) {
        let [Some(data), Some(parameter)] = node.inputs() else {
            return None;
        };
        let input = fp32_shape(*data)?;
        expand_bhwc(&input)?;
        let target = constant_i64(graph, *parameter)?
            .into_iter()
            .map(usize::try_from)
            .collect::<std::result::Result<Vec<_>, _>>()
            .ok()?;
        return (onnx_runtime_ir::broadcast_shapes(&input, &target).ok()? == output).then_some(
            Instruction {
                op: EXPAND,
                first_operand: 0,
                output: geometry,
                geometry: [0; 8],
            },
        );
    }
    if super::slice::is_slice(node, opset) {
        use onnx_runtime_ep_api::slice::{slice_axes_steps, slice_plan};
        let [Some(data), Some(starts), Some(ends), rest @ ..] = node.inputs() else {
            return None;
        };
        let input = fp32_shape(*data)?;
        bhwc(&input)?;
        let starts = constant_i64(graph, *starts)?;
        let ends = constant_i64(graph, *ends)?;
        let optional = |index| match rest.get(index).copied().flatten() {
            Some(id) => constant_i64(graph, id).map(Some),
            None => Some(None),
        };
        let axes = optional(0)?;
        let steps = optional(1)?;
        let (axes, steps) = slice_axes_steps(starts.len(), axes.as_deref(), steps.as_deref());
        let plan = slice_plan(&input, &starts, &ends, &axes, &steps).ok()?;
        if !plan
            .iter()
            .map(|axis| axis.count)
            .eq(output.iter().copied())
        {
            return None;
        }
        let mut parameters = [0; 8];
        parameters[4..].fill(1);
        let leading = 4 - input.len();
        for (index, axis) in plan.iter().enumerate() {
            parameters[leading + index] = i32::try_from(axis.start).ok()?;
            parameters[4 + leading + index] = if axis.count == 1 {
                1
            } else {
                i32::try_from(axis.step).ok()?
            };
        }
        return Some(Instruction {
            op: SLICE,
            first_operand: 0,
            output: geometry,
            geometry: parameters,
        });
    }
    let inputs = node
        .input_values()
        .map(fp32_shape)
        .collect::<Option<Vec<_>>>()?;
    if matches!(opcode(node, opset)?, Lowering::Concat) {
        let [left, right] = inputs.as_slice() else {
            return None;
        };
        let concat = concat_shape(node, &inputs)?;
        if output != concat.output {
            return None;
        }
        let (op, first_operand) = if left.contains(&0) {
            (RESHAPE, 1)
        } else if right.contains(&0) {
            (RESHAPE, 0)
        } else {
            (CONCAT, 0)
        };
        return Some(Instruction {
            op,
            first_operand,
            output: geometry,
            geometry: [concat.axis, 0, 0, 0, 0, 0, 0, 0],
        });
    }
    for shape in &inputs {
        bhwc(shape)?;
    }
    match opcode(node, opset)? {
        Lowering::Elementwise { code, .. } => {
            let expected = match inputs.as_slice() {
                [input] => input.clone(),
                [left, right] => onnx_runtime_ir::broadcast_shapes(left, right).ok()?,
                _ => return None,
            };
            (output == expected).then_some(Instruction {
                op: code,
                first_operand: 0,
                output: geometry,
                geometry: [0; 8],
            })
        }
        Lowering::MatMul => {
            let matrix = matmul_shape(&inputs)?;
            (output == matrix.output).then_some(Instruction {
                op: MATMUL,
                first_operand: 0,
                output: geometry,
                geometry: [
                    matrix.batch,
                    matrix.right_batch,
                    matrix.rows,
                    matrix.inner,
                    matrix.columns,
                    0,
                    0,
                    0,
                ],
            })
        }
        Lowering::Layout(op) => {
            let layout = layout_shape(op, node, opset, &inputs)?;
            let mut parameters = [0; 8];
            parameters[..4].copy_from_slice(&layout.permutation);
            let code = match layout.native_op {
                LayoutOp::Transpose => TRANSPOSE,
                LayoutOp::Softmax => SOFTMAX,
                LayoutOp::LogSoftmax => LOG_SOFTMAX,
                LayoutOp::Hardmax => HARDMAX,
                LayoutOp::LpNormalization => LP_NORMALIZATION,
                LayoutOp::LrnHeight => LRN_HEIGHT,
                LayoutOp::LrnWidth => LRN_WIDTH,
                LayoutOp::LrnChannels => LRN_CHANNELS,
                LayoutOp::Mean => MEAN,
                LayoutOp::MeanVarianceNormalization => MEAN_VARIANCE_NORMALIZATION,
                LayoutOp::Shrink => SHRINK,
            };
            (output == layout.output).then_some(Instruction {
                op: code,
                first_operand: 0,
                output: geometry,
                geometry: parameters,
            })
        }
        _ => None,
    }
}

const CAST_VIEW: &str = "CastInt64View";
const COMPARE_SELECT: &str = "CompareSelect";
const COMPARE_SELECT_CODE: u32 = 19;

pub(super) fn is_cast_view(node: &Node) -> bool {
    node.domain() == DOMAIN && node.op_type == CAST_VIEW && node.version == Some(1)
}

struct FuseCastViews;

impl OptimizationPass for FuseCastViews {
    fn name(&self) -> &str {
        "MLDriftFuseCastViews"
    }

    fn run(
        &self,
        graph: &mut Graph,
        _: &PassContext,
    ) -> onnx_runtime_ir::graph_rewrite::Result<()> {
        let captured: HashSet<_> = graph
            .captured_inputs_by_node()
            .into_values()
            .flatten()
            .collect();
        let groups: Vec<_> = graph
            .nodes()
            .values()
            .filter_map(|cast| {
                if !super::is_f32_cast(cast, graph.effective_opset(cast)?)
                    || cast.has_runtime_artifact()
                {
                    return None;
                }
                let intermediate = cast.input_values().next()?;
                let metadata = graph.try_value(intermediate)?;
                let id = metadata.producer()?;
                if metadata.dtype() != DataType::Int64
                    || metadata.is_graph_output()
                    || captured.contains(&intermediate)
                    || graph.consumers(intermediate) != [cast.id()]
                {
                    return None;
                }
                let view = graph.node(id);
                let Some(layout @ WordLayout::Unsqueeze) =
                    WordLayout::for_node(view, graph.effective_opset(view)?)
                else {
                    return None;
                };
                let [Some(data), Some(axes)] = view.inputs() else {
                    return None;
                };
                let data_info = graph.try_value(*data)?;
                let output_id = cast.output_values().next()?;
                let output_info = graph.try_value(output_id)?;
                if data_info.dtype() != DataType::Int64 || output_info.dtype() != DataType::Float32
                {
                    return None;
                }
                let shape = as_static_shape(data_info.tensor_shape()?)?;
                let expected = layout.output_shape(&shape, &constant_i64(graph, *axes)?)?;
                if as_static_shape(metadata.tensor_shape()?)? != expected
                    || as_static_shape(output_info.tensor_shape()?)? != expected
                {
                    return None;
                }
                let mut fused = Node::new(cast.id(), CAST_VIEW, vec![Some(*data)], vec![output_id]);
                fused.set_domain(DOMAIN);
                fused.version = Some(1);
                fused.name.clone_from(&cast.name);
                Some((vec![id, cast.id()], fused))
            })
            .collect();
        if !groups.is_empty() {
            graph.ensure_opset_import(DOMAIN, 1);
        }
        let outputs = graph.outputs().iter().copied().collect();
        graph.replace_node_groups(groups, &outputs);
        Ok(())
    }
}

struct FuseCompareSelect;

impl OptimizationPass for FuseCompareSelect {
    fn name(&self) -> &str {
        "MLDriftFuseCompareSelect"
    }

    fn run(
        &self,
        graph: &mut Graph,
        _: &PassContext,
    ) -> onnx_runtime_ir::graph_rewrite::Result<()> {
        let captured: HashSet<_> = graph
            .captured_inputs_by_node()
            .into_values()
            .flatten()
            .collect();
        let groups: Vec<_> = graph
            .nodes()
            .values()
            .filter_map(|select| {
                if SelectOp::for_node(select, graph.effective_opset(select)?)? != SelectOp::Where
                    || select.has_runtime_artifact()
                {
                    return None;
                }
                let [Some(condition), Some(t), Some(f)] = select.inputs() else {
                    return None;
                };
                let metadata = graph.try_value(*condition)?;
                let compare = graph.node(metadata.producer()?);
                if metadata.dtype() != DataType::Bool
                    || metadata.is_graph_output()
                    || captured.contains(condition)
                    || graph.consumers(*condition) != [select.id()]
                    || SelectOp::for_node(compare, graph.effective_opset(compare)?)?
                        != SelectOp::Equal
                    || compare.has_runtime_artifact()
                {
                    return None;
                }
                let [Some(a), Some(b)] = compare.inputs() else {
                    return None;
                };
                let mut fused = Node::new(
                    select.id(),
                    COMPARE_SELECT,
                    vec![Some(*a), Some(*b), Some(*t), Some(*f)],
                    select.output_values().collect(),
                );
                fused.set_domain(DOMAIN);
                fused.version = Some(1);
                fused.name.clone_from(&select.name);
                instruction(graph, &fused)?;
                Some((vec![compare.id(), select.id()], fused))
            })
            .collect();
        if !groups.is_empty() {
            graph.ensure_opset_import(DOMAIN, 1);
        }
        let outputs = graph.outputs().iter().copied().collect();
        graph.replace_node_groups(groups, &outputs);
        Ok(())
    }
}

pub(super) struct FuseRegions;

impl OptimizationPass for FuseRegions {
    fn name(&self) -> &str {
        "MLDriftFuseRegions"
    }

    fn run(
        &self,
        graph: &mut Graph,
        context: &PassContext,
    ) -> onnx_runtime_ir::graph_rewrite::Result<()> {
        // Admit and validate the composed rewrite once. CompareSelect is
        // just an intermediate representation until this pass builds its region.
        FuseCastViews.run(graph, context)?;
        FuseCompareSelect.run(graph, context)?;
        let Ok(order) = graph.topological_order() else {
            return Ok(());
        };
        let captured: HashSet<_> = graph
            .captured_inputs_by_node()
            .into_values()
            .flatten()
            .collect();
        let supported: HashMap<_, _> = order
            .iter()
            .filter_map(|&id| {
                let node = graph.node(id);
                // Lexical uses are not ordinary consumer edges. Preserve
                // their producer and value identity through the rewrite.
                if node.output_values().any(|value| captured.contains(&value)) {
                    return None;
                }
                instruction(graph, node).map(|op| (id, op))
            })
            .collect();
        // Contiguous topological intervals are convex. The rewrite cannot
        // create a dependency cycle through an external operation.
        let mut groups = Vec::new();
        let mut standalone_powers = HashMap::new();
        for (position, members) in order.split(|id| !supported.contains_key(id)).enumerate() {
            let Some(&last) = members.last() else {
                continue;
            };
            let mut absorbed = absorb_mean_powers(graph, members, &standalone_powers, &captured);
            if members.len() == 1
                && absorbed.is_empty()
                && !matches!(supported[&last].op, MATMUL | COMPARE_SELECT_CODE)
            {
                if graph.node(last).op_type == "Pow" {
                    standalone_powers.insert(last, position);
                }
                continue;
            }
            absorbed.extend_from_slice(members);
            if let Some((replacement, imports)) = make_node(graph, &supported, &absorbed, &captured)
            {
                let group = imports.into_iter().chain(absorbed).collect();
                groups.push((group, replacement));
            }
        }
        if !groups.is_empty() {
            graph.ensure_opset_import(DOMAIN, 1);
        }
        let outputs = graph.outputs().iter().copied().collect();
        graph.replace_node_groups(groups, &outputs);
        Ok(())
    }
}

/// A private singleton Pow used by a region's reduction can cross an
/// unrelated topological separator. Every predecessor comes before Pow in
/// the original order and every successor remains within the region, so
/// adding Pow to the interval preserves convexity even across the separator.
fn absorb_mean_powers(
    graph: &Graph,
    members: &[NodeId],
    standalone_powers: &HashMap<NodeId, usize>,
    captured: &HashSet<ValueId>,
) -> Vec<NodeId> {
    if standalone_powers.is_empty() {
        return Vec::new();
    }
    let internal: HashSet<_> = members.iter().copied().collect();
    members
        .iter()
        .map(|&id| graph.node(id))
        .filter(|node| node.op_type == "ReduceMean" && node.is_default_domain())
        .flat_map(Node::input_values)
        .filter_map(|operand| {
            let value = graph.value(operand);
            let producer = value.producer()?;
            let &position = standalone_powers.get(&producer)?;
            (!value.is_graph_output()
                && !captured.contains(&operand)
                && graph.node(producer).outputs() == [Some(operand)]
                && graph
                    .consumers(operand)
                    .iter()
                    .all(|id| internal.contains(id)))
            .then_some((position, producer))
        })
        .collect::<BTreeSet<_>>()
        .into_iter()
        .map(|(_, id)| id)
        .collect()
}

/// Absorb an internal CastView used by a region Add or MatMul even when the cast
/// comes before the region's contiguous source interval.
fn cast_import(
    graph: &Graph,
    instructions: &HashMap<NodeId, Instruction>,
    internal: &HashSet<NodeId>,
    captured: &HashSet<ValueId>,
    operand: ValueId,
) -> Option<(NodeId, ValueId, [i32; 4])> {
    let value = graph.try_value(operand)?;
    let producer = value.producer()?;
    let cast = graph.node(producer);
    if !cfg!(target_endian = "little")
        || !is_cast_view(cast)
        || cast.has_runtime_artifact()
        || cast.outputs() != [Some(operand)]
        || value.dtype() != DataType::Float32
        || value.is_graph_output()
        || captured.contains(&operand)
    {
        return None;
    }
    let users = graph.consumers(operand);
    if !users.iter().all(|id| internal.contains(id))
        || !users
            .iter()
            .any(|id| matches!(instructions[id].op, ADD_CODE | MATMUL))
    {
        return None;
    }
    let [Some(source)] = cast.inputs() else {
        return None;
    };
    let raw = graph.try_value(*source)?;
    if raw.dtype() != DataType::Int64
        || graph.is_constant_initializer(*source)
        || raw.producer().is_some_and(|id| internal.contains(&id))
    {
        return None;
    }
    let raw_shape = as_static_shape(raw.tensor_shape()?)?;
    let elements = super::cast_elements(std::slice::from_ref(&raw_shape))?;
    let view = expand_bhwc(&as_static_shape(value.tensor_shape()?)?)?;
    (view.iter().product::<i32>() == elements).then_some((producer, *source, view))
}

fn make_node(
    graph: &Graph,
    instructions: &HashMap<NodeId, Instruction>,
    members: &[NodeId],
    captured: &HashSet<ValueId>,
) -> Option<(Node, Vec<NodeId>)> {
    let internal: HashSet<_> = members.iter().copied().collect();
    let mut boundary = Vec::new();
    let mut imports = Vec::new();
    let mut cast_slots = Vec::new();
    let mut slots = HashMap::new();
    for &id in members {
        for operand in graph
            .node(id)
            .input_values()
            .skip(instructions[&id].first_operand)
            .take(instructions[&id].arity())
        {
            if !graph
                .value(operand)
                .producer()
                .is_some_and(|producer| internal.contains(&producer))
            {
                let next = boundary.len();
                slots.entry(operand).or_insert_with(|| {
                    if let Some((cast, source, shape)) =
                        cast_import(graph, instructions, &internal, captured, operand)
                    {
                        boundary.push(Some(source));
                        imports.push(cast);
                        cast_slots.push(next as i64);
                        cast_slots.extend(shape.map(i64::from));
                    } else {
                        boundary.push(Some(operand));
                    }
                    next
                });
            }
        }
    }
    if boundary.is_empty() {
        return None;
    }
    let mut program = Vec::with_capacity(members.len() * RECORD_WORDS);
    for (index, &id) in members.iter().enumerate() {
        let node = graph.node(id);
        let op = &instructions[&id];
        let mut operands = node
            .input_values()
            .skip(op.first_operand)
            .take(op.arity())
            .map(|value| slots[&value] as i64);
        program.extend([
            i64::from(op.op),
            operands.next()?,
            operands.next().unwrap_or(0),
        ]);
        program.extend(op.output.into_iter().map(i64::from));
        let mut geometry = op.geometry.map(i64::from);
        if op.op == COMPARE_SELECT_CODE {
            geometry[0] = operands.next()?;
            geometry[1] = operands.next()?;
        }
        program.extend(geometry);
        slots.insert(node.output_values().next()?, boundary.len() + index);
    }
    let mut outputs = Vec::new();
    let mut output_slots = Vec::new();
    for &id in members {
        let value = graph.node(id).output_values().next()?;
        if graph.value(value).is_graph_output()
            || graph
                .consumers(value)
                .into_iter()
                .any(|consumer| !internal.contains(&consumer))
        {
            outputs.push(value);
            output_slots.push(i64::try_from(slots[&value]).ok()?);
        }
    }
    if outputs.is_empty() {
        return None;
    }
    let root = *members.last()?;
    let mut node = Node::new(root, OP, boundary, outputs);
    node.name.clone_from(&graph.node(root).name);
    node.set_domain(DOMAIN);
    node.version = Some(1);
    node.attributes
        .insert("instructions".into(), Attribute::Ints(program));
    node.attributes
        .insert("output_slots".into(), Attribute::Ints(output_slots));
    if !cast_slots.is_empty() {
        node.attributes
            .insert("cast_imports".into(), Attribute::Ints(cast_slots));
    }
    Some((node, imports))
}

pub(super) fn compile(
    backend: &Arc<Backend>,
    graph: &Graph,
    node: &Node,
    shapes: &[Vec<usize>],
) -> Result<Box<dyn Kernel>> {
    let invalid = || {
        EpError::KernelFailed(format!(
            "ML Drift region '{}' needs well-formed static inputs, FP32 instructions and outputs",
            node.name
        ))
    };
    let data = node
        .attr("instructions")
        .and_then(Attribute::as_ints)
        .ok_or_else(invalid)?;
    let mut dimensions = shapes
        .iter()
        .map(|shape| expand_bhwc(shape).map(RegionInput::float))
        .collect::<Option<Vec<_>>>()
        .ok_or_else(invalid)?;
    if dimensions.is_empty()
        || dimensions.len() != node.inputs().len()
        || data.len() < RECORD_WORDS
        || data.len() % RECORD_WORDS != 0
    {
        return Err(invalid());
    }
    if let Some(imports) = node.attr("cast_imports") {
        let imports = imports.as_ints().ok_or_else(invalid)?;
        if !cfg!(target_endian = "little") || imports.len() % 5 != 0 {
            return Err(invalid());
        }
        for record in imports.chunks_exact(5) {
            let slot = usize::try_from(record[0]).map_err(|_| invalid())?;
            let port = dimensions.get_mut(slot).ok_or_else(invalid)?;
            let source_shape = shapes.get(slot).ok_or_else(invalid)?;
            let count =
                super::cast_elements(std::slice::from_ref(source_shape)).ok_or_else(invalid)?;
            let logical_shape = record[1..]
                .iter()
                .map(|&dim| usize::try_from(dim))
                .collect::<std::result::Result<Vec<_>, _>>()
                .map_err(|_| invalid())?;
            let logical = expand_bhwc(&logical_shape).ok_or_else(invalid)?;
            if port.storage != FP32_REGION_INPUT || logical.iter().product::<i32>() != count {
                return Err(invalid());
            }
            *port = RegionInput {
                shape: logical,
                storage: I64_CAST_REGION_INPUT,
            };
        }
    }
    if node.inputs().iter().zip(&dimensions).any(|(value, port)| {
        value
            .and_then(|id| graph.try_value(id))
            .is_none_or(|input| input.dtype() != port.dtype())
    }) {
        return Err(invalid());
    }
    let output_shapes = node
        .outputs()
        .iter()
        .map(|output| {
            let value = graph.try_value((*output)?)?;
            if value.dtype() != DataType::Float32 {
                return None;
            }
            as_static_shape(value.tensor_shape()?)
        })
        .collect::<Option<Vec<_>>>()
        .ok_or_else(invalid)?;
    let output_slots = node
        .attr("output_slots")
        .and_then(Attribute::as_ints)
        .ok_or_else(invalid)?
        .iter()
        .map(|&slot| u32::try_from(slot))
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(|_| invalid())?;
    if output_slots.is_empty() || output_slots.len() != output_shapes.len() {
        return Err(invalid());
    }
    let mut instructions = Vec::with_capacity(data.len() / RECORD_WORDS);
    for record in data.chunks_exact(RECORD_WORDS) {
        let mut dims = [0i32; 12];
        for (src, dst) in record[3..].iter().zip(&mut dims) {
            *dst = i32::try_from(*src).map_err(|_| invalid())?;
        }
        instructions.push(RegionNode {
            node: DriftNode {
                op: u32::try_from(record[0]).map_err(|_| invalid())?,
                left: u32::try_from(record[1]).map_err(|_| invalid())?,
                right: u32::try_from(record[2]).map_err(|_| invalid())?,
            },
            output: dims[..4].try_into().map_err(|_| invalid())?,
            geometry: dims[4..].try_into().map_err(|_| invalid())?,
        });
    }
    for (&slot, shape) in output_slots.iter().zip(&output_shapes) {
        let index = (slot as usize)
            .checked_sub(shapes.len())
            .ok_or_else(invalid)?;
        let expected = expand_bhwc(shape).ok_or_else(invalid)?;
        if instructions.get(index).map(|node| node.output) != Some(expected) {
            return Err(invalid());
        }
    }
    Ok(Box::new(RegionKernel {
        backend: Arc::clone(backend),
        dimensions,
        instructions,
        output_shapes,
        output_slots,
        input_shapes: shapes.to_vec(),
        constants: vec![false; shapes.len()],
        compiled: Mutex::new(None),
    }))
}

struct RegionKernel {
    backend: Arc<Backend>,
    dimensions: Vec<RegionInput>,
    instructions: Vec<RegionNode>,
    output_shapes: Vec<Vec<usize>>,
    output_slots: Vec<u32>,
    input_shapes: Vec<Vec<usize>>,
    constants: Vec<bool>,
    compiled: Mutex<Option<DeviceGraph>>,
}

impl Kernel for RegionKernel {
    fn set_constant_inputs(&mut self, constants: &[bool]) {
        if constants.len() == self.constants.len() {
            self.constants.copy_from_slice(constants);
            for (constant, port) in self.constants.iter_mut().zip(&self.dimensions) {
                *constant &= port.storage == FP32_REGION_INPUT;
            }
            // The native graph carries at least one runtime argument.
            if self.constants.iter().all(|&constant| constant) {
                self.constants[0] = false;
            }
        }
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        if inputs.len() != self.input_shapes.len()
            || inputs
                .iter()
                .zip(self.input_shapes.iter().zip(&self.dimensions))
                .any(|(input, (shape, port))| {
                    input.dtype != port.dtype()
                        || input.shape != shape
                        || !input.device.device_type.is_host_accessible()
                        || !input.is_contiguous()
                        || input.is_absent()
                })
            || outputs.len() != self.output_shapes.len()
            || outputs
                .iter()
                .zip(&self.output_shapes)
                .any(|(output, shape)| {
                    output.dtype != DataType::Float32
                        || output.shape != shape
                        || !output.device.device_type.is_host_accessible()
                        || !output.is_contiguous()
                        || output.is_absent()
                })
        {
            return Err(EpError::KernelFailed(format!(
                "ML Drift region requires compatible dense host inputs {:?} and FP32 outputs {:?}",
                self.input_shapes, self.output_shapes
            )));
        }
        let destinations = outputs
            .iter_mut()
            .map(|output| {
                let pointer = output.data_ptr_mut::<f32>();
                if pointer.is_null() || !pointer.is_aligned() {
                    return Err(EpError::KernelFailed(
                        "ML Drift region output is null or unaligned".into(),
                    ));
                }
                Ok(pointer.cast::<c_void>())
            })
            .collect::<Result<Vec<_>>>()?;
        let mut sources = Vec::with_capacity(inputs.len());
        let mut constant_data = Vec::with_capacity(inputs.len());
        for (input, &constant) in inputs.iter().zip(&self.constants) {
            input.validate()?;
            let source = input.data_ptr::<f32>();
            if source.is_null()
                || !source.is_aligned()
                || (input.dtype == DataType::Int64 && !source.cast::<i64>().is_aligned())
            {
                return Err(EpError::KernelFailed(
                    "ML Drift region input is null or unaligned".into(),
                ));
            }
            constant_data.push(if constant { source } else { std::ptr::null() });
            if !constant {
                sources.push(source.cast::<c_void>());
            }
        }
        let mut guard = self
            .compiled
            .lock()
            .map_err(|_| EpError::KernelFailed("ML Drift region cache lock was poisoned".into()))?;
        let graph = match guard.as_ref() {
            Some(graph) => graph,
            None => {
                // SAFETY: the validated constants remain live during compilation.
                let handle = unsafe {
                    plan::compile(
                        &self.backend,
                        &self.dimensions,
                        &constant_data,
                        &self.instructions,
                        &self.output_slots,
                        "compile region",
                    )
                }?;
                COMPILED_REGIONS.fetch_add(1, Ordering::Relaxed);
                COMPILED_OPERATIONS.fetch_add(self.instructions.len(), Ordering::Relaxed);
                record_resident_initializers(
                    self.constants.iter().filter(|&&constant| constant).count(),
                );
                guard.insert(DeviceGraph {
                    handle,
                    backend: Arc::clone(&self.backend),
                })
            }
        };
        let mut error = [0; 1024];
        // SAFETY: all live pointers span the validated shapes and the call is synchronous.
        let status = unsafe { graph.handle.run(&sources, &destinations, &mut error) };
        if status != 0 {
            return Err(diagnostic("execute region", &error));
        }
        Ok(())
    }
}

pub(super) enum GatedOperation {
    Add {
        matrix: [i32; 4],
        gate: [i32; 4],
    },
    Rms {
        matrix: [i32; 4],
        scale: [i32; 4],
        epsilon: f32,
        sigmoid_only: bool,
    },
}

impl GatedOperation {
    pub(super) fn parse(node: &Node, opset: u64, shapes: &[Vec<usize>]) -> Option<Self> {
        if node.domain() != "com.microsoft"
            || opset != 1
            || !matches!(node.inputs(), [Some(_), Some(_), Some(_)])
            || !matches!(node.outputs(), [Some(_)])
        {
            return None;
        }
        let [x, value, gate] = shapes else {
            return None;
        };
        let (&last, leading) = x.split_last()?;
        if last == 0 {
            return None;
        }
        let outer = onnx_runtime_ir::gemm::checked_elements(leading)?;
        match node.op_type.as_str() {
            "GatedAdd" if node.attributes.is_empty() && x == value => {
                let mut gate_shape = x.clone();
                *gate_shape.last_mut()? = 1;
                if gate != &gate_shape {
                    return None;
                }
                Some(Self::Add {
                    matrix: bhwc(&[outer, last])?,
                    gate: bhwc(&[outer, 1])?,
                })
            }
            "GatedRMSNorm" if x == gate => {
                let &[channels] = value.as_slice() else {
                    return None;
                };
                if channels == 0 || !last.is_multiple_of(channels) {
                    return None;
                }
                let mut epsilon = 1e-5;
                let mut sigmoid_only = false;
                for (name, attr) in &node.attributes {
                    match name.as_str() {
                        "epsilon" => epsilon = attr.as_float()?,
                        "activation" => match attr.as_str()? {
                            "silu" | "swish" => {}
                            "sigmoid" => sigmoid_only = true,
                            _ => return None,
                        },
                        _ => return None,
                    }
                }
                if !epsilon.is_finite() || epsilon < 0.0 {
                    return None;
                }
                Some(Self::Rms {
                    matrix: bhwc(&[outer.checked_mul(last / channels)?, channels])?,
                    scale: bhwc(&[channels])?,
                    epsilon,
                    sigmoid_only,
                })
            }
            _ => None,
        }
    }

    pub(super) fn compile(
        self,
        backend: &Arc<Backend>,
        shapes: &[Vec<usize>],
    ) -> Result<Box<dyn Kernel>> {
        let (program, result) = match self {
            Self::Add { matrix, gate } => {
                let mut program = RegionProgram::new(vec![matrix, matrix, gate]);
                let update = program.pointwise(1, 1, 2, matrix);
                let sum = program.pointwise(0, 0, update, matrix);
                (program, sum)
            }
            Self::Rms {
                matrix,
                scale,
                epsilon,
                sigmoid_only,
            } => {
                let mut program = RegionProgram::new(vec![matrix, scale, matrix]);
                let epsilon = program.constant(epsilon);
                let one = program.constant(1.0);
                let (normalized, _, _) = program.normalize_rows(0, matrix, epsilon, one, true);
                let scaled = program.pointwise(1, normalized, 1, matrix);
                let sigmoid = program.pointwise(7, 2, 0, matrix);
                let gate = if sigmoid_only {
                    sigmoid
                } else {
                    program.pointwise(1, 2, sigmoid, matrix)
                };
                let result = program.pointwise(1, scaled, gate, matrix);
                (program, result)
            }
        };
        program.compile(
            backend,
            shapes,
            shapes[0].clone(),
            result,
            "compile gated FP32 operation",
        )
    }
}

pub(super) struct LinearAttentionGate {
    activation: [i32; 4],
    param: [i32; 4],
    with_beta: bool,
    output_slots: usize,
}

impl LinearAttentionGate {
    pub(super) fn parse(node: &Node, opset: u64, shapes: &[Vec<usize>]) -> Option<Self> {
        if node.domain() != "com.microsoft"
            || node.op_type != "LinearAttentionGate"
            || opset != 1
            || !node.attributes.is_empty()
            || !matches!(node.inputs(), [Some(_), Some(_), Some(_), ..] if node.inputs().len() <= 4)
            || !matches!(node.outputs(), [Some(_)] | [Some(_), _])
            || shapes.len() != node.inputs().len()
        {
            return None;
        }
        let [_, _, heads] = shapes[0].as_slice() else {
            return None;
        };
        if shapes[1] != [*heads] || shapes[2] != [*heads] {
            return None;
        }
        let with_beta = node.outputs().get(1).is_some_and(Option::is_some);
        let has_b = node.inputs().get(3).is_some_and(Option::is_some);
        if (with_beta && !has_b) || (has_b && shapes[3] != shapes[0]) {
            return None;
        }
        Some(Self {
            activation: bhwc(&shapes[0])?,
            param: bhwc(&shapes[1])?,
            with_beta,
            output_slots: node.outputs().len(),
        })
    }

    pub(super) fn compile(
        self,
        backend: &Arc<Backend>,
        shapes: &[Vec<usize>],
    ) -> Result<Box<dyn Kernel>> {
        let mut inputs = vec![self.activation, self.param, self.param];
        if self.with_beta {
            inputs.push(self.activation);
        }
        let mut program = RegionProgram::new(inputs);
        let shifted = program.pointwise(0, 0, 1, self.activation);
        let positive = program.pointwise(51, shifted, 0, self.activation);
        let decay = program.pointwise(1, positive, 2, self.activation);
        let mut results = vec![decay];
        let mut output_shapes = vec![Some(shapes[0].clone())];
        if self.with_beta {
            results.push(program.pointwise(7, 3, 0, self.activation));
            output_shapes.push(Some(shapes[0].clone()));
        }
        output_shapes.resize(self.output_slots, None);
        let handle = program.compile_handle(backend, &results, "compile LinearAttentionGate")?;
        Ok(Box::new(LinearAttentionGateKernel {
            bound_inputs: shapes.len(),
            inner: super::DriftKernel {
                handle,
                output_shapes,
                input_shapes: shapes[..if self.with_beta { 4 } else { 3 }].to_vec(),
            },
        }))
    }
}

struct LinearAttentionGateKernel {
    bound_inputs: usize,
    inner: super::DriftKernel,
}

impl Kernel for LinearAttentionGateKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        if inputs.len() != self.bound_inputs {
            return Err(EpError::KernelFailed(format!(
                "ML Drift LinearAttentionGate expected {} input slots, got {}",
                self.bound_inputs,
                inputs.len()
            )));
        }
        self.inner
            .execute(&inputs[..self.inner.input_shapes.len()], outputs)
    }
}

struct RegionProgram {
    inputs: Vec<[i32; 4]>,
    constants: Vec<Option<f32>>,
    nodes: Vec<RegionNode>,
}

impl RegionProgram {
    fn new(inputs: Vec<[i32; 4]>) -> Self {
        let constants = vec![None; inputs.len()];
        Self {
            inputs,
            constants,
            nodes: Vec::new(),
        }
    }

    fn constant(&mut self, value: f32) -> u32 {
        let id = self.inputs.len() as u32;
        self.inputs.push([1; 4]);
        self.constants.push(Some(value));
        id
    }

    fn emit(
        &mut self,
        op: u32,
        left: u32,
        right: u32,
        output: [i32; 4],
        geometry: [i32; 8],
    ) -> u32 {
        let id = (self.inputs.len() + self.nodes.len()) as u32;
        self.nodes.push(RegionNode {
            node: DriftNode { op, left, right },
            output,
            geometry,
        });
        id
    }

    fn pointwise(&mut self, op: u32, left: u32, right: u32, output: [i32; 4]) -> u32 {
        self.emit(op, left, right, output, [0; 8])
    }

    fn normalize_rows(
        &mut self,
        x: u32,
        matrix: [i32; 4],
        epsilon: u32,
        one: u32,
        rms: bool,
    ) -> (u32, Option<u32>, u32) {
        let reduced = [matrix[0], matrix[1], matrix[2], 1];
        let mean = (!rms).then(|| self.pointwise(MEAN, x, 0, reduced));
        let centered = mean.map_or(x, |mean| self.pointwise(SUB_CODE, x, mean, matrix));
        let squared = self.pointwise(1, centered, centered, matrix);
        let variance = self.pointwise(MEAN, squared, 0, reduced);
        let stable = self.pointwise(0, variance, epsilon, reduced);
        let stdev = self.pointwise(8, stable, 0, reduced);
        let inverse = self.pointwise(2, one, stdev, reduced);
        let normalized = self.pointwise(1, centered, inverse, matrix);
        (normalized, mean, inverse)
    }

    fn compile(
        &self,
        backend: &Arc<Backend>,
        shapes: &[Vec<usize>],
        output: Vec<usize>,
        result: u32,
        action: &str,
    ) -> Result<Box<dyn Kernel>> {
        let handle = self.compile_handle(backend, &[result], action)?;
        Ok(Box::new(super::DriftKernel {
            handle,
            output_shapes: vec![Some(output)],
            input_shapes: shapes.to_vec(),
        }))
    }

    /// Defer compilation until first execution so constant weight/bias inputs
    /// reported via `set_constant_inputs` stay resident in GPU memory.
    fn compile_resident(
        self,
        backend: &Arc<Backend>,
        shapes: &[Vec<usize>],
        output: Vec<usize>,
        result: u32,
    ) -> Box<dyn Kernel> {
        debug_assert!(self.constants.iter().all(Option::is_none));
        let dimensions = self.inputs.into_iter().map(RegionInput::float).collect();
        Box::new(RegionKernel {
            backend: Arc::clone(backend),
            dimensions,
            instructions: self.nodes,
            output_shapes: vec![output],
            output_slots: vec![result],
            input_shapes: shapes.to_vec(),
            constants: vec![false; shapes.len()],
            compiled: Mutex::new(None),
        })
    }

    fn compile_handle(
        &self,
        backend: &Arc<Backend>,
        results: &[u32],
        action: &str,
    ) -> Result<crate::drift::HostExecutable> {
        let constants: Vec<_> = self
            .constants
            .iter()
            .map(|value| value.as_ref().map_or(std::ptr::null(), std::ptr::from_ref))
            .collect();
        let inputs: Vec<_> = self
            .inputs
            .iter()
            .copied()
            .map(RegionInput::float)
            .collect();
        // SAFETY: owned scalar constants stay live until compilation returns.
        unsafe { plan::compile(backend, &inputs, &constants, &self.nodes, results, action) }
    }
}

pub(super) struct Gemm {
    inputs: Vec<[i32; 4]>,
    output: Vec<usize>,
    matrix: onnx_runtime_ir::gemm::GemmGeometry,
    transpose_b: bool,
    alpha: f32,
    beta: f32,
}

impl Gemm {
    pub(super) fn new(node: &Node, opset: u64, shapes: &[Vec<usize>]) -> Option<Self> {
        use onnx_runtime_ir::gemm::{GemmGeometry, ND_GEMM_OPSET, validate_bias};

        if node.op_type != "Gemm"
            || !node.is_default_domain()
            || opset < 7
            || node.outputs().len() != 1
            || !matches!(
                node.inputs(),
                [Some(_), Some(_)] | [Some(_), Some(_), Some(_)]
            )
        {
            return None;
        }
        let [a, b, bias @ ..] = shapes else {
            return None;
        };
        if bias.len() > 1 || shapes.len() != node.inputs().len() {
            return None;
        }
        let mut trans_a = false;
        let mut trans_b = false;
        let mut alpha = 1.0;
        let mut beta = 1.0;
        let flag = |attribute: &Attribute| match attribute.as_int()? {
            0 => Some(false),
            1 => Some(true),
            _ => None,
        };
        for (name, value) in &node.attributes {
            match name.as_str() {
                "transA" => trans_a = flag(value)?,
                "transB" => trans_b = flag(value)?,
                "alpha" => alpha = value.as_float()?,
                "beta" => beta = value.as_float()?,
                _ => return None,
            }
        }
        let matrix = GemmGeometry::new(a, b, trans_a, trans_b, opset >= ND_GEMM_OPSET).ok()?;
        let output: Vec<_> = matrix.axes.output_dims(a, b).copied().collect();
        bhwc(&output)?;
        if let [bias] = bias {
            validate_bias(bias, &output).ok()?;
        }
        Some(Self {
            inputs: shapes
                .iter()
                .map(|shape| bhwc(shape))
                .collect::<Option<_>>()?,
            output,
            matrix,
            transpose_b: trans_b,
            alpha,
            beta,
        })
    }

    pub(super) fn compile(
        self,
        backend: &Arc<Backend>,
        shapes: &[Vec<usize>],
    ) -> Result<Box<dyn Kernel>> {
        let mut program = RegionProgram::new(self.inputs);
        let alpha = (self.alpha != 1.0).then(|| program.constant(self.alpha));
        let beta = (shapes.len() == 3 && self.beta != 0.0 && self.beta != 1.0)
            .then(|| program.constant(self.beta));
        let mut transpose = |index: u32| {
            let mut shape = program.inputs[index as usize];
            shape.swap(2, 3);
            program.emit(TRANSPOSE, index, 0, shape, [0, 1, 3, 2, 0, 0, 0, 0])
        };
        let a = if self.matrix.axes.trans_a {
            transpose(0)
        } else {
            0
        };
        let b = if self.transpose_b { transpose(1) } else { 1 };
        let out = bhwc(&self.output).ok_or_else(|| {
            EpError::KernelFailed("ML Drift Gemm output dimensions exceed backend capacity".into())
        })?;
        let mut result = program.emit(
            MATMUL,
            a,
            b,
            out,
            [
                self.matrix.batch as i32,
                1,
                self.matrix.m as i32,
                self.matrix.k as i32,
                self.matrix.n as i32,
                0,
                0,
                0,
            ],
        );
        if let Some(alpha) = alpha {
            result = program.pointwise(1, result, alpha, out);
        }
        if shapes.len() == 3 && self.beta != 0.0 {
            let bias = if let Some(beta) = beta {
                program.pointwise(1, 2, beta, program.inputs[2])
            } else {
                2
            };
            result = program.pointwise(0, result, bias, out);
        }
        program.compile(backend, shapes, self.output, result, "compile Gemm")
    }
}

pub(super) struct Variadic {
    inputs: Vec<[i32; 4]>,
    output: Vec<usize>,
    operation: u32,
    mean: bool,
}

impl Variadic {
    pub(super) fn new(node: &Node, opset: u64, shapes: &[Vec<usize>]) -> Option<Self> {
        if !node.is_default_domain()
            || opset < 8
            || !node.attributes.is_empty()
            || node.outputs().len() != 1
            || shapes.is_empty()
            || shapes.len() != node.inputs().len()
            || node.inputs().iter().any(Option::is_none)
        {
            return None;
        }
        let operation = match node.op_type.as_str() {
            "Sum" | "Mean" => 0,
            "Max" => 40,
            "Min" => 41,
            _ => return None,
        };
        let output = shapes.iter().try_fold(Vec::new(), |out, shape| {
            onnx_runtime_ir::broadcast_shapes(&out, shape).ok()
        })?;
        bhwc(&output)?;
        Some(Self {
            inputs: shapes
                .iter()
                .map(|shape| bhwc(shape))
                .collect::<Option<_>>()?,
            output,
            operation,
            mean: node.op_type == "Mean",
        })
    }

    pub(super) fn compile(
        self,
        backend: &Arc<Backend>,
        shapes: &[Vec<usize>],
    ) -> Result<Box<dyn Kernel>> {
        let mut program = RegionProgram::new(self.inputs);
        let denominator =
            (self.mean && shapes.len() > 1).then(|| program.constant(shapes.len() as f32));
        let output = bhwc(&self.output).ok_or_else(|| {
            EpError::KernelFailed(
                "ML Drift variadic output dimensions exceed backend capacity".into(),
            )
        })?;
        let mut result = 0;
        // Each instruction describes the intermediate pair's broadcast, which
        // may be smaller than the final variadic result.
        let mut partial = program.inputs[0];
        for input in 1..shapes.len() {
            partial = super::lowering_binary::broadcast_output(partial, program.inputs[input])
                .map_err(|axis| {
                    EpError::KernelFailed(format!(
                        "ML Drift variadic input {input} cannot broadcast at BHWC axis {axis}; use compatible dimensions"
                    ))
                })?;
            result = program.pointwise(self.operation, result, input as u32, partial);
        }
        if let Some(denominator) = denominator {
            result = program.pointwise(2, result, denominator, output);
        } else if shapes.len() == 1 {
            result = program.pointwise(RESHAPE, 0, 0, output);
        }
        program.compile(
            backend,
            shapes,
            self.output,
            result,
            "compile variadic operation",
        )
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum NormKind {
    Layer,
    Rms,
    Instance,
    Group,
    Batch,
}

pub(super) struct Normalization {
    kind: NormKind,
    inputs: Vec<[i32; 4]>,
    output: Vec<usize>,
    matrix: [i32; 4],
    channel_shape: [i32; 4],
    grouped_affine: Option<[i32; 4]>,
    stats_shape: Option<Vec<usize>>,
    output_count: usize,
    epsilon: f32,
}

impl Normalization {
    pub(super) fn new(node: &Node, opset: u64, shapes: &[Vec<usize>]) -> Option<Self> {
        let simplified = node.op_type == "SimplifiedLayerNormalization";
        let kind = match node.op_type.as_str() {
            "LayerNormalization" if opset >= 17 => NormKind::Layer,
            "RMSNormalization" if opset >= 23 => NormKind::Rms,
            "SimplifiedLayerNormalization" if opset >= 1 => NormKind::Rms,
            "InstanceNormalization" if opset >= 6 => NormKind::Instance,
            "GroupNormalization" if opset >= 18 => NormKind::Group,
            "BatchNormalization" if opset >= 7 => NormKind::Batch,
            _ => return None,
        };
        let domain_ok =
            node.is_default_domain() || (simplified && node.domain() == "com.microsoft");
        let output_ok = matches!(node.outputs(), [Some(_)])
            || (simplified && matches!(node.outputs(), [Some(_), _]));
        if !domain_ok
            || !output_ok
            || shapes.len() != node.inputs().len()
            || node.inputs().iter().any(Option::is_none)
        {
            return None;
        }
        if !match kind {
            NormKind::Layer => matches!(shapes.len(), 2 | 3),
            NormKind::Rms => shapes.len() == 2,
            NormKind::Instance | NormKind::Group => shapes.len() == 3,
            NormKind::Batch => shapes.len() == 5,
        } {
            return None;
        }
        let [input, params @ ..] = shapes else {
            return None;
        };
        let mut axis = -1;
        let mut epsilon = 1e-5;
        let mut groups = None;
        for (name, value) in &node.attributes {
            match name.as_str() {
                "axis" if matches!(kind, NormKind::Layer | NormKind::Rms) => {
                    axis = value.as_int()?
                }
                "epsilon" => epsilon = value.as_float()?,
                "num_groups" if kind == NormKind::Group => {
                    groups = usize::try_from(value.as_int()?)
                        .ok()
                        .filter(|&groups| groups != 0);
                }
                "stash_type"
                    if kind == NormKind::Group && opset >= 21 && value.as_int() == Some(1) => {}

                "stash_type"
                    if matches!(kind, NormKind::Layer | NormKind::Rms)
                        && value.as_int() == Some(1) => {}
                "training_mode" if kind == NormKind::Batch && value.as_int() == Some(0) => {}
                "momentum" if kind == NormKind::Batch => {
                    value.as_float()?;
                }
                _ => return None,
            }
        }
        if !epsilon.is_finite() || epsilon < 0.0 {
            return None;
        }
        let inputs = shapes
            .iter()
            .map(|shape| bhwc(shape))
            .collect::<Option<Vec<_>>>()?;
        use onnx_runtime_ir::gemm::{checked_elements, validate_bias};
        let mut channel_shape = [1; 4];
        let mut grouped_affine = None;
        let mut stats_shape = None;
        let matrix = if kind == NormKind::Group {
            let [batch, channels, spatial @ ..] = input.as_slice() else {
                return None;
            };
            let groups = groups?;
            if spatial.is_empty() || !channels.is_multiple_of(groups) {
                return None;
            }
            let affine_extent = if opset < 21 { groups } else { *channels };
            if params.iter().any(|shape| shape != &[affine_extent]) {
                return None;
            }
            let width = (channels / groups).checked_mul(checked_elements(spatial)?)?;
            if opset < 21 {
                grouped_affine = Some(bhwc(&[*batch, groups, width])?);
                channel_shape = bhwc(&[groups, 1])?;
            } else {
                channel_shape[5 - input.len()] = i32::try_from(*channels).ok()?;
            }
            bhwc(&[batch.checked_mul(groups)?, width])?
        } else if matches!(kind, NormKind::Batch | NormKind::Instance) {
            let [_, channels, spatial @ ..] = input.as_slice() else {
                return None;
            };
            if params.iter().any(|shape| shape != &[*channels])
                || (kind == NormKind::Instance && spatial.is_empty())
            {
                return None;
            }
            channel_shape[5 - input.len()] = i32::try_from(*channels).ok()?;
            bhwc(&[checked_elements(&input[..2])?, checked_elements(spatial)?])?
        } else {
            let axis = onnx_runtime_ir::squeeze::normalize_axes(&[axis], input.len()).ok()?[0];
            let (outer, inner) = input.split_at(axis);
            if simplified && node.outputs().get(1).is_some_and(Option::is_some) {
                let mut reduced = input.clone();
                reduced[axis..].fill(1);
                stats_shape = Some(reduced);
            }
            for param in params {
                validate_bias(param, input).ok()?;
            }
            bhwc(&[checked_elements(outer)?, checked_elements(inner)?])?
        };
        Some(Self {
            kind,
            epsilon,
            matrix,
            channel_shape,
            grouped_affine,
            stats_shape,
            output_count: node.outputs().len(),
            inputs,
            output: input.clone(),
        })
    }

    pub(super) fn compile(
        self,
        backend: &Arc<Backend>,
        shapes: &[Vec<usize>],
    ) -> Result<Box<dyn Kernel>> {
        let out = self.inputs[0];
        let affine_shape = self.grouped_affine.unwrap_or(out);
        let mut program = RegionProgram::new(self.inputs);
        let epsilon = program.constant(self.epsilon);
        let mut stats = None;
        let normalized = if self.kind == NormKind::Batch {
            let mean = program.pointwise(RESHAPE, 3, 0, self.channel_shape);
            let variance = program.pointwise(RESHAPE, 4, 0, self.channel_shape);
            let centered = program.pointwise(SUB_CODE, 0, mean, out);
            let stable = program.pointwise(0, variance, epsilon, self.channel_shape);
            let stdev = program.pointwise(8, stable, 0, self.channel_shape);
            program.pointwise(2, centered, stdev, out)
        } else {
            let numerator = program.constant(1.0);
            let x = program.pointwise(RESHAPE, 0, 0, self.matrix);
            let (normalized, _, reciprocal) = program.normalize_rows(
                x,
                self.matrix,
                epsilon,
                numerator,
                self.kind == NormKind::Rms,
            );
            if let Some(shape) = &self.stats_shape {
                let stats_dims = bhwc(shape).ok_or_else(|| {
                    EpError::KernelFailed(
                        "ML Drift normalization statistic shape exceeds backend capacity".into(),
                    )
                })?;
                stats = Some(program.pointwise(RESHAPE, reciprocal, 0, stats_dims));
            }
            program.pointwise(RESHAPE, normalized, 0, affine_shape)
        };
        let channel_params = matches!(
            self.kind,
            NormKind::Batch | NormKind::Instance | NormKind::Group
        );
        let scale = if channel_params {
            program.pointwise(RESHAPE, 1, 0, self.channel_shape)
        } else {
            1
        };
        let scaled = program.pointwise(1, normalized, scale, affine_shape);
        let result = if shapes.len() >= 3 {
            let bias = if channel_params {
                program.pointwise(RESHAPE, 2, 0, self.channel_shape)
            } else {
                2
            };
            program.pointwise(0, scaled, bias, affine_shape)
        } else {
            scaled
        };
        let result = if affine_shape != out {
            program.pointwise(RESHAPE, result, 0, out)
        } else {
            result
        };
        if self.output_count == 1 {
            return program.compile(
                backend,
                shapes,
                self.output,
                result,
                "compile normalization",
            );
        }
        let results: Vec<_> = std::iter::once(result).chain(stats).collect();
        let handle = program.compile_handle(backend, &results, "compile normalization")?;
        Ok(Box::new(super::DriftKernel {
            handle,
            output_shapes: vec![Some(self.output), self.stats_shape],
            input_shapes: shapes.to_vec(),
        }))
    }
}

pub(super) struct SkipNormalization {
    rms: bool,
    epsilon: f32,
    slots: Vec<usize>,
    slot_count: usize,
    shapes: Vec<Vec<usize>>,
    inputs: Vec<[i32; 4]>,
    output_shapes: Vec<Option<Vec<usize>>>,
    matrix: [i32; 4],
    reduced: [i32; 4],
}

impl SkipNormalization {
    pub(super) fn parse(node: &Node, opset: u64, shapes: &[Vec<usize>]) -> Option<Self> {
        let rms = match node.op_type.as_str() {
            "SkipLayerNormalization" => false,
            "SkipSimplifiedLayerNormalization" => true,
            _ => return None,
        };
        if node.domain() != "com.microsoft"
            || opset != 1
            || !(3..=if rms { 4 } else { 5 }).contains(&node.inputs().len())
            || node.inputs()[..3].iter().any(Option::is_none)
            || !(1..=4).contains(&node.outputs().len())
            || node.outputs()[0].is_none()
            || node.attributes.keys().any(|key| key != "epsilon")
        {
            return None;
        }
        let epsilon = match node.attr("epsilon") {
            Some(value) => value.as_float()?,
            None if rms => 1e-5,
            None => 1e-12,
        };
        if !epsilon.is_finite() || epsilon < 0.0 {
            return None;
        }
        let slots: Vec<_> = node
            .inputs()
            .iter()
            .enumerate()
            .filter_map(|(slot, value)| value.is_some().then_some(slot))
            .collect();
        let shapes = if shapes.len() == node.inputs().len() {
            slots
                .iter()
                .map(|&slot| shapes[slot].clone())
                .collect::<Vec<_>>()
        } else if shapes.len() == slots.len() {
            shapes.to_vec()
        } else {
            return None;
        };
        let [activation, skip, params @ ..] = shapes.as_slice() else {
            return None;
        };
        let (&width, outer) = activation.split_last()?;
        if (rms && onnx_runtime_ir::broadcast_shapes(activation, skip).ok()? != *activation)
            || (!rms && skip != activation)
            || params
                .iter()
                .any(|shape| onnx_runtime_ir::checked_numel(shape) != Some(width))
            || (rms && params.iter().any(|shape| shape.as_slice() != [width]))
        {
            return None;
        }
        let matrix = bhwc(&[onnx_runtime_ir::checked_numel(outer)?, width])?;
        let mut stats_shape = outer.to_vec();
        stats_shape.push(1);
        let reduced = bhwc(&stats_shape)?;
        let mut inputs = shapes
            .iter()
            .map(|shape| bhwc(shape))
            .collect::<Option<Vec<_>>>()?;
        // The skip-layer schema treats affine inputs as dense hidden vectors.
        for input in &mut inputs[2..] {
            *input = bhwc(&[width])?;
        }
        let output_shapes = node
            .outputs()
            .iter()
            .enumerate()
            .map(|(slot, value)| {
                value.map(|_| {
                    if matches!(slot, 0 | 3) {
                        activation.clone()
                    } else {
                        stats_shape.clone()
                    }
                })
            })
            .collect();
        Some(Self {
            rms,
            epsilon,
            slots,
            slot_count: node.inputs().len(),
            shapes,
            inputs,
            output_shapes,
            matrix,
            reduced,
        })
    }

    pub(super) fn supports(&self, dtypes: &[DataType]) -> bool {
        if dtypes.len() == self.slot_count {
            self.slots
                .iter()
                .all(|&slot| dtypes[slot] == DataType::Float32)
        } else {
            dtypes.len() == self.slots.len()
                && dtypes.iter().all(|&dtype| dtype == DataType::Float32)
        }
    }

    pub(super) fn compile(self, backend: &Arc<Backend>) -> Result<Box<dyn Kernel>> {
        let out = self.inputs[0];
        let mut program = RegionProgram::new(self.inputs);
        let epsilon = program.constant(self.epsilon);
        let one = program.constant(1.0);
        let zero = program.constant(0.0);
        let position = |slot| {
            self.slots
                .iter()
                .position(|&input| input == slot)
                .map(|i| i as u32)
        };
        let residual = program.pointwise(0, 0, 1, out);
        let bias = position(if self.rms { 3 } else { 4 });
        let residual = if !self.rms || bias.is_some() {
            program.pointwise(0, residual, bias.unwrap_or(zero), out)
        } else {
            residual
        };
        let data = program.pointwise(RESHAPE, residual, 0, self.matrix);
        let (normalized, mean, inverse) =
            program.normalize_rows(data, self.matrix, epsilon, one, self.rms);
        let normalized = program.pointwise(RESHAPE, normalized, 0, out);
        let scaled = program.pointwise(1, normalized, 2, out);
        let result = if let Some(beta) = (!self.rms).then(|| position(3)).flatten() {
            program.pointwise(0, scaled, beta, out)
        } else {
            scaled
        };
        let results = self
            .output_shapes
            .iter()
            .enumerate()
            .filter_map(|(slot, shape)| {
                shape.as_ref().map(|_| match slot {
                    0 => result,
                    1 => match mean {
                        Some(mean) => program.pointwise(RESHAPE, mean, 0, self.reduced),
                        None => program.pointwise(EXPAND, zero, 0, self.reduced),
                    },
                    2 => program.pointwise(RESHAPE, inverse, 0, self.reduced),
                    _ => residual,
                })
            })
            .collect::<Vec<_>>();
        let handle = program.compile_handle(backend, &results, "compile skip normalization")?;
        Ok(Box::new(SkipNormalizationKernel {
            slots: self.slots,
            slot_count: self.slot_count,
            inner: super::DriftKernel {
                handle,
                output_shapes: self.output_shapes,
                input_shapes: self.shapes,
            },
        }))
    }
}

struct SkipNormalizationKernel {
    slots: Vec<usize>,
    slot_count: usize,
    inner: super::DriftKernel,
}

impl Kernel for SkipNormalizationKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        if inputs.len() == self.slots.len() {
            return self.inner.execute(inputs, outputs);
        }
        if inputs.len() != self.slot_count
            || inputs
                .iter()
                .enumerate()
                .any(|(slot, input)| !self.slots.contains(&slot) && !input.is_absent())
        {
            return Err(EpError::KernelFailed(
                "ML Drift skip normalization input slots differ from the compiled signature".into(),
            ));
        }
        let present: Vec<_> = self.slots.iter().map(|&slot| inputs[slot]).collect();
        self.inner.execute(&present, outputs)
    }
}

#[derive(Clone, Copy)]
enum ClipBound {
    Input(u32),
    Constant(f32),
}

pub(super) struct Clip {
    bounds: [Option<ClipBound>; 2],
    inputs: Vec<[i32; 4]>,
    slots: Vec<usize>,
    shapes: Vec<Vec<usize>>,
}

impl Clip {
    fn signature(node: &Node, opset: u64) -> Option<([Option<ClipBound>; 2], Vec<usize>)> {
        if node.op_type != "Clip"
            || !node.is_default_domain()
            || opset < 6
            || node.outputs().len() != 1
            || !node.inputs().first().is_some_and(Option::is_some)
        {
            return None;
        }
        let mut bounds = [None, None];
        let slots: Vec<_> = node
            .inputs()
            .iter()
            .enumerate()
            .filter_map(|(index, input)| input.is_some().then_some(index))
            .collect();
        if opset < 11 {
            if node.inputs().len() != 1 {
                return None;
            }
            for (name, value) in &node.attributes {
                let index = match name.as_str() {
                    "min" => 0,
                    "max" => 1,
                    _ => return None,
                };
                bounds[index] = Some(ClipBound::Constant(value.as_float()?));
            }
        } else {
            if node.inputs().len() > 3 || !node.attributes.is_empty() {
                return None;
            }
            for (runtime, &slot) in slots.iter().enumerate().skip(1) {
                bounds[slot - 1] = Some(ClipBound::Input(runtime as u32));
            }
        }
        Some((bounds, slots))
    }

    pub(super) fn supports(
        node: &Node,
        opset: u64,
        shapes: &[onnx_runtime_ir::Shape],
        types: &[DataType],
    ) -> bool {
        let Some((_, slots)) = Self::signature(node, opset) else {
            return false;
        };
        shapes.first().is_some_and(|data| data.len() <= 4)
            && slots.iter().enumerate().all(|(position, &slot)| {
                let shape = if shapes.len() == node.inputs().len() {
                    shapes.get(slot)
                } else {
                    shapes.get(position)
                };
                let dtype = if types.len() == node.inputs().len() {
                    types.get(slot)
                } else {
                    types.get(position)
                };
                dtype == Some(&DataType::Float32)
                    && shape.is_some_and(|shape| slot == 0 || shape.is_empty())
            })
    }

    pub(super) fn new(node: &Node, opset: u64, shapes: &[Vec<usize>]) -> Option<Self> {
        let (bounds, slots) = Self::signature(node, opset)?;
        let selected: Vec<_> = if shapes.len() == node.inputs().len() {
            slots.iter().map(|&index| shapes[index].clone()).collect()
        } else if shapes.len() == slots.len() {
            shapes.to_vec()
        } else {
            return None;
        };
        if selected[1..].iter().any(|shape| !shape.is_empty()) {
            return None;
        }
        Some(Self {
            bounds,
            slots,
            inputs: selected
                .iter()
                .map(|shape| {
                    bhwc(
                        &shape
                            .iter()
                            .map(|&extent| extent.max(1))
                            .collect::<Vec<_>>(),
                    )
                })
                .collect::<Option<_>>()?,
            shapes: selected,
        })
    }

    pub(crate) fn new_graph(node: &Node, opset: u64, shapes: &[Vec<usize>]) -> Option<Self> {
        let (bounds, slots) = Self::signature(node, opset)?;
        if shapes.len() != slots.len() || shapes[1..].iter().any(|shape| !shape.is_empty()) {
            return None;
        }
        Some(Self {
            bounds,
            slots,
            inputs: Vec::new(),
            shapes: shapes.to_vec(),
        })
    }

    pub(crate) fn emit_graph(
        &self,
        builder: &mut crate::drift::builder::Builder,
        inputs: &[crate::drift::builder::Value],
    ) -> Result<crate::drift::builder::Value> {
        use crate::binary_shader::BinaryShader;
        use crate::drift::builder::{Scalar, Tensor};
        let Some(input) = inputs.first() else {
            return Err(EpError::KernelFailed(
                "whole-graph Clip is missing its data input".into(),
            ));
        };
        let output = Tensor::new(input.shape(), Scalar::F32)?;
        let mut result = input.clone();
        for (operation, bound) in [BinaryShader::Maximum, BinaryShader::Minimum]
            .into_iter()
            .zip(self.bounds)
        {
            let Some(bound) = bound else { continue };
            let bound = match bound {
                ClipBound::Input(slot) => inputs.get(slot as usize).cloned().ok_or_else(|| {
                    EpError::KernelFailed("whole-graph Clip is missing a bound".into())
                })?,
                ClipBound::Constant(value) => {
                    builder.constant(Tensor::new([1; 4], Scalar::F32)?, &value.to_le_bytes())?
                }
            };
            let shader = operation.source(input.shape(), bound.shape(), input.shape());
            // SAFETY: Clip accepts only scalar bounds and the shared pointwise
            // shader preserves the validated input geometry.
            let values = unsafe {
                builder.shader(
                    &shader,
                    &[(c"left", &result), (c"right", &bound)],
                    &[(c"output", output)],
                    None,
                    None,
                )
            }?;
            result = values[0].clone();
        }
        Ok(result)
    }

    pub(super) fn compile(self, backend: &Arc<Backend>) -> Result<Box<dyn Kernel>> {
        let output = self.inputs[0];
        let mut program = RegionProgram::new(self.inputs);
        let bounds = self.bounds.map(|bound| {
            bound.map(|bound| match bound {
                ClipBound::Input(index) => index,
                ClipBound::Constant(value) => program.constant(value),
            })
        });
        let mut result = 0;
        for (op, bound) in [40, 41].into_iter().zip(bounds) {
            if let Some(bound) = bound {
                result = program.pointwise(op, result, bound, output);
            }
        }
        if result == 0 {
            result = program.pointwise(RESHAPE, 0, 0, output);
        }
        let inner = program.compile(
            backend,
            &self.shapes,
            self.shapes[0].clone(),
            result,
            "compile Clip",
        )?;
        Ok(Box::new(ClipKernel {
            inner,
            slots: self.slots,
        }))
    }
}

struct ClipKernel {
    inner: Box<dyn Kernel>,
    slots: Vec<usize>,
}

impl Kernel for ClipKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        if let (Some(input), [output]) = (inputs.first(), &*outputs)
            && input.shape.contains(&0)
            && input.shape == output.shape
            && input.dtype == DataType::Float32
            && output.dtype == DataType::Float32
            && !input.is_absent()
            && !output.is_absent()
        {
            return Ok(());
        }
        if inputs.len() == self.slots.len() {
            return self.inner.execute(inputs, outputs);
        }
        let selected = self
            .slots
            .iter()
            .map(|&index| inputs.get(index).copied())
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| {
                EpError::KernelFailed("ML Drift Clip inputs differ from the compiled bounds".into())
            })?;
        self.inner.execute(&selected, outputs)
    }
}

pub(super) struct Activation {
    inputs: Vec<[i32; 4]>,
    output: Vec<usize>,
    alpha: f32,
    beta: Option<f32>,
    piecewise: Option<u32>,
    gamma: Option<f32>,
}

impl Activation {
    pub(super) fn new(node: &Node, opset: u64, shapes: &[Vec<usize>]) -> Option<Self> {
        if !node.is_default_domain()
            || node.outputs().len() != 1
            || node.inputs().len() != shapes.len()
            || node.inputs().iter().any(Option::is_none)
        {
            return None;
        }
        let mut alpha = 1.0;
        let mut beta = None;
        let mut piecewise = None;
        let mut gamma = None;
        match (node.op_type.as_str(), shapes) {
            ("SwiGLU", [x, y]) if opset >= 28 && x == y => {}
            ("HardSigmoid", [_]) if opset >= 6 => {
                alpha = 0.2;
                beta = Some(0.5);
            }
            ("LeakyRelu", [_]) if opset >= 6 => {
                piecewise = Some(46);
                alpha = 0.01;
            }
            ("PRelu", [input, slope])
                if opset >= 7
                    && node.attributes.is_empty()
                    && slope.len() <= input.len()
                    && slope
                        .iter()
                        .rev()
                        .zip(input.iter().rev())
                        .all(|(slope, input)| *slope == 1 || slope == input) =>
            {
                piecewise = Some(46);
            }
            ("Elu", [_]) if opset >= 6 => {
                piecewise = Some(47);
            }
            ("Celu", [_]) if opset >= 12 => {
                piecewise = Some(48);
            }
            ("ThresholdedRelu", [_]) if opset >= 10 => {
                piecewise = Some(49);
            }
            ("Selu", [_]) if opset >= 6 => {
                piecewise = Some(47);
                alpha = 1.6732632;
                gamma = Some(1.050701);
            }
            _ => return None,
        }
        for (key, value) in &node.attributes {
            match key.as_str() {
                "alpha" => alpha = value.as_float()?,
                "beta" if beta.is_some() => beta = Some(value.as_float()?),
                "gamma" if gamma.is_some() => gamma = Some(value.as_float()?),
                _ => return None,
            }
        }
        if piecewise == Some(48) && !(alpha > 0. && alpha.is_finite()) {
            return None;
        }
        Some(Self {
            inputs: shapes
                .iter()
                .map(|shape| bhwc(shape))
                .collect::<Option<_>>()?,
            output: shapes[0].clone(),
            alpha,
            beta,
            piecewise,
            gamma,
        })
    }

    pub(super) fn compile(
        self,
        backend: &Arc<Backend>,
        shapes: &[Vec<usize>],
    ) -> Result<Box<dyn Kernel>> {
        let output = self.inputs[0];
        let mut program = RegionProgram::new(self.inputs);
        if let Some(op) = self.piecewise {
            let alpha = if shapes.len() == 2 {
                1
            } else {
                program.constant(self.alpha)
            };
            let gamma = self.gamma.map(|value| program.constant(value));
            let activation = program.pointwise(op, 0, alpha, output);
            let result = gamma.map_or(activation, |gamma| {
                program.pointwise(1, activation, gamma, output)
            });
            return program.compile(
                backend,
                shapes,
                self.output,
                result,
                "compile piecewise activation",
            );
        }
        let alpha = (self.alpha != 1.).then(|| program.constant(self.alpha));
        let range = self.beta.map(|beta| {
            (
                program.constant(beta),
                program.constant(0.),
                program.constant(1.),
            )
        });
        let scaled = alpha.map_or(0, |alpha| program.pointwise(1, 0, alpha, output));
        let result = if let Some((beta, min, max)) = range {
            let shifted = program.pointwise(0, scaled, beta, output);
            let clamped = program.pointwise(40, shifted, min, output);
            program.pointwise(41, clamped, max, output)
        } else {
            let gate = program.pointwise(7, scaled, 0, output);
            let activated = program.pointwise(1, 0, gate, output);
            if shapes.len() == 2 {
                program.pointwise(1, activated, 1, output)
            } else {
                activated
            }
        };
        program.compile(backend, shapes, self.output, result, "compile activation")
    }
}

pub(super) struct BiasGelu {
    inputs: [[i32; 4]; 2],
}

impl BiasGelu {
    pub(super) fn new(node: &Node, opset: u64, shapes: &[Vec<usize>]) -> Option<Self> {
        if node.op_type != "BiasGelu"
            || node.domain() != "com.microsoft"
            || opset != 1
            || !node.attributes.is_empty()
            || !matches!(node.inputs(), [Some(_), Some(_)])
            || !matches!(node.outputs(), [Some(_)])
        {
            return None;
        }
        let [input, bias] = shapes else { return None };
        let [width] = bias.as_slice() else {
            return None;
        };
        if input.last()? != width {
            return None;
        }
        Some(Self {
            inputs: [bhwc(input)?, bhwc(bias)?],
        })
    }

    pub(super) fn compile(
        self,
        backend: &Arc<Backend>,
        shapes: &[Vec<usize>],
    ) -> Result<Box<dyn Kernel>> {
        let output = self.inputs[0];
        let mut program = RegionProgram::new(self.inputs.into());
        let shifted = program.pointwise(0, 0, 1, output);
        let result = program.pointwise(38, shifted, shifted, output);
        program.compile(
            backend,
            shapes,
            shapes[0].clone(),
            result,
            "compile BiasGelu",
        )
    }
}

pub(super) const HALF_CONV_DOMAIN: &str = "pkg.nxrt._private.drift";
pub(super) const HALF_CONV_OP: &str = "HalfConv";

pub(super) fn is_half_conv(node: &Node) -> bool {
    node.domain() == HALF_CONV_DOMAIN && node.op_type == HALF_CONV_OP && node.version == Some(1)
}

/// Fuse `Cast(BF16/FP16 -> FP32) -> Conv3d` (with optional `Cast(BF16/FP16 -> FP32)`
/// bias) into `pkg.nxrt._private.drift::HalfConv` so 3D VAEs and CNNs read
/// half-precision weights directly from zero-copy mmap without materializing
/// multi-GB FP32 copies or GPU C-padding repacks.
pub(super) struct HalfConvFusion;

impl HalfConvFusion {
    fn half_cast_source(
        graph: &onnx_runtime_ir::Graph,
        value_id: onnx_runtime_ir::ValueId,
        consumer: NodeId,
    ) -> Option<(NodeId, onnx_runtime_ir::ValueId)> {
        if graph.outputs().contains(&value_id) {
            return None;
        }
        let pid = graph.value(value_id).producer()?;
        let cast = graph.node(pid);
        let opset = graph.effective_opset(cast)?;
        if crate::cast::cast_target(cast, opset) != Some(DataType::Float32)
            || !cast.overload.is_empty()
            || cast.has_runtime_artifact()
        {
            return None;
        }
        let uses = graph.uses(value_id);
        if uses.len() != 1 || uses[0].0 != consumer {
            return None;
        }
        let [Some(src)] = cast.inputs() else {
            return None;
        };
        if !matches!(
            graph.value(*src).dtype(),
            DataType::BFloat16 | DataType::Float16
        ) {
            return None;
        }
        Some((pid, *src))
    }

    fn recognize(
        graph: &onnx_runtime_ir::Graph,
        node: &Node,
        captured: &std::collections::HashSet<onnx_runtime_ir::ValueId>,
    ) -> Option<onnx_runtime_ir::graph_rewrite::ClosedReplacement> {
        if !node.is_default_domain()
            || node.op_type != "Conv"
            || !node.overload.is_empty()
            || node.has_runtime_artifact()
            || node.outputs().len() != 1
            || !matches!(node.inputs().len(), 2 | 3)
            || node.inputs().iter().any(Option::is_none)
        {
            return None;
        }
        let x = node.inputs()[0]?;
        let w_f32 = node.inputs()[1]?;
        if captured.contains(&w_f32) || graph.value(x).dtype() != DataType::Float32 {
            return None;
        }
        let (w_cast_id, w_half) = Self::half_cast_source(graph, w_f32, node.id())?;
        let x_shape = graph.value(x).tensor_shape()?;
        let w_shape = onnx_runtime_ir::as_static_shape(graph.value(w_half).tensor_shape()?)?;
        if x_shape.len() != 5 || w_shape.len() != 5 {
            return None;
        }
        let [_oc, _ic, _kd, _kh, kw] = w_shape.as_slice() else {
            return None;
        };
        if !(1..=8).contains(kw) {
            return None;
        }
        let numel = onnx_runtime_ir::checked_numel(&w_shape)?;
        if numel == 0 || numel % 8 != 0 || numel / 2 > (i32::MAX - 3) as usize {
            return None;
        }
        // Validate Conv3d attributes match the zero-copy simdgroup fast path.
        let mut strides = [1i32; 3];
        let mut dilations = [1i32; 3];
        let mut pads = [0i32; 6];
        let mut groups = 1usize;
        for (key, value) in &node.attributes {
            match key.as_str() {
                "auto_pad" if value.as_str() == Some("NOTSET") => {}
                "group" => groups = usize::try_from(value.as_int()?).ok()?,
                "kernel_shape"
                    if value.as_ints()?
                        == [w_shape[2] as i64, w_shape[3] as i64, w_shape[4] as i64] => {}
                "strides" => strides = conv_attr(value, 1)?,
                "dilations" => dilations = conv_attr(value, 1)?,
                "pads" => pads = conv_attr(value, 0)?,
                _ => return None,
            }
        }
        if groups != 1 || strides[2] != 1 || dilations[2] != 1 || pads[2] < 0 {
            return None;
        }
        let mut source_nodes = vec![w_cast_id];
        let mut new_inputs = vec![Some(x), Some(w_half)];
        if let Some(Some(b_f32)) = node.inputs().get(2) {
            if !captured.contains(b_f32)
                && let Some((b_cast_id, b_half)) = Self::half_cast_source(graph, *b_f32, node.id())
                && let Some(b_shape) =
                    onnx_runtime_ir::as_static_shape(graph.value(b_half).tensor_shape()?)
                && b_shape == [w_shape[0]]
                && w_shape[0] % 2 == 0
            {
                source_nodes.push(b_cast_id);
                new_inputs.push(Some(b_half));
            } else {
                new_inputs.push(Some(*b_f32));
            }
        }
        source_nodes.push(node.id());
        let mut replacement = node.clone();
        replacement.set_domain(HALF_CONV_DOMAIN);
        replacement.op_type = HALF_CONV_OP.to_string();
        replacement.version = Some(1);
        let replacement = replacement.with_inputs(new_inputs);
        Some(onnx_runtime_ir::graph_rewrite::ClosedReplacement {
            source_nodes,
            replacement,
        })
    }
}

impl onnx_runtime_ir::graph_rewrite::OptimizationPass for HalfConvFusion {
    fn name(&self) -> &str {
        "HalfConvFusion"
    }

    fn closed_replacements(
        &self,
        graph: &onnx_runtime_ir::Graph,
    ) -> std::result::Result<
        Vec<onnx_runtime_ir::graph_rewrite::ClosedReplacement>,
        onnx_runtime_ir::graph_rewrite::OptimizerError,
    > {
        let matcher = onnx_runtime_ir::pattern::MatchSession::new(graph)?;
        let captured: std::collections::HashSet<_> = graph
            .captured_inputs_by_node()
            .into_values()
            .flatten()
            .collect();
        let mut proposals = Vec::new();
        for node in graph.nodes().values() {
            let Some(proposal) = Self::recognize(graph, node, &captured) else {
                continue;
            };
            let outputs: Vec<_> = proposal.replacement.output_values().collect();
            if matcher
                .first_escaping_use(&proposal.source_nodes, &outputs)
                .is_none()
            {
                proposals.push(proposal);
            }
        }
        Ok(proposals)
    }

    fn run(
        &self,
        graph: &mut onnx_runtime_ir::Graph,
        _: &onnx_runtime_ir::graph_rewrite::PassContext,
    ) -> std::result::Result<(), onnx_runtime_ir::graph_rewrite::OptimizerError> {
        let groups: Vec<(Vec<NodeId>, Node)> = self
            .closed_replacements(graph)?
            .into_iter()
            .map(|proposal| (proposal.source_nodes, proposal.replacement))
            .collect();
        if !groups.is_empty() {
            let outputs = graph.outputs().iter().copied().collect();
            graph.replace_node_groups(groups, &outputs);
            graph.ensure_opset_import(HALF_CONV_DOMAIN, 1);
        }
        Ok(())
    }
}

pub(super) fn supports_half_conv(
    node: &Node,
    shapes: &[onnx_runtime_ir::Shape],
    dtypes: &[DataType],
) -> bool {
    if !is_half_conv(node)
        || !cfg!(target_endian = "little")
        || node.outputs().len() != 1
        || node.inputs().len() != shapes.len()
        || !matches!(shapes.len(), 2 | 3)
        || node.inputs().iter().any(Option::is_none)
        || dtypes.len() != shapes.len()
        || dtypes[0] != DataType::Float32
        || !matches!(dtypes[1], DataType::BFloat16 | DataType::Float16)
    {
        return false;
    }
    if let Some(&b_dt) = dtypes.get(2)
        && !matches!(
            b_dt,
            DataType::Float32 | DataType::BFloat16 | DataType::Float16
        )
    {
        return false;
    }
    let [input, weights, bias @ ..] = shapes else {
        return false;
    };
    if input.len() != 5 || weights.len() != 5 {
        return false;
    }
    if let Some(w_static) = onnx_runtime_ir::as_static_shape(weights) {
        let Some(numel) = onnx_runtime_ir::checked_numel(&w_static) else {
            return false;
        };
        if numel == 0
            || numel % 8 != 0
            || numel / 2 > (i32::MAX - 3) as usize
            || !(1..=8).contains(&w_static[4])
        {
            return false;
        }
        if let Some(bias_shape) = bias.first()
            && (bias_shape.len() != 1
                || bias_shape[0].as_static().is_some_and(|b| b != w_static[0])
                || (dtypes[2] != DataType::Float32 && w_static[0] % 2 != 0))
        {
            return false;
        }
    }
    let mut strides = [1i32; 3];
    let mut dilations = [1i32; 3];
    let mut pads = [0i32; 6];
    let mut groups = 1usize;
    for (key, value) in &node.attributes {
        match key.as_str() {
            "auto_pad" if value.as_str() == Some("NOTSET") => {}
            "group" => {
                let Some(g) = value.as_int().and_then(|v| usize::try_from(v).ok()) else {
                    return false;
                };
                groups = g;
            }
            "kernel_shape" => {
                let Some(ks) = value.as_ints() else {
                    return false;
                };
                if ks.len() != 3 || ks.iter().any(|&k| k <= 0) {
                    return false;
                }
            }
            "strides" => {
                let Some(s) = conv_attr::<3>(value, 1) else {
                    return false;
                };
                strides = s;
            }
            "dilations" => {
                let Some(d) = conv_attr::<3>(value, 1) else {
                    return false;
                };
                dilations = d;
            }
            "pads" => {
                let Some(p) = conv_attr::<6>(value, 0) else {
                    return false;
                };
                pads = p;
            }
            _ => return false,
        }
    }
    groups == 1 && strides[2] == 1 && dilations[2] == 1 && pads[2] >= 0
}

pub(super) fn compile_half_conv3d(
    node: &Node,
    backend: &Arc<Backend>,
    shapes: &[Vec<usize>],
) -> Result<Box<dyn Kernel>> {
    let mut dummy = node.clone();
    dummy.set_domain("");
    dummy.op_type = "Conv".to_string();
    let spec = Conv3d::new(&dummy, 24, shapes).ok_or_else(|| {
        EpError::KernelFailed(format!(
            "ML Drift HalfConv3d does not support concrete shapes {shapes:?} and attributes {:?}",
            node.attributes
        ))
    })?;
    if spec.groups != 1
        || spec.strides[2] != 1
        || spec.dilations[2] != 1
        || !(1..=8).contains(&spec.k_dhw[2])
        || spec.pads[2] < 0
    {
        return Err(EpError::KernelFailed(format!(
            "ML Drift HalfConv3d requires ungrouped Conv3d with unit width stride/dilation, got {shapes:?}"
        )));
    }
    let w_numel = onnx_runtime_ir::checked_numel(&shapes[1])
        .ok_or_else(|| EpError::KernelFailed("ML Drift HalfConv3d weight size overflows".into()))?;
    if w_numel == 0 || w_numel % 8 != 0 || w_numel / 2 > (i32::MAX - 3) as usize {
        return Err(EpError::KernelFailed(format!(
            "ML Drift HalfConv3d requires weight element count divisible by 8, got {w_numel}"
        )));
    }
    Ok(Box::new(HalfConv3dKernel {
        spec,
        backend: Arc::clone(backend),
        input_shapes: shapes.to_vec(),
        w_words: (w_numel / 2) as i32,
        compiled: Mutex::new(None),
    }))
}

struct HalfConv3dKernel {
    spec: Conv3d,
    backend: Arc<Backend>,
    input_shapes: Vec<Vec<usize>>,
    w_words: i32,
    compiled: Mutex<Option<(DataType, Option<DataType>, DeviceGraph)>>,
}

impl Kernel for HalfConv3dKernel {
    fn mapped_input_slots(&self) -> &[usize] {
        if self.backend.supports_mapped_run() {
            &[1]
        } else {
            &[]
        }
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        if inputs.len() != self.input_shapes.len()
            || inputs[0].dtype != DataType::Float32
            || !matches!(inputs[1].dtype, DataType::BFloat16 | DataType::Float16)
            || inputs.iter().zip(&self.input_shapes).any(|(input, shape)| {
                input.shape != shape
                    || !input.device.device_type.is_host_accessible()
                    || !input.is_contiguous()
                    || input.is_absent()
            })
            || outputs.len() != 1
            || outputs[0].dtype != DataType::Float32
            || outputs[0].shape != self.spec.output
            || !outputs[0].device.device_type.is_host_accessible()
            || !outputs[0].is_contiguous()
            || outputs[0].is_absent()
        {
            return Err(EpError::KernelFailed(format!(
                "ML Drift HalfConv3d requires dense FP32 input, BF16/FP16 weights {:?}, and FP32 output {:?}",
                self.input_shapes, self.spec.output
            )));
        }
        let bias_dtype = inputs.get(2).map(|b| b.dtype);
        if let Some(dt) = bias_dtype
            && !matches!(
                dt,
                DataType::Float32 | DataType::BFloat16 | DataType::Float16
            )
        {
            return Err(EpError::KernelFailed(format!(
                "ML Drift HalfConv3d unsupported bias dtype {dt:?}"
            )));
        }
        for input in inputs {
            input.validate()?;
        }
        let dst = outputs[0].data_ptr_mut::<f32>();
        if dst.is_null() || !dst.is_aligned() {
            return Err(EpError::KernelFailed(
                "ML Drift HalfConv3d output pointer is null or unaligned".into(),
            ));
        }
        let src_ptr = inputs[0].data_ptr::<u8>();
        let w_ptr = inputs[1].data_ptr::<u8>();
        if src_ptr.is_null() || w_ptr.is_null() {
            return Err(EpError::KernelFailed(
                "ML Drift HalfConv3d received null input pointer".into(),
            ));
        }
        let mut ptrs: Vec<*const c_void> = vec![src_ptr.cast(), w_ptr.cast()];
        if let Some(b) = inputs.get(2) {
            let b_ptr = b.data_ptr::<u8>();
            if b_ptr.is_null() {
                return Err(EpError::KernelFailed(
                    "ML Drift HalfConv3d received null bias pointer".into(),
                ));
            }
            ptrs.push(b_ptr.cast());
        }
        let w_dtype = inputs[1].dtype;
        let mut guard = self.compiled.lock().map_err(|_| {
            EpError::KernelFailed("ML Drift HalfConv3d cache lock was poisoned".into())
        })?;
        let graph = match guard.as_ref() {
            Some((cached_w, cached_b, graph))
                if *cached_w == w_dtype && *cached_b == bias_dtype =>
            {
                graph
            }
            _ => {
                let mut b = builder::Builder::new(&self.backend.builder_api)?;
                let src = b.float_input([
                    self.spec.batch,
                    self.spec.ic,
                    self.spec.in_dhw[0] * self.spec.in_dhw[1],
                    self.spec.in_dhw[2],
                ])?;
                let weights = b.word_input([1, 1, 1, self.w_words])?;
                let bias = match bias_dtype {
                    Some(DataType::Float32) => {
                        Some((b.float_input([1, self.spec.oc, 1, 1])?, DataType::Float32))
                    }
                    Some(dt @ (DataType::BFloat16 | DataType::Float16)) => {
                        if self.spec.oc % 2 != 0 {
                            return Err(EpError::KernelFailed(
                                "ML Drift HalfConv3d half bias requires even OC".into(),
                            ));
                        }
                        Some((b.word_input([1, 1, 1, self.spec.oc / 2])?, dt))
                    }
                    _ => None,
                };
                let result = spatial::convolution_3d_half(
                    &mut b,
                    src,
                    weights,
                    bias,
                    w_dtype,
                    self.spec.in_dhw,
                    self.spec.k_dhw,
                    self.spec.out_dhw,
                    self.spec.strides,
                    self.spec.dilations,
                    self.spec.pads,
                    self.spec.oc,
                )?;
                let handle = b.finish(&[result])?;
                &guard
                    .insert((
                        w_dtype,
                        bias_dtype,
                        DeviceGraph {
                            handle,
                            backend: Arc::clone(&self.backend),
                        },
                    ))
                    .2
            }
        };
        let mut error = [0; 1024];
        // SAFETY: validated live input/output pointers match compiled shapes and
        // optional immutable mapping lives through synchronous execution.
        let status = unsafe {
            match inputs[1].mapped_source() {
                Some(backing) if self.backend.supports_mapped_run() => graph.handle.run_mapped(
                    &ptrs,
                    &[dst.cast()],
                    &crate::InputMapping {
                        input_index: 1,
                        base: backing.as_ptr().cast(),
                        bytes: backing.len(),
                    },
                    &mut error,
                ),
                _ => graph.handle.run(&ptrs, &[dst.cast()], &mut error),
            }
        };
        if status != 0 {
            return Err(diagnostic("execute HalfConv3d", &error));
        }
        Ok(())
    }
}

pub(super) fn supports_conv(
    node: &Node,
    opset: u64,
    shapes: &[onnx_runtime_ir::Shape],
    dtypes: &[DataType],
) -> bool {
    if node.op_type != "Conv"
        || !node.is_default_domain()
        || opset == 0
        || node.outputs().len() != 1
        || node.inputs().len() != shapes.len()
        || node.inputs().iter().any(Option::is_none)
        || dtypes.len() != shapes.len()
        || dtypes.iter().any(|&dtype| dtype != DataType::Float32)
    {
        return false;
    }
    if let Some(static_shapes) = shapes
        .iter()
        .map(|shape| onnx_runtime_ir::as_static_shape(shape))
        .collect::<Option<Vec<_>>>()
    {
        return Conv2d::new(node, opset, &static_shapes).is_some()
            || Conv3d::new(node, opset, &static_shapes).is_some();
    }
    let [input, weights, bias @ ..] = shapes else {
        return false;
    };
    let rank = input.len();
    if !(3..=5).contains(&rank) || weights.len() != rank || bias.len() > 1 {
        return false;
    }
    if let Some(bias_shape) = bias.first()
        && (bias_shape.len() != 1
            || bias_shape[0]
                .as_static()
                .zip(weights[0].as_static())
                .is_some_and(|(b, f)| b != f))
    {
        return false;
    }
    let spatial = rank - 2;
    let mut groups = 1usize;
    for (key, value) in &node.attributes {
        match key.as_str() {
            "auto_pad" if value.as_str() == Some("NOTSET") => {}
            "group" => {
                let Some(g) = value.as_int().and_then(|v| usize::try_from(v).ok()) else {
                    return false;
                };
                groups = g;
            }
            "kernel_shape" => {
                let Some(ks) = value.as_ints() else {
                    return false;
                };
                if ks.len() != spatial
                    || ks
                        .iter()
                        .zip(&weights[2..])
                        .any(|(&k, dim)| k <= 0 || dim.as_static().is_some_and(|w| w as i64 != k))
                {
                    return false;
                }
            }
            "strides" | "dilations" => {
                let Some(vals) = value.as_ints() else {
                    return false;
                };
                if vals.len() != spatial
                    || vals
                        .iter()
                        .any(|&v| i32::try_from(v).ok().is_none_or(|v| v < 1))
                {
                    return false;
                }
            }
            "pads" => {
                let Some(vals) = value.as_ints() else {
                    return false;
                };
                if vals.len() != spatial * 2
                    || vals
                        .iter()
                        .any(|&v| i32::try_from(v).ok().is_none_or(|v| v < 0))
                {
                    return false;
                }
            }
            _ => return false,
        }
    }
    if groups == 0 {
        return false;
    }
    if let (Some(ic), Some(fc)) = (input[1].as_static(), weights[1].as_static())
        && fc.checked_mul(groups) != Some(ic)
    {
        return false;
    }
    if let Some(oc) = weights[0].as_static()
        && oc % groups != 0
    {
        return false;
    }
    true
}

pub(super) struct Conv2d {
    inputs: Vec<[i32; 4]>,
    output_bhwc: [i32; 4],
    output: Vec<usize>,
    geometry: [i32; 8],
}

impl Conv2d {
    pub(super) fn new(node: &Node, opset: u64, shapes: &[Vec<usize>]) -> Option<Self> {
        if node.op_type != "Conv"
            || !node.is_default_domain()
            || opset == 0
            || node.outputs().len() != 1
            || node.inputs().len() != shapes.len()
            || node.inputs().iter().any(Option::is_none)
        {
            return None;
        }
        let [input, weights, bias @ ..] = shapes else {
            return None;
        };
        let (is_1d, batch, channels, height, width, filters, filter_channels, kernel_h, kernel_w) =
            match (input.as_slice(), weights.as_slice()) {
                ([b, c, l], [f, fc, kl]) => (true, *b, *c, 1usize, *l, *f, *fc, 1usize, *kl),
                ([b, c, h, w], [f, fc, kh, kw]) => (false, *b, *c, *h, *w, *f, *fc, *kh, *kw),
                _ => return None,
            };
        if bias.len() > 1 || bias.first().is_some_and(|shape| shape != &[filters]) {
            return None;
        }
        let mut strides = [1, 1];
        let mut dilations = [1, 1];
        let mut pads = [0, 0, 0, 0];
        let mut groups = 1;
        for (key, value) in &node.attributes {
            match key.as_str() {
                "auto_pad" if value.as_str() == Some("NOTSET") => {}
                "group" => groups = usize::try_from(value.as_int()?).ok()?,
                "kernel_shape" if is_1d && value.as_ints()? == [kernel_w as i64] => {}
                "kernel_shape"
                    if !is_1d && value.as_ints()? == [kernel_h as i64, kernel_w as i64] => {}
                "strides" if is_1d => {
                    let [sw] = conv_attr::<1>(value, 1)?;
                    strides = [1, sw];
                }
                "strides" if !is_1d => strides = conv_attr(value, 1)?,
                "dilations" if is_1d => {
                    let [dw] = conv_attr::<1>(value, 1)?;
                    dilations = [1, dw];
                }
                "dilations" if !is_1d => dilations = conv_attr(value, 1)?,
                "pads" if is_1d => {
                    let [pl, pr] = conv_attr::<2>(value, 0)?;
                    pads = [0, pl, 0, pr];
                }
                "pads" if !is_1d => pads = conv_attr(value, 0)?,
                _ => return None,
            }
        }
        if groups == 0 || filter_channels.checked_mul(groups)? != channels || filters % groups != 0
        {
            return None;
        }
        let mut inputs = vec![
            bhwc(&[batch, channels, height, width])?,
            bhwc(&[filters, filter_channels, kernel_h, kernel_w])?,
        ];
        if bias.len() == 1 {
            inputs.push(bhwc(&[filters])?);
        }
        let mut out_hw = [0usize; 2];
        for (axis, (extent, kernel)) in [(height, kernel_h), (width, kernel_w)]
            .into_iter()
            .enumerate()
        {
            let stride = strides[axis] as usize;
            let dilation = dilations[axis] as usize;
            let padded = extent
                .checked_add(pads[axis] as usize)?
                .checked_add(pads[axis + 2] as usize)?;
            let effective = kernel
                .checked_sub(1)?
                .checked_mul(dilation)?
                .checked_add(1)?;
            i32::try_from(padded).ok()?;
            i32::try_from(effective).ok()?;
            out_hw[axis] = padded.checked_sub(effective)? / stride + 1;
        }
        let output_bhwc = bhwc(&[batch, filters, out_hw[0], out_hw[1]])?;
        let output = if is_1d {
            vec![batch, filters, out_hw[1]]
        } else {
            vec![batch, filters, out_hw[0], out_hw[1]]
        };
        let [sh, sw] = strides;
        let [dh, dw] = dilations;
        let [pt, pl, pb, pr] = pads;
        Some(Self {
            inputs,
            output_bhwc,
            output,
            geometry: [sh, sw, dh, dw, pt, pl, pb, pr],
        })
    }

    pub(super) fn compile(
        self,
        backend: &Arc<Backend>,
        shapes: &[Vec<usize>],
    ) -> Result<Box<dyn Kernel>> {
        let output = self.output_bhwc;
        let mut program = RegionProgram::new(self.inputs);
        let conv = program.emit(42, 0, 1, output, self.geometry);
        let result = if shapes.len() == 3 {
            let channels = program.pointwise(RESHAPE, 2, 0, [1, output[1], 1, 1]);
            program.pointwise(0, conv, channels, output)
        } else {
            conv
        };
        Ok(program.compile_resident(backend, shapes, self.output, result))
    }
}

/// Native Metal 3D convolution (`NCDHW`) operating on zero-copy `[B, C, D*H, W]` buffers.
pub(super) struct Conv3d {
    batch: i32,
    ic: i32,
    oc: i32,
    ic_g: i32,
    groups: i32,
    in_dhw: [i32; 3],
    k_dhw: [i32; 3],
    out_dhw: [i32; 3],
    strides: [i32; 3],
    dilations: [i32; 3],
    pads: [i32; 3],
    output: Vec<usize>,
    has_bias: bool,
}

impl Conv3d {
    pub(super) fn new(node: &Node, opset: u64, shapes: &[Vec<usize>]) -> Option<Self> {
        if node.op_type != "Conv"
            || !node.is_default_domain()
            || opset == 0
            || node.outputs().len() != 1
            || node.inputs().len() != shapes.len()
            || node.inputs().iter().any(Option::is_none)
        {
            return None;
        }
        let [input, weights, bias @ ..] = shapes else {
            return None;
        };
        let [batch, channels, id, ih, iw] = input.as_slice() else {
            return None;
        };
        let [filters, filter_channels, kd, kh, kw] = weights.as_slice() else {
            return None;
        };
        if bias.len() > 1 || bias.first().is_some_and(|shape| shape != &[*filters]) {
            return None;
        }
        let mut strides = [1, 1, 1];
        let mut dilations = [1, 1, 1];
        let mut pads = [0, 0, 0, 0, 0, 0];
        let mut groups = 1usize;
        for (key, value) in &node.attributes {
            match key.as_str() {
                "auto_pad" if value.as_str() == Some("NOTSET") => {}
                "group" => groups = usize::try_from(value.as_int()?).ok()?,
                "kernel_shape" if value.as_ints()? == [*kd as i64, *kh as i64, *kw as i64] => {}
                "strides" => strides = conv_attr(value, 1)?,
                "dilations" => dilations = conv_attr(value, 1)?,
                "pads" => pads = conv_attr(value, 0)?,
                _ => return None,
            }
        }
        if groups == 0 || filter_channels.checked_mul(groups)? != *channels || filters % groups != 0
        {
            return None;
        }
        let mut out_dhw_usize = [0usize; 3];
        for (axis, (&extent, &kernel)) in [id, ih, iw].into_iter().zip([kd, kh, kw]).enumerate() {
            let stride = strides[axis] as usize;
            let dilation = dilations[axis] as usize;
            let padded = extent
                .checked_add(pads[axis] as usize)?
                .checked_add(pads[axis + 3] as usize)?;
            let effective = kernel
                .checked_sub(1)?
                .checked_mul(dilation)?
                .checked_add(1)?;
            i32::try_from(padded).ok()?;
            i32::try_from(effective).ok()?;
            out_dhw_usize[axis] = padded.checked_sub(effective)? / stride + 1;
        }
        let [od, oh, ow] = out_dhw_usize;
        let in_dh = id.checked_mul(*ih)?;
        let k_dh = kd.checked_mul(*kh)?;
        let out_dh = od.checked_mul(oh)?;
        bhwc(&[*batch, *channels, in_dh, *iw])?;
        bhwc(&[*filters, *filter_channels, k_dh, *kw])?;
        bhwc(&[*batch, *filters, out_dh, ow])?;
        Some(Self {
            batch: i32::try_from(*batch).ok()?,
            ic: i32::try_from(*channels).ok()?,
            oc: i32::try_from(*filters).ok()?,
            ic_g: i32::try_from(*filter_channels).ok()?,
            groups: i32::try_from(groups).ok()?,
            in_dhw: [
                i32::try_from(*id).ok()?,
                i32::try_from(*ih).ok()?,
                i32::try_from(*iw).ok()?,
            ],
            k_dhw: [
                i32::try_from(*kd).ok()?,
                i32::try_from(*kh).ok()?,
                i32::try_from(*kw).ok()?,
            ],
            out_dhw: [
                i32::try_from(od).ok()?,
                i32::try_from(oh).ok()?,
                i32::try_from(ow).ok()?,
            ],
            strides,
            dilations,
            pads: [pads[0], pads[1], pads[2]],
            output: vec![*batch, *filters, od, oh, ow],
            has_bias: bias.len() == 1,
        })
    }

    pub(super) fn compile(
        self,
        backend: &Arc<Backend>,
        shapes: &[Vec<usize>],
    ) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(Conv3dKernel {
            spec: self,
            backend: Arc::clone(backend),
            input_shapes: shapes.to_vec(),
            constants: vec![false; shapes.len()],
            compiled: Mutex::new(None),
        }))
    }
}

struct Conv3dKernel {
    spec: Conv3d,
    backend: Arc<Backend>,
    input_shapes: Vec<Vec<usize>>,
    constants: Vec<bool>,
    compiled: Mutex<Option<DeviceGraph>>,
}

impl Kernel for Conv3dKernel {
    fn set_constant_inputs(&mut self, constants: &[bool]) {
        if constants.len() == self.constants.len() {
            self.constants.copy_from_slice(constants);
            // Keep at least one runtime input so the compiled graph is executable.
            if self.constants.iter().all(|&constant| constant) {
                self.constants[0] = false;
            }
        }
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        if inputs.len() != self.input_shapes.len()
            || inputs.iter().zip(&self.input_shapes).any(|(input, shape)| {
                input.dtype != DataType::Float32
                    || input.shape != shape
                    || !input.device.device_type.is_host_accessible()
                    || !input.is_contiguous()
                    || input.is_absent()
            })
            || outputs.len() != 1
            || outputs[0].dtype != DataType::Float32
            || outputs[0].shape != self.spec.output
            || !outputs[0].device.device_type.is_host_accessible()
            || !outputs[0].is_contiguous()
            || outputs[0].is_absent()
        {
            return Err(EpError::KernelFailed(format!(
                "ML Drift Conv3d requires dense FP32 host inputs {:?} and output {:?}",
                self.input_shapes, self.spec.output
            )));
        }
        let dst = outputs[0].data_ptr_mut::<f32>();
        if dst.is_null() || !dst.is_aligned() {
            return Err(EpError::KernelFailed(
                "ML Drift Conv3d output pointer is null or unaligned".into(),
            ));
        }
        let mut runtime_sources = Vec::with_capacity(inputs.len());
        let mut ptrs = Vec::with_capacity(inputs.len());
        for (input, &is_const) in inputs.iter().zip(&self.constants) {
            input.validate()?;
            let ptr = input.data_ptr::<f32>();
            if ptr.is_null() || !ptr.is_aligned() {
                return Err(EpError::KernelFailed(
                    "ML Drift Conv3d input pointer is null or unaligned".into(),
                ));
            }
            ptrs.push(ptr);
            if !is_const {
                runtime_sources.push(ptr.cast::<c_void>());
            }
        }
        let mut guard = self
            .compiled
            .lock()
            .map_err(|_| EpError::KernelFailed("ML Drift Conv3d cache lock was poisoned".into()))?;
        let graph = match guard.as_ref() {
            Some(graph) => graph,
            None => {
                let mut b = builder::Builder::new(&self.backend.builder_api)?;
                let bind = |b: &mut builder::Builder<'_>,
                            slot: usize,
                            shape: [i32; 4]|
                 -> Result<builder::Value> {
                    if self.constants[slot] {
                        let count = self.input_shapes[slot].iter().product::<usize>();
                        // SAFETY: validated contiguous FP32 host input covers `count` elements.
                        let slice = unsafe { std::slice::from_raw_parts(ptrs[slot], count) };
                        b.float_constant(shape, slice)
                    } else {
                        b.float_input(shape)
                    }
                };
                let src = bind(
                    &mut b,
                    0,
                    [
                        self.spec.batch,
                        self.spec.ic,
                        self.spec.in_dhw[0] * self.spec.in_dhw[1],
                        self.spec.in_dhw[2],
                    ],
                )?;
                let weights = bind(
                    &mut b,
                    1,
                    [
                        self.spec.oc,
                        self.spec.ic_g,
                        self.spec.k_dhw[0] * self.spec.k_dhw[1],
                        self.spec.k_dhw[2],
                    ],
                )?;
                let bias = self
                    .spec
                    .has_bias
                    .then(|| bind(&mut b, 2, [1, self.spec.oc, 1, 1]))
                    .transpose()?;
                let result = spatial::convolution_3d(
                    &mut b,
                    src,
                    weights,
                    bias,
                    self.spec.in_dhw,
                    self.spec.k_dhw,
                    self.spec.out_dhw,
                    self.spec.strides,
                    self.spec.dilations,
                    self.spec.pads,
                    self.spec.groups,
                )?;
                let handle = b.finish(&[result])?;
                record_resident_initializers(
                    self.constants.iter().filter(|&&constant| constant).count(),
                );
                guard.insert(DeviceGraph {
                    handle,
                    backend: Arc::clone(&self.backend),
                })
            }
        };
        let mut error = [0; 1024];
        // SAFETY: validated live input and output pointers span the compiled shapes.
        let status = unsafe {
            graph
                .handle
                .run(&runtime_sources, &[dst.cast()], &mut error)
        };
        if status != 0 {
            return Err(diagnostic("execute Conv3d", &error));
        }
        Ok(())
    }
}

fn conv_attr<const N: usize>(value: &Attribute, minimum: i32) -> Option<[i32; N]> {
    let values: &[i64; N] = value.as_ints()?.try_into().ok()?;
    let mut output = [0; N];
    for (result, &value) in output.iter_mut().zip(values) {
        let value = i32::try_from(value).ok()?;
        if value < minimum {
            return None;
        }
        *result = value;
    }
    Some(output)
}

pub(super) struct WindowPool {
    spec: onnx_runtime_ir::pooling::Window2d,
    input: [i32; 4],
    output: Vec<usize>,
}

impl WindowPool {
    pub(super) fn new(node: &Node, opset: u64, shapes: &[Vec<usize>]) -> Option<Self> {
        if (node.op_type == "LpPool" && opset < 18)
            || !node.is_default_domain()
            || !matches!(node.inputs(), [Some(_)])
            || !matches!(node.outputs(), [Some(_)])
        {
            return None;
        }
        let [shape] = shapes else { return None };
        let spec = onnx_runtime_ir::pooling::Window2d::parse(node).ok()?;
        let output = spec.output_shape(shape).ok()?;
        bhwc(&output)?;
        if spec.lp_power.is_some()
            && (0..2).any(|axis| {
                (output[axis + 2] as i64 - 1) * i64::from(spec.strides[axis])
                    + i64::from(spec.kernel[axis])
                    > i64::from(i32::MAX)
            })
        {
            return None;
        }
        Some(Self {
            spec,
            input: bhwc(shape)?,
            output: output.to_vec(),
        })
    }

    pub(super) fn compile(
        self,
        backend: &Arc<Backend>,
        shapes: &[Vec<usize>],
    ) -> Result<Box<dyn Kernel>> {
        let mut program = RegionProgram::new(vec![self.input]);
        let output = bhwc(&self.output).ok_or_else(|| {
            EpError::KernelFailed("ML Drift Pool output exceeds backend capacity".into())
        })?;
        let [kh, kw] = self.spec.kernel;
        let [sh, sw] = self.spec.strides;
        let [pt, pl, pb, pr] = self.spec.pads;
        let (op, geometry) = if let Some(power) = self.spec.lp_power {
            (70, [kh, kw, sh, sw, pt, pl, power, 0])
        } else {
            let op = if self.spec.max {
                43
            } else if self.spec.include_pad {
                45
            } else {
                44
            };
            (op, [kh, kw, sh, sw, pt, pl, pb, pr])
        };
        let result = program.emit(op, 0, 0, output, geometry);
        program.compile(backend, shapes, self.output, result, "compile Pool")
    }
}

pub(super) struct SplitKernel {
    backend: Arc<Backend>,
    spec: onnx_runtime_ir::split::Split,
    input: Vec<usize>,
    graph: Mutex<Option<(Vec<usize>, DeviceGraph)>>,
}

impl SplitKernel {
    pub(super) fn admits(
        spec: &onnx_runtime_ir::split::Split,
        shapes: &[Vec<usize>],
        types: &[DataType],
    ) -> bool {
        use onnx_runtime_ir::split::Parts;
        let Some(input) = shapes.first() else {
            return false;
        };
        if input.is_empty() || bhwc(input).is_none() {
            return false;
        }
        if matches!(spec.parts, Parts::Input) {
            return types == [DataType::Float32, DataType::Int64]
                && shapes
                    .get(1)
                    .is_some_and(|shape| *shape == [spec.output_count]);
        }
        matches!(
            types,
            [DataType::Float32] | [DataType::Float32, DataType::Undefined]
        ) && spec
            .plan(input, None)
            .is_ok_and(|(_, sizes)| !sizes.contains(&0))
    }

    pub(super) fn prepare(
        backend: Arc<Backend>,
        spec: onnx_runtime_ir::split::Split,
        shapes: &[Vec<usize>],
    ) -> Result<Box<dyn Kernel>> {
        let input = shapes
            .first()
            .filter(|shape| bhwc(shape).is_some())
            .ok_or_else(|| {
                EpError::KernelFailed("ML Drift Split needs a static FP32 input".into())
            })?;
        Ok(Box::new(Self {
            backend,
            spec,
            input: input.clone(),
            graph: Mutex::new(None),
        }))
    }
}

impl Kernel for SplitKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        use onnx_runtime_ir::split::Parts;
        let malformed = || {
            EpError::KernelFailed(
            "ML Drift Split requires dense FP32 buffers and an INT64 vector when sizes are supplied".into()
        )
        };
        let dense = |value: &TensorView| {
            value.device.device_type.is_host_accessible()
                && value.is_contiguous()
                && !value.is_absent()
        };
        let input = inputs
            .first()
            .filter(|input| {
                input.dtype == DataType::Float32 && input.shape == self.input && dense(input)
            })
            .ok_or_else(malformed)?;
        let sizes = if matches!(self.spec.parts, Parts::Input) {
            let value = inputs
                .get(1)
                .filter(|input| {
                    input.dtype == DataType::Int64
                        && input.shape == [self.spec.output_count]
                        && dense(input)
                })
                .ok_or_else(malformed)?;
            let pointer = value.data_ptr::<i64>();
            if pointer.is_null() || !pointer.is_aligned() {
                return Err(malformed());
            }
            // SAFETY: the dense host sizes tensor covers the validated count.
            Some(unsafe { std::slice::from_raw_parts(pointer, self.spec.output_count) })
        } else {
            None
        };
        let (axis, sizes) = self
            .spec
            .plan(&self.input, sizes)
            .map_err(EpError::KernelFailed)?;
        if sizes.len() != outputs.len() || sizes.contains(&0) {
            return Err(EpError::KernelFailed(
                "ML Drift Split needs one nonempty tensor for each output".into(),
            ));
        }
        let source = input.data_ptr::<f32>();
        if source.is_null() || !source.is_aligned() {
            return Err(malformed());
        }
        let mut destinations = Vec::with_capacity(outputs.len());
        let mut shapes = Vec::with_capacity(outputs.len());
        for (output, &size) in outputs.iter_mut().zip(&sizes) {
            let mut expected = self.input.clone();
            expected[axis] = size;
            let pointer = output.data_ptr_mut::<f32>();
            if output.shape != expected
                || output.dtype != DataType::Float32
                || !output.device.device_type.is_host_accessible()
                || !output.is_contiguous()
                || output.is_absent()
                || pointer.is_null()
                || !pointer.is_aligned()
            {
                return Err(EpError::KernelFailed(format!(
                    "ML Drift Split output requires dense FP32 shape {expected:?}, got {:?}",
                    output.shape
                )));
            }
            shapes.push(bhwc(&expected).ok_or_else(malformed)?);
            destinations.push(pointer.cast::<c_void>());
        }
        let mut guard = self.graph.lock().map_err(|_| {
            EpError::KernelFailed("ML Drift Split graph cache lock was poisoned".into())
        })?;
        if !guard
            .as_ref()
            .is_some_and(|(previous, _)| *previous == sizes)
        {
            let mut program = RegionProgram::new(vec![bhwc(&self.input).ok_or_else(malformed)?]);
            let mut result_ids = Vec::with_capacity(shapes.len());
            let native_axis = axis + 4 - self.input.len();
            let mut start = 0;
            for shape in shapes {
                let mut geometry = [0, 0, 0, 0, 1, 1, 1, 1];
                geometry[native_axis] = start;
                start += shape[native_axis];
                result_ids.push(program.emit(SLICE, 0, 0, shape, geometry));
            }
            let handle = program.compile_handle(&self.backend, &result_ids, "compile Split")?;
            *guard = Some((
                sizes,
                DeviceGraph {
                    handle,
                    backend: Arc::clone(&self.backend),
                },
            ));
        }
        let (_, graph) = guard.as_ref().ok_or_else(malformed)?;
        let mut error = [0; 1024];
        // SAFETY: validated input and disjoint outputs are borrowed only for the synchronous call.
        let status = unsafe {
            graph
                .handle
                .run(&[source.cast()], &destinations, &mut error)
        };
        if status != 0 {
            return Err(diagnostic("execute Split", &error));
        }
        Ok(())
    }
}

pub(super) struct PadKernel {
    backend: Arc<Backend>,
    spec: onnx_runtime_ir::pad::Parameters,
    input: Vec<usize>,
    graph: Mutex<Option<(PadGeometry, DeviceGraph)>>,
}

#[derive(PartialEq, Eq)]
struct PadGeometry {
    starts: [i32; 4],
    cropped: [i32; 4],
    padding: [i32; 8],
    output: [i32; 4],
    fill: u32,
}

impl PadKernel {
    pub(super) fn supports(
        spec: &onnx_runtime_ir::pad::Parameters,
        shapes: &[onnx_runtime_ir::Shape],
        types: &[DataType],
    ) -> bool {
        let Some(input) = shapes.first() else {
            return false;
        };
        if spec.pads.is_some() && input.iter().any(|dim| dim.as_static().is_none()) {
            return false;
        }
        let concrete = shapes
            .iter()
            .enumerate()
            .map(|(slot, shape)| {
                shape
                    .iter()
                    .map(|dim| {
                        dim.as_static()
                            .unwrap_or(if slot == 0 { 1 } else { usize::MAX })
                    })
                    .collect()
            })
            .collect::<Vec<_>>();
        Self::admits(spec, &concrete, types)
    }

    pub(super) fn admits(
        spec: &onnx_runtime_ir::pad::Parameters,
        shapes: &[Vec<usize>],
        types: &[DataType],
    ) -> bool {
        if types.first() != Some(&DataType::Float32) {
            return false;
        }
        let Some(input) = shapes
            .first()
            .filter(|shape| shape.len() <= 4 && (shape.contains(&0) || bhwc(shape).is_some()))
        else {
            return false;
        };
        if spec.pads.is_some() {
            return spec.plan(input, None, None).is_ok();
        }
        let vector_len = |slot| match (types.get(slot), shapes.get(slot).map(Vec::as_slice)) {
            (Some(DataType::Int64 | DataType::Int32), Some([count])) => Some(*count),
            _ => None,
        };
        if spec.value_input
            && (types.get(2) != Some(&DataType::Float32)
                || shapes.get(2).is_none_or(|shape| !shape.is_empty()))
        {
            return false;
        }
        let axis_count = if spec.axes_input {
            let Some(count) = vector_len(3) else {
                return false;
            };
            count
        } else {
            input.len()
        };
        types.get(1) == Some(&DataType::Int64)
            && axis_count <= input.len()
            && vector_len(1) == Some(2 * axis_count)
    }

    pub(super) fn prepare(
        backend: Arc<Backend>,
        spec: onnx_runtime_ir::pad::Parameters,
        shapes: &[Vec<usize>],
    ) -> Result<Box<dyn Kernel>> {
        let input = shapes
            .first()
            .filter(|shape| shape.len() <= 4 && (shape.contains(&0) || bhwc(shape).is_some()))
            .ok_or_else(|| {
                EpError::KernelFailed(
                    "ML Drift Pad needs a rank-four-or-less input within GPU index capacity".into(),
                )
            })?;
        Ok(Box::new(Self {
            backend,
            spec,
            input: input.clone(),
            graph: Mutex::new(None),
        }))
    }
}

impl Kernel for PadKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        use onnx_runtime_ir::pad::Mode;
        let dense = |input: &TensorView| {
            input.device.device_type.is_host_accessible()
                && input.is_contiguous()
                && !input.is_absent()
        };
        let data = inputs
            .first()
            .filter(|input| {
                dense(input) && input.dtype == DataType::Float32 && input.shape == self.input
            })
            .ok_or_else(|| {
                EpError::KernelFailed(
                    "ML Drift Pad data must be a dense host FP32 tensor of the compiled shape"
                        .into(),
                )
            })?;
        let values = |slot, name, int32| -> Result<Vec<i64>> {
            let bad = || {
                EpError::KernelFailed(format!(
                    "ML Drift Pad {name} must be a dense host integer vector"
                ))
            };
            let input: &TensorView = inputs.get(slot).ok_or_else(bad)?;
            let [count] = input.shape else {
                return Err(bad());
            };
            if !dense(input) {
                return Err(bad());
            }
            if *count == 0 {
                return Ok(Vec::new());
            }
            if input.dtype == DataType::Int64 {
                let pointer = input.data_ptr::<i64>();
                if pointer.is_null() || !pointer.is_aligned() {
                    return Err(bad());
                }
                // SAFETY: the dense INT64 input spans the validated number of entries.
                return Ok(unsafe { std::slice::from_raw_parts(pointer, *count) }.to_vec());
            }
            if int32 && input.dtype == DataType::Int32 {
                let pointer = input.data_ptr::<i32>();
                if pointer.is_null() || !pointer.is_aligned() {
                    return Err(bad());
                }
                // SAFETY: the dense INT32 input spans the validated number of entries.
                return Ok(unsafe { std::slice::from_raw_parts(pointer, *count) }
                    .iter()
                    .map(|&value| i64::from(value))
                    .collect());
            }
            Err(bad())
        };
        let pads = self
            .spec
            .pads
            .is_none()
            .then(|| values(1, "pads", false))
            .transpose()?;
        let axes = self
            .spec
            .axes_input
            .then(|| values(3, "axes", true))
            .transpose()?;
        let mut fill = self.spec.value;
        if self.spec.mode == Mode::Constant && self.spec.value_input {
            let bad = || {
                EpError::KernelFailed(
                    "ML Drift Pad constant value must be a dense host FP32 scalar".into(),
                )
            };
            let scalar = inputs
                .get(2)
                .filter(|value| {
                    dense(value) && value.dtype == DataType::Float32 && value.shape.is_empty()
                })
                .ok_or_else(bad)?;
            let pointer = scalar.data_ptr::<f32>();
            if pointer.is_null() || !pointer.is_aligned() {
                return Err(bad());
            }
            // SAFETY: the validated scalar addresses one FP32 element.
            fill = unsafe { pointer.read() };
        }
        let [output] = outputs else {
            return Err(EpError::KernelFailed(
                "ML Drift Pad requires one output".into(),
            ));
        };
        self.run(data, output, pads.as_deref(), axes.as_deref(), fill)
    }
}

impl PadKernel {
    fn run(
        &self,
        data: &TensorView,
        output: &mut TensorMut,
        pads: Option<&[i64]>,
        axes: Option<&[i64]>,
        fill: f32,
    ) -> Result<()> {
        use onnx_runtime_ir::pad::Mode;
        let plan = self
            .spec
            .plan(&self.input, pads, axes)
            .map_err(EpError::KernelFailed)?;
        let expected: Vec<_> = plan.iter().map(|axis| axis.output).collect();
        if output.dtype != DataType::Float32
            || output.shape != expected
            || !output.is_contiguous()
            || output.is_absent()
            || !output.device.device_type.is_host_accessible()
        {
            return Err(EpError::KernelFailed(format!(
                "ML Drift Pad requires dense FP32 output with shape {expected:?}, got {:?}",
                output.shape
            )));
        }
        data.validate()?;
        output.validate()?;
        if expected.contains(&0) {
            return Ok(());
        }
        let destination = output.data_ptr_mut::<f32>();
        if destination.is_null() || !destination.is_aligned() {
            return Err(EpError::KernelFailed(
                "ML Drift Pad requires aligned writable FP32 output".into(),
            ));
        }
        if self.spec.mode == Mode::Constant && plan.iter().any(|axis| axis.cropped == 0) {
            // SAFETY: the validated contiguous output covers these FP32 elements.
            unsafe { std::slice::from_raw_parts_mut(destination, output.byte_size() / 4) }
                .fill(fill);
            return Ok(());
        }
        let invalid_geometry = || {
            EpError::KernelFailed(
            "ML Drift Pad requires nonempty cropped and padded tensors within GPU index capacity".into(),
        )
        };
        let cropped: Vec<_> = plan.iter().map(|axis| axis.cropped).collect();
        let mut geometry = PadGeometry {
            starts: [0; 4],
            cropped: bhwc(&cropped).ok_or_else(invalid_geometry)?,
            padding: [0; 8],
            output: bhwc(&expected).ok_or_else(invalid_geometry)?,
            fill: fill.to_bits(),
        };
        let shift = 4 - self.input.len();
        for (axis, entry) in plan.iter().enumerate() {
            let before = i32::try_from(entry.pad_begin).map_err(|_| invalid_geometry())?;
            let after = geometry.output[axis + shift] - geometry.cropped[axis + shift] - before;
            if after < 0 {
                return Err(invalid_geometry());
            }
            geometry.starts[axis + shift] =
                i32::try_from(entry.crop_start).map_err(|_| invalid_geometry())?;
            geometry.padding[axis + shift] = before;
            geometry.padding[axis + shift + 4] = after;
        }
        let source = data.data_ptr::<f32>();
        if source.is_null() || !source.is_aligned() {
            return Err(EpError::KernelFailed(
                "ML Drift Pad requires aligned FP32 input".into(),
            ));
        }
        let mut guard = self.graph.lock().map_err(|_| {
            EpError::KernelFailed("ML Drift Pad graph cache lock was poisoned".into())
        })?;
        if !guard
            .as_ref()
            .is_some_and(|(previous, _)| *previous == geometry)
        {
            let input = bhwc(&self.input).ok_or_else(invalid_geometry)?;
            let mut program = RegionProgram::new(vec![input]);
            let fill_id = if self.spec.mode == Mode::Constant {
                program.constant(fill)
            } else {
                0
            };
            let crop = if geometry.cropped != input {
                let [b, h, w, c] = geometry.starts;
                program.emit(SLICE, 0, 0, geometry.cropped, [b, h, w, c, 1, 1, 1, 1])
            } else {
                0
            };
            let operation = match self.spec.mode {
                Mode::Constant => 52,
                Mode::Reflect => 53,
                Mode::Edge => 54,
                Mode::Wrap => 55,
            };
            let result = if geometry.padding == [0; 8] {
                program.pointwise(RESHAPE, crop, 0, geometry.output)
            } else {
                program.emit(operation, crop, fill_id, geometry.output, geometry.padding)
            };
            let handle = program.compile_handle(&self.backend, &[result], "compile Pad")?;
            *guard = Some((
                geometry,
                DeviceGraph {
                    handle,
                    backend: Arc::clone(&self.backend),
                },
            ));
        }
        let (_, graph) = guard.as_ref().ok_or_else(invalid_geometry)?;
        let mut error = [0; 1024];
        // SAFETY: buffers span the checked graph geometry through the synchronous run.
        let status = unsafe {
            graph
                .handle
                .run(&[source.cast()], &[destination.cast()], &mut error)
        };
        if status != 0 {
            return Err(diagnostic("execute Pad", &error));
        }
        Ok(())
    }
}

pub(super) struct CenterCropPad {
    axes: Vec<usize>,
    input: Vec<usize>,
}

impl CenterCropPad {
    pub(super) fn parse(node: &Node, opset: u64, shapes: &[Vec<usize>]) -> Option<Self> {
        if !node.is_default_domain()
            || node.op_type != "CenterCropPad"
            || opset < 18
            || !matches!(node.inputs(), [Some(_), Some(_)])
            || !matches!(node.outputs(), [Some(_)])
            || node.attributes.keys().any(|key| key != "axes")
        {
            return None;
        }
        let [input, target] = shapes else { return None };
        bhwc(input)?;
        let axes = match node.attr("axes") {
            Some(axes) => {
                onnx_runtime_ir::squeeze::normalize_axes(axes.as_ints()?, input.len()).ok()?
            }
            None => (0..input.len()).collect(),
        };
        if target.as_slice() != [axes.len()] {
            return None;
        }
        Some(Self {
            axes,
            input: input.clone(),
        })
    }

    pub(super) fn prepare(self, backend: Arc<Backend>) -> Box<dyn Kernel> {
        Box::new(CenterCropPadKernel {
            axes: self.axes,
            pad: PadKernel {
                backend,
                input: self.input,
                spec: onnx_runtime_ir::pad::Parameters {
                    mode: onnx_runtime_ir::pad::Mode::Constant,
                    pads: None,
                    value: 0.0,
                    value_input: false,
                    axes_input: false,
                },
                graph: Mutex::new(None),
            },
        })
    }
}

struct CenterCropPadKernel {
    axes: Vec<usize>,
    pad: PadKernel,
}

impl Kernel for CenterCropPadKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let ([data, shape], [output]) = (inputs, outputs) else {
            return Err(EpError::KernelFailed(
                "ML Drift CenterCropPad requires data, a shape vector, and one output".into(),
            ));
        };
        data.validate()?;
        shape.validate()?;
        output.validate()?;
        if data.dtype != DataType::Float32
            || data.shape != self.pad.input
            || shape.dtype != DataType::Int64
            || shape.shape != [self.axes.len()]
            || [data, shape].iter().any(|input| {
                !input.is_contiguous() || !input.device.device_type.is_host_accessible()
            })
        {
            return Err(EpError::KernelFailed(
                "ML Drift CenterCropPad needs dense host FP32 data and its INT64 shape vector"
                    .into(),
            ));
        }
        let target = if self.axes.is_empty() {
            &[]
        } else {
            let pointer = shape.data_ptr::<i64>();
            if !pointer.is_aligned() {
                return Err(EpError::KernelFailed(
                    "ML Drift CenterCropPad shape vector is unaligned".into(),
                ));
            }
            // SAFETY: shape is a validated contiguous INT64 vector.
            unsafe { std::slice::from_raw_parts(pointer, self.axes.len()) }
        };
        let rank = self.pad.input.len();
        let mut pads = vec![0; 2 * rank];
        let mut expected = self.pad.input.clone();
        for (&axis, &size) in self.axes.iter().zip(target) {
            let size = i32::try_from(size).ok().filter(|&extent| extent >= 0).ok_or_else(|| {
                EpError::KernelFailed(format!("ML Drift CenterCropPad shape extent {size} at axis {axis} must fit a nonnegative i32"))
            })?;
            let delta = i64::from(size) - self.pad.input[axis] as i64;
            let before = delta / 2;
            pads[axis] = before;
            pads[rank + axis] = delta - before;
            expected[axis] = size as usize;
        }
        if output.shape != expected || output.dtype != DataType::Float32 {
            return Err(EpError::KernelFailed(format!(
                "ML Drift CenterCropPad expected FP32 output with shape {expected:?}, got {:?} {:?}",
                output.dtype, output.shape
            )));
        }
        if expected.contains(&0) {
            return Ok(());
        }
        self.pad.run(data, output, Some(&pads), None, 0.0)
    }
}

pub(super) struct Deconvolution {
    inputs: Vec<[i32; 4]>,
    output_bhwc: [i32; 4],
    output: Vec<usize>,
    geometry: [i32; 8],
}

impl Deconvolution {
    pub(super) fn new(node: &Node, shapes: &[Vec<usize>]) -> Option<Self> {
        if !matches!(node.outputs(), [Some(_)])
            || node.inputs().len() != shapes.len()
            || node.inputs().iter().any(Option::is_none)
        {
            return None;
        }
        let [input, weights, bias @ ..] = shapes else {
            return None;
        };
        if let ([b, c_in, in_len], [w_in, c_out_g, kw]) = (input.as_slice(), weights.as_slice()) {
            // 1D ConvTranspose promoted zero-copy to [B, C, 1, L].
            let mut strides = 1i32;
            let mut dilations = 1i32;
            let mut pads = [0i32, 0i32];
            let mut output_padding = 0i32;
            let mut groups = 1usize;
            for (key, value) in &node.attributes {
                match key.as_str() {
                    "auto_pad" if value.as_str() == Some("NOTSET") => {}
                    "group" => groups = usize::try_from(value.as_int()?).ok()?,
                    "kernel_shape" if value.as_ints()? == [*kw as i64] => {}
                    "strides" => [strides] = conv_attr::<1>(value, 1)?,
                    "dilations" => [dilations] = conv_attr::<1>(value, 1)?,
                    "pads" => pads = conv_attr::<2>(value, 0)?,
                    "output_padding" => [output_padding] = conv_attr::<1>(value, 0)?,
                    _ => return None,
                }
            }
            if groups == 0 || *w_in != *c_in || *c_in % groups != 0 || *c_out_g == 0 || *kw == 0 {
                return None;
            }
            if output_padding >= strides && output_padding >= dilations {
                return None;
            }
            let c_out = c_out_g.checked_mul(groups)?;
            if bias.len() > 1 || bias.first().is_some_and(|shape| shape != &[c_out]) {
                return None;
            }
            let eff_k = (*kw - 1).checked_mul(dilations as usize)?.checked_add(1)?;
            let base = (strides as usize)
                .checked_mul(in_len.checked_sub(1)?)?
                .checked_add(output_padding as usize)?
                .checked_add(eff_k)?;
            let out_len = base.checked_sub((pads[0] + pads[1]) as usize)?;
            let mut inputs = vec![
                bhwc(&[*b, *c_in, 1, *in_len])?,
                bhwc(&[*w_in, *c_out_g, 1, *kw])?,
            ];
            if bias.len() == 1 {
                inputs.push(bhwc(&[c_out])?);
            }
            let output_bhwc = bhwc(&[*b, c_out, 1, out_len])?;
            return Some(Self {
                inputs,
                output_bhwc,
                output: vec![*b, c_out, out_len],
                geometry: [1, strides, 1, dilations, 0, pads[0], 0, pads[1]],
            });
        }
        let spec = onnx_runtime_ir::conv::Transpose2d::parse(node).ok()?;
        let output = spec.output_shape(input, weights).ok()?;
        if bias.len() > 1 || bias.first().is_some_and(|shape| shape != &[output[1]]) {
            return None;
        }
        let output_bhwc = bhwc(&output)?;
        let [sh, sw] = spec.strides;
        let [pt, pl, pb, pr] = spec.pads;
        Some(Self {
            inputs: shapes
                .iter()
                .map(|shape| bhwc(shape))
                .collect::<Option<_>>()?,
            output_bhwc,
            output: output.to_vec(),
            geometry: [sh, sw, 1, 1, pt, pl, pb, pr],
        })
    }

    pub(super) fn compile(
        self,
        backend: &Arc<Backend>,
        shapes: &[Vec<usize>],
    ) -> Result<Box<dyn Kernel>> {
        let output = self.output_bhwc;
        let mut program = RegionProgram::new(self.inputs);
        let conv = program.emit(56, 0, 1, output, self.geometry);
        let result = if shapes.len() == 3 {
            let bias = program.pointwise(RESHAPE, 2, 0, [1, output[1], 1, 1]);
            program.pointwise(0, conv, bias, output)
        } else {
            conv
        };
        Ok(program.compile_resident(backend, shapes, self.output, result))
    }
}

#[cfg(test)]
mod world_model_spatial_tests {
    use super::*;
    use onnx_runtime_ir::ValueId;

    #[test]
    fn conv_1d_and_3d_admit_audio_and_video_vae_geometries() {
        // 1D dilated audio ConvNeXt (AVAE)
        let mut node_1d = Node::new(
            NodeId(0),
            "Conv",
            vec![Some(ValueId(0)), Some(ValueId(1)), Some(ValueId(2))],
            vec![ValueId(3)],
        );
        node_1d
            .attributes
            .insert("dilations".into(), Attribute::Ints(vec![3]));
        node_1d
            .attributes
            .insert("pads".into(), Attribute::Ints(vec![9, 9]));
        let c1d = Conv2d::new(&node_1d, 24, &[vec![1, 64, 32], vec![64, 64, 7], vec![64]])
            .expect("1D dilated Conv should be admitted");
        assert_eq!(c1d.output, vec![1, 64, 32]);
        assert_eq!(c1d.output_bhwc, [1, 64, 1, 32]);
        assert_eq!(c1d.geometry, [1, 1, 1, 3, 0, 9, 0, 9]);

        // 3D causal video VAE Conv (Wan2.2: asymmetric temporal padding [2, 1, 1, 0, 1, 1])
        let mut node_3d = Node::new(
            NodeId(1),
            "Conv",
            vec![Some(ValueId(0)), Some(ValueId(1)), Some(ValueId(2))],
            vec![ValueId(3)],
        );
        node_3d
            .attributes
            .insert("pads".into(), Attribute::Ints(vec![2, 1, 1, 0, 1, 1]));
        let c3d = Conv3d::new(
            &node_3d,
            24,
            &[vec![1, 48, 5, 16, 16], vec![128, 48, 3, 3, 3], vec![128]],
        )
        .expect("3D causal Conv should be admitted");
        assert_eq!(c3d.output, vec![1, 128, 5, 16, 16]);
        assert_eq!(c3d.in_dhw, [5, 16, 16]);
        assert_eq!(c3d.k_dhw, [3, 3, 3]);
        assert_eq!(c3d.pads, [2, 1, 1]);
        assert!(c3d.has_bias);
    }

    #[test]
    fn conv_transpose_1d_admits_oobleck_audio_decoder_geometry() {
        // Oobleck decoder block: stride=5, kernel=10, pad=3, output_padding=1
        let mut node = Node::new(
            NodeId(0),
            "ConvTranspose",
            vec![Some(ValueId(0)), Some(ValueId(1)), Some(ValueId(2))],
            vec![ValueId(3)],
        );
        node.attributes
            .insert("strides".into(), Attribute::Ints(vec![5]));
        node.attributes
            .insert("pads".into(), Attribute::Ints(vec![3, 3]));
        node.attributes
            .insert("output_padding".into(), Attribute::Ints(vec![1]));
        let deconv = Deconvolution::new(&node, &[vec![1, 64, 10], vec![64, 32, 10], vec![32]])
            .expect("1D ConvTranspose with output_padding should be admitted");
        // (10 - 1) * 5 + 1 + 10 - 6 = 50
        assert_eq!(deconv.output, vec![1, 32, 50]);
        assert_eq!(deconv.output_bhwc, [1, 32, 1, 50]);
        assert_eq!(deconv.geometry, [1, 5, 1, 1, 0, 3, 0, 3]);
    }

    #[test]
    fn dynamic_conv_admission_and_half_conv_fusion() {
        use onnx_runtime_ir::graph_rewrite::{OptimizationPass, PassContext};
        use onnx_runtime_ir::{Dim, Graph, SymbolId, static_shape};

        // Dynamic symbolic rank-5 Conv3d is admitted by supports_conv.
        let mut conv_node = Node::new(
            NodeId(0),
            "Conv",
            vec![Some(ValueId(0)), Some(ValueId(1)), Some(ValueId(2))],
            vec![ValueId(3)],
        );
        conv_node
            .attributes
            .insert("pads".into(), Attribute::Ints(vec![0, 0, 0, 0, 0, 0]));
        let dyn_x = vec![
            Dim::Symbolic(SymbolId(0)),
            Dim::Static(48),
            Dim::Symbolic(SymbolId(1)),
            Dim::Symbolic(SymbolId(2)),
            Dim::Symbolic(SymbolId(3)),
        ];
        let w = static_shape([128, 48, 3, 3, 3]);
        let b = static_shape([128]);
        assert!(supports_conv(
            &conv_node,
            24,
            &[dyn_x.clone(), w.clone(), b.clone()],
            &[DataType::Float32; 3]
        ));
        assert!(!supports_conv(
            &conv_node,
            24,
            &[dyn_x.clone(), w.clone(), b.clone()],
            &[DataType::Float32, DataType::BFloat16, DataType::Float32]
        ));

        // HalfConvFusion fuses Cast(BF16->FP32) on both weight and bias into HalfConv.
        let mut graph = Graph::new();
        graph.set_opset_import("", 24);
        let x_id = graph.create_value(DataType::Float32, dyn_x.clone());
        let w_bf16 = graph.create_value(DataType::BFloat16, w.clone());
        let b_bf16 = graph.create_value(DataType::BFloat16, b.clone());
        let w_f32 = graph.create_value(DataType::Float32, w.clone());
        let b_f32 = graph.create_value(DataType::Float32, b.clone());
        let y_id = graph.create_value(
            DataType::Float32,
            vec![
                Dim::Symbolic(SymbolId(0)),
                Dim::Static(128),
                Dim::Symbolic(SymbolId(1)),
                Dim::Symbolic(SymbolId(2)),
                Dim::Symbolic(SymbolId(3)),
            ],
        );
        for inp in [x_id, w_bf16, b_bf16] {
            graph.add_input(inp);
        }
        graph.add_output(y_id);
        let mut cast_w = Node::new(NodeId(0), "Cast", vec![Some(w_bf16)], vec![w_f32]);
        cast_w.attributes.insert(
            "to".into(),
            Attribute::Int(i64::from(DataType::Float32.to_onnx())),
        );
        let mut cast_b = Node::new(NodeId(1), "Cast", vec![Some(b_bf16)], vec![b_f32]);
        cast_b.attributes.insert(
            "to".into(),
            Attribute::Int(i64::from(DataType::Float32.to_onnx())),
        );
        let mut conv = Node::new(
            NodeId(2),
            "Conv",
            vec![Some(x_id), Some(w_f32), Some(b_f32)],
            vec![y_id],
        );
        conv.attributes
            .insert("pads".into(), Attribute::Ints(vec![0, 0, 0, 0, 0, 0]));
        graph.insert_node(cast_w);
        graph.insert_node(cast_b);
        graph.insert_node(conv);

        HalfConvFusion
            .run(&mut graph, &PassContext::new())
            .expect("HalfConvFusion should succeed");
        assert_eq!(graph.num_nodes(), 1);
        let fused = graph.nodes().values().next().unwrap();
        assert!(is_half_conv(fused));
        assert_eq!(fused.inputs(), &[Some(x_id), Some(w_bf16), Some(b_bf16)]);
        assert!(supports_half_conv(
            fused,
            &[dyn_x, w, b],
            &[DataType::Float32, DataType::BFloat16, DataType::BFloat16]
        ));
    }
}
