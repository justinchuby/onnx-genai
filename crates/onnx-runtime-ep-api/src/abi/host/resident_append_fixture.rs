use std::collections::HashSet;
#[cfg(test)]
use std::{ffi::c_void, path::Path, ptr};

#[cfg(test)]
use onnx_genai_ort_sys as ort;
#[cfg(any(test, feature = "resident-kv-diagnostics"))]
use onnx_runtime_ir::NodeId;
use onnx_runtime_ir::{Attribute, DataType, Dim, Graph, Node, ValueId, WeightRef, static_shape};
#[cfg(test)]
use onnx_runtime_ir::{TensorData, checked_expected_bytes};

#[cfg(test)]
use super::{HostOrtValue, ort_api, tests::interval_fixture_provider};
#[cfg(test)]
use crate::abi::{
    PluginCompiledKernel, PluginExecutionPlan, PluginLibrary,
    device::{
        FixtureWriteInterval as Interval, IntervalFixtureInput::Host, IntervalFixtureUnbind,
        execute_interval_fixture, kernel_error, read_interval_fixture,
    },
};
#[cfg(test)]
use crate::error::Result;

#[cfg(test)]
const APPEND: &[u8] = b"nxrt_mlx_onnx_resident_append_fixture_v1\0";
#[cfg(test)]
const BASE: &[u8] = b"nxrt_mlx_onnx_interval_set_fixture_v1\0";

#[cfg(test)]
#[repr(C)]
struct AppendInput {
    owner: *mut c_void,
    intervals: *const Interval,
    count: usize,
}

#[cfg(test)]
#[repr(C)]
struct AppendApi {
    submit: unsafe extern "C" fn(
        *const AppendInput,
        *const ort::OrtApi,
        *const ort::OrtValue,
        *const ort::OrtValue,
        bool,
        *mut *mut c_void,
    ) -> i32,
    scope:
        unsafe extern "C" fn(*mut c_void, usize, *mut u64, *mut u64, *mut Interval, usize) -> usize,
}

#[cfg(test)]
#[repr(C)]
struct BaseApi {
    create: unsafe extern "C" fn(usize, *mut u64) -> *mut c_void,
    destroy: unsafe extern "C" fn(*mut c_void),
    _submit: unsafe extern "C" fn(
        *mut c_void,
        *const ort::OrtApi,
        *const ort::OrtValue,
        *const Interval,
        usize,
        *mut *mut c_void,
    ) -> i32,
    _scope: unsafe extern "C" fn(*mut c_void, *mut u64, *mut u64, *mut Interval, usize) -> usize,
    wait: unsafe extern "C" fn(*mut c_void) -> i32,
    release: unsafe extern "C" fn(*mut c_void),
    snapshot: unsafe extern "C" fn(*mut c_void, *mut c_void, usize) -> i32,
    gate: unsafe extern "C" fn(*mut c_void, bool) -> i32,
    acquire_read:
        unsafe extern "C" fn(*mut c_void, u64, u64, *const Interval, usize) -> *mut c_void,
    release_read: unsafe extern "C" fn(*mut c_void),
    bind_read: unsafe extern "C" fn(*const c_void, *mut c_void) -> i32,
    unbind_read: extern "C" fn(),
}

#[cfg(test)]
struct Owner<'a> {
    ptr: *mut c_void,
    generation: u64,
    api: &'a BaseApi,
}

#[cfg(test)]
impl Drop for Owner<'_> {
    fn drop(&mut self) {
        // The table borrows the loaded image; the native receipt retains uncertain backing.
        unsafe {
            (self.api.gate)(self.ptr, true);
            (self.api.destroy)(self.ptr);
        }
    }
}

#[cfg(test)]
struct Receipt<'a>(*mut c_void, &'a BaseApi);
#[cfg(test)]
impl Drop for Receipt<'_> {
    fn drop(&mut self) {
        unsafe { (self.1.release)(self.0) };
    }
}

#[cfg(test)]
struct Lease(*mut c_void, unsafe extern "C" fn(*mut c_void));
#[cfg(test)]
impl Drop for Lease {
    fn drop(&mut self) {
        unsafe { (self.1)(self.0) };
    }
}

#[derive(Clone)]
pub(super) struct AppendPlan {
    pub(super) shape: [usize; 4],
    pub(super) rows: usize,
    pub(super) position: ValueId,
    pub(super) sources: [ValueId; 2],
    pub(super) updates: [Graph; 2],
}

fn producer<'a>(graph: &'a Graph, value: ValueId, op: &str) -> Option<&'a Node> {
    let node = graph.node(graph.value(value).producer?);
    (node.op_type == op
        && node.is_default_domain()
        && node.overload.is_empty()
        && node.outputs == [Some(value)]
        && !node.has_runtime_artifact()
        && graph.effective_opset(node).is_some_and(|v| v >= 13))
    .then_some(node)
}

fn prove_update_extent(
    graph: &Graph,
    resize: &Node,
    update: ValueId,
) -> std::result::Result<(), &'static str> {
    let [Some(source)] = resize.inputs.as_slice() else {
        return Err("Shape needs one tensor operand");
    };
    if !resize.attributes.is_empty() {
        return Err("Shape must select every axis without attributes");
    }
    let exact = |id| {
        graph.value(id).tensor_shape().filter(|shape| {
            shape.len() == 4 && shape.iter().all(|dim| matches!(dim, Dim::Static(_)))
        })
    };
    // Shape contributes only extents, which must be exact for every axis.
    if exact(*source).ok_or("Shape operand lacks a static BNSH extent")?
        != exact(update).ok_or("ScatterElements update lacks a static BNSH extent")?
    {
        return Err("Shape operand and ScatterElements update extents differ");
    }
    Ok(())
}

fn update_source(graph: &Graph, node: &Node, update: ValueId, dtype: DataType) -> Option<ValueId> {
    let mut ports = node.inputs.iter().copied().collect::<Option<Vec<_>>>()?;
    ports.dedup();
    let [source] = ports.as_slice() else {
        return None;
    };
    let source_value = graph.value(*source);
    if node.has_runtime_artifact()
        || source_value.tensor_shape()? != graph.value(update).tensor_shape()?
    {
        return None;
    }
    let source_dtype = source_value.tensor_dtype()?;
    if source_dtype == dtype
        || (source_dtype == DataType::Float32
            && dtype == DataType::Float16
            && producer(graph, update, "Cast").is_some()
            && node.inputs == [Some(*source)]
            && node.attributes.len() == 1
            && node.attr("to").and_then(Attribute::as_int) == Some(i64::from(dtype.to_onnx())))
    {
        Some(*source)
    } else {
        None
    }
}

fn canonical_append_axes(graph: &Graph, axes: ValueId) -> std::result::Result<&WeightRef, String> {
    let refusal = || {
        format!("axes {axes:?} must be an immutable inline INT64[2] initializer containing [1,3]")
    };
    let Some(weight @ WeightRef::Inline(value)) = graph.initializers.get(&axes) else {
        return Err(refusal());
    };
    let canonical = [1_i64, 3].map(i64::to_le_bytes).concat();
    if !graph.is_constant_initializer(axes)
        || graph.value(axes).producer.is_some()
        || graph.value(axes).tensor_dtype() != Some(DataType::Int64)
        || graph.value(axes).tensor_shape() != Some(&static_shape([2]))
        || value.dtype != DataType::Int64
        || value.dims != [2]
        || value.data.as_slice() != canonical
    {
        return Err(refusal());
    }
    Ok(weight)
}

pub(super) fn recognize(graph: &Graph, dtype: DataType) -> Option<AppendPlan> {
    // Admit only a closed terminal pair and closed update producers.
    if graph.outputs.len() != 2
        || !graph.subgraphs.is_empty()
        || !graph.model_functions.is_empty()
        || graph
            .inputs
            .iter()
            .any(|id| graph.initializers.contains_key(id))
    {
        return None;
    }
    let producer = |value, op| producer(graph, value, op);
    let typed_shape = |value, dtype| {
        let value = graph.value(value);
        (value.tensor_dtype()? == dtype)
            .then(|| value.tensor_shape())
            .flatten()
    };
    let float_shape = |value| typed_shape(value, dtype);
    let mut shared = None;
    let mut updates = Vec::new();
    let mut sources = Vec::new();
    let mut boundary = Vec::new();
    let mut selected = HashSet::new();
    for &out in &graph.outputs {
        let scatter = producer(out, "ScatterElements")?;
        let [Some(history), Some(indices), Some(updates_id)] = scatter.inputs.as_slice() else {
            return None;
        };
        if !matches!(scatter.attr("axis"), Some(Attribute::Int(2 | -2)))
            || scatter.attributes.len() != 1
            || !graph.value(out).consumers.is_empty()
            || graph.value(*history).consumers.uses() != [(scatter.id, 0)]
        {
            return None;
        }
        let update_shape = float_shape(*updates_id)?;
        let [
            Dim::Static(1),
            Dim::Static(heads),
            Dim::Static(capacity),
            Dim::Static(width),
        ] = float_shape(*history)?.as_slice()
        else {
            return None;
        };
        let [
            Dim::Static(1),
            Dim::Static(update_heads),
            Dim::Static(rows),
            Dim::Static(update_width),
        ] = update_shape.as_slice()
        else {
            return None;
        };
        let shape = [1, *heads, *capacity, *width];
        if [*heads, *width, *rows].contains(&0)
            || rows > capacity
            || heads != update_heads
            || width != update_width
            || float_shape(*history)? != float_shape(out)?
            || typed_shape(*indices, DataType::Int64)? != update_shape
        {
            return None;
        }
        let expand = producer(*indices, "Expand")?;
        let [Some(view), Some(size)] = expand.inputs.as_slice() else {
            return None;
        };
        let unsqueeze = producer(*view, "Unsqueeze")?;
        let [Some(position), Some(axes)] = unsqueeze.inputs.as_slice() else {
            return None;
        };
        let resize = producer(*size, "Shape")?;
        if !expand.attributes.is_empty()
            || !unsqueeze.attributes.is_empty()
            || prove_update_extent(graph, resize, *updates_id).is_err()
            || typed_shape(*size, DataType::Int64)? != &static_shape([4])
            || typed_shape(*position, DataType::Int64)? != &static_shape([1, *rows])
            || typed_shape(*view, DataType::Int64)? != &static_shape([1, 1, *rows, 1])
        {
            return None;
        }

        canonical_append_axes(graph, *axes).ok()?;
        let geometry = (shape, *rows, *position, unsqueeze.id);
        if shared
            .replace(geometry)
            .is_some_and(|prev| prev != geometry)
        {
            return None;
        }
        // The direct producer is isolated from the original graph, not substituted
        // using matching metadata or a different tensor with the same dimensions.
        let update_node = graph.node(graph.value(*updates_id).producer?);
        let source = update_source(graph, update_node, *updates_id, dtype)?;
        selected.extend([
            scatter.id,
            expand.id,
            unsqueeze.id,
            resize.id,
            update_node.id,
        ]);
        boundary.extend([*history, source]);
        sources.push(source);
        updates.push(
            graph
                .isolate_region(&[update_node.id], &[source], &[*updates_id])
                .ok()?,
        );
    }
    let (shape, rows, position, _) = shared?;
    boundary.push(position);
    let ports: HashSet<_> = graph.inputs.iter().copied().collect();
    if selected.len() != graph.nodes.len()
        || ports.len() != boundary.len()
        || ports.len() != graph.inputs.len()
        || ports != boundary.into_iter().collect()
    {
        return None;
    }
    Some(AppendPlan {
        shape,
        rows,
        position,
        sources: sources.try_into().ok()?,
        updates: updates.try_into().ok()?,
    })
}

/// Observe only the extent proof on exact Attention K/V writer edges. This
/// neither extracts a decoder nor establishes whole-graph admission.
/// When supplied, `outer_partition` must be the owning graph and the fused
/// node whose retained shape body is the source of `graph`.
#[cfg(feature = "resident-kv-diagnostics")]
pub fn audit_resident_update_extents(
    graph: &Graph,
    bound_position: Option<ValueId>,
    outer_partition: Option<(&Graph, &Node)>,
) -> Vec<String> {
    let describe = |id: ValueId| {
        let value = graph.value(id);
        let shape = value.tensor_shape().map(|dims| {
            dims.iter()
                .map(|dim| match dim {
                    Dim::Static(n) => n.to_string(),
                    Dim::Symbolic(id) => format!("{id:?} ({:?})", graph.symbol_constraints.get(id)),
                })
                .collect::<Vec<_>>()
        });
        format!("{id:?}: {:?} {shape:?}", value.tensor_dtype())
    };
    let site = |operand: ValueId| {
        let cast = producer(graph, operand, "Cast")?;
        let scatter = producer(
            graph,
            cast.inputs.first().copied().flatten()?,
            "ScatterElements",
        )?;
        let [Some(_), Some(indices), Some(update)] = scatter.inputs.as_slice() else {
            return None;
        };
        let extent_node = || {
            let expand =
                producer(graph, *indices, "Expand").ok_or("indices have no canonical Expand")?;
            let [Some(_), Some(size)] = expand.inputs.as_slice() else {
                return Err("Expand needs the position view and size operands");
            };
            producer(graph, *size, "Shape").ok_or("Expand size has no canonical Shape")
        };
        let details = match extent_node() {
            Ok(resize) => {
                let extents = resize
                    .inputs
                    .iter()
                    .flatten()
                    .copied()
                    .map(describe)
                    .collect::<Vec<_>>();
                let proof = prove_update_extent(graph, resize, *update);
                format!(
                    "Shape {:?} {extents:?}: {}",
                    resize.id,
                    proof.err().unwrap_or("exact extent proved")
                )
            }
            Err(reason) => reason.to_owned(),
        };
        Some((
            scatter,
            cast,
            format!(
                "ScatterElements {:?}, update {}, {details}",
                scatter.id,
                describe(*update)
            ),
        ))
    };
    graph
        .nodes
        .values()
        .filter_map(|node| {
            if !node.is_default_domain() || node.op_type != "Attention" {
                return None;
            }
            let [_, Some(k), Some(v), ..] = node.inputs.as_slice() else {
                return None;
            };
            let (key, key_cast, key_extent) = site(*k)?;
            let (value, value_cast, value_extent) = site(*v)?;
            let mut report = format!("Attention {:?}: K {key_extent}; V {value_extent}", node.id);
            if let Some(position) = bound_position {
                let status = extract_one_row_pair(
                    graph,
                    [(key, key_cast), (value, value_cast)],
                    position,
                    outer_partition,
                )
                .map(|(_, _, proof)| proof)
                .unwrap_or_else(|reason| format!("refused: {reason}"));
                report.push_str(&format!("; append recognizer: {status}"));
            }
            Some(report)
        })
        .collect()
}

#[cfg(feature = "resident-kv-diagnostics")]
fn outer_axes_binding<'a>(
    partition: &Graph,
    axes: ValueId,
    outer: &'a Graph,
    fused: &Node,
) -> std::result::Result<(usize, &'a WeightRef), String> {
    let invalid = || {
        format!(
            "axes {axes:?} do not have a unique exact input-slot binding to outer node {:?}",
            fused.id
        )
    };
    let slots: Vec<_> = partition
        .inputs
        .iter()
        .enumerate()
        .filter(|(_, id)| **id == axes)
        .collect();
    let [(slot, _)] = slots.as_slice() else {
        return Err(invalid());
    };
    if !outer
        .try_node(fused.id)
        .is_some_and(|node| std::ptr::eq(node, fused))
        || !fused
            .inputs
            .iter()
            .copied()
            .eq(partition.inputs.iter().copied().map(Some))
        || outer.try_value(axes).is_none()
    {
        return Err(invalid());
    }
    let owner = canonical_append_axes(outer, axes)
        .map_err(|reason| format!("outer node {:?} input {slot}: {reason}", fused.id))?;
    Ok((*slot, owner))
}

#[cfg(feature = "resident-kv-diagnostics")]
fn extract_one_row_pair(
    graph: &Graph,
    sites: [(&Node, &Node); 2],
    position: ValueId,
    outer_partition: Option<(&Graph, &Node)>,
) -> std::result::Result<(Graph, AppendPlan, String), String> {
    let mut selected = HashSet::new();
    let mut outputs = Vec::new();
    let mut update_sources = Vec::new();
    let mut shared_axes = None;
    for (writer, reader_cast) in sites {
        let [Some(history), Some(indices), Some(updates)] = writer.inputs.as_slice() else {
            return Err("writer needs history, indices, and updates".into());
        };
        let present = writer.outputs[0].expect("canonical single writer output");
        if graph.value(*history).consumers.uses() != [(writer.id, 0)]
            || graph.value(present).consumers.uses() != [(reader_cast.id, 0)]
            || !graph.inputs.contains(history)
            || !graph.outputs.contains(&present)
        {
            return Err(format!(
                "writer {:?} has unclosed history/present partition edges",
                writer.id
            ));
        }
        let expand =
            producer(graph, *indices, "Expand").ok_or("indices have no canonical Expand")?;
        let [Some(view), Some(size)] = expand.inputs.as_slice() else {
            return Err("Expand needs the position view and size operands".into());
        };
        let unsqueeze =
            producer(graph, *view, "Unsqueeze").ok_or("no canonical position Unsqueeze")?;
        if unsqueeze.inputs.first() != Some(&Some(position)) {
            return Err("writer position does not match the explicitly bound input".into());
        }
        let [_, Some(axes)] = unsqueeze.inputs.as_slice() else {
            return Err("position Unsqueeze needs an exact axes operand".into());
        };
        if shared_axes
            .replace((unsqueeze.id, *axes))
            .is_some_and(|previous| previous != (unsqueeze.id, *axes))
        {
            return Err("K/V writers do not share one Unsqueeze axes binding".into());
        }
        let shape = producer(graph, *size, "Shape").ok_or("Expand size has no canonical Shape")?;
        prove_update_extent(graph, shape, *updates)?;
        let update_node = graph
            .value(*updates)
            .producer
            .ok_or("no original update producer")?;
        let update_node = graph.node(update_node);
        selected.extend([writer.id, expand.id, unsqueeze.id, shape.id, update_node.id]);
        outputs.push(present);
        update_sources.push((update_node, *updates));
    }
    let mut selected: Vec<_> = selected.into_iter().collect();
    selected.sort_unstable_by_key(|id| id.0);
    let mut boundary: Vec<_> = selected
        .iter()
        .flat_map(|&id| graph.node(id).input_values())
        .filter(|&input| {
            !graph
                .value(input)
                .producer
                .is_some_and(|id| selected.contains(&id))
        })
        .collect();
    boundary.sort_unstable_by_key(|id| id.0);
    boundary.dedup();
    let mut append = graph
        .isolate_region(&selected, &boundary, &outputs)
        .map_err(|e| e.to_string())?;
    let (_, axes) = shared_axes.expect("two checked writers");
    let (owner, origin) = if graph.is_constant_initializer(axes) {
        (
            canonical_append_axes(graph, axes)?,
            format!("partition initializer {axes:?}"),
        )
    } else {
        let (outer, fused) = outer_partition.ok_or_else(|| format!(
                "axes {axes:?} are not an immutable partition initializer; supply the original compiled outer binding"
            ))?;
        let (slot, owner) = outer_axes_binding(graph, axes, outer, fused)?;
        (
            owner,
            format!(
                "outer initializer {axes:?} at fused node {:?} input {slot}",
                fused.id
            ),
        )
    };
    append.set_inputs(
        boundary
            .into_iter()
            .filter(|id| *id != axes && !graph.is_constant_initializer(*id))
            .collect(),
    );
    append.set_initializer(axes, owner.clone());
    append
        .validate()
        .map_err(|e| format!("invalid extracted append: {e:?}"))?;
    if let Some(plan) = recognize(&append, DataType::Float16) {
        return Ok((
            append,
            plan,
            format!(
                "proved closed FP16 append for one supplied row (diagnostic only); axes [1,3] from {origin}"
            ),
        ));
    }
    for (node, update) in update_sources {
        if update_source(graph, node, update, DataType::Float16).is_none() {
            return Err(format!(
                "producer {:?} must have an exact FP16 source or an audited equal-shape FP32-to-FP16 Cast for update {update:?}; input dtypes {:?}",
                node.id,
                node.input_values()
                    .map(|id| graph.value(id).tensor_dtype())
                    .collect::<Vec<_>>()
            ));
        }
    }
    let nodes = selected
        .iter()
        .map(|&id| {
            let node = append.node(id);
            let facts = |value| {
                let value = append.value(value);
                (value.id, value.tensor_dtype(), value.tensor_shape())
            };
            format!(
                "{id:?} {} {:?} inputs {:?} outputs {:?}",
                node.op_type,
                node.attributes,
                node.input_values().map(facts).collect::<Vec<_>>(),
                node.output_values().map(facts).collect::<Vec<_>>()
            )
        })
        .collect::<Vec<_>>();
    Err(format!(
        "existing closed paired-append recognizer declined the extracted body; inputs {:?}; nodes {nodes:?}",
        append.inputs
    ))
}

/// Extract one audited original append and its ordered K/V producer input IDs.
#[cfg(feature = "resident-kv-diagnostics")]
pub fn audit_extract_resident_append(
    graph: &Graph,
    attention: NodeId,
    position: ValueId,
    outer_partition: (&Graph, &Node),
) -> std::result::Result<(Graph, [ValueId; 2]), String> {
    let attention = graph
        .try_node(attention)
        .filter(|node| node.is_default_domain() && node.op_type == "Attention")
        .ok_or_else(|| format!("missing original Attention {attention:?}"))?;
    let [_, Some(key), Some(value), _] = attention.inputs.as_slice() else {
        return Err(format!(
            "Attention {:?} needs exact Q/K/V/mask operands",
            attention.id
        ));
    };
    let writer = |operand| -> std::result::Result<_, String> {
        let cast = producer(graph, operand, "Cast").ok_or_else(|| {
            format!(
                "Attention {:?} operand {operand:?} has no original Cast",
                attention.id
            )
        })?;
        let [Some(present)] = cast.inputs.as_slice() else {
            return Err(format!(
                "Attention reader Cast {:?} needs one present input",
                cast.id
            ));
        };
        let scatter = producer(graph, *present, "ScatterElements")
            .ok_or_else(|| format!("present {present:?} has no original ScatterElements"))?;
        Ok((scatter, cast))
    };
    let (append, plan, _) = extract_one_row_pair(
        graph,
        [writer(*key)?, writer(*value)?],
        position,
        Some(outer_partition),
    )?;
    Ok((append, plan.sources))
}

#[cfg(test)]
struct Pair<'a> {
    owners: [Owner<'a>; 2],
    api: &'a AppendApi,
    plan: AppendPlan,
    kernels: [PluginCompiledKernel; 2],
    next: Option<usize>,
    publication: Option<(u64, [Vec<Interval>; 2])>,
}

#[cfg(test)]
impl Pair<'_> {
    fn append(
        &mut self,
        position: (ValueId, &[i64]),
        updates: [(ValueId, &[u8]); 2],
        lose_commit: bool,
    ) -> Result<()> {
        let plan = &self.plan;
        let kernels = &self.kernels;
        let start = self
            .next
            .ok_or_else(|| kernel_error("both resident cache owners are quarantined"))?;
        let end = start
            .checked_add(plan.rows)
            .filter(|&end| end <= plan.shape[2])
            .ok_or_else(|| {
                kernel_error("resident append exceeds capacity; use a fresh larger cache")
            })?;
        if position.0 != plan.position
            || position.1.len() != plan.rows
            || position
                .1
                .iter()
                .zip(start..end)
                .any(|(&actual, expected)| usize::try_from(actual) != Ok(expected))
            || updates.each_ref().map(|binding| binding.0) != plan.sources
        {
            return Err(kernel_error(
                "bind the exact shared contiguous append positions and compiled update ports",
            ));
        }
        let mut tail_shape = plan.shape;
        tail_shape[2] = plan.rows;
        let expected = checked_expected_bytes(DataType::Float32, &tail_shape).ok_or_else(|| {
            kernel_error("resident append update shape exceeds the addressable extent")
        })?;
        if updates.iter().any(|(_, input)| input.len() != expected) {
            return Err(kernel_error(format!(
                "bind both complete update sources; each requires {expected} bytes for {tail_shape:?}"
            )));
        }
        let submission = self
            .publication
            .as_ref()
            .map_or(Some(1), |(previous, _)| previous.checked_add(1))
            .ok_or_else(|| {
                kernel_error("resident append submission counter exhausted; use a fresh cache")
            })?;
        let owners = &self.owners;
        let api = self.api;
        let mut committed = None;
        self.publication = None;
        self.next = None;
        execute_interval_fixture(
            &kernels[0].shared,
            vec![Host(updates[0].1)],
            &plan.shape,
            2,
            start,
            |key, keys| {
                execute_interval_fixture(
                    &kernels[1].shared,
                    vec![Host(updates[1].1)],
                    &plan.shape,
                    2,
                    start,
                    |value, values| {
                        write_pair(
                            api,
                            owners,
                            [key, value],
                            [keys, values],
                            submission,
                            lose_commit,
                        )?;
                        committed = Some((submission, [keys.to_vec(), values.to_vec()]));
                        Ok(())
                    },
                )
            },
        )?;
        self.publication = committed;
        self.next = Some(end);
        Ok(())
    }

    fn read(&self, index: usize) -> Result<Vec<u8>> {
        let (submission, intervals) = self.publication.as_ref().ok_or_else(|| {
            kernel_error("no paired resident append has a published completion receipt")
        })?;
        let owner = &self.owners[index];
        let intervals = &intervals[index];
        let table = owner.api;
        let lease = unsafe {
            (table.acquire_read)(
                owner.ptr,
                owner.generation,
                *submission,
                intervals.as_ptr(),
                intervals.len(),
            )
        };
        if lease.is_null() {
            return Err(kernel_error(
                "provider refused the matching paired resident read lease",
            ));
        }
        let lease = Lease(lease, table.release_read);
        let bind = table.bind_read;
        let unbind = table.unbind_read;
        read_interval_fixture(
            &self.kernels[index].shared,
            Box::new(move |token| {
                if unsafe { bind(token, lease.0) } != 0 {
                    return Err(kernel_error(
                        "provider could not bind the paired resident read lease",
                    ));
                }
                Ok(IntervalFixtureUnbind(
                    Box::new(move || unbind()),
                    Some(Box::new(lease)),
                ))
            }),
        )
    }
}

#[cfg(test)]
fn write_pair(
    api: &AppendApi,
    owners: &[Owner<'_>; 2],
    outputs: [&HostOrtValue; 2],
    intervals: [&[Interval]; 2],
    submission: u64,
    lose_commit: bool,
) -> Result<()> {
    let base = owners[0].api;
    let build = |i: usize, list: &[Interval]| AppendInput {
        owner: owners[i].ptr,
        intervals: list.as_ptr(),
        count: list.len(),
    };
    let enqueue = |inputs: &[AppendInput; 2], lose_commit, raw: &mut *mut c_void| unsafe {
        (api.submit)(
            inputs.as_ptr(),
            ort_api(),
            ptr::from_ref(outputs[0]).cast(),
            ptr::from_ref(outputs[1]).cast(),
            lose_commit,
            raw,
        )
    };
    let mut raw = ptr::null_mut();
    let mut invalid = intervals[1].to_vec();
    invalid[0].start = usize::MAX;
    assert_eq!(
        enqueue(
            &[build(0, intervals[0]), build(1, &invalid)],
            false,
            &mut raw
        ),
        0
    );
    assert!(raw.is_null());
    for owner in owners {
        assert_eq!(unsafe { (base.gate)(owner.ptr, false) }, 0);
    }
    let requests = [build(0, intervals[0]), build(1, intervals[1])];
    let status = enqueue(&requests, lose_commit, &mut raw);
    if raw.is_null() {
        return Err(kernel_error(
            "Metal did not return a receipt for both resident owners",
        ));
    }
    let receipt = Receipt(raw, base);
    let mut matched = true;
    for (index, owner) in owners.iter().enumerate() {
        let expected = intervals[index];
        let mut actual = vec![Interval::default(); expected.len()];
        let (mut allocation, mut accepted) = (0, 0);
        let count = unsafe {
            (api.scope)(
                receipt.0,
                index,
                &mut allocation,
                &mut accepted,
                actual.as_mut_ptr(),
                actual.len(),
            )
        };
        matched &= (allocation, accepted, count) == (owner.generation, submission, expected.len())
            && actual == expected;
        assert!(
            unsafe {
                (base.acquire_read)(
                    owner.ptr,
                    owner.generation,
                    submission,
                    expected.as_ptr(),
                    expected.len(),
                )
            }
            .is_null()
        );
    }
    // Open both gates, but a failed commit report is not a receipt we can publish.
    for owner in owners {
        assert_eq!(unsafe { (base.gate)(owner.ptr, true) }, 0);
    }
    if status != 1 || !matched || unsafe { (base.wait)(receipt.0) } != 0 {
        assert_eq!(enqueue(&requests, false, &mut raw), 0);
        return Err(kernel_error(
            "one Metal completion did not prove both exact append scopes; quarantine both owners",
        ));
    }
    Ok(())
}

#[cfg(test)]
fn graph() -> Graph {
    paired_scatter_graph(DataType::Float32, [2, 3, 2])
}

#[cfg(test)]
pub(super) fn paired_scatter_graph(dtype: DataType, geometry: [usize; 3]) -> Graph {
    build_paired_scatter_graph(dtype, geometry, false)
}

#[cfg(test)]
pub(super) fn mixed_paired_scatter_graph(geometry: [usize; 3]) -> Graph {
    build_paired_scatter_graph(DataType::Float16, geometry, true)
}

#[cfg(test)]
fn build_paired_scatter_graph(
    dtype: DataType,
    [heads, capacity, width]: [usize; 3],
    cast_key: bool,
) -> Graph {
    let mut graph = Graph::new();
    graph.opset_imports.insert(String::new(), 18);
    let pos = graph.create_named_value("positions", DataType::Int64, static_shape([1, 1]));
    graph.add_input(pos);
    let axes = graph.create_named_value("axes", DataType::Int64, static_shape([2]));
    graph.set_initializer(
        axes,
        WeightRef::Inline(
            TensorData::from_raw(
                DataType::Int64,
                vec![2],
                [1_i64, 3].map(i64::to_le_bytes).concat(),
            )
            .into(),
        ),
    );
    let view =
        graph.create_named_value("position_view", DataType::Int64, static_shape([1, 1, 1, 1]));
    graph.insert_node(Node::new(
        NodeId(0),
        "Unsqueeze",
        vec![Some(pos), Some(axes)],
        vec![view],
    ));
    for (port, label) in [(0, "key"), (1, "value")] {
        let cast = cast_key && port == 0;
        let mut make =
            |role, dtype, shape| graph.create_named_value(format!("{label}_{role}"), dtype, shape);
        let history = make("history", dtype, static_shape([1, heads, capacity, width]));
        let input = make(
            "input",
            if cast { DataType::Float32 } else { dtype },
            static_shape([1, heads, 1, width]),
        );
        let updates = make("updates", dtype, static_shape([1, heads, 1, width]));
        let shape = make("shape", DataType::Int64, static_shape([4]));
        let indices = make(
            "indices",
            DataType::Int64,
            static_shape([1, heads, 1, width]),
        );
        let out = make("present", dtype, static_shape([1, heads, capacity, width]));
        graph.add_input(history);
        graph.add_input(input);
        graph.add_output(out);
        let id = 1 + 4 * port;
        for (offset, op, inputs, output) in [
            if cast {
                (0, "Cast", vec![Some(input)], updates)
            } else {
                (0, "Add", vec![Some(input), Some(input)], updates)
            },
            (1, "Shape", vec![Some(updates)], shape),
            (2, "Expand", vec![Some(view), Some(shape)], indices),
            (
                3,
                "ScatterElements",
                vec![Some(history), Some(indices), Some(updates)],
                out,
            ),
        ] {
            let mut node = Node::new(NodeId(id + offset), op, inputs, vec![output]);
            if offset == 0 && cast {
                node.attributes
                    .insert("to".into(), Attribute::Int(i64::from(dtype.to_onnx())));
            }
            if offset == 3 {
                node.attributes.insert("axis".into(), Attribute::Int(2));
            }
            graph.insert_node(node);
        }
    }
    graph
}

#[test]
fn canonical_pair_keeps_independent_input_dtypes_and_rejects_unproven_casts() {
    let mut body = mixed_paired_scatter_graph([2, 3, 2]);
    body.validate().unwrap();
    let plan = recognize(&body, DataType::Float16).unwrap();
    assert_eq!(
        plan.updates
            .each_ref()
            .map(|graph| graph.value(graph.inputs[0]).tensor_dtype()),
        [Some(DataType::Float32), Some(DataType::Float16)]
    );
    assert!(
        plan.updates
            .iter()
            .all(|g| g.value(g.outputs[0]).tensor_dtype() == Some(DataType::Float16))
    );
    let mut wrong_target = body.clone();
    wrong_target.node_mut(NodeId(1)).attributes.insert(
        "to".into(),
        Attribute::Int(i64::from(DataType::Float32.to_onnx())),
    );
    assert!(recognize(&wrong_target, DataType::Float16).is_none());
    body.value_mut(plan.sources[0]).dtype = DataType::Float64;
    assert!(recognize(&body, DataType::Float16).is_none());
}

#[test]
fn canonical_pair_requires_shared_positions_and_full_width() {
    let model = graph();
    assert!(recognize(&model, DataType::Float32).is_some());
    let mut partial_axis = model.clone();
    partial_axis
        .node_mut(NodeId(8))
        .attributes
        .insert("axis".into(), Attribute::Int(3));
    assert!(recognize(&partial_axis, DataType::Float32).is_none());
    let mut other_pos = model;
    let other =
        other_pos.create_named_value("different_positions", DataType::Int64, static_shape([1, 1]));
    other_pos.add_input(other);
    let view = other_pos.create_value(DataType::Int64, static_shape([1, 1, 1, 1]));
    let axes = other_pos.node(NodeId(0)).inputs[1];
    other_pos.insert_node(Node::new(
        NodeId(9),
        "Unsqueeze",
        vec![Some(other), axes],
        vec![view],
    ));
    other_pos.replace_input(NodeId(7), 0, Some(view));
    assert!(recognize(&other_pos, DataType::Float32).is_none());
}

#[test]
fn canonical_pair_accepts_shared_shape_of_distinct_static_source() {
    let mut model = paired_scatter_graph(DataType::Float16, [2, 3, 2]);
    let source = model.node(NodeId(1)).inputs[0];
    let indices = model.node(NodeId(4)).inputs[1];
    let expected = [NodeId(4), NodeId(8)].map(|id| model.node(id).inputs[2].unwrap());
    model.replace_input(NodeId(2), 0, source);
    model.replace_input(NodeId(8), 1, indices);
    model.remove_nodes(&[NodeId(6), NodeId(7)]);
    model.validate().unwrap();
    let plan = recognize(&model, DataType::Float16).expect("equal static update extents");
    assert_eq!(
        plan.updates.map(|graph| graph.outputs[0]),
        expected,
        "the extent source must not change the exact executed update ports"
    );
}

#[test]
fn canonical_pair_rejects_unproven_extent_or_additional_history_use() {
    let mut model = graph();
    let add_extent = |model: &mut Graph, width| {
        let dims = [1, 2, 1, width];
        let extent = model.create_value(DataType::Uint8, static_shape(dims));
        model.set_initializer(
            extent,
            WeightRef::Inline(
                TensorData::from_raw(DataType::Uint8, dims.to_vec(), vec![0; 2 * width]).into(),
            ),
        );
        extent
    };
    let exact = add_extent(&mut model, 2);
    model.replace_input(NodeId(2), 0, Some(exact));
    assert!(recognize(&model, DataType::Float32).is_some());
    let extent = add_extent(&mut model, 3);
    model.replace_input(NodeId(2), 0, Some(extent));
    assert!(recognize(&model, DataType::Float32).is_none());
    let symbol = model.intern_symbol("width");
    model.value_mut(extent).shape[3] = Dim::Symbolic(symbol);
    assert!(recognize(&model, DataType::Float32).is_none());
    model.mark_value_shape_unknown(extent);
    assert!(recognize(&model, DataType::Float32).is_none());

    let mut extra_reader = paired_scatter_graph(DataType::Float32, [2, 1, 2]);
    let history = extra_reader.node(NodeId(4)).inputs[0];
    extra_reader.replace_input(NodeId(2), 0, history);
    assert!(recognize(&extra_reader, DataType::Float32).is_none());
}

#[cfg(feature = "resident-kv-diagnostics")]
#[test]
fn canonical_pair_diagnostic_reports_each_original_reader_edge() {
    let mut body = paired_scatter_graph(DataType::Float16, [2, 3, 2]);
    let [key, value] = [NodeId(4), NodeId(8)].map(|writer| {
        let present = body.node(writer).outputs[0];
        let cast = body.create_value(DataType::Float32, static_shape([1, 2, 3, 2]));
        body.insert_node(Node::new(NodeId(0), "Cast", vec![present], vec![cast]));
        cast
    });
    let result = body.create_value(DataType::Float32, static_shape([1, 2, 1, 2]));
    let attention = body.insert_node(Node::new(
        NodeId(0),
        "Attention",
        vec![None, Some(key), Some(value), None],
        vec![result],
    ));
    let report = audit_resident_update_extents(&body, None, None);
    assert_eq!(report.len(), 1);
    assert_eq!(report[0].matches("exact extent proved").count(), 2);
    let position = body.inputs[0];
    assert!(
        audit_resident_update_extents(&body, Some(position), None)[0]
            .contains("proved closed FP16 append")
    );

    let axes = body.node(NodeId(0)).inputs[1].unwrap();
    let mut outer = body.clone();
    let mut partition = body.clone();
    partition.add_input(axes);
    let fused = outer.insert_node(Node::new(
        NodeId(0),
        "Fused",
        partition.inputs.iter().copied().map(Some).collect(),
        vec![],
    ));
    let report = |partition: &Graph, outer: &Graph| {
        audit_resident_update_extents(partition, Some(position), Some((outer, outer.node(fused))))
            .remove(0)
    };
    let proof = report(&partition, &outer);
    assert!(proof.contains("proved closed FP16 append"), "{proof}");
    assert!(proof.contains(&format!("outer initializer {axes:?}")));
    assert!(partition.inputs.contains(&axes));
    let (append, sources) =
        audit_extract_resident_append(&partition, attention, position, (&outer, outer.node(fused)))
            .unwrap();
    assert_eq!(
        sources,
        [NodeId(1), NodeId(5)].map(|id| partition.node(id).inputs[0].unwrap())
    );
    assert!(recognize(&append, DataType::Float16).is_some());
    let mut no_origin = outer.clone();
    no_origin.initializers.remove(&axes);
    assert!(report(&partition, &no_origin).contains("immutable inline INT64"));
    let mut overridable = outer.clone();
    overridable.add_input(axes);
    assert!(report(&partition, &overridable).contains("immutable inline INT64"));
    for (dtype, bytes) in [
        (DataType::Int64, [3_i64, 1].map(i64::to_le_bytes).concat()),
        (DataType::Int32, [1_i32, 3].map(i32::to_le_bytes).concat()),
    ] {
        let mut malformed = outer.clone();
        malformed.set_initializer(
            axes,
            WeightRef::Inline(std::sync::Arc::new(TensorData::from_raw(
                dtype,
                vec![2],
                bytes,
            ))),
        );
        assert!(report(&partition, &malformed).contains("immutable inline INT64"));
    }
    let mut wrong_slot = outer.clone();
    wrong_slot.replace_input(fused, partition.inputs.len() - 1, Some(position));
    assert!(report(&partition, &wrong_slot).contains("exact input-slot binding"));
    assert!(
        audit_extract_resident_append(
            &partition,
            attention,
            position,
            (&wrong_slot, wrong_slot.node(fused))
        )
        .is_err()
    );
    let mut split = partition.clone();
    let separate_axes = split.create_value(DataType::Int64, static_shape([2]));
    split.set_initializer(separate_axes, outer.initializers[&axes].clone());
    let separate_view = split.create_value(DataType::Int64, static_shape([1, 1, 1, 1]));
    split.insert_node(Node::new(
        NodeId(0),
        "Unsqueeze",
        vec![Some(position), Some(separate_axes)],
        vec![separate_view],
    ));
    split.replace_input(NodeId(7), 0, Some(separate_view));
    assert!(report(&split, &outer).contains("do not share one Unsqueeze axes binding"));

    let update = body.node(NodeId(8)).inputs[2].unwrap();
    let unresolved = body.intern_symbol("unresolved_width");
    body.value_mut(update).shape[3] = Dim::Symbolic(unresolved);
    let report = audit_resident_update_extents(&body, None, None);
    assert_eq!(report[0].matches("exact extent proved").count(), 1);
    assert!(report[0].contains("Shape operand lacks a static BNSH extent"));
    assert!(report[0].contains("unresolved_width"));
}

#[test]
#[ignore = "requires NXRT_MLX_OLD_PLUGIN_PATH and real Metal"]
fn mlx_native_ordinary_scatter_without_paired_append() {
    use crate::{DevicePtr, DevicePtrMut, Kernel, TensorMut, TensorView};
    use onnx_runtime_ir::DeviceId;

    let path = std::env::var_os("NXRT_MLX_OLD_PLUGIN_PATH").expect("set old plugin path");
    let library = unsafe {
        PluginLibrary::open(Path::new(&path))
            .unwrap()
            .with_device_execution()
    };
    let mut body = graph();
    let [pos, history, input, ..] = body.inputs.as_slice() else {
        unreachable!()
    };
    // The claimed boundary follows first use: Unsqueeze, Add, then Scatter.
    let ports = [*pos, *input, *history];
    let axes = body.node(NodeId(0)).inputs[1].unwrap();
    body.set_initializer(
        axes,
        WeightRef::Inline(
            TensorData::from_raw(
                DataType::Int64,
                vec![2],
                [0_i64, 3].map(i64::to_le_bytes).concat(),
            )
            .into(),
        ),
    );
    assert!(
        recognize(&body, DataType::Float32).is_none(),
        "ordinary ORT broadcasting is valid but not admitted as BNSH append"
    );
    let mut body = body
        .isolate_region(
            &[NodeId(0), NodeId(1), NodeId(2), NodeId(3), NodeId(4)],
            &[ports[0], ports[1], ports[2], axes],
            &body.outputs[..1],
        )
        .unwrap();
    body.set_inputs(ports.to_vec());
    let (_, kernel) = PluginExecutionPlan::compile_tensor_body(
        &body,
        None,
        &library,
        None,
        "ordinary unprojected ScatterElements",
        interval_fixture_provider(),
    )
    .unwrap();
    let image = &kernel.shared.runtime.lib;
    assert!(
        unsafe {
            image
                .library()
                .get::<unsafe extern "C" fn() -> *const AppendApi>(APPEND)
        }
        .is_err()
    );
    let position = [1_i64];
    let history = [91.0_f32; 12];
    let source = [1.0_f32, 2.0, 3.0, 4.0];
    let shape = [1, 2, 3, 2];
    let strides = [12, 6, 2, 1];
    let inputs = [
        TensorView::new(
            DevicePtr(position.as_ptr().cast()),
            DataType::Int64,
            &[1, 1],
            &[1, 1],
            DeviceId::cpu(),
        ),
        TensorView::new(
            DevicePtr(source.as_ptr().cast()),
            DataType::Float32,
            &[1, 2, 1, 2],
            &[4, 2, 2, 1],
            DeviceId::cpu(),
        ),
        TensorView::new(
            DevicePtr(history.as_ptr().cast()),
            DataType::Float32,
            &shape,
            &strides,
            DeviceId::cpu(),
        ),
    ];
    let mut actual = [0.0_f32; 12];
    let mut output = [TensorMut::new(
        DevicePtrMut(actual.as_mut_ptr().cast()),
        DataType::Float32,
        &shape,
        &strides,
        DeviceId::cpu(),
    )];
    kernel.execute(&inputs, &mut output).unwrap();
    assert_eq!(
        actual,
        [
            91.0, 91.0, 2.0, 4.0, 91.0, 91.0, 91.0, 91.0, 6.0, 8.0, 91.0, 91.0
        ]
    );
}

#[test]
#[ignore = "requires the paired fixture MLX dylib, device tensors and real Metal"]
fn mlx_native_onnx_resident_paired_append_lifecycle() {
    let path = std::env::var_os("NXRT_MLX_PLUGIN_PATH").expect("set paired fixture plugin path");
    let library = unsafe {
        PluginLibrary::open(Path::new(&path))
            .unwrap()
            .with_device_execution()
    };
    let plan = recognize(&graph(), DataType::Float32).unwrap();
    let kernels = plan.updates.each_ref().map(|updates| {
        let (claim, compiled) = PluginExecutionPlan::compile_tensor_body(
            updates,
            None,
            &library,
            None,
            "paired resident update producer",
            interval_fixture_provider(),
        )
        .unwrap();
        assert_eq!(claim.node_ids.len(), 1);
        compiled
    });
    let image = std::sync::Arc::clone(&kernels[0].shared.runtime.lib);
    assert!(std::sync::Arc::ptr_eq(
        &image,
        &kernels[1].shared.runtime.lib
    ));
    let base = unsafe {
        image
            .library()
            .get::<unsafe extern "C" fn() -> *const BaseApi>(BASE)
            .unwrap()()
        .as_ref()
    }
    .unwrap();
    let api = unsafe {
        image
            .library()
            .get::<unsafe extern "C" fn() -> *const AppendApi>(APPEND)
            .unwrap()()
        .as_ref()
    }
    .unwrap();
    let (position, sources) = (plan.position, plan.sources);
    let capacity = checked_expected_bytes(DataType::Float32, &plan.shape).unwrap();
    let mut pair = Pair {
        owners: std::array::from_fn(|_| {
            let mut generation = 0;
            let ptr = unsafe { (base.create)(capacity, &mut generation) };
            assert!(!ptr.is_null());
            Owner {
                ptr,
                generation,
                api: base,
            }
        }),
        api,
        plan,
        kernels,
        next: Some(0),
        publication: None,
    };
    let data = [
        [1.0_f32, 2.0, 3.0, 4.0],
        [5.0, 6.0, 7.0, 8.0],
        [9.0, 10.0, 11.0, 12.0],
        [13.0, 14.0, 15.0, 16.0],
    ]
    .map(|values| values.map(f32::to_ne_bytes).concat());
    let bindings = |first: usize| {
        [
            (sources[0], data[first].as_slice()),
            (sources[1], data[first + 1].as_slice()),
        ]
    };
    assert!(pair.append((position, &[1]), bindings(0), false).is_err());
    for (row, first) in [(0, 0), (1, 2)] {
        let mut short_value = bindings(first);
        short_value[1].1 = &short_value[1].1[..4];
        assert!(pair.append((position, &[row]), short_value, false).is_err());
        pair.append((position, &[row]), bindings(first), false)
            .unwrap();
        for index in 0..2 {
            let bytes = pair.read(index).unwrap();
            let actual = bytes
                .chunks_exact(4)
                .map(|lane| f32::from_ne_bytes(lane.try_into().unwrap()))
                .collect::<Vec<_>>();
            let expected = data[first + index]
                .chunks_exact(4)
                .map(|lane| 4.0 * f32::from_ne_bytes(lane.try_into().unwrap()))
                .collect::<Vec<_>>();
            assert_eq!(actual, expected);
        }
    }
    for (index, owner) in pair.owners.iter().enumerate() {
        let mut snapshot = [0.0_f32; 12];
        assert_eq!(
            unsafe { (base.snapshot)(owner.ptr, snapshot.as_mut_ptr().cast(), 48) },
            0
        );
        let delta = 8.0 * index as f32;
        assert_eq!(
            snapshot,
            [
                2.0 + delta,
                4.0 + delta,
                18.0 + delta,
                20.0 + delta,
                91.0,
                91.0,
                6.0 + delta,
                8.0 + delta,
                22.0 + delta,
                24.0 + delta,
                91.0,
                91.0
            ]
        );
    }
    let error = pair
        .append((position, &[2]), bindings(0), true)
        .unwrap_err();
    assert!(error.to_string().contains("quarantined"), "{error}");
    assert!(pair.append((position, &[2]), bindings(0), false).is_err());
    for (index, owner) in pair.owners.iter().enumerate() {
        assert!(pair.read(index).is_err());
        let mut snapshot = [73.0_f32; 12];
        assert_ne!(
            unsafe { (base.snapshot)(owner.ptr, snapshot.as_mut_ptr().cast(), 48) },
            0
        );
        assert_eq!(snapshot, [73.0; 12]);
    }
}
