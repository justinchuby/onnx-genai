//! Convex (acyclic) subgraph partitioning and QNN graph compilation into a [`QnnSharedContext`].

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use nxrt_ir::graph_rewrite::InitializerResolver;
use nxrt_ir::{Graph, NodeId, ValueId};

use crate::error::{QnnError, Result};
use crate::ffi::{
    QNN_SUCCESS, QNN_TENSOR_TYPE_APP_READ, QNN_TENSOR_TYPE_APP_WRITE, QNN_TENSOR_TYPE_NATIVE,
    QNN_TENSOR_TYPE_STATIC, Qnn_DataType_t, Qnn_GraphHandle_t, Qnn_TensorType_t, qnn_tensor_id,
};
use crate::kernel::QnnCompiledGraphKernel;
use crate::lowering::{
    LoweredTensor, LoweredUnit, OwnedQnnOpConfig, lower_graph_candidates, onnx_to_qnn_dtype,
    read_initializer_bytes, require_static_dims,
};
use crate::shared_context::{IoTensorSpec, OwnedQnnTensor, QnnSharedContext, QuantEncoding};

/// One convex, acyclic partition of ONNX nodes validated against the QNN backend.
#[derive(Clone, Debug)]
pub struct QnnPartition {
    /// Topological order of ONNX `NodeId`s replaced by this partition.
    pub node_ids: Vec<NodeId>,
    /// Ordered lowered units inside this partition.
    pub units: Vec<LoweredUnit>,
    /// Runtime (non-initializer) boundary input `ValueId`s in deterministic order.
    pub input_values: Vec<ValueId>,
    /// Boundary output `ValueId`s (consumed outside the partition or graph outputs).
    pub output_values: Vec<ValueId>,
}

/// Partition `graph` into maximal convex subgraphs of QNN-validated units.
///
/// If `allow_partial` is `false`, returns an actionable error on the first unsupported node.
pub fn partition_graph(
    shared_context: &QnnSharedContext,
    graph: &Graph,
    resolver: Option<&dyn InitializerResolver>,
    allow_partial: bool,
) -> Result<Vec<QnnPartition>> {
    let runtime = shared_context.runtime();
    let mut candidates = lower_graph_candidates(runtime, graph, resolver);
    let topo = graph
        .topological_order()
        .map_err(|err| QnnError::InvalidConfig {
            field: "graph",
            reason: format!("graph is not a valid DAG: {err}"),
        })?;

    // Map each consumed ONNX node -> its owning unit index.
    let mut accepted_units: Vec<LoweredUnit> = Vec::new();
    let mut node_to_unit: HashMap<NodeId, usize> = HashMap::new();
    let mut first_error: Option<QnnError> = None;

    for &nid in &topo {
        if node_to_unit.contains_key(&nid) {
            continue;
        }
        match candidates.remove(&nid) {
            Some(Ok(unit)) => {
                // Ensure none of `unit.consumed_nodes` was already assigned.
                if unit
                    .consumed_nodes
                    .iter()
                    .any(|cid| node_to_unit.contains_key(cid))
                {
                    continue;
                }
                let idx = accepted_units.len();
                for &cid in &unit.consumed_nodes {
                    node_to_unit.insert(cid, idx);
                }
                accepted_units.push(unit);
            }
            Some(Err(err)) if !allow_partial && first_error.is_none() => {
                let node = graph.node(nid);
                first_error = Some(QnnError::UnsupportedOp {
                    backend: runtime.backend(),
                    node: node.name.clone(),
                    domain: node.domain().to_string(),
                    op_type: node.op_type.clone(),
                    reason: err.to_string(),
                });
            }
            Some(Err(_)) | None => {
                // Either partial partitioning is enabled (unclaimed node falls back to CPU)
                // or node was consumed by a fused unit anchored later in `topo`.
            }
        }
    }

    if !allow_partial {
        if let Some(err) = first_error {
            return Err(err);
        }
        if let Some(&uncovered) = topo.iter().find(|nid| !node_to_unit.contains_key(nid)) {
            let node = graph.node(uncovered);
            return Err(QnnError::UnsupportedOp {
                backend: runtime.backend(),
                node: node.name.clone(),
                domain: node.domain().to_string(),
                op_type: node.op_type.clone(),
                reason: "node was not claimed by QNN EP and CPU fallback is disabled".into(),
            });
        }
    }

    if accepted_units.is_empty() {
        return Ok(Vec::new());
    }

    let mut remaining: Vec<usize> = accepted_units
        .iter()
        .map(|unit| unit.consumed_nodes.len())
        .collect();

    // Fast path: if every node in the graph is supported, emit ONE whole-graph partition.
    // Emit each (possibly multi-node fused) unit at the topological position of its LAST
    // consumed node so every external producer of every consumed node is guaranteed to
    // precede the unit in QNN `QnnGraph_addNode` order.
    if node_to_unit.len() == topo.len() {
        let mut ordered_units = Vec::with_capacity(accepted_units.len());
        let mut units: Vec<_> = accepted_units.into_iter().map(Some).collect();
        for &nid in &topo {
            let uid = node_to_unit[&nid];
            remaining[uid] -= 1;
            if remaining[uid] == 0 {
                ordered_units.push(units[uid].take().expect("emit each lowered unit once"));
            }
        }
        let partition = build_partition(graph, topo, ordered_units);
        return Ok(vec![partition]);
    }

    // General convex (acyclic) partitioning when some nodes stay on CPU fallback:
    // A node `u` is marked "blocked_by_unclaimed" if there is a path from an unclaimed
    // node to `u` that starts after another claimed node, which prevents merging across
    // unclaimed nodes in a way that would introduce a cycle.
    // Assign each node a monotonic "epoch" incremented whenever we cross an unclaimed node:
    // all claimed nodes in the same topological epoch with no intervening unclaimed dependency
    // form a guaranteed-convex partition.
    let mut node_epoch: HashMap<NodeId, usize> = HashMap::new();
    for &nid in &topo {
        let node = graph.node(nid);
        let max_pred_epoch = node
            .input_values()
            .filter_map(|vid| graph.value(vid).producer())
            .filter_map(|pid| node_epoch.get(&pid).copied())
            .max()
            .unwrap_or(0);
        let is_claimed = node_to_unit.contains_key(&nid);
        let epoch = if is_claimed {
            // Claimed nodes occupy even epochs (0, 2, 4, ...).
            if max_pred_epoch % 2 == 0 {
                max_pred_epoch
            } else {
                max_pred_epoch + 1
            }
        } else {
            // Unclaimed nodes occupy odd epochs (1, 3, 5, ...).
            if max_pred_epoch % 2 == 1 {
                max_pred_epoch
            } else {
                max_pred_epoch + 1
            }
        };
        node_epoch.insert(nid, epoch);
    }

    // Keep multi-node fused units pinned to their maximum constituent epoch so no fused unit
    // is ever split across partitions.
    let mut unit_epoch: Vec<usize> = vec![0; accepted_units.len()];
    for (uid, unit) in accepted_units.iter().enumerate() {
        let ep = unit
            .consumed_nodes
            .iter()
            .filter_map(|nid| node_epoch.get(nid).copied())
            .max()
            .unwrap_or(0);
        unit_epoch[uid] = ep;
    }

    let mut by_epoch: HashMap<usize, (Vec<NodeId>, Vec<LoweredUnit>)> = HashMap::new();
    let mut units: Vec<_> = accepted_units.into_iter().map(Some).collect();
    for &nid in &topo {
        let Some(&uid) = node_to_unit.get(&nid) else {
            continue;
        };
        let ep = unit_epoch[uid];
        let entry = by_epoch.entry(ep).or_default();
        entry.0.push(nid);
        remaining[uid] -= 1;
        if remaining[uid] == 0 {
            entry
                .1
                .push(units[uid].take().expect("emit each lowered unit once"));
        }
    }

    let mut epochs: Vec<usize> = by_epoch.keys().copied().collect();
    epochs.sort_unstable();
    let partitions = epochs
        .into_iter()
        .map(|ep| {
            let (node_ids, units) = by_epoch.remove(&ep).unwrap();
            build_partition(graph, node_ids, units)
        })
        .collect();
    Ok(partitions)
}

fn build_partition(graph: &Graph, node_ids: Vec<NodeId>, units: Vec<LoweredUnit>) -> QnnPartition {
    let member_set: HashSet<NodeId> = node_ids.iter().copied().collect();
    let graph_outputs: HashSet<ValueId> = graph.outputs().iter().copied().collect();

    let mut input_values = Vec::new();
    let mut seen_inputs = HashSet::new();
    let mut output_values = Vec::new();
    let mut seen_outputs = HashSet::new();

    // Collect runtime boundary inputs (preserving graph input order first when possible).
    let mut produced_inside = HashSet::new();
    for &nid in &node_ids {
        for vid in graph.node(nid).output_values() {
            produced_inside.insert(vid);
        }
    }

    // Check which external runtime inputs are actually referenced by lowered QNN ops
    // (skipping consumed constant initializers like Reshape shapes or DQ scales/weights).
    let mut referenced_onnx_inputs = HashSet::new();
    for unit in &units {
        for op in &unit.ops {
            for t in &op.inputs {
                if let LoweredTensor::OnnxValue { value_id, .. } = t {
                    referenced_onnx_inputs.insert(*value_id);
                }
            }
        }
    }

    for &gin in graph.inputs() {
        if referenced_onnx_inputs.contains(&gin)
            && !produced_inside.contains(&gin)
            && !graph.initializers().contains_key(&gin)
            && seen_inputs.insert(gin)
        {
            input_values.push(gin);
        }
    }
    for &nid in &node_ids {
        for vid in graph.node(nid).input_values() {
            if referenced_onnx_inputs.contains(&vid)
                && !produced_inside.contains(&vid)
                && !graph.initializers().contains_key(&vid)
                && seen_inputs.insert(vid)
            {
                input_values.push(vid);
            }
        }
    }

    // Collect lexical captures by nodes outside this partition so captured values are
    // exported across the partition boundary instead of being dropped.
    let externally_captured: HashSet<ValueId> = graph
        .captured_inputs_by_node()
        .into_iter()
        .filter(|(nid, _)| !member_set.contains(nid))
        .flat_map(|(_, vids)| vids)
        .collect();

    // Collect boundary outputs (preserving graph output order first when possible).
    let is_boundary_output = |vid: ValueId| -> bool {
        if !produced_inside.contains(&vid) {
            return false;
        }
        if graph_outputs.contains(&vid) || externally_captured.contains(&vid) {
            return true;
        }
        graph
            .consumers(vid)
            .iter()
            .any(|cid| !member_set.contains(cid))
    };

    for &gout in graph.outputs() {
        if is_boundary_output(gout) && seen_outputs.insert(gout) {
            output_values.push(gout);
        }
    }
    for &nid in &node_ids {
        for vid in graph.node(nid).output_values() {
            if is_boundary_output(vid) && seen_outputs.insert(vid) {
                output_values.push(vid);
            }
        }
    }

    QnnPartition {
        node_ids,
        units,
        input_values,
        output_values,
    }
}

/// Registered tensor metadata inside a QNN graph being compiled.
#[derive(Clone, Debug)]
struct CreatedTensorRef {
    id: u32,
    name: String,
    tensor_type: Qnn_TensorType_t,
    data_type: Qnn_DataType_t,
    dims: Vec<u32>,
    quant: QuantEncoding,
}

/// Compile one [`QnnPartition`] into a live QNN graph inside `shared_context`, deduplicating
/// all static weights across sessions via [`QnnSharedContext::get_or_register_weight`] and
/// returning an executable [`QnnCompiledGraphKernel`].
pub fn compile_partition(
    shared_context: &Arc<QnnSharedContext>,
    graph: &Graph,
    resolver: Option<&dyn InitializerResolver>,
    partition: &QnnPartition,
    graph_name: String,
) -> Result<QnnCompiledGraphKernel> {
    let runtime = shared_context.runtime();
    let backend = runtime.backend();
    let vtable = runtime.vtable();

    let create_graph_tensor =
        vtable
            .tensorCreateGraphTensor
            .ok_or(QnnError::MissingVtableEntry {
                backend,
                entry: "tensorCreateGraphTensor",
            })?;
    let add_node_fn = vtable.graphAddNode.ok_or(QnnError::MissingVtableEntry {
        backend,
        entry: "graphAddNode",
    })?;
    let finalize_fn = vtable.graphFinalize.ok_or(QnnError::MissingVtableEntry {
        backend,
        entry: "graphFinalize",
    })?;

    let graph_handle: Qnn_GraphHandle_t = shared_context.create_graph(&graph_name)?;

    let boundary_inputs: HashSet<ValueId> = partition.input_values.iter().copied().collect();
    let boundary_outputs: HashSet<ValueId> = partition.output_values.iter().copied().collect();

    // Pre-scan quantization encodings for ONNX values (so boundary or intermediate quantized
    // values keep their fixed-point QNN dtype + encoding). Reject partitions where two
    // consumers require incompatible `(data_type, QuantEncoding)` descriptors for the same
    // ONNX value instead of silently substituting the first encoding.
    let mut onnx_value_specs: HashMap<ValueId, (Qnn_DataType_t, Vec<u32>, QuantEncoding)> =
        HashMap::new();
    for unit in &partition.units {
        for op in &unit.ops {
            for t in op.inputs.iter().chain(op.outputs.iter()) {
                if let LoweredTensor::OnnxValue {
                    value_id,
                    data_type,
                    dims,
                    quant,
                } = t
                {
                    if let Some((prev_dt, prev_dims, prev_quant)) = onnx_value_specs.get(value_id) {
                        if *prev_dt != *data_type || prev_dims != dims || *prev_quant != *quant {
                            return Err(QnnError::UnsupportedOp {
                                backend,
                                node: op.name.clone(),
                                domain: String::new(),
                                op_type: op.qnn_op_type.to_string(),
                                reason: format!(
                                    "conflicting QNN tensor encodings for ONNX value v{}: existing (dtype=0x{:x}, dims={prev_dims:?}, quant={prev_quant:?}) vs new (dtype=0x{:x}, dims={dims:?}, quant={quant:?}); insert an explicit requantize or split the partition",
                                    value_id.0, prev_dt, data_type
                                ),
                            });
                        }
                    } else {
                        onnx_value_specs
                            .insert(*value_id, (*data_type, dims.clone(), quant.clone()));
                    }
                }
            }
        }
    }

    let mut onnx_tensors: HashMap<ValueId, CreatedTensorRef> = HashMap::new();
    let mut internal_tensors: HashMap<String, CreatedTensorRef> = HashMap::new();
    let mut graph_local_weights: HashMap<crate::shared_context::WeightId, CreatedTensorRef> =
        HashMap::new();
    // Keep all tensor & op descriptors registered into `graph_handle` pinned on the heap
    // until after `QnnGraph_finalize` finishes, since Qualcomm HTP retains pointers inside
    // nested quantization structs (such as `Qnn_BlockwiseExpansion_t::blocksScale8`) across
    // `QnnTensor_createGraphTensor` -> `QnnGraph_addNode` -> `QnnGraph_finalize`.
    let mut pinned_tensors: Vec<Box<OwnedQnnTensor>> = Vec::new();
    let mut pinned_ops: Vec<OwnedQnnOpConfig> = Vec::new();

    // 1. Register boundary inputs (`QNN_TENSOR_TYPE_APP_WRITE`) in exact partition input order.
    let mut io_inputs: Vec<IoTensorSpec> = Vec::with_capacity(partition.input_values.len());
    for (slot, &vid) in partition.input_values.iter().enumerate() {
        let val = graph.value(vid);
        let onnx_name = val
            .name
            .clone()
            .unwrap_or_else(|| format!("in_{slot}_v{}", vid.0));
        let (qnn_dt, dims, quant) = match onnx_value_specs.get(&vid) {
            Some(spec) => spec.clone(),
            None => (
                onnx_to_qnn_dtype(val.dtype()).ok_or_else(|| QnnError::InvalidConfig {
                    field: "input.dtype",
                    reason: format!("unsupported boundary input dtype {:?}", val.dtype()),
                })?,
                require_static_dims(backend, graph, vid)?,
                QuantEncoding::None,
            ),
        };
        let qnn_name = format!("{graph_name}_in_{slot}_v{}", vid.0);
        let mut owned = OwnedQnnTensor::new(
            0,
            &qnn_name,
            QNN_TENSOR_TYPE_APP_WRITE,
            qnn_dt,
            &dims,
            &quant,
            None,
        )?;
        let mut raw = owned.to_raw_tensor();
        // SAFETY: `owned` stays pinned for the synchronous `tensorCreateGraphTensor` call.
        let status = unsafe { create_graph_tensor(graph_handle, &mut raw) };
        if status != QNN_SUCCESS {
            return Err(QnnError::from_status(
                backend,
                "QnnTensor_createGraphTensor(APP_WRITE)",
                status,
                format!(
                    "input '{onnx_name}': {}",
                    runtime.format_error_detail(status)
                ),
            ));
        }
        // SAFETY: V1 tensor updated by QNN with assigned ID.
        let id = unsafe { qnn_tensor_id(&raw) };
        pinned_tensors.push(Box::new(owned));
        onnx_tensors.insert(
            vid,
            CreatedTensorRef {
                id,
                name: qnn_name.clone(),
                tensor_type: QNN_TENSOR_TYPE_APP_WRITE,
                data_type: qnn_dt,
                dims: dims.clone(),
                quant: quant.clone(),
            },
        );
        io_inputs.push(IoTensorSpec::new(
            id, qnn_name, onnx_name, qnn_dt, dims, quant,
        )?);
    }

    // 2. Register boundary outputs (`QNN_TENSOR_TYPE_APP_READ`) in exact partition output order.
    let mut io_outputs: Vec<IoTensorSpec> = Vec::with_capacity(partition.output_values.len());
    for (slot, &vid) in partition.output_values.iter().enumerate() {
        let val = graph.value(vid);
        let onnx_name = val
            .name
            .clone()
            .unwrap_or_else(|| format!("out_{slot}_v{}", vid.0));
        let (qnn_dt, dims, quant) = match onnx_value_specs.get(&vid) {
            Some(spec) => spec.clone(),
            None => (
                onnx_to_qnn_dtype(val.dtype()).ok_or_else(|| QnnError::InvalidConfig {
                    field: "output.dtype",
                    reason: format!("unsupported boundary output dtype {:?}", val.dtype()),
                })?,
                require_static_dims(backend, graph, vid)?,
                QuantEncoding::None,
            ),
        };
        let qnn_name = format!("{graph_name}_out_{slot}_v{}", vid.0);
        let mut owned = OwnedQnnTensor::new(
            0,
            &qnn_name,
            QNN_TENSOR_TYPE_APP_READ,
            qnn_dt,
            &dims,
            &quant,
            None,
        )?;
        let mut raw = owned.to_raw_tensor();
        // SAFETY: `owned` stays pinned for the synchronous call.
        let status = unsafe { create_graph_tensor(graph_handle, &mut raw) };
        if status != QNN_SUCCESS {
            return Err(QnnError::from_status(
                backend,
                "QnnTensor_createGraphTensor(APP_READ)",
                status,
                format!(
                    "output '{onnx_name}': {}",
                    runtime.format_error_detail(status)
                ),
            ));
        }
        // SAFETY: V1 tensor updated by QNN with assigned ID.
        let id = unsafe { qnn_tensor_id(&raw) };
        pinned_tensors.push(Box::new(owned));
        onnx_tensors.insert(
            vid,
            CreatedTensorRef {
                id,
                name: qnn_name.clone(),
                tensor_type: QNN_TENSOR_TYPE_APP_READ,
                data_type: qnn_dt,
                dims: dims.clone(),
                quant: quant.clone(),
            },
        );
        io_outputs.push(IoTensorSpec::new(
            id, qnn_name, onnx_name, qnn_dt, dims, quant,
        )?);
    }

    // Helper to resolve or register any operand tensor (static weights go through
    // `QnnSharedContext::get_or_register_weight` for cross-session deduplication!).
    let mut resolve_tensor = |t: &LoweredTensor| -> Result<OwnedQnnTensor> {
        match t {
            LoweredTensor::OnnxValue {
                value_id,
                data_type,
                dims,
                quant,
            } => {
                if let Some(existing) = onnx_tensors.get(value_id) {
                    return OwnedQnnTensor::new(
                        existing.id,
                        &existing.name,
                        existing.tensor_type,
                        existing.data_type,
                        &existing.dims,
                        &existing.quant,
                        None,
                    );
                }

                // Static initializer weight -> deduplicate via `QnnSharedContext`!
                if let Some(bytes) = read_initializer_bytes(graph, *value_id, resolver) {
                    let (reg, graph_local_backing) =
                        shared_context.register_weight(*data_type, dims, quant, bytes)?;
                    let tref = if reg.is_context_tensor {
                        CreatedTensorRef {
                            id: reg.context_tensor_id,
                            name: reg.qnn_name.clone(),
                            tensor_type: QNN_TENSOR_TYPE_STATIC,
                            data_type: reg.data_type,
                            dims: reg.dims.clone(),
                            quant: reg.quant.clone(),
                        }
                    } else if let Some(existing_local) = graph_local_weights.get(&reg.weight_id) {
                        existing_local.clone()
                    } else {
                        let mut owned_w = match graph_local_backing {
                            Some(owned) => owned,
                            None => Box::new(OwnedQnnTensor::new(
                                0,
                                &reg.qnn_name,
                                QNN_TENSOR_TYPE_STATIC,
                                reg.data_type,
                                &reg.dims,
                                &reg.quant,
                                Some(bytes),
                            )?),
                        };
                        let mut raw = owned_w.to_raw_tensor();
                        // SAFETY: `owned_w` stays heap-pinned in `pinned_tensors` until `QnnGraph_finalize`.
                        let st = unsafe { create_graph_tensor(graph_handle, &mut raw) };
                        if st != QNN_SUCCESS {
                            return Err(QnnError::from_status(
                                backend,
                                "QnnTensor_createGraphTensor(STATIC)",
                                st,
                                runtime.format_error_detail(st),
                            ));
                        }
                        let id = unsafe { qnn_tensor_id(&raw) };
                        pinned_tensors.push(owned_w);
                        let created = CreatedTensorRef {
                            id,
                            name: reg.qnn_name.clone(),
                            tensor_type: QNN_TENSOR_TYPE_STATIC,
                            data_type: reg.data_type,
                            dims: reg.dims.clone(),
                            quant: reg.quant.clone(),
                        };
                        graph_local_weights.insert(reg.weight_id, created.clone());
                        created
                    };
                    onnx_tensors.insert(*value_id, tref.clone());
                    return OwnedQnnTensor::new(
                        tref.id,
                        &tref.name,
                        tref.tensor_type,
                        tref.data_type,
                        &tref.dims,
                        &tref.quant,
                        None,
                    );
                }

                // Native intermediate tensor (`QNN_TENSOR_TYPE_NATIVE`).
                debug_assert!(
                    !boundary_inputs.contains(value_id) && !boundary_outputs.contains(value_id)
                );
                let qnn_name = format!("{graph_name}_native_v{}", value_id.0);
                let mut owned_n = OwnedQnnTensor::new(
                    0,
                    &qnn_name,
                    QNN_TENSOR_TYPE_NATIVE,
                    *data_type,
                    dims,
                    quant,
                    None,
                )?;
                let mut raw = owned_n.to_raw_tensor();
                // SAFETY: `owned_n` stays pinned for the synchronous call.
                let status = unsafe { create_graph_tensor(graph_handle, &mut raw) };
                if status != QNN_SUCCESS {
                    return Err(QnnError::from_status(
                        backend,
                        "QnnTensor_createGraphTensor(NATIVE)",
                        status,
                        format!(
                            "tensor '{qnn_name}': {}",
                            runtime.format_error_detail(status)
                        ),
                    ));
                }
                let id = unsafe { qnn_tensor_id(&raw) };
                owned_n.set_id(id);
                onnx_tensors.insert(
                    *value_id,
                    CreatedTensorRef {
                        id,
                        name: qnn_name,
                        tensor_type: QNN_TENSOR_TYPE_NATIVE,
                        data_type: *data_type,
                        dims: dims.clone(),
                        quant: quant.clone(),
                    },
                );
                Ok(owned_n)
            }
            LoweredTensor::Internal {
                name,
                data_type,
                dims,
                quant,
            } => {
                let full_name = format!("{graph_name}_{name}");
                if let Some(existing) = internal_tensors.get(&full_name) {
                    return OwnedQnnTensor::new(
                        existing.id,
                        &existing.name,
                        existing.tensor_type,
                        existing.data_type,
                        &existing.dims,
                        &existing.quant,
                        None,
                    );
                }
                let mut owned_i = OwnedQnnTensor::new(
                    0,
                    &full_name,
                    QNN_TENSOR_TYPE_NATIVE,
                    *data_type,
                    dims,
                    quant,
                    None,
                )?;
                let mut raw = owned_i.to_raw_tensor();
                // SAFETY: `owned_i` stays pinned for the synchronous call.
                let status = unsafe { create_graph_tensor(graph_handle, &mut raw) };
                if status != QNN_SUCCESS {
                    return Err(QnnError::from_status(
                        backend,
                        "QnnTensor_createGraphTensor(INTERNAL)",
                        status,
                        format!(
                            "internal tensor '{full_name}': {}",
                            runtime.format_error_detail(status)
                        ),
                    ));
                }
                let id = unsafe { qnn_tensor_id(&raw) };
                owned_i.set_id(id);
                internal_tensors.insert(
                    full_name.clone(),
                    CreatedTensorRef {
                        id,
                        name: full_name,
                        tensor_type: QNN_TENSOR_TYPE_NATIVE,
                        data_type: *data_type,
                        dims: dims.clone(),
                        quant: quant.clone(),
                    },
                );
                Ok(owned_i)
            }
            LoweredTensor::StaticConstant {
                data_type,
                dims,
                quant,
                bytes,
                ..
            } => {
                let (reg, graph_local_backing) =
                    shared_context.register_weight(*data_type, dims, quant, bytes)?;
                let tref = if reg.is_context_tensor {
                    CreatedTensorRef {
                        id: reg.context_tensor_id,
                        name: reg.qnn_name.clone(),
                        tensor_type: QNN_TENSOR_TYPE_STATIC,
                        data_type: reg.data_type,
                        dims: reg.dims.clone(),
                        quant: reg.quant.clone(),
                    }
                } else if let Some(existing_local) = graph_local_weights.get(&reg.weight_id) {
                    existing_local.clone()
                } else {
                    let mut owned_w = match graph_local_backing {
                        Some(owned) => owned,
                        None => Box::new(OwnedQnnTensor::new(
                            0,
                            &reg.qnn_name,
                            QNN_TENSOR_TYPE_STATIC,
                            reg.data_type,
                            &reg.dims,
                            &reg.quant,
                            Some(bytes),
                        )?),
                    };
                    let mut raw = owned_w.to_raw_tensor();
                    // SAFETY: `owned_w` stays heap-pinned in `pinned_tensors` until `QnnGraph_finalize`.
                    let st = unsafe { create_graph_tensor(graph_handle, &mut raw) };
                    if st != QNN_SUCCESS {
                        return Err(QnnError::from_status(
                            backend,
                            "QnnTensor_createGraphTensor(STATIC_CONST)",
                            st,
                            runtime.format_error_detail(st),
                        ));
                    }
                    let id = unsafe { qnn_tensor_id(&raw) };
                    pinned_tensors.push(owned_w);
                    let created = CreatedTensorRef {
                        id,
                        name: reg.qnn_name.clone(),
                        tensor_type: QNN_TENSOR_TYPE_STATIC,
                        data_type: reg.data_type,
                        dims: reg.dims.clone(),
                        quant: reg.quant.clone(),
                    };
                    graph_local_weights.insert(reg.weight_id, created.clone());
                    created
                };
                OwnedQnnTensor::new(
                    tref.id,
                    &tref.name,
                    tref.tensor_type,
                    tref.data_type,
                    &tref.dims,
                    &tref.quant,
                    None,
                )
            }
        }
    };

    // 3. Emit every lowered QNN op into `graph_handle` via `QnnGraph_addNode`.
    for unit in &partition.units {
        for op in &unit.ops {
            let scoped_name = format!("{graph_name}_{}", op.name);
            let q_inputs = op
                .inputs
                .iter()
                .map(&mut resolve_tensor)
                .collect::<Result<Vec<_>>>()?;
            let q_outputs = op
                .outputs
                .iter()
                .map(&mut resolve_tensor)
                .collect::<Result<Vec<_>>>()?;

            let mut owned_cfg =
                OwnedQnnOpConfig::build_named(&scoped_name, op, q_inputs, q_outputs)?;
            // SAFETY: `graph_handle` is a live unfinalized graph created on `runtime`.
            unsafe {
                owned_cfg.register_param_tensors(backend, graph_handle, create_graph_tensor)?;
            }
            let status = owned_cfg.with_raw_op_config(|raw_cfg| {
                // SAFETY: `owned_cfg` pins all arrays/CStrings for the synchronous `add_node_fn`.
                unsafe { add_node_fn(graph_handle, raw_cfg) }
            });
            if status != QNN_SUCCESS {
                return Err(QnnError::from_status(
                    backend,
                    "QnnGraph_addNode",
                    status,
                    format!(
                        "op '{}' ({}): {}",
                        scoped_name,
                        op.qnn_op_type,
                        runtime.format_error_detail(status)
                    ),
                ));
            }
            pinned_ops.push(owned_cfg);
        }
    }

    // 4. Finalize the QNN graph (`QnnGraph_finalize`).
    // SAFETY: all nodes, tensors, and nested quant descriptors stay pinned until `finalize_fn` returns.
    let status = unsafe { finalize_fn(graph_handle, std::ptr::null_mut(), std::ptr::null_mut()) };
    drop(pinned_ops);
    drop(pinned_tensors);
    if status != QNN_SUCCESS {
        return Err(QnnError::from_status(
            backend,
            "QnnGraph_finalize",
            status,
            format!(
                "graph '{graph_name}': {}",
                runtime.format_error_detail(status)
            ),
        ));
    }

    // SAFETY: `graph_handle` was created in `shared_context` and just finalized cleanly.
    unsafe {
        shared_context.record_finalized_graph(
            graph_name.clone(),
            graph_handle,
            io_inputs.clone(),
            io_outputs.clone(),
        );
        QnnCompiledGraphKernel::from_raw_handle(
            Arc::clone(shared_context),
            graph_name,
            graph_handle,
            io_inputs,
            io_outputs,
        )
    }
}
