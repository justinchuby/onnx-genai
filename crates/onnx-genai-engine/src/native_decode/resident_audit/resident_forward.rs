use super::{NativeDecodeSession, continuation, forward, schedule};
use anyhow::{Context, ensure};
use onnx_runtime_ep_api::abi::{DiagnosticResidentImage, audit_extract_resident_append};
use onnx_runtime_ir::{
    Attribute, DataType, Dim, Graph, Node, NodeId, TensorData, ValueId, WeightRef, as_static_shape,
    static_shape,
};
use onnx_runtime_session::Tensor;
use serde_json::{Value, json};
use std::{collections::BTreeMap, path::Path, sync::Arc};

fn readers(
    source: &Graph,
    attention: &Node,
    query: ValueId,
    output: ValueId,
    [_, heads, capacity, width]: [usize; 4],
) -> anyhow::Result<(Graph, Graph, Vec<usize>)> {
    let shape = |id| {
        source
            .value(id)
            .tensor_shape()
            .and_then(|dims| as_static_shape(dims))
    };
    let q = shape(query).context("resident Attention requires a static query shape")?;
    ensure!(
        q.len() == 4
            && q[0] == 1
            && q[2] == 1
            && q[3] == width
            && Some(&q) == shape(output).as_ref()
            && [query, output]
                .iter()
                .all(|&id| source.value(id).tensor_dtype() == Some(DataType::Float32)),
        "Attention {:?} must preserve the original one-row FP32 query/output geometry",
        attention.id
    );
    let build = |direct: bool| -> anyhow::Result<Graph> {
        let mut graph = Graph::new();
        graph.opset_imports.insert(
            String::new(),
            if direct {
                *source
                    .opset_imports
                    .get("")
                    .context("original Attention has no default-domain import")?
            } else {
                25
            },
        );
        // The static graph is a v2 binding descriptor only; the sealed reader
        // below is the only graph used to execute attention.
        let rows = if direct { capacity } else { 1 };
        let query =
            graph.create_named_value("q", DataType::Float32, static_shape(q.iter().copied()));
        let output =
            graph.create_named_value("y", DataType::Float32, static_shape(q.iter().copied()));
        let bounds = if direct {
            let end = graph.create_named_value("live_rows", DataType::Int64, static_shape([1]));
            let mut literal = |name, value: i64| {
                let id = graph.create_named_value(name, DataType::Int64, static_shape([1]));
                graph.set_initializer(
                    id,
                    WeightRef::Inline(Arc::new(TensorData::from_raw(
                        DataType::Int64,
                        vec![1],
                        value.to_le_bytes().to_vec(),
                    ))),
                );
                id
            };
            Some((
                end,
                literal("start", 0),
                literal("kv_axis", 2),
                literal("mask_axis", 3),
                Dim::Symbolic(graph.create_symbol(None)),
            ))
        } else {
            None
        };
        let mut ports = Vec::new();
        let mut operands = vec![Some(query)];
        for (name, dtype, target, shape, axis) in [
            (
                "k",
                DataType::Float16,
                DataType::Float32,
                [1, heads, rows, width],
                2,
            ),
            (
                "v",
                DataType::Float16,
                DataType::Float32,
                [1, heads, rows, width],
                2,
            ),
            (
                "visibility",
                DataType::Uint8,
                DataType::Bool,
                [1, 1, 1, rows],
                3,
            ),
        ] {
            let port = graph.create_named_value(name, dtype, static_shape(shape));
            ports.push(port);
            let mut result_shape = static_shape(shape);
            let input = if let Some((end, start, kv_axis, mask_axis, live)) = bounds {
                result_shape[axis] = live;
                let slice = graph.create_value(dtype, result_shape.clone());
                graph.insert_node(Node::new(
                    NodeId(0),
                    "Slice",
                    [
                        port,
                        start,
                        end,
                        if axis == 2 { kv_axis } else { mask_axis },
                    ]
                    .map(Some)
                    .to_vec(),
                    vec![slice],
                ));
                slice
            } else {
                port
            };
            let cast = graph.create_value(target, result_shape);
            let mut node = Node::new(NodeId(0), "Cast", vec![Some(input)], vec![cast]);
            node.attributes
                .insert("to".into(), Attribute::Int(i64::from(target.to_onnx())));
            graph.insert_node(node);
            operands.push(Some(cast));
        }
        if let Some((end, ..)) = bounds {
            ports.insert(1, end);
        }
        ports.push(query);
        graph.set_inputs(ports);
        graph.set_outputs(vec![output]);
        let mut node = Node::new(NodeId(0), "Attention", operands, vec![output]);
        node.attributes = attention.attributes.clone();
        if !direct {
            node.attributes
                .insert("softmax_precision".into(), Attribute::Int(1));
        }
        graph.insert_node(node);
        Ok(graph)
    };
    Ok((build(false)?, build(true)?, q))
}

pub(super) fn run(
    native: &NativeDecodeSession,
    specialized: &Graph,
    fused: &Node,
    regions: &[schedule::Region],
    position: ValueId,
    token: u32,
    path: &Path,
) -> anyhow::Result<Value> {
    let session = native.inference_session();
    let outer = session.graph();
    let original = onnx_runtime_session::plugin_shape_graph(fused)
        .context("resident schedule requires the original installed Host partition")?;
    let graph = schedule::with_partition_constants(original, outer, session.initializer_store())?;
    let seeds = forward::prepare_stage_inputs(native, fused.id, &graph.inputs, token)?;
    let slot = seeds
        .get(&position)
        .context("missing captured position input")?;
    ensure!(
        slot.dtype == DataType::Int64 && slot.try_as_host_bytes()? == 0i64.to_ne_bytes(),
        "resident schedule qualifies a fresh position zero only; use the original zero-position capture"
    );
    let ordered = graph
        .inputs
        .iter()
        .map(|&id| (id, &seeds[&id]))
        .collect::<Vec<_>>();
    let expected = session.audit_run_original_host_partition(fused.id, &ordered)?;
    ensure!(
        expected.len() == graph.outputs.len(),
        "original Host partition output arity changed"
    );
    let reference = graph
        .outputs
        .iter()
        .copied()
        .zip(expected)
        .collect::<BTreeMap<_, _>>();
    let image = unsafe {
        DiagnosticResidentImage::open(path, session.audit_resident_funding_provider(fused.id)?)
    }?;
    let mut pairs = BTreeMap::new();
    let mut taps = BTreeMap::new();
    let mut states = BTreeMap::new();
    for (index, region) in regions.iter().enumerate().filter(|(_, r)| r.resident) {
        let attention = region
            .nodes
            .iter()
            .map(|&id| specialized.node(id))
            .find(|node| node.is_default_domain() && node.op_type == "Attention")
            .with_context(|| format!("resident stage {index} has no original Attention"))?;
        let [Some(q), _, _, Some(mask)] = attention.inputs.as_slice() else {
            anyhow::bail!("resident stage {index} has malformed Attention inputs");
        };
        let [Some(y)] = attention.outputs.as_slice() else {
            anyhow::bail!("resident stage {index} needs exactly one Attention output");
        };
        let (append, sources) =
            audit_extract_resident_append(specialized, attention.id, position, (outer, fused))
                .map_err(anyhow::Error::msg)
                .with_context(|| format!("extract resident stage {index}"))?;
        let &[key, value] = append.outputs.as_slice() else {
            anyhow::bail!("resident append must have exact ordered K/V present outputs");
        };
        let histories = [key, value].map(|id| {
            let scatter = specialized.node(
                specialized
                    .value(id)
                    .producer
                    .context("present has no writer")?,
            );
            scatter.inputs[0].context("ScatterElements has no history input")
        });
        let [history_k, history_v] = histories;
        let histories = [history_k?, history_v?];
        let geometry: [usize; 4] = seeds[&histories[0]]
            .shape
            .as_slice()
            .try_into()
            .context("resident history seed must have rank four")?;
        let [batch, heads, capacity, width] = geometry;
        ensure!(
            batch == 1 && heads > 0 && capacity > 1 && width > 0,
            "resident stage {index} has unsupported history shape {geometry:?}"
        );
        let row_bytes = width.checked_mul(2).context("FP16 row bytes overflow")?;
        let stride = row_bytes
            .checked_mul(capacity)
            .context("FP16 history stride overflow")?;
        let mut packed = [Vec::new(), Vec::new()];
        for (lane, (history, present)) in histories.into_iter().zip([key, value]).enumerate() {
            let seed = &seeds[&history];
            let eager = reference
                .get(&present)
                .context("missing eager K/V present")?;
            ensure!(
                seed.dtype == DataType::Float16
                    && eager.dtype == DataType::Float16
                    && seed.shape == geometry
                    && eager.shape == geometry,
                "resident stage {index} changed FP16 history geometry"
            );
            for (head, (seed, eager)) in seed
                .try_as_host_bytes()?
                .chunks_exact(stride)
                .zip(eager.try_as_host_bytes()?.chunks_exact(stride))
                .enumerate()
            {
                ensure!(
                    seed.iter().all(|&byte| byte == 0) && seed[row_bytes..] == eager[row_bytes..],
                    "resident stage {index} state {present:?} head {head} does not have the original zero-seeded logical suffix"
                );
                packed[lane].extend_from_slice(&eager[..row_bytes]);
            }
            ensure!(
                packed[lane].len() == heads * row_bytes,
                "incomplete resident history row"
            );
            ensure!(states.insert(present, json!({
                "id": present.0, "bit_exact": true, "max_abs_error": 0,
                "committed_row_intervals": (0..heads).map(|head| [head * stride, head * stride + row_bytes]).collect::<Vec<_>>(),
                "untouched_suffix": "original_zero_seed_logical_only",
            })).is_none(), "duplicate resident state output {present:?}");
        }
        let (binding, direct, q_shape) = readers(specialized, attention, *q, *y, geometry)?;
        let pair = image.compile(&append, &binding, &direct).with_context(|| {
            format!(
                "compile funded resident stage {index}, Attention {:?}",
                attention.id
            )
        })?;
        taps.insert(index, sources.to_vec());
        pairs.insert(
            index,
            (pair, sources, histories, packed, *q, *mask, *y, q_shape),
        );
    }
    ensure!(
        !pairs.is_empty(),
        "no resident pair was sealed for the schedule"
    );
    let terminals = graph
        .outputs
        .iter()
        .copied()
        .filter(|id| !states.contains_key(id))
        .collect::<Vec<_>>();
    let observed = continuation::run_schedule(
        native,
        continuation::ScheduleRequest {
            specialized,
            partition: fused.id,
            regions,
            seeds,
            resident_taps: &taps,
            terminals: &terminals,
        },
        |stage| {
            let (pair, sources, histories, packed, q, mask, y, q_shape) = pairs
                .get_mut(&stage.index)
                .context("schedule reached an unsealed resident stage")?;
            ensure!(
                stage.resident_inputs.len() == histories.len()
                    && histories
                        .iter()
                        .all(|id| stage.resident_inputs.contains(id))
                    && stage.taps == sources
                    && stage.outputs == [*y],
                "resident stage {} boundary does not match its sealed original ValueIds",
                stage.index
            );
            let get = |id| {
                stage
                    .host_inputs
                    .iter()
                    .find_map(|&(port, tensor)| (port == id).then_some(tensor))
                    .with_context(|| {
                        format!("resident stage {} missing live input {id:?}", stage.index)
                    })
            };
            let source = |id| Ok::<_, anyhow::Error>((id, get(id)?.try_as_host_bytes()?));
            let output = pair.step(
                (position, &[0]),
                [source(sources[0])?, source(sources[1])?],
                get(*mask)?.try_as_host_bytes()?,
                get(*q)?.try_as_host_bytes()?,
            )?;
            ensure!(
                pair.matches_joined_row(1, &packed[0], &packed[1])?,
                "resident stage {} joined K/V rows differ from original eager state",
                stage.index
            );
            if Some(&stage.index) == taps.keys().next() {
                let mut wrong_key = packed[0].clone();
                wrong_key[0] ^= 1;
                ensure!(
                    !pair.matches_joined_row(1, &wrong_key, &packed[1])?
                        && pair.matches_joined_row(2, &packed[0], &packed[1]).is_err(),
                    "resident row comparator accepted a changed byte or a non-joined offset"
                );
            }
            Ok(vec![(
                *y,
                Tensor::from_raw(DataType::Float32, q_shape.clone(), &output)?,
            )])
        },
    )
    .context("resident schedule withheld all outputs and cursor; discard its single-use pairs")?;
    for (id, actual) in observed {
        let (bit_exact, max_abs_error) = continuation::compare(&actual, &reference[&id])
            .with_context(|| format!("compare original partition output {id:?}"))?;
        states.insert(
            id,
            json!({"id": id.0, "bit_exact": bit_exact, "max_abs_error": max_abs_error}),
        );
    }
    let outputs = graph
        .outputs
        .iter()
        .map(|id| {
            let mut record = states
                .remove(id)
                .with_context(|| format!("missing output receipt {id:?}"))?;
            record["name"] = json!(graph.value(*id).name);
            Ok(record)
        })
        .collect::<anyhow::Result<Vec<_>>>()?;
    Ok(json!({
        "token": token, "position": 0, "published_cursor": 1, "stage_count": regions.len(),
        "resident_joins": pairs.len(), "row_comparator_negative_controls": ["changed_key_byte", "wrong_committed_end"],
        "reference": "original_installed_whole_host_partition_same_captured_inputs",
        "runtime_inputs": graph.inputs.iter().map(|id| id.0).collect::<Vec<_>>(), "outputs": outputs,
    }))
}
