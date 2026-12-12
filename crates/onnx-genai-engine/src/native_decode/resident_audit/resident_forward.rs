use super::{NativeDecodeSession, continuation, forward, schedule};
use anyhow::{Context, ensure};
use onnx_runtime_ep_api::abi::{
    DiagnosticResidentImage, DiagnosticResidentPair, audit_extract_resident_append,
};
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

#[derive(Debug)]
struct StepRefused {
    position: usize,
    published_cursor: usize,
    source: anyhow::Error,
}

impl std::fmt::Display for StepRefused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "resident position {} refused; discard the diagnostic executor without replay",
            self.position
        )
    }
}

impl std::error::Error for StepRefused {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(self.source.as_ref())
    }
}

pub(super) fn refusal(error: anyhow::Error) -> Value {
    let mut receipt = json!({"status": "refused", "kind": "setup", "published_cursor": 0,
        "reason": format!("{error:#}")});
    if let Some(step) = error.downcast_ref::<StepRefused>() {
        receipt["kind"] = json!("step_not_published");
        receipt["position"] = json!(step.position);
        receipt["published_cursor"] = json!(step.published_cursor);
        if let Some(row) = step.source.downcast_ref::<RowRefused>() {
            receipt["kind"] = json!("joined_row_oracle_mismatch");
            receipt["row_evidence"] = row.0.clone();
        }
    }
    receipt
}

#[derive(Debug)]
struct RowRefused(Value);

impl std::fmt::Display for RowRefused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "stage {} joined K/V rows differ from the original whole Host partition",
            self.0["stage"]
        )
    }
}

impl std::error::Error for RowRefused {}

struct Binding<'a> {
    pair: DiagnosticResidentPair<'a>,
    sources: [ValueId; 2],
    histories: [ValueId; 2],
    presents: [ValueId; 2],
    casts: [Option<(NodeId, ValueId)>; 2],
    geometry: [usize; 4],
    q: ValueId,
    mask: ValueId,
    y: ValueId,
    q_shape: Vec<usize>,
}

pub(super) fn run(
    native: &NativeDecodeSession,
    specialized: &Graph,
    fused: &Node,
    regions: &[schedule::Region],
    position: ValueId,
    tokens: (u32, Option<u32>),
    path: &Path,
) -> anyhow::Result<Value> {
    let session = native.inference_session();
    let outer = session.graph();
    let original = onnx_runtime_session::plugin_shape_graph(fused)
        .context("resident schedule requires the original installed Host partition")?;
    let graph = schedule::with_partition_constants(original, outer, session.initializer_store())?;
    let outer_feedback = continuation::outer_feedback_outputs(native, &graph, tokens.1.is_some());
    let initial = continuation::capture_reference(
        native,
        &graph,
        fused.id,
        (tokens.0, 0),
        None,
        &outer_feedback,
    )?;
    let image = unsafe {
        DiagnosticResidentImage::open(path, session.audit_resident_funding_provider(fused.id)?)
    }?;
    let mut pairs = BTreeMap::new();
    let mut taps = BTreeMap::new();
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
        let casts = [key, value].map(|id| {
            let scatter = specialized.node(specialized.value(id).producer?);
            let output = *scatter.inputs.get(2)?.as_ref()?;
            let node = specialized.node(specialized.value(output).producer?);
            (node.is_default_domain() && node.op_type == "Cast").then_some((node.id, output))
        });
        let geometry: [usize; 4] = initial.seeds[&histories[0]]
            .shape
            .as_slice()
            .try_into()
            .context("resident history seed must have rank four")?;
        let [batch, heads, capacity, width] = geometry;
        ensure!(
            batch == 1 && heads > 0 && capacity > 1 && width > 0,
            "resident stage {index} has unsupported history shape {geometry:?}"
        );
        for (history, present) in histories.into_iter().zip([key, value]) {
            let history = outer.value(history).name.as_ref();
            let present = outer.value(present).name.as_ref();
            ensure!(
                history.is_some()
                    && present.and_then(|name| native.present_to_past.get(name)) == history,
                "resident stage {index} does not bind its exact declared present-to-past history"
            );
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
            Binding {
                pair,
                sources,
                histories,
                presents: [key, value],
                casts,
                geometry,
                q: *q,
                mask: *mask,
                y: *y,
                q_shape,
            },
        );
    }
    ensure!(
        !pairs.is_empty(),
        "no resident pair was sealed for the schedule"
    );
    let state_ids = pairs
        .values()
        .flat_map(|binding| binding.presents)
        .collect::<std::collections::BTreeSet<_>>();
    let terminals = graph
        .outputs
        .iter()
        .copied()
        .filter(|id| !state_ids.contains(id))
        .collect::<Vec<_>>();
    let mut cursor = 0;
    let mut step = |token, mut captured: continuation::CapturedReference| {
        let request = continuation::ScheduleRequest {
            specialized,
            partition: fused.id,
            regions,
            seeds: std::mem::take(&mut captured.seeds),
            resident_taps: &taps,
            terminals: &terminals,
        };
        match run_step(
            native,
            &graph,
            position,
            (token, cursor),
            request,
            &mut pairs,
            captured,
            &outer_feedback,
        ) {
            Ok(result) => {
                cursor += 1;
                Ok(result)
            }
            Err(source) => Err(StepRefused {
                position: cursor,
                published_cursor: cursor,
                source,
            }),
        }
    };
    let (mut first, reference) = step(tokens.0, initial)?;
    if let Some(token) = tokens.1 {
        let captured = (|| {
            let feedback = continuation::checked_reference_feedback(native, reference)?;
            continuation::capture_reference(
                native,
                &graph,
                fused.id,
                (token, 1),
                Some(feedback),
                &outer_feedback,
            )
        })()
        .map_err(|source| StepRefused {
            position: 1,
            published_cursor: 1,
            source,
        })?;
        let (second, _) = step(token, captured)?;
        first["next_step"] = second;
    }
    Ok(first)
}

#[allow(
    clippy::too_many_arguments,
    reason = "the diagnostic joins separately owned graph, pair and reference state"
)]
fn run_step(
    native: &NativeDecodeSession,
    graph: &Graph,
    position: ValueId,
    (token, row): (u32, usize),
    mut request: continuation::ScheduleRequest<'_>,
    pairs: &mut BTreeMap<usize, Binding<'_>>,
    captured: continuation::CapturedReference,
    outer_feedback: &[ValueId],
) -> anyhow::Result<(Value, Vec<(ValueId, Tensor)>)> {
    let continuation::CapturedReference {
        mut outer_outputs,
        expected,
        feedback_ports,
        ..
    } = captured;
    let stage_count = request.regions.len();
    let seeds = &request.seeds;
    let slot = seeds
        .get(&position)
        .context("missing captured position input")?;
    let offset = i64::try_from(row)?;
    ensure!(
        slot.dtype == DataType::Int64 && slot.try_as_host_bytes()? == offset.to_ne_bytes(),
        "resident continuation requires the actual captured position {row}"
    );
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
    let mut states = BTreeMap::new();
    let mut rows = BTreeMap::new();
    for (&index, binding) in pairs.iter() {
        let [_, heads, capacity, width] = binding.geometry;
        let row_bytes = width.checked_mul(2).context("FP16 row bytes overflow")?;
        let stride = row_bytes
            .checked_mul(capacity)
            .context("FP16 history stride overflow")?;
        let lo = row * row_bytes;
        let hi = lo + row_bytes;
        let mut current = [Vec::new(), Vec::new()];
        let mut previous = [Vec::new(), Vec::new()];
        for (lane, (history, present)) in binding
            .histories
            .into_iter()
            .zip(binding.presents)
            .enumerate()
        {
            let seed = seeds
                .get(&history)
                .context("missing exact Host oracle history")?;
            let eager = reference
                .get(&present)
                .context("missing eager K/V present")?;
            ensure!(
                seed.dtype == DataType::Float16
                    && eager.dtype == DataType::Float16
                    && seed.shape == binding.geometry
                    && eager.shape == binding.geometry,
                "resident stage {index} changed FP16 history geometry"
            );
            for (head, (seed, eager)) in seed
                .try_as_host_bytes()?
                .chunks_exact(stride)
                .zip(eager.try_as_host_bytes()?.chunks_exact(stride))
                .enumerate()
            {
                ensure!(
                    seed[lo..].iter().all(|&byte| byte == 0)
                        && seed[hi..] == eager[hi..]
                        && seed[..lo] == eager[..lo],
                    "resident stage {index} state {present:?} head {head} has changed prior rows or zero logical suffix in the oracle"
                );
                current[lane].extend_from_slice(&eager[lo..hi]);
                previous[lane].extend_from_slice(&seed[..lo]);
            }
            ensure!(
                current[lane].len() == heads * row_bytes
                    && previous[lane].len() == row * heads * row_bytes,
                "incomplete resident history row"
            );
            ensure!(states.insert(present, json!({
                "id": present.0, "bit_exact": true, "max_abs_error": 0,
                "committed_row_intervals": (0..heads).map(|head| [head * stride + lo, head * stride + hi]).collect::<Vec<_>>(),
                "preserved_first_row_intervals": (row == 1).then(|| (0..heads).map(|head| [head * stride, head * stride + row_bytes]).collect::<Vec<_>>()),
                "untouched_suffix": "original_zero_seed_logical_only",
                "unwritten_rows": [row + 1, capacity],
            })).is_none(), "duplicate resident state output {present:?}");
        }
        rows.insert(index, (current, previous));
    }
    let session = native.inference_session();
    let owned_history = pairs
        .values()
        .flat_map(|binding| binding.histories)
        .collect::<std::collections::BTreeSet<_>>();
    let eager = if row == 1 {
        let candidate_seeds = request
            .seeds
            .iter()
            .filter(|(id, _)| !owned_history.contains(id))
            .map(|(&id, tensor)| Ok((id, tensor.try_clone()?)))
            .collect::<anyhow::Result<_>>()?;
        let oracle_seeds = std::mem::replace(&mut request.seeds, candidate_seeds);
        continuation::capture_eager_barriers(session, graph, request.partition, request.regions,
            request.resident_taps, oracle_seeds).context("capture position-one eager taps and barrier outputs from the exact Host reference inputs")?
    } else {
        request.seeds.retain(|id, _| !owned_history.contains(id));
        BTreeMap::new()
    };
    let mut first_prior_attention_difference = None;
    let original = request.specialized;
    let partition = request.partition;
    let observed = continuation::run_schedule(native, request, |stage| {
        let Binding {
            pair,
            sources,
            histories,
            casts,
            presents,
            q,
            mask,
            y,
            q_shape,
            ..
        } = pairs
            .get_mut(&stage.index)
            .context("schedule reached an unsealed resident stage")?;
        let (packed, previous) = &rows[&stage.index];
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
            (position, &[offset]),
            [source(sources[0])?, source(sources[1])?],
            get(*mask)?.try_as_host_bytes()?,
            get(*q)?.try_as_host_bytes()?,
        )?;
        let row = i32::try_from(row)?;
        let end = row + 1;
        let preserved = if row == 1 {
            Some(pair.compare_joined_row(end, 0, &previous[0], &previous[1])?)
        } else {
            None
        };
        let whole_oracle = pair.compare_joined_row(end, row, &packed[0], &packed[1])?;
        let eager_barrier = eager.get(&stage.index);
        if whole_oracle != [true; 2] || preserved.is_some_and(|result| result != [true; 2]) {
            let causal = (|| -> anyhow::Result<Value> {
                let mut exact_cast = [Vec::new(), Vec::new()];
                let mut inputs_match = [None, None];
                for lane in 0..2 {
                    let source = sources[lane];
                    let tensor = get(source)?;
                    let (node, update) = casts[lane].context("same-input control requires the original writer Cast")?;
                    ensure!(original.node(node).inputs == [Some(source)], "original Cast does not consume the exact live tap {source:?}");
                    let region = schedule::Region { resident: false, nodes: vec![node], inputs: vec![source], outputs: vec![update] };
                    let request = forward::body_request(original, &region, &region.inputs, &region.outputs);
                    let results = session.audit_run_host_tensor_body(partition, request, &[tensor])?;
                    let [output] = results.as_slice() else { anyhow::bail!("independent Host Cast {node:?} did not return exactly one output"); };
                    ensure!(output.dtype == DataType::Float16 && output.shape == tensor.shape,
                        "independent Cast {node:?} did not produce matching FP16 writer shape");
                    exact_cast[lane].extend_from_slice(output.try_as_host_bytes()?);
                    if let Some(eager) = eager_barrier {
                        let expected = eager.taps.get(&source).context("same-step eager barrier did not capture the original writer tap")?;
                        inputs_match[lane] = Some(tensor.try_as_host_bytes()? == expected.try_as_host_bytes()?);
                    }
                }
                let matches = pair.compare_joined_row(end, row, &exact_cast[0], &exact_cast[1])?;
                Ok(json!({
                    "same_input_original_host_cast_matches": {"key": matches[0], "value": matches[1]},
                    "candidate_taps_match_same_step_eager": {"key": inputs_match[0], "value": inputs_match[1]},
                    "tap_value_ids": sources.map(|id| id.0),
                }))
            })().unwrap_or_else(|error| json!({"status": "refused", "reason": format!("{error:#}")}));
            return Err(RowRefused(json!({
                "stage": stage.index, "row": row, "joined_prefix": end,
                "new_intervals": states[&presents[0]]["committed_row_intervals"],
                "new_row_matches_whole_oracle": {"key": whole_oracle[0], "value": whole_oracle[1]},
                "first_row_preservation": preserved.map(|r| json!({
                    "key": r[0], "value": r[1], "intervals": states[&presents[0]]["preserved_first_row_intervals"],
                })),
                "logical_unwritten_suffix": {"rows": states[&presents[0]]["unwritten_rows"], "rule": "original_zero_seed_logical_only"},
                "prior_attention_difference": first_prior_attention_difference,
                "causal_control": causal,
                "reference_feedback_ports": feedback_ports,
                "outer_feedback_outputs": outer_feedback.iter().map(|id| id.0).collect::<Vec<_>>(),
            })).into());
        }
        if Some(&stage.index) == rows.keys().next() {
            let mut wrong_key = packed[0].clone();
            wrong_key[0] ^= 1;
            ensure!(
                pair.compare_joined_row(end, row, &wrong_key, &packed[1])? == [false, true]
                    && pair
                        .compare_joined_row(end, end, &packed[0], &packed[1])
                        .is_err(),
                "resident row comparator accepted a changed byte or a non-joined offset"
            );
        }
        let tensor = Tensor::from_raw(DataType::Float32, q_shape.clone(), &output)?;
        if first_prior_attention_difference.is_none() && let Some(eager) = eager_barrier {
            let expected = eager.outputs.get(y).context("eager barrier did not report the original Attention output")?;
            if tensor.try_as_host_bytes()? != expected.try_as_host_bytes()? {
                let delta = continuation::compare(&tensor, expected)
                    .map(|(_, delta)| json!(delta))
                    .unwrap_or_else(|error| json!({"reason": format!("{error:#}")}));
                first_prior_attention_difference = Some(json!({
                    "stage": stage.index, "output": y.0, "bit_exact": false, "max_abs_error": delta,
                    "query": q.0, "visibility": mask.0,
                }));
            }
        }
        Ok(vec![(*y, tensor)])
    })
    .context("resident schedule withheld all outputs and cursor; discard its owned pairs")?;
    for (id, actual) in observed {
        let (bit_exact, max_abs_error) = continuation::compare(&actual, &reference[&id])
            .with_context(|| format!("compare original partition output {id:?}"))?;
        ensure!(
            row != 0 || bit_exact,
            "position-zero output {id:?} is not bit-exact; do not share its reference as continuation feedback"
        );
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
    outer_outputs.extend(reference);
    Ok((
        json!({
            "token": token, "position": row, "published_cursor": row + 1,
            "stage_count": stage_count,
            "reference_feedback_ports": feedback_ports,
            "outer_feedback_outputs": outer_feedback.iter().map(|id| id.0).collect::<Vec<_>>(),
            "resident_joins": pairs.len(), "row_comparator_negative_controls": ["changed_key_byte", "wrong_committed_end"],
            "reference": "original_installed_whole_host_partition_same_captured_inputs",
            "runtime_inputs": graph.inputs.iter().map(|id| id.0).collect::<Vec<_>>(), "outputs": outputs,
        }),
        outer_outputs,
    ))
}
