//! Construct a graph from complete GGUF header prefixes and declared full file lengths.
//! This does not load weight payloads or execute the model.
use onnx_genai_mobius::gguf::{self, BuildOptions};
use onnx_runtime_ir::DataType;
use onnx_runtime_loader::{GgufMemberHeader, gguf_group_index};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1).collect::<Vec<_>>();
    let mut cpu_plan = false;
    let mut body_nodes = None;
    let mut compile_body = None;
    let mut dimension_overrides = Vec::new();
    loop {
        match args.first().map(String::as_str) {
            Some("--cpu-plan") => {
                cpu_plan = true;
                args.remove(0);
            }
            Some("--compile-body") => {
                if args.len() < 2 {
                    return Err("--compile-body requires a plugin library path".into());
                }
                compile_body = Some(std::path::PathBuf::from(&args[1]));
                args.drain(..2);
            }
            Some("--dimension") => {
                if args.len() < 4 {
                    return Err("--dimension requires PORT AXIS EXTENT".into());
                }
                dimension_overrides.push((args[1].clone(), args[2].parse()?, args[3].parse()?));
                args.drain(..4);
            }
            Some("--body-nodes") => {
                if args.len() < 3 {
                    return Err("--body-nodes requires FIRST and LAST node IDs".into());
                }
                let first = args[1].parse::<u32>()?;
                let last = args[2].parse::<u32>()?;
                if first > last {
                    return Err("--body-nodes FIRST must not exceed LAST".into());
                }
                body_nodes = Some(first..=last);
                args.drain(..3);
            }
            _ => break,
        }
    }
    if (compile_body.is_some() && body_nodes.is_none())
        || (!dimension_overrides.is_empty() && compile_body.is_none())
    {
        return Err(
            "--compile-body requires --body-nodes; --dimension applies to --compile-body".into(),
        );
    }
    if args.is_empty() || !args.len().is_multiple_of(2) || args.len() / 2 > 64 {
        return Err("usage: inspect_gguf_headers [--cpu-plan] [--body-nodes FIRST LAST] [--compile-body PLUGIN] [--dimension PORT AXIS EXTENT] HEADER_PREFIX FULL_FILE_LENGTH [HEADER_PREFIX FULL_FILE_LENGTH ...]; supply one complete header per source member (at most64)".into());
    }
    let mut headers = Vec::new();
    let mut total = 0u64;
    for pair in args.chunks_exact(2) {
        let length: u64 = pair[1]
            .parse()
            .map_err(|e| format!("full source length {:?} for {:?}: {e}", pair[1], pair[0]))?;
        let size = std::fs::metadata(&pair[0])
            .map_err(|e| format!("inspect header prefix {:?}: {e}", pair[0]))?
            .len();
        if size > length {
            return Err(format!("header prefix {:?} has {size} bytes, exceeding declared full source length {length}; supply the actual full source length", pair[0]).into());
        }
        total = total
            .checked_add(size)
            .ok_or("header prefix total length overflow")?;
        if size > 16 * 1024 * 1024 || total > 64 * 1024 * 1024 {
            return Err(format!("header prefix {:?} exceeds16MiB per member or64MiB total; supply bounded complete headers",pair[0]).into());
        }
        headers.push((
            std::fs::read(&pair[0])
                .map_err(|e| format!("read header prefix {:?}: {e}", pair[0]))?,
            length,
        ));
    }
    let members = headers
        .iter()
        .map(|(bytes, length)| GgufMemberHeader {
            prefix: bytes,
            file_len: *length,
        })
        .collect();
    let group = gguf_group_index(members).map_err(|source| {
        onnx_runtime_loader::LoaderError::OpenedSourceValidation {
            label: format!(
                "GGUF header prefixes [{}]",
                args.chunks_exact(2)
                    .enumerate()
                    .map(|(ordinal, pair)| format!(
                        "member {ordinal}: prefix {:?}, declared full source length {:?}",
                        pair[0], pair[1]
                    ))
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
            source: Box::new(source),
        }
    })?;
    let mut model = gguf::inspect_headers(
        &group.index,
        BuildOptions {
            sequence_source: onnx_genai_metadata::SequenceInputKind::TokenIds,
            context_limit: None,
            cache_dtype: DataType::Float32,
            max_layers: 512,
            max_tensors: 100_000,
            max_nodes: 100_000,
            max_inline_bytes: 16 * 1024 * 1024,
        },
        None,
    )?;
    let unvalidated = model.unvalidated_source_values().iter().map(|requirement| serde_json::json!({"original_key":requirement.original_key,"elements":requirement.elements,"predicate":"plain_F32_finite_positive","validated":false})).collect::<Vec<_>>();
    if let Some(ids) = body_nodes {
        if cpu_plan {
            return Err("--body-nodes selects original node IDs; omit --cpu-plan".into());
        }
        return inspect_body(model.graph(), ids, compile_body, dimension_overrides);
    }
    if cpu_plan {
        // Unresolved original weights remain declarations: no initializer resolver,
        // payload mapping, session compilation, or model execution is involved.
        let mut passes = Vec::new();
        for pass in onnx_runtime_ep_cpu::optimizer::cpu_optimization_passes() {
            let name = pass.name().to_owned();
            pass.run(model.graph_mut(), &Default::default())
                .map_err(|errors| format!("header-only CPU rewrite pass {name:?} failed: {errors:?}; inspect the declared graph and pass diagnostics"))?;
            passes.push(name);
        }
        let mut operators = std::collections::BTreeMap::<String, usize>::new();
        let mut packed = Vec::new();
        for (_, node) in model.graph().nodes().iter() {
            *operators
                .entry(format!("{}::{}", node.domain(), node.op_type))
                .or_default() += 1;
            if matches!(
                node.op_type.as_str(),
                "DequantizePacked"
                    | "DequantizePackedGather"
                    | "PackedGroupedMatMul"
                    | "BlockQuantizedMatMul"
                    | "SoftmaxFirstRoutedMoE"
            ) {
                let describe = |id: onnx_runtime_ir::ValueId| {
                    let value = model.graph().value(id);
                    serde_json::json!({"name":value.name,"dtype":format!("{:?}",value.dtype()),"shape":format!("{:?}",value.tensor_shape()),"initializer":model.graph().initializers().contains_key(&id)})
                };
                // Scalar/list metadata only; never serialize tensor attributes or
                // initializer payloads in this bounded header diagnostic.
                let attributes = node
                    .attributes
                    .iter()
                    .filter_map(|(name, value)| {
                        use onnx_runtime_ir::Attribute;
                        let value = match value {
                            Attribute::Int(v) => serde_json::json!(v),
                            Attribute::Ints(v) => serde_json::json!(v),
                            Attribute::Float(v) => serde_json::json!(v),
                            Attribute::Floats(v) => serde_json::json!(v),
                            Attribute::String(v) => serde_json::json!(String::from_utf8_lossy(v)),
                            _ => return None,
                        };
                        Some((name.clone(), value))
                    })
                    .collect::<std::collections::BTreeMap<_, _>>();
                packed.push(serde_json::json!({"domain":node.domain(),"op":node.op_type,"attributes":attributes,"inputs":node.inputs().iter().map(|id|id.map(&describe)).collect::<Vec<_>>(),"outputs":node.outputs().iter().map(|id|id.map(&describe)).collect::<Vec<_>>()}));
            }
        }
        println!(
            "{}",
            serde_json::json!({"scope":"header_only_cpu_graph_rewrite","unvalidated_source_values":unvalidated,"source_values_validated":false,"original_weight_payload_access":false,"compiled":false,"executed":false,"members":headers.len(),"source_tensors":group.index.tensors.len(),"graph_nodes":model.graph().nodes().iter().count(),"input_vocab":model.input_vocab(),"output_vocab":model.output_vocab(),"passes":passes,"operators":operators,"packed_operators":packed})
        );
        return Ok(());
    }
    println!(
        "{}",
        serde_json::json!({"scope":"header_only_graph_construction","unvalidated_source_values":unvalidated,"source_values_validated":false,"members":headers.len(),"source_tensors":group.index.tensors.len(),"graph_nodes":model.graph().nodes().iter().count(),"input_vocab":model.input_vocab(),"output_vocab":model.output_vocab()})
    );
    Ok(())
}

/// Select a candidate region using source node identities, derive its complete
/// boundary, and pass it through the same closure check used by tensor bodies.
fn inspect_body(
    source: &onnx_runtime_ir::Graph,
    range: std::ops::RangeInclusive<u32>,
    plugin: Option<std::path::PathBuf>,
    dimensions: Vec<(String, usize, usize)>,
) -> Result<(), Box<dyn std::error::Error>> {
    use onnx_runtime_ir::{Graph, ValueId};
    use std::collections::{BTreeMap, BTreeSet, HashSet};

    let order = source.topological_order()?;
    let selected: Vec<_> = order
        .into_iter()
        .filter(|id| range.contains(&id.0))
        .collect();
    let membership: HashSet<_> = selected.iter().copied().collect();
    let captures = source.captured_inputs_by_node();
    let captured: HashSet<_> = captures.values().flatten().copied().collect();
    let mut inputs = BTreeSet::new();
    let mut outputs = BTreeSet::new();
    for &id in &selected {
        let node = source.node(id);
        inputs.extend(
            node.input_values()
                .chain(captures.get(&id).into_iter().flatten().copied())
                .filter(|&value| {
                    source
                        .value(value)
                        .producer()
                        .is_none_or(|producer| !membership.contains(&producer))
                }),
        );
        outputs.extend(node.output_values().filter(|&value| {
            source.outputs().contains(&value)
                || captured.contains(&value)
                || source
                    .consumers(value)
                    .iter()
                    .any(|consumer| !membership.contains(consumer))
        }));
    }
    let boundary: Vec<_> = inputs.into_iter().collect();
    let outputs: Vec<_> = outputs.into_iter().collect();
    let mut region = source.isolate_region(&selected, &boundary, &outputs)?;
    if let Some(plugin) = plugin {
        // Shape constants keep their owned payloads. Header-only model
        // initializers are supplied as boundary declarations at compile time.
        let runtime_inputs = region
            .inputs()
            .iter()
            .copied()
            .filter(|id| {
                !matches!(
                    region.initializers().get(id),
                    Some(onnx_runtime_ir::WeightRef::Inline(_))
                )
            })
            .collect();
        region.set_inputs(runtime_inputs);
        region.retain_initializers(|_, weight| {
            matches!(weight, onnx_runtime_ir::WeightRef::Inline(_))
        });
        return compile_region(region, plugin, dimensions);
    }
    let describe = |graph: &Graph, id: ValueId| {
        let value = graph.value(id);
        serde_json::json!({
            "id": id.0,
            "name":value.name,
            "dtype":format!("{:?}", value.dtype()),
            "shape":format!("{:?}", value.tensor_shape()),
            "initializer":source.is_constant_initializer(id),
            "producer":source.value(id).producer().map(|node| node.0),
        })
    };
    let mut operators = BTreeMap::<String, usize>::new();
    let nodes = selected
        .iter()
        .map(|&id| {
            let node = region.node(id);
            *operators
                .entry(format!("{}::{}", node.domain(), node.op_type))
                .or_default() += 1;
            serde_json::json!({
                "id":id.0, "domain":node.domain(), "op":node.op_type,
                "inputs":node.inputs().iter().map(|id| id.map(|id| id.0)).collect::<Vec<_>>(),
                "outputs":node.outputs().iter().map(|id| id.map(|id| id.0)).collect::<Vec<_>>(),
            })
        })
        .collect::<Vec<_>>();
    println!(
        "{}",
        serde_json::json!({
            "scope":"header_only_original_tensor_body",
            "inputs":region.inputs().iter().map(|&id| describe(&region, id)).collect::<Vec<_>>(),
            "outputs":region.outputs().iter().map(|&id| describe(&region, id)).collect::<Vec<_>>(),
            "operators":operators,
            "nodes":nodes,
        })
    );
    Ok(())
}

fn compile_region(
    region: onnx_runtime_ir::Graph,
    plugin: std::path::PathBuf,
    dimensions: Vec<(String, usize, usize)>,
) -> Result<(), Box<dyn std::error::Error>> {
    use onnx_runtime_ep_cpu::CpuExecutionProvider;
    use onnx_runtime_session::{InferenceSession, PluginExecutionProvider};
    use std::sync::Arc;

    if std::env::var("NXRT_DRIFT_COMPILE_PARTITION").as_deref() != Ok("1") {
        return Err("set NXRT_DRIFT_COMPILE_PARTITION=1 for the whole-partition compiler".into());
    }
    let nodes = region.nodes().len();
    let provider = PluginExecutionProvider::new(
        onnx_runtime_session::plugin_interop::NativePluginSpec::host(
            plugin,
            Some("ml_drift:metal".into()),
            "ml_drift",
            "metal",
            Default::default(),
            onnx_runtime_session::plugin_interop::HostPluginPlacement::Exclusive,
        )?,
        Arc::new(CpuExecutionProvider::new()?),
    )?;
    let mut build = InferenceSession::builder()
        .model_graph(region, Arc::new(Default::default()))
        .execution_provider(Arc::new(provider));
    for (port, axis, extent) in dimensions {
        build = build.dimension_override(port, axis, extent);
    }
    let session = build.build()?;
    let graph = session.graph();
    let partitions = graph
        .nodes()
        .values()
        .filter(|node| onnx_runtime_session::plugin_interop::is_plugin_fused_node(node))
        .count();
    let deferred_shapes: Vec<_> = graph
        .nodes()
        .values()
        .filter_map(onnx_runtime_session::plugin_interop::plugin_shape_graph)
        .flat_map(|body| {
            body.topological_order()
                .into_iter()
                .flatten()
                .flat_map(move |id| {
                    let node = body.node(id);
                    node.input_values()
                        .chain(node.output_values())
                        .filter_map(move |value| {
                            let value = body.value(value);
                            let shape = value.tensor_shape()?;
                            shape.iter().any(|dim| !dim.is_static()).then(|| serde_json::json!({
                        "node": node.id().0, "operator": node.op_type, "value": value.name,
                        "shape": format!("{shape:?}"),
                    }))
                        })
                })
        })
        .take(8)
        .collect();
    println!(
        "{}",
        serde_json::json!({
            "scope":"header_only_drift_partition_compile",
            "unresolved_shape_examples": deferred_shapes,
            "source_nodes": nodes,
            "compiled_graph_nodes": graph.nodes().len(),
            "plugin_partitions": partitions,
            "original_weight_payload_access": false,
            "executed": false,
        })
    );
    if partitions != 1 || graph.nodes().len() != 1 {
        return Err(format!("whole body requires one compiled partition, got {partitions} partitions and {} graph nodes", graph.nodes().len()).into());
    }
    Ok(())
}
