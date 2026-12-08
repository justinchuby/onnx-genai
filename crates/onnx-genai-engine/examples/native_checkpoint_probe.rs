//! Export the actual compiled Native graph summary and two complete logits rows.
//! No reference math or model-specific architecture decisions live here.
//! --plan-only loads and compiles original weights, but returns before decoder forward.
use anyhow::{Context, ensure};
use onnx_genai_engine::{
    Engine, EngineConfig, EngineDecodeBackend, NativeDecodeDevice, NativePluginHostArenaCapacities,
};
use onnx_runtime_ir::{DataType, Graph, Value};
use serde::Serialize;
use std::{collections::BTreeMap, io::Write, num::NonZeroUsize, path::PathBuf};

#[derive(Debug, Default, Serialize)]
struct StaticOutputEstimate {
    host_intermediate_bytes: u64,
    host_intermediate_bytes_by_dtype: BTreeMap<String, u64>,
    plugin_packed_decode_bytes: u64,
    plugin_packed_decode_bytes_by_dtype: BTreeMap<String, u64>,
    compiled_plugin_packed_decode_count: u64,
    unresolved_plugin_packed_decode_count: usize,
    unverified_plugin_partition_count: usize,
    host_packed_weight_decode_count: usize,
    host_unclassified_packed_decode_count: usize,
    host_packed_decode_bytes: u64,
    unresolved_output_count: usize,
    plugin_partitions: Vec<PartitionOutputEstimate>,
}

#[derive(Debug, Default, Serialize)]
struct PartitionOutputEstimate {
    node_id: u32,
    name: String,
    host_output_bytes_by_dtype: BTreeMap<String, u64>,
    unresolved_output_count: usize,
    claimed_ops: BTreeMap<String, usize>,
    packed_decode_outputs: Vec<PackedDecodeEstimate>,
    compiled_full_decode_count: Option<u64>,
    compiled_full_decode_bytes_by_dtype: Option<BTreeMap<String, u64>>,
    compiled_inventory_issue: Option<String>,
}

#[derive(Debug, Serialize)]
struct PackedDecodeEstimate {
    format: Option<String>,
    name: Option<String>,
    dtype: String,
    shape: String,
    bytes: Option<u64>,
    leaves_partition: bool,
}

fn static_output_bytes(value: &Value) -> anyhow::Result<Option<u64>> {
    if matches!(value.dtype, DataType::String | DataType::Undefined) {
        return Ok(None);
    }
    let Some(shape) = value.tensor_shape() else {
        return Ok(None);
    };
    let mut elements = 1usize;
    for dim in shape {
        let Some(dim) = dim.as_static() else {
            return Ok(None);
        };
        elements = elements.checked_mul(dim).with_context(|| {
            format!(
                "static output {:?} has an unrepresentable shape {:?}; reduce its dimensions",
                value.name, shape
            )
        })?;
    }
    let bytes = value
        .dtype
        .checked_storage_bytes(elements)
        .with_context(|| {
            format!(
                "static output {:?} with dtype {:?} and shape {:?} exceeds addressable storage; reduce its dimensions",
                value.name, value.dtype, shape
            )
        })?
        .max(1);
    Ok(Some(u64::try_from(bytes)?))
}

fn add_bytes(
    by_dtype: &mut BTreeMap<String, u64>,
    dtype: DataType,
    bytes: u64,
) -> anyhow::Result<()> {
    let total = by_dtype.entry(format!("{dtype:?}")).or_default();
    *total = total
        .checked_add(bytes)
        .context("static output byte estimate overflows; reduce the graph's tensor sizes")?;
    Ok(())
}

fn estimate_claimed_nodes(
    source: &Graph,
    partition: &mut PartitionOutputEstimate,
    estimate: &mut StaticOutputEstimate,
) -> anyhow::Result<()> {
    for claimed in source.nodes.values() {
        *partition
            .claimed_ops
            .entry(format!("{}::{}", claimed.domain, claimed.op_type))
            .or_default() += 1;
        if !claimed.is_default_domain() || claimed.op_type != "DequantizePacked" {
            continue;
        }
        for id in claimed.output_values() {
            let value = source.value(id);
            let bytes = static_output_bytes(value)?;
            let leaves_partition = source.outputs.contains(&id);
            if let Some(bytes) = bytes {
                estimate.plugin_packed_decode_bytes = estimate
                    .plugin_packed_decode_bytes
                    .checked_add(bytes)
                    .context("source packed-decode byte estimate overflows; reduce the graph's tensor sizes")?;
                add_bytes(
                    &mut estimate.plugin_packed_decode_bytes_by_dtype,
                    value.dtype,
                    bytes,
                )?;
            } else {
                estimate.unresolved_plugin_packed_decode_count += 1;
            }
            partition.packed_decode_outputs.push(PackedDecodeEstimate {
                format: claimed
                    .attr("format")
                    .and_then(onnx_runtime_ir::Attribute::as_str)
                    .map(str::to_owned),
                name: value.name.clone(),
                dtype: format!("{:?}", value.dtype),
                shape: format!("{:?}", value.shape),
                bytes,
                leaves_partition,
            });
        }
    }
    Ok(())
}

fn merge_partition_decode_estimate(
    estimate: &mut StaticOutputEstimate,
    source: &StaticOutputEstimate,
    partition: &mut PartitionOutputEstimate,
    actual: Option<&onnx_runtime_ep_api::abi::packed_decode_inventory::PackedDecodeInventory>,
) -> anyhow::Result<()> {
    use onnx_runtime_ep_api::abi::packed_decode_inventory::PackedDecodeInventory;
    let (by_dtype, unresolved) = match actual {
        Some(PackedDecodeInventory::Known(inventory)) => {
            estimate.compiled_plugin_packed_decode_count = estimate
                .compiled_plugin_packed_decode_count
                .checked_add(inventory.full_decode_count)
                .context("compiled packed-decode count overflows; reduce the graph's node count")?;
            let by_dtype = [
                (DataType::Float32, inventory.float32_bytes),
                (DataType::Float16, inventory.float16_bytes),
                (DataType::BFloat16, inventory.bfloat16_bytes),
                (DataType::Float64, inventory.float64_bytes),
            ]
            .into_iter()
            .filter(|(_, bytes)| *bytes != 0)
            .map(|(dtype, bytes)| (format!("{dtype:?}"), bytes))
            .collect::<BTreeMap<_, _>>();
            partition.compiled_full_decode_count = Some(inventory.full_decode_count);
            partition.compiled_full_decode_bytes_by_dtype = Some(by_dtype.clone());
            (by_dtype, 0)
        }
        Some(PackedDecodeInventory::Unknown(reason)) => {
            partition.compiled_inventory_issue = Some(reason.to_string());
            (
                source.plugin_packed_decode_bytes_by_dtype.clone(),
                source.unresolved_plugin_packed_decode_count,
            )
        }
        None => {
            partition.compiled_inventory_issue =
                Some("the node has no actual compiled plugin inventory".into());
            (
                source.plugin_packed_decode_bytes_by_dtype.clone(),
                source.unresolved_plugin_packed_decode_count,
            )
        }
    };
    if !matches!(actual, Some(PackedDecodeInventory::Known(_))) {
        estimate.unverified_plugin_partition_count = estimate
            .unverified_plugin_partition_count
            .checked_add(1)
            .context(
                "unverified plugin partition count overflows; reduce the graph's node count",
            )?;
    }
    for (dtype, bytes) in by_dtype {
        estimate.plugin_packed_decode_bytes = estimate
            .plugin_packed_decode_bytes
            .checked_add(bytes)
            .context(
                "compiled packed-decode byte estimate overflows; reduce the graph's tensor sizes",
            )?;
        let total = estimate
            .plugin_packed_decode_bytes_by_dtype
            .entry(dtype)
            .or_default();
        *total = total.checked_add(bytes).context(
            "packed-decode dtype byte estimate overflows; reduce the graph's tensor sizes",
        )?;
    }
    estimate.unresolved_plugin_packed_decode_count = estimate
        .unresolved_plugin_packed_decode_count
        .checked_add(unresolved)
        .context("packed-decode output count overflows; reduce the graph's node count")?;
    Ok(())
}

fn estimate_static_outputs(graph: &Graph) -> anyhow::Result<StaticOutputEstimate> {
    let mut estimate = StaticOutputEstimate::default();
    for (node_id, node) in graph.nodes.iter() {
        let mut partition =
            (node.op_type == "NativePluginFused").then(|| PartitionOutputEstimate {
                node_id: node_id.0,
                name: node.name.clone(),
                ..Default::default()
            });
        for id in node.output_values() {
            let value = graph.value(id);
            match static_output_bytes(value)? {
                Some(bytes) => {
                    if let Some(partition) = &mut partition {
                        add_bytes(
                            &mut partition.host_output_bytes_by_dtype,
                            value.dtype,
                            bytes,
                        )?;
                    }
                    // Graph outputs may be externally bound. The remaining
                    // sum is logical payload, not a simultaneous peak.
                    if !value.is_graph_output && !graph.initializers.contains_key(&id) {
                        estimate.host_intermediate_bytes = estimate
                            .host_intermediate_bytes
                            .checked_add(bytes)
                            .context("static intermediate byte estimate overflows; reduce the graph's tensor sizes")?;
                        add_bytes(
                            &mut estimate.host_intermediate_bytes_by_dtype,
                            value.dtype,
                            bytes,
                        )?;
                    }
                }
                None => {
                    estimate.unresolved_output_count += 1;
                    if let Some(partition) = &mut partition {
                        partition.unresolved_output_count += 1;
                    }
                }
            }
        }
        if node.is_default_domain() && node.op_type == "DequantizePacked" {
            if node
                .inputs
                .first()
                .and_then(|input| *input)
                .is_some_and(|input| graph.is_initializer(input))
            {
                estimate.host_packed_weight_decode_count += 1;
            } else {
                estimate.host_unclassified_packed_decode_count += 1;
            }
            for id in node.output_values() {
                if let Some(bytes) = static_output_bytes(graph.value(id))? {
                    estimate.host_packed_decode_bytes = estimate
                        .host_packed_decode_bytes
                        .checked_add(bytes)
                        .context("host packed-weight decode estimate overflows; reduce the graph's tensor sizes")?;
                }
            }
        }
        if let Some(partition) = &mut partition {
            if let Some(source) = onnx_runtime_session::plugin_shape_graph(node) {
                let mut source_estimate = StaticOutputEstimate::default();
                estimate_claimed_nodes(source, partition, &mut source_estimate)?;
                merge_partition_decode_estimate(
                    &mut estimate,
                    &source_estimate,
                    partition,
                    onnx_runtime_session::plugin_packed_decode_inventory(node),
                )?;
            } else {
                partition.compiled_inventory_issue =
                    Some("the plugin node has no retained source graph".into());
                estimate.unresolved_plugin_packed_decode_count = estimate
                    .unresolved_plugin_packed_decode_count
                    .checked_add(1)
                    .context(
                        "unresolved packed-decode count overflows; reduce the graph's node count",
                    )?;
                estimate.unverified_plugin_partition_count = estimate
                    .unverified_plugin_partition_count
                    .checked_add(1)
                    .context("unverified plugin partition count overflows; reduce the graph's node count")?;
            }
        }
        if let Some(partition) = partition {
            estimate.plugin_partitions.push(partition);
        }
    }
    Ok(estimate)
}

fn check_static_output_budget(
    estimate: &StaticOutputEstimate,
    mapped_weights: u64,
    allowance: u64,
) -> anyhow::Result<()> {
    let total = mapped_weights
        .checked_add(estimate.host_intermediate_bytes)
        .and_then(|total| total.checked_add(estimate.plugin_packed_decode_bytes))
        .context(
            "mapped weight capacity and static intermediate estimates overflow; reduce the model size",
        )?;
    ensure!(
        total <= allowance,
        "mapped weight capacity ({mapped_weights} bytes), statically sized Host intermediate outputs ({} bytes), and potential plugin packed-decode payloads ({} bytes) total {total} bytes, exceeding the configured Host backing allowance of {allowance} bytes before the first forward; use a packed execution path or a smaller model, or select a device and allowance with sufficient memory. This conservative exposure estimate can count reusable or boundary payloads and excludes dynamic tensors, other plugin allocations and process memory; it is not measured peak or resident memory",
        estimate.host_intermediate_bytes,
        estimate.plugin_packed_decode_bytes,
    );
    Ok(())
}

fn require_packed_plugin_weights(estimate: &StaticOutputEstimate) -> anyhow::Result<()> {
    ensure!(
        estimate.host_packed_weight_decode_count == 0
            && estimate.host_unclassified_packed_decode_count == 0
            && estimate.plugin_packed_decode_bytes == 0
            && estimate.compiled_plugin_packed_decode_count == 0
            && estimate.unresolved_plugin_packed_decode_count == 0
            && estimate.unverified_plugin_partition_count == 0,
        "plugin plan may materialize full decoded weights before forward: {} host initializer decode(s), {} unclassified host decode(s) ({} logical bytes total), {} compiled plugin full-decode kernel(s) ({} logical bytes), {} unresolved plugin decode(s), and {} plugin partition(s) without verified compiled-decode inventory; use native packed matmul or row-gather kernels and a plugin that reports its compiled inventory before retrying",
        estimate.host_packed_weight_decode_count,
        estimate.host_unclassified_packed_decode_count,
        estimate.host_packed_decode_bytes,
        estimate.compiled_plugin_packed_decode_count,
        estimate.plugin_packed_decode_bytes,
        estimate.unresolved_plugin_packed_decode_count,
        estimate.unverified_plugin_partition_count,
    );
    Ok(())
}

fn main() -> anyhow::Result<()> {
    let mut args = std::env::args().skip(1).collect::<Vec<_>>();
    let mut plan_only = false;
    let mut benchmark = None;
    let mut device = NativeDecodeDevice::Cpu;
    let mut offload_graph = false;
    let mut require_full_graph = false;
    loop {
        match args.first().map(String::as_str) {
            Some("--plan-only") => {
                plan_only = true;
                args.remove(0);
            }
            Some("--benchmark") => {
                ensure!(
                    args.len() >= 4,
                    "--benchmark requires WARMUPS RUNS DECODE_STEPS"
                );
                let values = args[1..4]
                    .iter()
                    .map(|s| s.parse::<usize>())
                    .collect::<Result<Vec<_>, _>>()?;
                ensure!(
                    values.iter().all(|&v| v > 0),
                    "benchmark warmups, runs and steps must be positive"
                );
                benchmark = Some((values[0], values[1], values[2]));
                args.drain(..4);
            }
            Some("--hybrid-graph") => {
                offload_graph = true;
                args.remove(0);
            }
            Some("--require-full-graph") => {
                require_full_graph = true;
                args.remove(0);
            }
            Some("--plugin") => {
                ensure!(
                    matches!(device, NativeDecodeDevice::Cpu) && !offload_graph,
                    "--plugin cannot be combined with --hybrid-experts or --hybrid-graph; select one explicit placement"
                );
                ensure!(
                    args.len() >= 6,
                    "--plugin requires LIBRARY PROVIDER WEIGHTS_ARENA_BYTES SESSION_ARENA_BYTES STEP_ARENA_BYTES"
                );
                device = NativeDecodeDevice::Plugin {
                    library: args[1].clone().into(),
                    registration_name: None,
                    provider_name: args[2].clone(),
                    require_full_graph: false,
                    dimension_overrides: vec![],
                    host_arenas: Some(NativePluginHostArenaCapacities {
                        weights: args[3]
                            .parse()
                            .context("parse plugin Host weights arena bytes")?,
                        session_workspace: args[4]
                            .parse()
                            .context("parse plugin Host session arena bytes")?,
                        step_workspace: args[5]
                            .parse()
                            .context("parse plugin Host step arena bytes")?,
                    }),
                };
                args.drain(..6);
            }
            Some("--hybrid-experts") => {
                ensure!(
                    matches!(device, NativeDecodeDevice::Cpu),
                    "--hybrid-experts cannot be combined with --plugin or repeated; select one explicit placement"
                );
                ensure!(
                    args.len() >= 10,
                    "--hybrid-experts requires LIBRARY PROVIDER DEVICE CACHE_BYTES CPU_MISS_SHARE MAX_BATCH_ROWS WEIGHTS_ARENA_BYTES SESSION_ARENA_BYTES STEP_ARENA_BYTES"
                );
                device = NativeDecodeDevice::HybridExperts {
                    library: args[1].clone().into(),
                    registration_name: None,
                    provider_name: args[2].clone(),
                    device_label: args[3].clone(),
                    offload_graph: false,
                    cache: onnx_runtime_ep_api::ExpertCachePolicy::new(
                        args[4]
                            .parse()
                            .context("parse per-operation encoded expert cache bytes")?,
                        args[5].parse().context("parse CPU expert miss share")?,
                        args[6]
                            .parse()
                            .context("parse cached expert maximum batch rows")?,
                    )?,
                    host_arenas: NativePluginHostArenaCapacities {
                        weights: args[7]
                            .parse()
                            .context("parse plugin Host weights arena bytes")?,
                        session_workspace: args[8]
                            .parse()
                            .context("parse plugin Host session arena bytes")?,
                        step_workspace: args[9]
                            .parse()
                            .context("parse plugin Host step arena bytes")?,
                    },
                };
                args.drain(..10);
            }
            _ => break,
        }
    }
    ensure!(
        args.len() >= 5,
        "usage: native_checkpoint_probe [--plan-only | --benchmark WARMUPS RUNS DECODE_STEPS] [--require-full-graph --plugin LIBRARY PROVIDER WEIGHTS_ARENA_BYTES SESSION_ARENA_BYTES STEP_ARENA_BYTES | --hybrid-graph --hybrid-experts LIBRARY PROVIDER DEVICE CACHE_BYTES CPU_MISS_SHARE MAX_BATCH_ROWS WEIGHTS_ARENA_BYTES SESSION_ARENA_BYTES STEP_ARENA_BYTES] MODEL OUTPUT_PREFIX HOST_ALLOWANCE_BYTES CONTEXT TOKEN_ID [TOKEN_ID ...]; cache bytes apply per exporting operation; Host allowance is conservative backing admission, not physical RAM or RSS"
    );
    ensure!(
        !plan_only || benchmark.is_none(),
        "--plan-only and --benchmark are mutually exclusive"
    );
    if require_full_graph {
        let NativeDecodeDevice::Plugin {
            require_full_graph, ..
        } = &mut device
        else {
            anyhow::bail!(
                "--require-full-graph requires --plugin; select an explicit plugin placement"
            );
        };
        *require_full_graph = true;
    }
    if offload_graph {
        ensure!(
            !matches!(device, NativeDecodeDevice::Plugin { .. }),
            "--hybrid-graph cannot be combined with --plugin; select whole-graph plugin placement or cached expert placement"
        );
        let NativeDecodeDevice::HybridExperts { offload_graph, .. } = &mut device else {
            anyhow::bail!(
                "--hybrid-graph requires --hybrid-experts with an explicit plugin and arenas"
            );
        };
        *offload_graph = true;
    }
    let prefix = PathBuf::from(&args[1]);
    let host_bytes: u64 = args[2]
        .parse()
        .context("parse explicit Host backing allowance")?;
    let context: NonZeroUsize = args[3]
        .parse()
        .context("parse positive load context ceiling")?;
    let prompt = args[4..]
        .iter()
        .map(|s| {
            s.parse::<u32>()
                .with_context(|| format!("parse original token ID {s:?}"))
        })
        .collect::<anyhow::Result<Vec<_>>>()?;
    ensure!(
        prompt.len() < context.get(),
        "prompt must leave one cached-decode position under context ceiling {context}"
    );
    if let Some((warmups, runs, steps)) = benchmark {
        ensure!(
            warmups.checked_add(runs).is_some(),
            "benchmark run count overflows"
        );
        ensure!(
            prompt
                .len()
                .checked_add(steps)
                .is_some_and(|v| v <= context.get()),
            "benchmark prompt and decode steps exceed context ceiling {context}"
        );
    }
    let teacher = *prompt
        .last()
        .context("teacher-forced prompt must contain a token")?;
    let mut config = EngineConfig {
        decode_backend: EngineDecodeBackend::Native,
        native_device: Some(device.clone()),
        context_limit: Some(context),
        ..Default::default()
    };
    config.limits.host_ram_limit = onnx_genai_scheduler::ResourceLimit::Bytes(host_bytes);
    let load_begin = std::time::Instant::now();
    let mut engine = Engine::from_dir(std::path::Path::new(&args[0]), config).context(
        "load original checkpoint with explicit Native placement and load context ceiling",
    )?;
    let load_wall_s = load_begin.elapsed().as_secs_f64();
    let provider = engine.execution_provider_status();
    let native = engine
        .native_decode_session_mut()
        .context("requested Native checkpoint has no decoder session")?;
    let mapped_weight_capacity_bytes = native.mapped_weight_capacity_bytes()?;
    let graph = native.compiled_graph();
    let memory_estimate = estimate_static_outputs(graph)?;
    let mut operators = BTreeMap::<String, usize>::new();
    let mut packed = Vec::new();
    let mut static_outputs = Vec::new();
    for (_, node) in graph.nodes.iter() {
        *operators
            .entry(format!("{}::{}", node.domain, node.op_type))
            .or_default() += 1;
        for id in node.output_values() {
            let value = graph.value(id);
            if let Some(bytes) = static_output_bytes(value)? {
                static_outputs.push((bytes, node, value));
            }
        }
        if matches!(
            node.op_type.as_str(),
            "DequantizePacked"
                | "DequantizePackedGather"
                | "PackedMatMul"
                | "PackedGroupedMatMul"
                | "BlockQuantizedMatMul"
                | "SoftmaxFirstRoutedMoE"
        ) {
            let attributes = node
                .attributes
                .iter()
                .filter_map(|(name, value)| {
                    use onnx_runtime_ir::Attribute;
                    let value = match value {
                        Attribute::Int(value) => serde_json::json!(value),
                        Attribute::Ints(value) => serde_json::json!(value),
                        Attribute::Float(value) => serde_json::json!(value),
                        Attribute::Floats(value) => serde_json::json!(value),
                        Attribute::String(value) => {
                            serde_json::json!(String::from_utf8_lossy(value))
                        }
                        _ => return None,
                    };
                    Some((name.clone(), value))
                })
                .collect::<BTreeMap<_, _>>();
            packed.push(serde_json::json!({
                "domain": node.domain,
                "op": node.op_type,
                "inputs": node.inputs.iter().map(|id| id.map(|id| serde_json::json!({"name":graph.value(id).name,"shape":format!("{:?}",graph.value(id).shape),"dtype":format!("{:?}",graph.value(id).dtype),"initializer":graph.is_initializer(id)}))).collect::<Vec<_>>(),
                "consumers": node.output_values().flat_map(|id| graph.uses(id).into_iter().map(|(consumer, input)| {
                    let consumer = graph.node(consumer);
                    serde_json::json!({"domain": consumer.domain, "op": consumer.op_type, "input": input})
                })).collect::<Vec<_>>(),
                "attributes": attributes,
                "stream_decoded_rows": node.attr("_nxrt_stream_decoded_rows").and_then(onnx_runtime_ir::Attribute::as_int),
            }));
        }
    }
    static_outputs.sort_unstable_by_key(|(bytes, _, _)| std::cmp::Reverse(*bytes));
    let largest_static_outputs = static_outputs
        .iter()
        .take(32)
        .map(|(bytes, node, value)| {
            serde_json::json!({
                "bytes": bytes,
                "producer": format!("{}::{}", node.domain, node.op_type),
                "name": value.name,
                "shape": format!("{:?}", value.shape),
                "dtype": format!("{:?}", value.dtype),
            })
        })
        .collect::<Vec<_>>();
    // This is the source graph for each claim, not the rewritten kernel plan.
    let partitions: Vec<_> = graph.nodes.iter().filter_map(|(id, node)| {
        let source = onnx_runtime_session::plugin_shape_graph(node)?;
        let nodes: Vec<_> = source.nodes.iter().map(|(id, node)| {
            let packed = if node.is_default_domain() && node.op_type == "DequantizePacked" {
                Some(onnx_runtime_ir::dequantize_packed::Metadata::from_node(node).map_or_else(
                    |error| serde_json::json!({"error":error}),
                    |m| serde_json::json!({"shape":m.shape(),"format":format!("{:?}",m.format()),"encoded_bytes":m.packed_bytes()}),
                ))
            } else { None };
            serde_json::json!({"id":id.0,"domain":node.domain,"op":node.op_type,
                "inputs":node.inputs.iter().map(|v| v.map(|v| v.0)).collect::<Vec<_>>(),
                "outputs":node.outputs.iter().map(|v| v.map(|v| v.0)).collect::<Vec<_>>(),"packed":packed})
        }).collect();
        Some(serde_json::json!({"node":id.0,"name":node.name,
            "inputs":source.inputs.iter().map(|v| v.0).collect::<Vec<_>>(),
            "outputs":source.outputs.iter().map(|v| v.0).collect::<Vec<_>>(),"nodes":nodes}))
    }).collect();
    let plan_path = prefix.with_extension("plan.json");
    let mut plan_file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&plan_path)
        .with_context(|| {
            format!(
                "create fresh compiled graph summary {}; use a fresh output prefix",
                plan_path.display()
            )
        })?;
    plan_file.write_all(&serde_json::to_vec_pretty(&serde_json::json!({"scope":"actual_compiled_native_graph_before_forward","placement":format!("{device:?}"),"load_wall_s":load_wall_s,"benchmark":benchmark,"provider":provider,"context_ceiling":context.get(),"planned_prompt_ids":prompt,"planned_teacher_forced_id":teacher,"operators":operators,"packed_operators":packed,"plugin_partitions":partitions,"largest_static_outputs":largest_static_outputs,"memory_estimate":{"scope":"unmeasured mapped-file capacity, static Host outputs, and compiled full-decode outputs (including boundaries) when declared; otherwise conservative source full packed decodes. This can double-count reusable or boundary payloads and excludes dynamic tensors, other provider allocations and physical residency","mapped_weight_capacity_bytes":mapped_weight_capacity_bytes,"metal_allocated_bytes":null,"static_outputs":memory_estimate}}))?)?;
    plan_file.flush()?;
    if plan_only {
        println!(
            "{}",
            serde_json::json!({"scope":"actual_compiled_native_graph_without_forward","plan":plan_path,"provider":provider})
        );
        return Ok(());
    }
    if matches!(
        &device,
        NativeDecodeDevice::Plugin { .. } | NativeDecodeDevice::HybridExperts { .. }
    ) {
        require_packed_plugin_weights(&memory_estimate)?;
    }
    check_static_output_budget(&memory_estimate, mapped_weight_capacity_bytes, host_bytes)?;
    if let Some((warmups, runs, steps)) = benchmark {
        println!(
            "{}",
            serde_json::json!({"phase":"load", "wall_s":load_wall_s, "placement":format!("{device:?}"), "provider":provider, "warmups":warmups,"runs":runs,"decode_steps":steps,"prompt_ids":prompt})
        );
        return benchmark_forward(native, &prefix, &prompt, warmups, runs, steps);
    }
    let mut next = prompt.clone();
    let mut past = 0;
    let mut predicted = Vec::new();
    let mut widths = Vec::new();
    let mut consumed = Vec::new();
    let mut context_lengths = Vec::new();
    let mut queried_positions = Vec::new();
    for step in 0..2 {
        consumed.push(next.clone());
        let logits = native
            .decode(&next, past)
            .with_context(|| format!("execute actual Native checkpoint forward step{step}"))?;
        past += next.len();
        ensure!(
            native.current_len() == past,
            "actual Native cached context length {} differs from consumed prefix {past}",
            native.current_len()
        );
        context_lengths.push(native.current_len());
        queried_positions.push(past - 1);
        let row = logits
            .iter()
            .next_back()
            .context("actual forward returned no logits rows")?;
        ensure!(
            !row.is_empty() && row.iter().all(|v| v.is_finite()),
            "actual forward step{step} returned empty or nonfinite logits"
        );
        ensure!(
            widths.first().is_none_or(|width| *width == row.len()),
            "actual forward step{step} changed vocabulary width from {:?} to {}",
            widths.first(),
            row.len()
        );
        let mut best = 0;
        for index in 1..row.len() {
            if row[index] > row[best] {
                best = index;
            }
        }
        let id = u32::try_from(best).context("actual greedy token ID exceeds public token type")?;
        let output = PathBuf::from(format!("{}.step{step}.f32", prefix.display()));
        let mut file = std::io::BufWriter::new(
            std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&output)
                .with_context(|| format!("create fresh logits output {}", output.display()))?,
        );
        for value in row.iter() {
            file.write_all(&value.to_le_bytes())?;
        }
        file.flush()?;
        widths.push(row.len());
        predicted.push(id);
        // Teacher-force an explicit original prompt token so both independent
        // implementations consume identical IDs even if their argmax differs.
        next = vec![teacher];
    }
    println!(
        "{}",
        serde_json::json!({"scope":if device == NativeDecodeDevice::Cpu {"native_cpu_actual_checkpoint_forward"} else {"native_hybrid_expert_actual_checkpoint_forward"},"placement":format!("{device:?}"),"prompt_ids":prompt,"consumed_ids":consumed,"context_lengths":context_lengths,"queried_logit_positions":queried_positions,"teacher_forced_id":teacher,"greedy_ids":predicted,"logits_widths":widths,"dtype":"little_endian_f32","context_ceiling":context.get(),"provider":provider})
    );
    Ok(())
}

#[derive(Clone, Copy)]
struct ProcessUsage {
    cpu_seconds: f64,
    minor_page_faults: u64,
    major_page_faults: u64,
}

impl ProcessUsage {
    fn since(self, earlier: Self) -> Self {
        Self {
            cpu_seconds: self.cpu_seconds - earlier.cpu_seconds,
            minor_page_faults: self.minor_page_faults - earlier.minor_page_faults,
            major_page_faults: self.major_page_faults - earlier.major_page_faults,
        }
    }
}

#[cfg(unix)]
fn process_usage() -> Option<ProcessUsage> {
    let mut usage = std::mem::MaybeUninit::<libc::rusage>::uninit();
    // SAFETY: getrusage initializes this correctly sized output on success.
    if unsafe { libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()) } != 0 {
        return None;
    }
    // SAFETY: getrusage succeeded and initialized usage.
    let usage = unsafe { usage.assume_init() };
    Some(ProcessUsage {
        cpu_seconds: usage.ru_utime.tv_sec as f64
            + usage.ru_stime.tv_sec as f64
            + (usage.ru_utime.tv_usec + usage.ru_stime.tv_usec) as f64 / 1e6,
        minor_page_faults: u64::try_from(usage.ru_minflt).ok()?,
        major_page_faults: u64::try_from(usage.ru_majflt).ok()?,
    })
}
#[cfg(not(unix))]
fn process_usage() -> Option<ProcessUsage> {
    None
}

fn benchmark_forward(
    native: &mut onnx_genai_engine::native_decode::NativeDecodeSession,
    prefix: &std::path::Path,
    prompt: &[u32],
    warmups: usize,
    runs: usize,
    steps: usize,
) -> anyhow::Result<()> {
    let teacher = *prompt.last().context("benchmark requires a prompt token")?;
    let mut reference: Vec<Vec<f32>> = Vec::new();
    for run in 0..warmups + runs {
        native.reset()?;
        let mut past = 0;
        for step in 0..=steps {
            let tokens = if step == 0 {
                prompt
            } else {
                std::slice::from_ref(&teacher)
            };
            let usage_before = process_usage();
            let begin = std::time::Instant::now();
            // Stops at synchronous Host logits, before validation and file I/O.
            let logits = native
                .decode(tokens, past)
                .with_context(|| format!("benchmark run {run} forward {step}"))?;
            let wall_s = begin.elapsed().as_secs_f64();
            let usage = usage_before
                .zip(process_usage())
                .map(|(before, after)| after.since(before));
            past += tokens.len();
            ensure!(
                native.current_len() == past,
                "benchmark cache length differs from consumed prefix at run {run} step {step}"
            );
            let row = logits
                .iter()
                .next_back()
                .context("benchmark returned no logits")?;
            ensure!(
                !row.is_empty() && row.iter().all(|x| x.is_finite()),
                "benchmark returned empty/nonfinite logits at run {run} step {step}"
            );
            if run == 0 {
                reference.push(row.to_vec());
            }
            let expected = &reference[step];
            ensure!(
                row.len() == expected.len(),
                "benchmark vocabulary width changed"
            );
            let mut max_error = 0.0f32;
            for (a, b) in row.iter().zip(expected) {
                max_error = max_error.max((a - b).abs());
                ensure!(
                    (a - b).abs() <= 0.0002 * (1.0 + b.abs()),
                    "benchmark repeated logits differ at run {run} step {step}: {a} vs {b}"
                );
            }
            let greedy = row
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.total_cmp(b))
                .context("empty logits")?
                .0;
            let output = PathBuf::from(format!("{}.run{run}.step{step}.f32", prefix.display()));
            let mut file = std::io::BufWriter::new(
                std::fs::OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(&output)
                    .with_context(|| {
                        format!("write fresh benchmark logits {}", output.display())
                    })?,
            );
            for value in row.iter() {
                file.write_all(&value.to_le_bytes())?;
            }
            file.flush()?;
            println!(
                "{}",
                serde_json::json!({"phase":if step==0 {"prefill"}else{"decode"},"warmup":run<warmups,"run":run,"step":step,"wall_s":wall_s,"cpu_s":usage.map(|u|u.cpu_seconds),"minor_page_faults":usage.map(|u|u.minor_page_faults),"major_page_faults":usage.map(|u|u.major_page_faults),"past":past,"input_tokens":tokens.len(),"vocab":row.len(),"greedy":greedy,"max_repeat_error":max_error,"logits":output})
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use onnx_runtime_ir::{Dim, Node, NodeId, static_shape};

    #[test]
    fn static_output_guard_counts_real_intermediates_and_rejects_insufficient_budget() {
        let mut graph = Graph::new();
        let input = graph.create_named_value("input", DataType::Float32, static_shape([2, 3]));
        let expanded =
            graph.create_named_value("expanded", DataType::Float32, static_shape([2, 3]));
        let output = graph.create_named_value("output", DataType::Float32, static_shape([2, 3]));
        let symbol = Dim::Symbolic(graph.intern_symbol("dynamic"));
        let dynamic = graph.create_named_value("dynamic", DataType::Float32, vec![symbol]);
        let packed = graph.create_named_value("packed", DataType::Uint4, static_shape([3]));
        graph.add_input(input);
        graph.insert_node(Node::new(
            NodeId(0),
            "NativePluginFused",
            vec![Some(input)],
            vec![expanded, dynamic, packed],
        ));
        graph.insert_node(Node::new(
            NodeId(0),
            "Identity",
            vec![Some(expanded)],
            vec![output],
        ));
        graph.add_output(output);

        let estimate = estimate_static_outputs(&graph).unwrap();
        assert_eq!(estimate.host_intermediate_bytes, 26);
        assert_eq!(estimate.host_intermediate_bytes_by_dtype["Float32"], 24);
        assert_eq!(estimate.host_intermediate_bytes_by_dtype["Uint4"], 2);
        assert_eq!(estimate.unresolved_output_count, 1);
        assert_eq!(estimate.plugin_partitions.len(), 1);
        assert_eq!(
            estimate.plugin_partitions[0].host_output_bytes_by_dtype["Float32"],
            24
        );
        assert_eq!(estimate.plugin_partitions[0].unresolved_output_count, 1);
        let error = check_static_output_budget(&estimate, 24, 49).unwrap_err();
        let text = error.to_string();
        assert!(text.contains("capacity (24 bytes)"), "{text}");
        assert!(text.contains("outputs (26 bytes)"), "{text}");
        assert!(text.contains("total 50 bytes"), "{text}");
        assert!(text.contains("allowance of 49 bytes"), "{text}");
        assert!(text.contains("packed execution path"), "{text}");
        assert!(
            text.contains("not measured peak or resident memory"),
            "{text}"
        );
        check_static_output_budget(&estimate, 24, 50).unwrap();
        assert!(check_static_output_budget(&estimate, u64::MAX, u64::MAX).is_err());
    }

    #[test]
    fn static_output_guard_counts_source_decodes_including_boundaries() {
        let mut source = Graph::new();
        let internal =
            source.create_named_value("internal", DataType::Float32, static_shape([4, 8]));
        let boundary =
            source.create_named_value("boundary", DataType::Float16, static_shape([4, 8]));
        let symbolic = onnx_runtime_ir::Dim::Symbolic(source.intern_symbol("unknown"));
        let unknown = source.create_named_value("unknown", DataType::Float32, vec![symbolic]);
        for output in [internal, boundary, unknown] {
            source.insert_node(Node::new(
                NodeId(0),
                "DequantizePacked",
                vec![],
                vec![output],
            ));
        }
        source.add_output(boundary);
        let mut partition = PartitionOutputEstimate::default();
        let mut estimate = StaticOutputEstimate::default();
        estimate_claimed_nodes(&source, &mut partition, &mut estimate).unwrap();
        assert_eq!(partition.packed_decode_outputs.len(), 3);
        assert_eq!(estimate.plugin_packed_decode_bytes, 192);
        assert_eq!(estimate.plugin_packed_decode_bytes_by_dtype["Float32"], 128);
        assert_eq!(estimate.plugin_packed_decode_bytes_by_dtype["Float16"], 64);
        assert_eq!(estimate.unresolved_plugin_packed_decode_count, 1);
        estimate.host_intermediate_bytes = 32;
        let error = check_static_output_budget(&estimate, 48, 271).unwrap_err();
        let text = error.to_string();
        assert!(
            text.contains("plugin packed-decode payloads (192 bytes)"),
            "{text}"
        );
        assert!(text.contains("total 272 bytes"), "{text}");
        check_static_output_budget(&estimate, 48, 272).unwrap();
        estimate.plugin_packed_decode_bytes = u64::MAX;
        assert!(check_static_output_budget(&estimate, 48, u64::MAX).is_err());
    }

    #[test]
    fn compiled_inventory_can_clear_only_proven_decodes() {
        use onnx_runtime_ep_api::abi::packed_decode_inventory::{
            PackedDecodeBytes, PackedDecodeInventory,
        };
        let mut source = StaticOutputEstimate::default();
        source.plugin_packed_decode_bytes = 128;
        source
            .plugin_packed_decode_bytes_by_dtype
            .insert("Float32".into(), 128);
        source.unresolved_plugin_packed_decode_count = 1;

        let mut actual = StaticOutputEstimate::default();
        let mut partition = PartitionOutputEstimate::default();
        merge_partition_decode_estimate(
            &mut actual,
            &source,
            &mut partition,
            Some(&PackedDecodeInventory::Known(PackedDecodeBytes::default())),
        )
        .unwrap();
        assert_eq!(partition.compiled_full_decode_count, Some(0));
        require_packed_plugin_weights(&actual).unwrap();

        let mut fallback = StaticOutputEstimate::default();
        let mut partition = PartitionOutputEstimate::default();
        merge_partition_decode_estimate(
            &mut fallback,
            &source,
            &mut partition,
            Some(&PackedDecodeInventory::Unknown("unavailable".into())),
        )
        .unwrap();
        assert_eq!(fallback.plugin_packed_decode_bytes, 128);
        assert_eq!(fallback.unresolved_plugin_packed_decode_count, 1);
        assert_eq!(fallback.unverified_plugin_partition_count, 1);
        assert_eq!(
            partition.compiled_inventory_issue.as_deref(),
            Some("unavailable")
        );
        assert!(require_packed_plugin_weights(&fallback).is_err());

        let mut boundary = StaticOutputEstimate::default();
        merge_partition_decode_estimate(
            &mut boundary,
            &StaticOutputEstimate::default(),
            &mut PartitionOutputEstimate::default(),
            Some(&PackedDecodeInventory::Known(PackedDecodeBytes {
                full_decode_count: 1,
                float16_bytes: 64,
                ..Default::default()
            })),
        )
        .unwrap();
        assert_eq!(boundary.plugin_packed_decode_bytes, 64);
        assert!(require_packed_plugin_weights(&boundary).is_err());
    }

    #[test]
    fn packed_weight_guard_rejects_unverified_inventory_and_empty_full_decodes() {
        use onnx_runtime_ep_api::abi::packed_decode_inventory::{
            PackedDecodeBytes, PackedDecodeInventory,
        };

        for inventory in [
            None,
            Some(PackedDecodeInventory::Unknown("unavailable".into())),
        ] {
            let mut estimate = StaticOutputEstimate::default();
            merge_partition_decode_estimate(
                &mut estimate,
                &StaticOutputEstimate::default(),
                &mut PartitionOutputEstimate::default(),
                inventory.as_ref(),
            )
            .unwrap();
            let error = require_packed_plugin_weights(&estimate).unwrap_err();
            assert!(
                error
                    .to_string()
                    .contains("1 plugin partition(s) without verified"),
                "{error}"
            );
        }

        let mut estimate = StaticOutputEstimate::default();
        merge_partition_decode_estimate(
            &mut estimate,
            &StaticOutputEstimate::default(),
            &mut PartitionOutputEstimate::default(),
            Some(&PackedDecodeInventory::Known(PackedDecodeBytes {
                full_decode_count: 1,
                ..Default::default()
            })),
        )
        .unwrap();
        let error = require_packed_plugin_weights(&estimate).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("1 compiled plugin full-decode kernel(s)"),
            "{error}"
        );
    }

    #[test]
    fn packed_weight_guard_rejects_host_initializer_decode() {
        use onnx_runtime_ir::{TensorData, WeightRef};

        let mut graph = Graph::new();
        let weight = graph.create_named_value("weight", DataType::Uint8, static_shape([34]));
        graph.set_initializer(
            weight,
            WeightRef::Inline(TensorData::from_raw(DataType::Uint8, vec![34], vec![0; 34]).into()),
        );
        let decoded = graph.create_named_value("decoded", DataType::Float32, static_shape([32]));
        graph.insert_node(Node::new(
            NodeId(0),
            "DequantizePacked",
            vec![Some(weight)],
            vec![decoded],
        ));
        let estimate = estimate_static_outputs(&graph).unwrap();
        assert_eq!(estimate.host_packed_weight_decode_count, 1);
        assert_eq!(estimate.host_unclassified_packed_decode_count, 0);
        assert_eq!(estimate.host_packed_decode_bytes, 128);
        let text = require_packed_plugin_weights(&estimate)
            .unwrap_err()
            .to_string();
        assert!(text.contains("1 host initializer decode(s)"), "{text}");
        assert!(text.contains("128 logical bytes"), "{text}");
        assert!(text.contains("packed matmul or row-gather"), "{text}");
    }

    #[test]
    fn packed_weight_guard_fails_closed_for_unclassified_host_input() {
        let mut graph = Graph::new();
        let packed = graph.create_named_value("packed", DataType::Uint8, static_shape([34]));
        graph.add_input(packed);
        let decoded = graph.create_named_value("decoded", DataType::Float32, static_shape([32]));
        graph.insert_node(Node::new(
            NodeId(0),
            "DequantizePacked",
            vec![Some(packed)],
            vec![decoded],
        ));
        let estimate = estimate_static_outputs(&graph).unwrap();
        assert_eq!(estimate.host_packed_weight_decode_count, 0);
        assert_eq!(estimate.host_unclassified_packed_decode_count, 1);
        assert_eq!(estimate.host_packed_decode_bytes, 128);
        let text = require_packed_plugin_weights(&estimate)
            .unwrap_err()
            .to_string();
        assert!(text.contains("1 unclassified host decode(s)"), "{text}");
    }

    #[test]
    fn static_output_estimate_rejects_overflow() {
        let mut graph = Graph::new();
        let output = graph.create_named_value(
            "too_large",
            DataType::Float32,
            static_shape([usize::MAX, 2]),
        );
        graph.insert_node(Node::new(NodeId(0), "Identity", vec![], vec![output]));
        let error = estimate_static_outputs(&graph).unwrap_err();
        assert!(error.to_string().contains("too_large"), "{error}");
        assert!(
            error.to_string().contains("reduce its dimensions"),
            "{error}"
        );
    }
}
