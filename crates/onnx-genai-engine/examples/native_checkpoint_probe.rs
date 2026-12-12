//! Export the actual compiled Native graph summary and two complete logits rows.
//! No reference math or model-specific architecture decisions live here.
//! --plan-only loads and compiles original weights, but returns before decoder forward.
use anyhow::{Context, ensure};
use onnx_genai_engine::{
    Engine, EngineConfig, EngineDecodeBackend, ImportedKvStorage, NativeDecodeDevice,
    NativePluginHostArenaCapacities, NativePluginHostResources,
};
use std::{collections::BTreeMap, io::Write, num::NonZeroUsize, path::PathBuf};

#[cfg(feature = "staged-kv-tail-test-probe")]
fn report_staged_kv_tail(graph: &onnx_runtime_ir::Graph) {
    use onnx_runtime_session::{
        plugin_host_kv_tail_rows, plugin_shape_graph,
        plugin_staged_caller_sized_kv_tail_rows_for_test,
        plugin_uses_kernel_sized_outputs_for_test,
    };

    for (id, node) in graph.nodes.iter() {
        let Some(kernel_sized) = plugin_uses_kernel_sized_outputs_for_test(node) else {
            continue;
        };
        let body = plugin_shape_graph(node).expect("a compiled claim must retain its shape graph");
        let inputs = body
            .inputs
            .iter()
            .filter_map(|&id| body.value(id).name.as_deref());
        let outputs = body
            .outputs
            .iter()
            .filter_map(|&id| body.value(id).name.as_deref());
        let inputs: std::collections::BTreeSet<_> = inputs.collect();
        let kv: Vec<_> = outputs
            .filter_map(|present| {
                let suffix = present.strip_prefix("present_state.")?;
                if !suffix.ends_with(".fixed_key") && !suffix.ends_with(".fixed_value") {
                    return None;
                }
                let past = format!("past_state.{suffix}");
                let admits = inputs
                    .contains(past.as_str())
                    .then(|| plugin_host_kv_tail_rows(node, &past, present, "position_ids"))
                    .flatten();
                let caller_sized = inputs
                    .contains(past.as_str())
                    .then(|| {
                        plugin_staged_caller_sized_kv_tail_rows_for_test(
                            node,
                            &past,
                            present,
                            "position_ids",
                        )
                    })
                    .flatten();
                Some(serde_json::json!({
                    "past":past, "present":present, "rows":admits,
                    "test_caller_sized_rows": caller_sized,
                }))
            })
            .collect();
        println!(
            "{}",
            serde_json::json!({
                "probe":"staged_kv_tail",
                "partition":id.0,
                "nodes":body.nodes.len(),
                "kernel_sized_outputs":kernel_sized,
                "position_ids_on_boundary":inputs.contains("position_ids"),
                "output_count":body.outputs.len(),
                "fixed_kv":kv,
            })
        );
    }
}

/// A byte count is exact; MIN:PREFERRED explicitly permits a smaller arena.
fn parse_arena_capacity(value: &str) -> anyhow::Result<onnx_runtime_ep_api::CapacityRange> {
    use onnx_runtime_ep_api::CapacityRange;
    let parse = |text: &str| -> anyhow::Result<u64> {
        ensure!(
            !text.is_empty() && text.bytes().all(|b| b.is_ascii_digit()),
            "arena capacity {value:?} must be positive decimal BYTES or MIN:PREFERRED"
        );
        text.parse()
            .with_context(|| format!("arena capacity {value:?} exceeds u64 bytes"))
    };
    let capacity = if let Some((minimum, preferred)) = value.split_once(':') {
        CapacityRange::new(parse(minimum)?, parse(preferred)?)?
    } else {
        CapacityRange::exact(parse(value)?)
    };
    ensure!(
        capacity.minimum() > 0,
        "arena capacity {value:?} requires a positive minimum; use 'none' for unscoped plugin execution"
    );
    Ok(capacity)
}

#[cfg(test)]
mod arena_capacity_tests {
    use super::*;
    #[test]
    fn explicit_arena_bounds_are_validated_before_model_load() {
        assert_eq!(
            parse_arena_capacity("1024").unwrap(),
            onnx_runtime_ep_api::CapacityRange::exact(1024)
        );
        assert_eq!(
            parse_arena_capacity("512:1024").unwrap(),
            onnx_runtime_ep_api::CapacityRange::new(512, 1024).unwrap()
        );
        for value in [
            "0",
            "0:1024",
            "1024:512",
            "1:2:3",
            "-1",
            " 32",
            "+32",
            "1:",
            "18446744073709551616",
        ] {
            assert!(parse_arena_capacity(value).is_err(), "{value}");
        }
    }
}

fn parse_kv_storage(value: &str) -> anyhow::Result<ImportedKvStorage> {
    match value {
        "float32" => Ok(ImportedKvStorage::Float32),
        "float16" => Ok(ImportedKvStorage::Float16),
        "bfloat16" => Ok(ImportedKvStorage::Bfloat16),
        _ => anyhow::bail!("invalid GGUF K/V storage {value:?}; use float32, float16, or bfloat16"),
    }
}

fn main() -> anyhow::Result<()> {
    let mut args = std::env::args().skip(1).collect::<Vec<_>>();
    let mut plan_only = false;
    #[cfg(feature = "resident-kv-diagnostics")]
    let mut resident_position = None;
    #[cfg(feature = "resident-kv-diagnostics")]
    let mut compile_ordinary = false;
    #[cfg(feature = "resident-kv-diagnostics")]
    let mut forward_first = false;
    #[cfg(feature = "resident-kv-diagnostics")]
    let mut eager_control = false;
    #[cfg(feature = "resident-kv-diagnostics")]
    let mut resident_device_image = None;
    let mut rollback_check = false;
    let mut kv_storage = None;
    let mut benchmark = None;
    let mut last_logits = false;
    let mut greedy_feedback = false;
    let mut prompt_text = None;
    let mut device = NativeDecodeDevice::Cpu;
    let mut offload_graph = false;
    let mut plugin_entries = Vec::new();
    loop {
        match args.first().map(String::as_str) {
            Some("--plugin-option") => {
                ensure!(
                    args.len() >= 3,
                    "--plugin-option requires KEY VALUE; supply one explicit plugin session entry"
                );
                plugin_entries.push((args[1].clone(), args[2].clone()));
                args.drain(..3);
            }
            #[cfg(feature = "resident-kv-diagnostics")]
            Some("--resident-device-control") => {
                ensure!(
                    args.len() >= 2 && resident_device_image.is_none(),
                    "--resident-device-control requires one trusted Device probe dylib path"
                );
                resident_device_image = Some(std::path::PathBuf::from(args.remove(1)));
                args.remove(0);
            }
            Some("--kv-storage") => {
                ensure!(
                    args.len() >= 2 && kv_storage.is_none(),
                    "--kv-storage requires one storage type"
                );
                kv_storage = Some(parse_kv_storage(&args[1])?);
                args.drain(..2);
            }
            Some("--rollback-check") => {
                rollback_check = true;
                args.remove(0);
            }
            Some("--plan-only") => {
                plan_only = true;
                args.remove(0);
            }
            #[cfg(feature = "resident-kv-diagnostics")]
            Some("--resident-one-row") => {
                ensure!(
                    args.len() >= 2 && resident_position.is_none(),
                    "--resident-one-row requires one exact INT64 position input name"
                );
                resident_position = Some(args.remove(1));
                args.remove(0);
            }
            #[cfg(feature = "resident-kv-diagnostics")]
            Some("--resident-compile-ordinary") => {
                compile_ordinary = true;
                args.remove(0);
            }
            #[cfg(feature = "resident-kv-diagnostics")]
            Some("--resident-forward-first") => {
                forward_first = true;
                args.remove(0);
            }
            #[cfg(feature = "resident-kv-diagnostics")]
            Some("--resident-eager-control") => {
                eager_control = true;
                args.remove(0);
            }
            Some("--last-logits") => {
                last_logits = true;
                args.remove(0);
            }
            Some("--prompt-text") => {
                ensure!(
                    args.len() >= 2 && prompt_text.is_none(),
                    "--prompt-text requires one prompt"
                );
                prompt_text = Some(args.remove(1));
                args.remove(0);
            }
            Some("--greedy-feedback") => {
                greedy_feedback = true;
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
                    values[1] > 0 && values[2] > 0,
                    "benchmark runs and steps must be positive"
                );
                benchmark = Some((values[0], values[1], values[2]));
                args.drain(..4);
            }
            Some("--hybrid-graph") => {
                offload_graph = true;
                args.remove(0);
            }
            Some("--plugin") => {
                ensure!(
                    matches!(device, NativeDecodeDevice::Cpu) && !offload_graph,
                    "--plugin cannot be combined with --hybrid-experts or --hybrid-graph; select one explicit placement"
                );
                ensure!(
                    args.len() >= 4,
                    "--plugin requires LIBRARY PROVIDER followed by 'none', 'mapped', or three Host arena capacities"
                );
                let (plugin_host_resources, consumed) = if args[3] == "none" {
                    (None, 4)
                } else if args[3] == "mapped" {
                    (Some(NativePluginHostResources::MappedWeights), 4)
                } else {
                    ensure!(
                        args.len() >= 6,
                        "--plugin requires three Host arena capacities"
                    );
                    (
                        Some(NativePluginHostResources::Arenas(
                            NativePluginHostArenaCapacities {
                                weights: parse_arena_capacity(&args[3])
                                    .context("parse plugin Host weights arena capacity")?,
                                session_workspace: parse_arena_capacity(&args[4])
                                    .context("parse plugin Host session arena capacity")?,
                                step_workspace: parse_arena_capacity(&args[5])
                                    .context("parse plugin Host step arena capacity")?,
                            },
                        )),
                        6,
                    )
                };
                device = NativeDecodeDevice::Plugin {
                    library: args[1].clone().into(),
                    registration_name: None,
                    session_options: Default::default(),
                    provider_name: args[2].clone(),
                    require_full_graph: false,
                    dimension_overrides: vec![],
                    plugin_host_resources,
                };
                args.drain(..consumed);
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
                    session_options: Default::default(),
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
                        weights: parse_arena_capacity(&args[7])
                            .context("parse plugin Host weights arena capacity")?,
                        session_workspace: parse_arena_capacity(&args[8])
                            .context("parse plugin Host session arena capacity")?,
                        step_workspace: parse_arena_capacity(&args[9])
                            .context("parse plugin Host step arena capacity")?,
                    },
                };
                args.drain(..10);
            }
            _ => break,
        }
    }
    let has_plugin_options = !plugin_entries.is_empty();
    let session_options = onnx_runtime_ep_api::abi::PluginSessionOptions::new(plugin_entries)?;
    match &mut device {
        NativeDecodeDevice::Plugin {
            session_options: selected,
            ..
        }
        | NativeDecodeDevice::HybridExperts {
            session_options: selected,
            ..
        } => *selected = session_options,
        _ => ensure!(
            !has_plugin_options,
            "--plugin-option requires --plugin or --hybrid-experts; choose the intended provider before configuring it"
        ),
    }
    ensure!(
        args.len() >= 4 && (prompt_text.is_some() != (args.len() > 4)),
        "usage: native_checkpoint_probe [--kv-storage float32|float16|bfloat16] [--last-logits] [--greedy-feedback] [--prompt-text TEXT] [--plan-only | --rollback-check | --benchmark WARMUPS RUNS DECODE_STEPS] [--plugin-option KEY VALUE ...] [--plugin LIBRARY PROVIDER (none | WEIGHTS_ARENA_BYTES SESSION_ARENA_BYTES STEP_ARENA_BYTES) | --hybrid-graph --hybrid-experts LIBRARY PROVIDER DEVICE CACHE_BYTES CPU_MISS_SHARE MAX_BATCH_ROWS WEIGHTS_ARENA_BYTES SESSION_ARENA_BYTES STEP_ARENA_BYTES] MODEL OUTPUT_PREFIX HOST_ALLOWANCE_BYTES CONTEXT [TOKEN_ID ...]; cache bytes apply per exporting operation; Host allowance is conservative backing admission, not physical RAM or RSS"
    );
    ensure!(
        !plan_only || benchmark.is_none(),
        "--plan-only and --benchmark are mutually exclusive"
    );
    #[cfg(feature = "resident-kv-diagnostics")]
    ensure!(
        resident_position.is_none() || plan_only,
        "--resident-one-row is a diagnostic; use it with --plan-only"
    );
    #[cfg(feature = "resident-kv-diagnostics")]
    ensure!(
        !compile_ordinary || resident_position.is_some(),
        "--resident-compile-ordinary needs --plan-only --resident-one-row POSITION_INPUT"
    );
    #[cfg(feature = "resident-kv-diagnostics")]
    ensure!(
        !forward_first || (resident_position.is_some() && !compile_ordinary),
        "--resident-forward-first needs --plan-only --resident-one-row POSITION_INPUT and replaces --resident-compile-ordinary"
    );
    #[cfg(feature = "resident-kv-diagnostics")]
    ensure!(
        !eager_control
            || (plan_only && resident_position.is_some() && !compile_ordinary && !forward_first),
        "--resident-eager-control needs --plan-only --resident-one-row POSITION_INPUT and cannot combine with compile-only or first-stage modes"
    );
    #[cfg(feature = "resident-kv-diagnostics")]
    ensure!(
        resident_device_image.is_none()
            || (plan_only
                && resident_position.is_some()
                && !eager_control
                && !compile_ordinary
                && !forward_first),
        "--resident-device-control PATH requires --plan-only --resident-one-row POSITION_INPUT and no other resident execution mode"
    );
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
        !last_logits || benchmark.is_some(),
        "--last-logits requires --benchmark"
    );
    ensure!(
        !greedy_feedback || benchmark.is_some(),
        "--greedy-feedback requires --benchmark"
    );
    if let Some((warmups, runs, _)) = benchmark {
        ensure!(
            warmups.checked_add(runs).is_some(),
            "benchmark run count overflows"
        );
    }
    ensure!(
        !rollback_check || !(plan_only || benchmark.is_some()),
        "--rollback-check runs actual forwards and cannot be combined with --plan-only or --benchmark"
    );
    let validate_prompt = |prompt: &[u32]| -> anyhow::Result<()> {
        ensure!(!prompt.is_empty(), "prompt must contain at least one token");
        ensure!(
            prompt.len() < context.get(),
            "prompt must leave one cached-decode position under context ceiling {context}"
        );
        if rollback_check {
            ensure!(
                prompt.len() <= context.get().saturating_sub(3) && context.get() >= 4,
                "--rollback-check needs three available slots after the prompt"
            );
        }
        if let Some((_, _, steps)) = benchmark {
            ensure!(
                prompt
                    .len()
                    .checked_add(steps)
                    .is_some_and(|v| v <= context.get()),
                "benchmark prompt and decode steps exceed context ceiling {context}"
            );
        }
        Ok(())
    };
    if prompt_text.is_none() {
        validate_prompt(&prompt)?;
    }
    let mut config = EngineConfig {
        decode_backend: EngineDecodeBackend::Native,
        native_device: Some(device.clone()),
        context_limit: Some(context),
        ..Default::default()
    };
    config.limits.host_ram_limit = onnx_genai_scheduler::ResourceLimit::Bytes(host_bytes);
    if let Some(storage) = kv_storage {
        config.gguf_import.kv_storage = storage;
    }
    let gguf_kv_storage = match config.gguf_import.kv_storage {
        ImportedKvStorage::Float32 => "float32",
        ImportedKvStorage::Float16 => "float16",
        ImportedKvStorage::Bfloat16 => "bfloat16",
    };
    let load_begin = std::time::Instant::now();
    let mut engine = Engine::from_dir(std::path::Path::new(&args[0]), config).context(
        "load original checkpoint with explicit Native placement and load context ceiling",
    )?;
    let load_wall_s = load_begin.elapsed().as_secs_f64();
    let prompt = if let Some(text) = prompt_text {
        let ids = engine
            .tokenize(&text)
            .context("tokenize benchmark prompt")?;
        validate_prompt(&ids)?;
        ids
    } else {
        prompt
    };
    let teacher = *prompt
        .last()
        .context("prompt must contain at least one token")?;
    let provider = engine.execution_provider_status();
    let native = engine
        .native_decode_session_mut()
        .context("requested Native checkpoint has no decoder session")?;
    let graph = native.compiled_graph();
    #[cfg(feature = "staged-kv-tail-test-probe")]
    report_staged_kv_tail(graph);
    let mut operators = BTreeMap::<String, usize>::new();
    let mut packed = Vec::new();
    for (_, node) in graph.nodes.iter() {
        *operators
            .entry(format!("{}::{}", node.domain, node.op_type))
            .or_default() += 1;
        if matches!(
            node.op_type.as_str(),
            "DequantizePacked"
                | "DequantizePackedGather"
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
                "inputs": node.inputs.iter().map(|id| id.map(|id| serde_json::json!({"name":graph.value(id).name,"shape":format!("{:?}",graph.value(id).shape),"dtype":format!("{:?}",graph.value(id).dtype)}))).collect::<Vec<_>>(),
                "attributes": attributes,
                "stream_decoded_rows": node.attr("_nxrt_stream_decoded_rows").and_then(onnx_runtime_ir::Attribute::as_int),
            }));
        }
    }
    // Retain actual claim boundaries, not inferred device labels. A consumer
    // can audit packed source/consumer co-location before permitting forward.
    #[cfg(feature = "resident-kv-diagnostics")]
    let mut resident_outer_audit = Vec::new();
    #[cfg(feature = "resident-kv-diagnostics")]
    let mut resident_region_schedules = Vec::new();
    #[cfg(not(feature = "resident-kv-diagnostics"))]
    let resident_outer_audit: Vec<serde_json::Value> = Vec::new();
    #[cfg(not(feature = "resident-kv-diagnostics"))]
    let resident_region_schedules: Vec<serde_json::Value> = Vec::new();
    #[cfg(feature = "resident-kv-diagnostics")]
    if let Some(name) = resident_position.as_deref() {
        let mut matched = false;
        for (id, node) in graph.nodes.iter() {
            let Some(source) = onnx_runtime_session::plugin_shape_graph(node) else {
                continue;
            };
            let Some(&port) = source
                .inputs
                .iter()
                .find(|&&port| source.value(port).name.as_deref() == Some(name))
            else {
                continue;
            };
            matched = true;
            let specialized = onnx_runtime_session::resident_audit_one_row(source, port)
                .with_context(|| {
                    format!("specialize position port {name:?} in partition {}", id.0)
                })?;
            let (claims, schedule) = native.resident_outer_audit(
                &specialized,
                node,
                compile_ordinary,
                prompt.first().copied().filter(|_| forward_first),
                prompt
                    .first()
                    .filter(|_| eager_control)
                    .map(|&first| (first, prompt.get(1).copied())),
                resident_device_image
                    .as_deref()
                    .zip(prompt.first().copied())
                    .map(|(path, token)| ((token, prompt.get(1).copied()), port, path)),
            );
            resident_outer_audit.extend(claims);
            resident_region_schedules.push(schedule);
            for report in onnx_runtime_ep_api::abi::audit_resident_update_extents(
                &specialized,
                Some(port),
                Some((graph, node)),
            ) {
                eprintln!("resident one-row audit partition {}: {report}", id.0);
            }
        }
        ensure!(
            matched,
            "no plugin partition exposes position input {name:?}; use the original compiled position port name"
        );
    }
    let partitions: Vec<_> = graph.nodes.iter().filter_map(|(id, node)| {
        let source = onnx_runtime_session::plugin_shape_graph(node)?;
        #[cfg(feature = "resident-kv-diagnostics")]
        if plan_only {
            for report in onnx_runtime_ep_api::abi::audit_resident_update_extents(source, None, None) {
                eprintln!("resident extent audit partition {}: {report}", id.0);
            }
        }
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
    let state_ports = |ports: &[onnx_runtime_ir::ValueId], prefixes: &[&str]| {
        ports
            .iter()
            .filter_map(|&port| {
                let value = graph.value(port);
                let name = value.name.as_deref()?;
                prefixes
                    .iter()
                    .any(|prefix| name.starts_with(prefix))
                    .then(|| serde_json::json!({"name":name,"dtype":format!("{:?}",value.dtype)}))
            })
            .collect::<Vec<_>>()
    };
    let state_inputs = state_ports(&graph.inputs, &["past_state.", "past_key_values."]);
    let state_outputs = state_ports(&graph.outputs, &["present_state.", "present."]);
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
    let plan_scope = "actual_compiled_native_graph_before_forward";
    #[cfg(feature = "resident-kv-diagnostics")]
    let plan_scope = if forward_first {
        "ordinary_stage_zero_probe"
    } else if eager_control {
        "all_host_staged_eager_control"
    } else if resident_device_image.is_some() {
        "joined_resident_device_control"
    } else {
        plan_scope
    };
    plan_file.write_all(&serde_json::to_vec_pretty(&serde_json::json!({"scope":plan_scope,"placement":format!("{device:?}"),"load_wall_s":load_wall_s,"benchmark":benchmark,"provider":provider,"context_ceiling":context.get(),"gguf_kv_storage":gguf_kv_storage,"state_inputs":state_inputs,"state_outputs":state_outputs,"planned_prompt_ids":prompt,"planned_teacher_forced_id":(!greedy_feedback).then_some(teacher),"operators":operators,"packed_operators":packed,"plugin_partitions":partitions,"resident_outer_audit":resident_outer_audit,"resident_region_schedules":resident_region_schedules}))?)?;
    plan_file.flush()?;
    if plan_only {
        #[cfg(feature = "resident-kv-diagnostics")]
        if resident_device_image.is_some() {
            ensure!(
                resident_region_schedules
                    .iter()
                    .any(|p| p["schedule"]["resident_device_control"]["status"] == "executed"),
                "resident Device schedule did not publish a joined receipt; see {}",
                plan_path.display()
            );
            println!(
                "{}",
                serde_json::json!({"scope":plan_scope,"plan":plan_path,"provider":provider})
            );
            return Ok(());
        }
        #[cfg(feature = "resident-kv-diagnostics")]
        if eager_control {
            let executed = resident_region_schedules.iter().any(|partition| {
                partition["schedule"]["eager_host_control"]["status"] == "executed"
            });
            ensure!(
                executed,
                "all-Host eager control did not match the original partition; see exact refusals in {}",
                plan_path.display()
            );
            println!(
                "{}",
                serde_json::json!({"scope":"all_host_staged_eager_control","plan":plan_path,"provider":provider})
            );
            return Ok(());
        }
        #[cfg(feature = "resident-kv-diagnostics")]
        if forward_first {
            let executed = resident_region_schedules
                .iter()
                .any(|partition| partition["schedule"]["ordinary_forward"]["status"] == "executed");
            ensure!(
                executed,
                "ordinary stage 0 did not complete its one-token comparison; see forward refusals in {}",
                plan_path.display()
            );
            println!(
                "{}",
                serde_json::json!({"scope":"ordinary_stage_zero_only","plan":plan_path,"provider":provider})
            );
            return Ok(());
        }
        #[cfg(feature = "resident-kv-diagnostics")]
        if compile_ordinary {
            let all_compiled = !resident_region_schedules.is_empty()
                && resident_region_schedules.iter().all(|partition| {
                    let result = &partition["schedule"]["ordinary_compile"];
                    result["compiled"].as_u64().is_some_and(|count| count > 0)
                        && result["refused"].as_u64() == Some(0)
                });
            ensure!(
                all_compiled,
                "ordinary resident-schedule compilation is incomplete on its installed provider; see partition and stage refusals in {}",
                plan_path.display()
            );
        }
        println!(
            "{}",
            serde_json::json!({"scope":"actual_compiled_native_graph_without_forward","plan":plan_path,"provider":provider})
        );
        return Ok(());
    }
    if rollback_check {
        return check_rejected_prefix(native, &prompt, teacher);
    }
    if let Some((warmups, runs, steps)) = benchmark {
        println!(
            "{}",
            serde_json::json!({"phase":"load", "wall_s":load_wall_s, "placement":format!("{device:?}"), "provider":provider, "warmups":warmups,"runs":runs,"decode_steps":steps,"greedy_feedback":greedy_feedback,"prompt_ids":prompt})
        );
        return benchmark_forward(
            native,
            &prefix,
            &prompt,
            warmups,
            runs,
            steps,
            last_logits,
            greedy_feedback,
        );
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
    peak_rss_bytes: Option<u64>,
}

impl ProcessUsage {
    fn since(self, earlier: Self) -> Self {
        Self {
            cpu_seconds: self.cpu_seconds - earlier.cpu_seconds,
            minor_page_faults: self.minor_page_faults - earlier.minor_page_faults,
            major_page_faults: self.major_page_faults - earlier.major_page_faults,
            peak_rss_bytes: self.peak_rss_bytes,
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
        peak_rss_bytes: if cfg!(target_os = "macos") {
            u64::try_from(usage.ru_maxrss).ok()
        } else if cfg!(target_os = "linux") {
            u64::try_from(usage.ru_maxrss).ok()?.checked_mul(1024)
        } else {
            None
        },
    })
}
#[cfg(not(unix))]
fn process_usage() -> Option<ProcessUsage> {
    None
}

fn check_rejected_prefix(
    native: &mut onnx_genai_engine::native_decode::NativeDecodeSession,
    prompt: &[u32],
    teacher: u32,
) -> anyhow::Result<()> {
    #[cfg(feature = "staged-kv-tail-test-probe")]
    if std::env::var("NXRT_STAGED_KV_TAIL_REPEAT_TEST").as_deref() == Ok("1") {
        return check_repeated_staged_windows(native, prompt, teacher);
    }
    let base = prompt.len();
    ensure!(
        native.has_recurrent_state_public(),
        "--rollback-check requires a decoder with recurrent state"
    );
    // Rejected token IDs come from the validated prompt, including on models
    // with small vocabularies. Compare full logits against a clean, sequential
    // run with only the accepted prefix and the same continuation token.
    let draft = [teacher, prompt[0]];
    let continuation = [teacher, prompt[0]];
    let collect_continuation =
        |native: &mut onnx_genai_engine::native_decode::NativeDecodeSession, base| {
            continuation
                .iter()
                .enumerate()
                .map(|(i, token)| {
                    native
                        .decode_next_logits(std::slice::from_ref(token), base + i)?
                        .iter()
                        .next_back()
                        .map(|row| row.to_vec())
                        .context("continuation produced no logits")
                })
                .collect::<anyhow::Result<Vec<_>>>()
        };
    for accepted in [0, 1] {
        native.reset()?;
        native.decode_next_logits(prompt, 0)?;
        #[cfg(feature = "staged-kv-tail-test-probe")]
        let staged = if std::env::var("NXRT_STAGED_KV_TAIL_TEST_PROBE").as_deref() == Ok("1") {
            let (_, tails, carries) =
                native.exercise_caller_sized_verify_for_test(&draft, accepted)?;
            ensure!(
                tails > 0 && carries > 0,
                "staged verification must return both compact tails and ordinary carry outputs"
            );
            Some((tails, carries))
        } else {
            None
        };
        #[cfg(not(feature = "staged-kv-tail-test-probe"))]
        let staged: Option<(usize, usize)> = None;
        if staged.is_none() {
            let snapshot = native.snapshot_recurrent_state_public()?;
            let proposed = native.decode(&draft, base)?;
            ensure!(
                native.current_len() == base + draft.len() && proposed.len() == draft.len(),
                "Native verify did not materialize all {} draft positions",
                draft.len()
            );
            native.rollback_recurrent_to_accepted(&snapshot, base, &draft[..accepted])?;
        }
        ensure!(
            native.current_len() == base + accepted,
            "rollback published the wrong length"
        );
        let replayed = collect_continuation(native, base + accepted)?;
        let rolled_back_next_len = native.current_len();

        native.reset()?;
        native.decode_next_logits(prompt, 0)?;
        for (index, token) in draft[..accepted].iter().enumerate() {
            #[cfg(feature = "staged-kv-tail-test-probe")]
            if let Some(expected_counts) = staged {
                let (_, tails, carries) =
                    native.exercise_caller_sized_verify_for_test(std::slice::from_ref(token), 1)?;
                let counts = (tails, carries);
                ensure!(
                    counts == expected_counts,
                    "clean staged replay used different output bindings: {counts:?} versus {expected_counts:?}"
                );
                continue;
            }
            native.decode_next_logits(&[*token], base + index)?;
        }
        let reference = collect_continuation(native, base + accepted)?;
        let clean_next_len = native.current_len();
        ensure!(
            rolled_back_next_len == base + accepted + continuation.len()
                && rolled_back_next_len == clean_next_len,
            "rollback continuation ended at {rolled_back_next_len}, clean replay ended at {clean_next_len}; expected {}",
            base + accepted + continuation.len()
        );
        for (i, (actual, expected)) in replayed.iter().zip(&reference).enumerate() {
            ensure!(
                actual.len() == expected.len(),
                "rollback changed vocabulary width at continuation row {i}"
            );
            ensure!(
                actual
                    .iter()
                    .zip(expected)
                    .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()),
                "rollback accepting {accepted} of {} draft tokens changed vocabulary logits at continuation row {i}",
                draft.len()
            );
        }
        println!(
            "{}",
            serde_json::json!({
                "phase":"rejected_prefix", "base":base, "draft":draft.len(),
                "accepted":accepted, "rolled_back_next_len":rolled_back_next_len,
                "clean_next_len":clean_next_len,
                "vocab_logits":replayed.iter().map(Vec::len).sum::<usize>(),
                "continuation_rows":replayed.len(), "staged_tails_and_carries":staged, "bitwise":true
            })
        );
    }
    Ok(())
}

#[cfg(feature = "staged-kv-tail-test-probe")]
fn check_repeated_staged_windows(
    native: &mut onnx_genai_engine::native_decode::NativeDecodeSession,
    prompt: &[u32],
    teacher: u32,
) -> anyhow::Result<()> {
    let pattern = [0, 1, 0, 1];
    let draft = [teacher, prompt[0]];
    let continuation = prompt[1 % prompt.len()];
    let mut actual = Vec::new();
    native.reset()?;
    native.decode_next_logits(prompt, 0)?;
    for (window, accepted) in pattern.into_iter().enumerate() {
        let base = native.current_len();
        println!(
            "{}",
            serde_json::json!({"phase":"repeated_staged_window_begin","window":window,"base":base,"accepted":accepted})
        );
        let (_, tails, carries) = native.exercise_caller_sized_verify_for_test(&draft, accepted)?;
        ensure!(
            tails > 0 && carries > 0 && native.current_len() == base + accepted,
            "repeated compact verification must publish one exact accepted boundary and produce tails and carry"
        );
        let (rows, _, _) = native.exercise_caller_sized_verify_for_test(&[continuation], 1)?;
        ensure!(
            rows.len() == 1,
            "expected exactly one repeated continuation logits row"
        );
        actual.push((base, native.current_len(), rows[0].to_vec(), tails, carries));
    }

    native.reset()?;
    native.decode_next_logits(prompt, 0)?;
    for (window, (accepted, (base, cursor, logits, tails, carries))) in
        pattern.into_iter().zip(actual).enumerate()
    {
        ensure!(
            native.current_len() == base,
            "clean repeated replay started at the wrong cursor"
        );
        for token in &draft[..accepted] {
            native.exercise_caller_sized_verify_for_test(std::slice::from_ref(token), 1)?;
        }
        let (reference, _, _) = native.exercise_caller_sized_verify_for_test(&[continuation], 1)?;
        ensure!(
            native.current_len() == cursor
                && cursor == base + accepted + 1
                && reference.len() == 1
                && reference[0].len() == logits.len()
                && logits
                    .iter()
                    .zip(&reference[0])
                    .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()),
            "repeated compact verification changed the cursor or logits at window {window}, base {base}, accepted {accepted}"
        );
        println!(
            "{}",
            serde_json::json!({
                "phase":"repeated_staged_window", "window":window, "base":base,
                "draft":draft.len(), "accepted":accepted, "cursor":cursor,
                "clean_cursor":native.current_len(), "staged_tails_and_carries":[tails,carries],
                "vocab_logits":logits.len(), "bitwise":true
            })
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn benchmark_forward(
    native: &mut onnx_genai_engine::native_decode::NativeDecodeSession,
    prefix: &std::path::Path,
    prompt: &[u32],
    warmups: usize,
    runs: usize,
    steps: usize,
    last_logits: bool,
    greedy_feedback: bool,
) -> anyhow::Result<()> {
    let teacher = *prompt.last().context("benchmark requires a prompt token")?;
    let mut reference: Vec<Vec<f32>> = Vec::new();
    for run in 0..warmups + runs {
        native.reset()?;
        let mut past = 0;
        let mut next = teacher;
        for step in 0..=steps {
            let tokens = if step == 0 {
                prompt
            } else {
                std::slice::from_ref(&next)
            };
            let usage_before = process_usage();
            let begin = std::time::Instant::now();
            // Stops at synchronous Host logits, before validation and file I/O.
            let logits = if last_logits {
                native.decode_next_logits(tokens, past)
            } else {
                native.decode(tokens, past)
            }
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
                serde_json::json!({"phase":if step==0 {"prefill"}else{"decode"},"warmup":run<warmups,"run":run,"step":step,"wall_s":wall_s,"cpu_s":usage.map(|u|u.cpu_seconds),"minor_page_faults":usage.map(|u|u.minor_page_faults),"major_page_faults":usage.map(|u|u.major_page_faults),"peak_rss_bytes":usage.and_then(|u|u.peak_rss_bytes),"past":past,"input_tokens":tokens.len(),"logits_rows":logits.len(),"vocab":row.len(),"greedy":greedy,"input_id":(step != 0).then_some(next),"max_repeat_error":max_error,"logits":output})
            );
            if greedy_feedback {
                next = u32::try_from(greedy).context("greedy token ID exceeds u32")?;
            }
        }
    }
    Ok(())
}
