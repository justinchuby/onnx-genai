//! Compare two shape-specialized decoder steps through nxrt Session.
//!
//! Accepts ONNX decoder-with-past models with the standard Optimum cache ports
//! and a batch-one workload. CPU and plugin sessions get independent caches.

use std::collections::BTreeMap;
use std::error::Error;
use std::io::{Error as IoError, ErrorKind};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use onnx_runtime_ep_cpu::CpuExecutionProvider;
use onnx_runtime_ir::{DataType, Graph, RUNTIME_DOMAIN, as_static_shape};
use onnx_runtime_loader::{OnnxLoadLimits, WeightStore, load_model_with_weights};
use onnx_runtime_session::{InferenceSession, PluginExecutionProvider, Tensor};
use onnx_runtime_tracer::TraceContext;

#[path = "drift_decoder/shared_cache.rs"]
mod drift_shared_cache;
use drift_shared_cache::{Cache, SharedBackend, SharedStep};

type Result<T> = std::result::Result<T, Box<dyn Error>>;
type Outputs = BTreeMap<String, Tensor>;

fn invalid(message: impl Into<String>) -> IoError {
    IoError::new(ErrorKind::InvalidData, message.into())
}

fn decoder_dimensions(
    graph: &Graph,
    query: usize,
    past: usize,
) -> Result<Vec<(&str, usize, usize)>> {
    let total = query
        .checked_add(past)
        .ok_or_else(|| invalid("query plus past overflows"))?;
    let mut dimensions = Vec::new();
    for &id in &graph.inputs {
        if graph.initializers.contains_key(&id) {
            continue;
        }
        let value = graph.value(id);
        let name = value.name.as_deref().unwrap_or_default();
        let (expected_rank, time_axis, length, dtype) = match name {
            "input_ids" | "position_ids" => (2, 1, query, DataType::Int64),
            "attention_mask" => (2, 1, total, DataType::Int64),
            name if name.starts_with("past_key_values.") => (4, 2, past, DataType::Float32),
            _ => return Err(invalid(format!("unsupported decoder input {name:?}")).into()),
        };
        if value.shape.len() != expected_rank || value.dtype != dtype {
            return Err(invalid(format!(
                "decoder input {name:?} needs rank {expected_rank} and {dtype:?}, got {:?} {:?}",
                value.shape, value.dtype
            ))
            .into());
        }
        dimensions.extend([(name, 0, 1), (name, time_axis, length)]);
    }
    for &id in &graph.outputs {
        let value = graph.value(id);
        let name = value.name.as_deref().unwrap_or_default();
        let (rank, time_axis, length) = match name {
            "logits" => (3, 1, query),
            name if name.starts_with("present.") => (4, 2, total),
            _ => return Err(invalid(format!("unsupported decoder output {name:?}")).into()),
        };
        if value.shape.len() != rank || value.dtype != DataType::Float32 {
            return Err(invalid(format!(
                "decoder output {name:?} needs rank {rank} FP32, got {:?} {:?}",
                value.shape, value.dtype
            ))
            .into());
        }
        dimensions.extend([(name, 0, 1), (name, time_axis, length)]);
    }
    Ok(dimensions)
}

fn inputs(
    session: &InferenceSession,
    tokens: &[i64],
    past: usize,
    previous: Option<&Outputs>,
    shared_input: bool,
) -> Result<BTreeMap<String, Tensor>> {
    let allocator = session.host_tensor_allocator()?;
    let mut values = BTreeMap::new();
    let total = tokens.len() + past;
    let positions = (past..total)
        .map(i64::try_from)
        .collect::<std::result::Result<Vec<_>, _>>()?;
    for input in session.inputs() {
        let name = input.name.as_str();
        if shared_input && name.starts_with("past_key_values.") {
            continue;
        }
        let shape = as_static_shape(&input.shape).ok_or_else(|| {
            invalid(format!(
                "decoder input {name:?} has unspecialized shape {:?}",
                input.shape
            ))
        })?;
        let fresh = match name {
            "input_ids" => allocator.from_i64(&shape, tokens)?,
            "attention_mask" => allocator.from_i64(&shape, &vec![1; total])?,
            "position_ids" => allocator.from_i64(&shape, &positions)?,
            name if name.starts_with("past_key_values.") => {
                if let Some(previous) = previous {
                    let output = format!("present.{}", &name["past_key_values.".len()..]);
                    let cache = previous.get(&output).ok_or_else(|| {
                        invalid(format!("prefill omitted cache output {output:?}"))
                    })?;
                    if cache.shape != shape || cache.dtype != input.dtype {
                        return Err(invalid(format!(
                            "prefill cache {output:?} has {:?} {:?}, decoder expects {:?} {shape:?}",
                            cache.dtype, cache.shape, input.dtype
                        )).into());
                    }
                    allocator.from_f32(&shape, &cache.to_vec_f32())?
                } else {
                    allocator.zeros(input.dtype, shape)?
                }
            }
            _ => return Err(invalid(format!("unsupported decoder input {name:?}")).into()),
        };
        values.insert(input.name.clone(), fresh);
    }
    Ok(values)
}

struct Run {
    outputs: Outputs,
    shared: Cache,
    build: Duration,
    first_traced: Duration,
    first_completed: Instant,
    median: Option<Duration>,
    warm_latencies: Vec<Duration>,
    partitions: usize,
    observed_partitions: usize,
    host_nodes: usize,
}

impl Run {
    fn materialize_shared(&mut self) -> Result<()> {
        for (name, cache) in &self.shared {
            self.outputs
                .insert(name.clone(), drift_shared_cache::materialize(cache)?);
        }
        Ok(())
    }
}

enum CacheInput<'a> {
    Host(Option<&'a Outputs>),
    Shared(SharedStep<'a>),
}

fn run_stage(
    graph: Graph,
    weights: Arc<WeightStore>,
    plugin: Option<(&Path, &str)>,
    tokens: &[i64],
    past: usize,
    cache: CacheInput<'_>,
    repeats: usize,
) -> Result<Run> {
    let (previous, shared) = match cache {
        CacheInput::Host(previous) => (previous, None),
        CacheInput::Shared(step) => (None, Some(step)),
    };
    let require_full_ep =
        plugin.is_some() && std::env::var("NXRT_DECODER_REQUIRE_FULL_EP").as_deref() == Ok("1");
    if shared.is_some() && (!require_full_ep || !matches!(plugin, Some((_, "metal")))) {
        return Err(invalid("shared KV requires strict ML Drift Metal execution").into());
    }
    let host = Arc::new(CpuExecutionProvider::new()?);
    let mut builder = InferenceSession::builder();
    for (port, axis, extent) in decoder_dimensions(&graph, tokens.len(), past)? {
        builder = builder.dimension_override(port, axis, extent);
    }
    builder = builder.model_graph(graph, weights);
    builder = if let Some((path, device_label)) = plugin {
        let registration = (device_label != "mlx").then(|| format!("ml_drift:{device_label}"));
        let provider = PluginExecutionProvider::new(
            path.to_path_buf(),
            registration,
            device_label,
            device_label,
            host,
        )?;
        if require_full_ep {
            builder
                .option("optimization", "basic")
                .execution_provider(Arc::new(provider.without_cpu_fallback()))
        } else {
            builder.execution_provider(Arc::new(provider))
        }
    } else {
        builder.execution_provider(host)
    };
    let start = Instant::now();
    let mut session = builder.build()?;
    let build = start.elapsed();
    let expected_partitions = session
        .graph()
        .nodes
        .values()
        .filter(|node| node.domain == RUNTIME_DOMAIN && node.op_type == "NativePluginFused")
        .map(|node| {
            let device = node
                .device
                .ok_or_else(|| invalid(format!("Drift partition {} has no device", node.id.0)))?;
            Ok((
                u64::from(node.id.0),
                device.device_type.trace_name().into_owned(),
            ))
        })
        .collect::<Result<BTreeMap<_, _>>>()?;
    let partitions = expected_partitions.len();
    let host_nodes = session.graph().nodes.len() - partitions;
    if require_full_ep && host_nodes != 0 {
        return Err(invalid(format!(
            "strict decoder expected every node on the EP, found {host_nodes} nodes outside EP partitions"
        )).into());
    }

    let values = inputs(
        &session,
        tokens,
        past,
        previous,
        shared.as_ref().is_some_and(|step| step.previous.is_some()),
    )?;
    let mut shared_outputs = shared
        .as_ref()
        .map(|step| step.allocate_outputs(&session))
        .transpose()?
        .unwrap_or_default();
    let mut bound = shared
        .as_ref()
        .map(|step| step.bind(&session, &mut shared_outputs))
        .transpose()?;
    let feeds = values
        .iter()
        .map(|(name, tensor)| (name.as_str(), tensor))
        .collect::<Vec<_>>();
    let (trace, events) = TraceContext::in_memory();
    session.set_trace_context(trace);
    // Measure the traced Session call through its synchronous return.
    let first_start = Instant::now();
    let first = if let Some(bound) = &mut bound {
        session.run_with_device_bindings(&feeds, bound.bindings())?
    } else {
        session.run(&feeds)?.into_iter().map(Some).collect()
    };
    let first_completed = Instant::now();
    let first_traced = first_completed.duration_since(first_start);
    let mut observed = BTreeMap::new();
    for event in events.events() {
        if event.cat != "op" || event.name != "NativePluginFused" {
            continue;
        }
        let args = event
            .args
            .ok_or_else(|| invalid("Drift trace has no node metadata"))?;
        let node = args["node_id"]
            .as_u64()
            .ok_or_else(|| invalid("Drift trace has no node identifier"))?;
        let device = args["device"]
            .as_str()
            .ok_or_else(|| invalid(format!("Drift trace for node {node} has no device")))?;
        if observed.insert(node, device.to_owned()).is_some() {
            return Err(invalid(format!("Drift partition {node} executed more than once")).into());
        }
    }
    if observed != expected_partitions {
        return Err(invalid(format!(
            "Drift compiled partitions {expected_partitions:?} do not match trace {observed:?}",
        ))
        .into());
    }
    let observed_partitions = observed.len();
    session.set_trace_context(TraceContext::noop());

    let mut latencies = Vec::with_capacity(repeats);
    for _ in 0..repeats {
        // The untraced sample includes all binding and output work before return.
        let start = Instant::now();
        if let Some(bound) = &mut bound {
            let _ = session.run_with_device_bindings(&feeds, bound.bindings())?;
        } else {
            let _ = session.run(&feeds)?;
        }
        latencies.push(start.elapsed());
    }
    if let Some(bound) = bound {
        bound.verify(
            (repeats as u64)
                .checked_add(1)
                .ok_or_else(|| invalid("shared KV repeat count overflows"))?,
        )?;
    }
    let mut sorted_latencies = latencies.clone();
    sorted_latencies.sort_unstable();
    let outputs = session
        .outputs()
        .iter()
        .map(|output| output.name.clone())
        .zip(first)
        .filter_map(|(name, tensor)| tensor.map(|tensor| (name, tensor)))
        .collect();
    Ok(Run {
        outputs,
        shared: shared_outputs,
        build,
        first_traced,
        first_completed,
        median: sorted_latencies.get(sorted_latencies.len() / 2).copied(),
        warm_latencies: latencies,
        partitions,
        observed_partitions,
        host_nodes,
    })
}

fn compare(reference: &Outputs, actual: &Outputs) -> Result<f32> {
    if reference.keys().ne(actual.keys()) {
        return Err(invalid("ML Drift and CPU decoder output names differ").into());
    }
    let mut max_error: f32 = 0.0;
    let mut mismatches = 0usize;
    let mut first_mismatch = None;
    for (name, expected) in reference {
        let found = &actual[name];
        if expected.shape != found.shape || expected.dtype != found.dtype {
            return Err(invalid(format!(
                "decoder output {name:?} has mismatched shape or type"
            ))
            .into());
        }
        for (index, (expected, found)) in expected
            .to_vec_f32()
            .into_iter()
            .zip(found.to_vec_f32())
            .enumerate()
        {
            let delta = (expected - found).abs();
            max_error = max_error.max(if delta.is_finite() {
                delta
            } else {
                f32::INFINITY
            });
            if !delta.is_finite() || delta > 3.0e-4 + 3.0e-4 * expected.abs() {
                mismatches += 1;
                first_mismatch.get_or_insert((name, index, expected, found));
            }
        }
    }
    if let Some((name, index, expected, found)) = first_mismatch {
        return Err(invalid(format!(
            "{mismatches} decoder values exceeded tolerance (max absolute error {max_error:.6}). First mismatch at {name:?}[{index}]: CPU {expected}, EP {found}"
        )).into());
    }
    Ok(max_error)
}

fn next_token(outputs: &Outputs) -> Result<i64> {
    let logits = outputs
        .get("logits")
        .ok_or_else(|| invalid("decoder omitted logits"))?;
    let vocabulary = logits
        .shape
        .last()
        .copied()
        .filter(|&width| width > 0)
        .ok_or_else(|| invalid("decoder logits have no vocabulary"))?;
    let values = logits.to_vec_f32();
    let row = values
        .get(values.len().saturating_sub(vocabulary)..)
        .filter(|row| row.len() == vocabulary)
        .ok_or_else(|| invalid("decoder logits have no complete final row"))?;
    let token = row
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .ok_or_else(|| invalid("decoder logits final row is empty"))?
        .0;
    Ok(i64::try_from(token)?)
}

fn report(phase: &str, reference: &Run, actual: &Run) -> Result<()> {
    let cpu_median = reference
        .median
        .ok_or_else(|| invalid(format!("{phase}: CPU warm samples are missing")))?;
    let ep_median = actual
        .median
        .ok_or_else(|| invalid(format!("{phase}: EP warm samples are missing")))?;
    let cpu_token = next_token(&reference.outputs)?;
    let plugin_token = next_token(&actual.outputs)?;
    let error = compare(&reference.outputs, &actual.outputs).map_err(|error| {
        invalid(format!("{phase}: {error} (CPU greedy token {cpu_token}, EP greedy token {plugin_token}, host_nodes={})", actual.host_nodes))
    })?;
    if cpu_token != plugin_token {
        return Err(invalid(format!(
            "{phase} greedy token differs: CPU {cpu_token}, plugin {plugin_token}"
        ))
        .into());
    }
    println!(
        "{phase}: cpu_build_ms={:.3} ep_build_ms={:.3} cpu_first_traced_ms={:.3} ep_first_traced_ms={:.3} cpu_median_ms={:.3} ep_median_ms={:.3} ep_partitions={} observed_partition_calls={} host_nodes={} max_absolute_error={error:.6} next_token={cpu_token}",
        reference.build.as_secs_f64() * 1e3,
        actual.build.as_secs_f64() * 1e3,
        reference.first_traced.as_secs_f64() * 1e3,
        actual.first_traced.as_secs_f64() * 1e3,
        cpu_median.as_secs_f64() * 1e3,
        ep_median.as_secs_f64() * 1e3,
        actual.partitions,
        actual.observed_partitions,
        actual.host_nodes,
    );
    for (device, run) in [("cpu", reference), ("ep", actual)] {
        let samples = run
            .warm_latencies
            .iter()
            .map(|elapsed| format!("{:.6}", elapsed.as_secs_f64() * 1e3))
            .collect::<Vec<_>>()
            .join(",");
        println!("{phase}: {device}_warm_samples_ms=[{samples}]");
    }
    if actual.partitions == 0 || actual.partitions != actual.observed_partitions {
        return Err(invalid(format!(
            "{phase}: expected every compiled plugin partition to execute exactly once, compiled {}, observed {}",
            actual.partitions, actual.observed_partitions
        )).into());
    }
    Ok(())
}

fn main() -> Result<()> {
    let process_start = Instant::now();
    // Cargo passes --bench to custom benchmark harnesses.
    let mut args = std::env::args_os().skip(1).collect::<Vec<_>>();
    if args.last().is_some_and(|arg| arg == "--bench") {
        args.pop();
    }
    // Practically, cargo test --all-targets has no model or plugin arguments.
    if args.is_empty() {
        return Ok(());
    }
    let [model, plugin, tokens, repeats, device @ ..] = args.as_slice() else {
        return Err(invalid(
            "usage: ml_drift_decoder MODEL.onnx EP_LIBRARY TOKEN,TOKEN,... REPEATS [DEVICE_LABEL]",
        )
        .into());
    };
    let device_label = match device {
        [] => "metal",
        [label] => label
            .to_str()
            .filter(|label| !label.is_empty())
            .ok_or_else(|| invalid("device label must be nonempty UTF-8"))?,
        _ => return Err(invalid("expected at most one device label").into()),
    };
    let model = PathBuf::from(model);
    let plugin = PathBuf::from(plugin);
    let prompt = tokens
        .to_str()
        .ok_or_else(|| invalid("tokens must be UTF-8 integers"))?
        .split(',')
        .map(str::parse::<i64>)
        .collect::<std::result::Result<Vec<_>, _>>()?;
    if prompt.len() < 2 || prompt.iter().any(|&token| token < 0) {
        return Err(invalid("prefill requires at least two nonnegative token ids").into());
    }
    let repeats = repeats
        .to_str()
        .ok_or_else(|| invalid("repeat count must be a positive integer"))?
        .parse::<std::num::NonZeroUsize>()?
        .get();

    let shared_backend = if std::env::var_os("NXRT_DRIFT_SHARED_KV").as_deref()
        == Some("1".as_ref())
    {
        if device_label != "metal"
            || std::env::var("NXRT_DECODER_REQUIRE_FULL_EP").as_deref() != Ok("1")
        {
            return Err(invalid("NXRT_DRIFT_SHARED_KV=1 needs device label metal and NXRT_DECODER_REQUIRE_FULL_EP=1").into());
        }
        let path = std::env::var_os("NXRT_ML_DRIFT_BACKEND_LIBRARY")
            .ok_or_else(|| invalid("shared KV requires NXRT_ML_DRIFT_BACKEND_LIBRARY"))?;
        // SAFETY: the environment selects the same trusted native library as the EP.
        Some(unsafe { SharedBackend::load(Path::new(&path)) }?)
    } else {
        None
    };
    let steps = match std::env::var("NXRT_DRIFT_DECODE_STEPS") {
        Ok(value) => value
            .parse::<std::num::NonZeroUsize>()
            .map_err(|_| invalid("NXRT_DRIFT_DECODE_STEPS must be a positive integer"))?
            .get(),
        Err(std::env::VarError::NotPresent) => {
            if shared_backend.is_some() {
                2
            } else {
                1
            }
        }
        Err(error) => return Err(error.into()),
    };
    let load_start = Instant::now();
    let (source, weights) = load_model_with_weights(&model, &OnnxLoadLimits::default())?;
    println!(
        "model_load_ms={:.3}",
        load_start.elapsed().as_secs_f64() * 1e3
    );
    if std::env::var("NXRT_DECODER_COLD_ONLY").as_deref() == Ok("1") {
        if std::env::var("NXRT_DECODER_REQUIRE_FULL_EP").as_deref() != Ok("1") {
            return Err(invalid("NXRT_DECODER_COLD_ONLY=1 requires strict EP placement").into());
        }
        let run = run_stage(
            source,
            weights,
            Some((&plugin, device_label)),
            &prompt,
            0,
            shared_backend
                .as_ref()
                .map_or(CacheInput::Host(None), |backend| {
                    CacheInput::Shared(SharedStep {
                        backend,
                        previous: None,
                    })
                }),
            0,
        )?;
        if run.partitions != 1 || run.observed_partitions != 1 {
            return Err(invalid(format!(
                "cold prefill expected one executed EP partition, compiled {} and observed {}",
                run.partitions, run.observed_partitions
            ))
            .into());
        }
        println!(
            "cold_prefill: main_to_first_ms={:.3} ep_build_ms={:.3} ep_first_traced_ms={:.3} ep_partitions={} host_nodes={}",
            run.first_completed
                .duration_since(process_start)
                .as_secs_f64()
                * 1e3,
            run.build.as_secs_f64() * 1e3,
            run.first_traced.as_secs_f64() * 1e3,
            run.partitions,
            run.host_nodes,
        );
        return Ok(());
    }
    let mut cpu_previous = run_stage(
        source.clone(),
        weights.clone(),
        None,
        &prompt,
        0,
        CacheInput::Host(None),
        repeats,
    )?;
    let mut plugin_previous = run_stage(
        source.clone(),
        weights.clone(),
        Some((&plugin, device_label)),
        &prompt,
        0,
        shared_backend
            .as_ref()
            .map_or(CacheInput::Host(None), |backend| {
                CacheInput::Shared(SharedStep {
                    backend,
                    previous: None,
                })
            }),
        repeats,
    )?;
    if shared_backend.is_none() {
        report("prefill", &cpu_previous, &plugin_previous)?;
    }

    for index in 0..steps {
        let token = next_token(&cpu_previous.outputs)?;
        let past = prompt
            .len()
            .checked_add(index)
            .ok_or_else(|| invalid("cache length plus decode steps overflows"))?;
        let cpu_output = run_stage(
            source.clone(),
            weights.clone(),
            None,
            &[token],
            past,
            CacheInput::Host(Some(&cpu_previous.outputs)),
            repeats,
        )?;
        let plugin_output = run_stage(
            source.clone(),
            weights.clone(),
            Some((&plugin, device_label)),
            &[token],
            past,
            shared_backend.as_ref().map_or(
                CacheInput::Host(Some(&plugin_previous.outputs)),
                |backend| {
                    CacheInput::Shared(SharedStep {
                        backend,
                        previous: Some(&plugin_previous.shared),
                    })
                },
            ),
            repeats,
        )?;
        if shared_backend.is_some() {
            // Read back the preceding cache only after its GPU consumer finished.
            plugin_previous.materialize_shared()?;
            let previous_phase = if index == 0 {
                "prefill".into()
            } else {
                format!("decode_{index}")
            };
            report(&previous_phase, &cpu_previous, &plugin_previous)?;
        }
        if shared_backend.is_none() && index + 1 < steps {
            report(
                &format!("decode_{}", index + 1),
                &cpu_output,
                &plugin_output,
            )?;
        }
        cpu_previous = cpu_output;
        plugin_previous = plugin_output;
    }
    plugin_previous.materialize_shared()?;
    let final_phase = if steps == 1 {
        "decode".into()
    } else {
        format!("decode_{steps}")
    };
    report(&final_phase, &cpu_previous, &plugin_previous)?;
    Ok(())
}
