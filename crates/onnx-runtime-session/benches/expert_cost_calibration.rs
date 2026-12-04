//! Complete routed-expert calibration inputs, not an automatic placement policy.
//! Run release builds under the shared validation lock; compare independent arms.
use onnx_runtime_ep_api::resources::{ExecutionResources, ResourceClass};
use onnx_runtime_ep_api::sources::ResourceMappingAdmission;
use onnx_runtime_ep_api::{ExecutionProvider, ExpertCostEstimate, ExpertPlacementPolicy};
use onnx_runtime_ep_cpu::{CpuBufferMemory, CpuExecutionProvider, CpuMemoryResources};
use onnx_runtime_ir::{DataType, TensorData, WeightRef};
use onnx_runtime_memory_api::DeviceKey;
use onnx_runtime_memory_governor::{LeaseLedger, LedgerGovernor, ProcessMemoryManager};
use onnx_runtime_ort_testkit::routed_moe::{fixture_banks, unfused_reference};
use onnx_runtime_session::{InferenceSession, PluginExecutionProvider, Tensor};
use onnx_runtime_tracer::{TraceContext, TraceVerbosity};
use prost::Message;
use serde_json::{Value, json};
use std::{error::Error, path::PathBuf, sync::Arc, time::Instant};
type Result<T> = std::result::Result<T, Box<dyn Error>>;

struct Config {
    arm: String,
    route: String,
    owner: String,
    rows: usize,
    hidden: usize,
    intermediate: usize,
    iterations: usize,
    warmup: usize,
    arena_bytes: usize,
    output: PathBuf,
    trace: Option<PathBuf>,
    plugin: Option<PathBuf>,
}
fn reject(message: impl Into<String>) -> Box<dyn Error> {
    std::io::Error::new(std::io::ErrorKind::InvalidInput, message.into()).into()
}
fn product(values: &[usize]) -> Result<usize> {
    values.iter().try_fold(1usize, |n, &v| {
        n.checked_mul(v).ok_or_else(|| {
            reject("shape/allocation product overflows usize; reduce rows/hidden/intermediate")
        })
    })
}
impl Config {
    fn parse() -> Result<Self> {
        let mut c = Self {
            arm: "cpu".into(),
            route: "clustered".into(),
            owner: "same".into(),
            rows: 8,
            hidden: 48,
            intermediate: 48,
            iterations: 10,
            warmup: 3,
            arena_bytes: 64 << 20,
            output: PathBuf::new(),
            trace: None,
            plugin: None,
        };
        let mut args = std::env::args().skip(1);
        while let Some(key) = args.next() {
            let value = args
                .next()
                .ok_or_else(|| reject(format!("{key} requires a value")))?;
            let number = || {
                value
                    .parse::<usize>()
                    .map_err(|e| reject(format!("{key}={value}: {e}")))
            };
            match key.as_str() {
                "--arm" => c.arm = value,
                "--route" => c.route = value,
                "--owner" => c.owner = value,
                "--rows" => c.rows = number()?,
                "--hidden" => c.hidden = number()?,
                "--intermediate" => c.intermediate = number()?,
                "--iterations" => c.iterations = number()?,
                "--warmup" => c.warmup = number()?,
                "--arena-mib" => c.arena_bytes = product(&[number()?, 1 << 20])?,
                "--output" => c.output = value.into(),
                "--trace" => c.trace = Some(value.into()),
                "--plugin" => c.plugin = Some(value.into()),
                _ => {
                    return Err(reject(format!(
                        "unknown option {key}; expected --arm cpu|mlx --rows N --hidden N --intermediate N --iterations N --warmup N --arena-mib N --owner same|new --route clustered|sparse --output PATH [--trace PATH] [--plugin PATH]"
                    )));
                }
            }
        }
        if !matches!(c.arm.as_str(), "cpu" | "mlx")
            || !matches!(c.route.as_str(), "clustered" | "sparse")
            || !matches!(c.owner.as_str(), "same" | "new")
        {
            return Err(reject(
                "invalid --arm/--route/--owner; expected cpu|mlx, clustered|sparse, same|new",
            ));
        }
        if c.rows == 0
            || !c.rows.is_multiple_of(4)
            || c.hidden == 0
            || !c.hidden.is_multiple_of(16)
            || c.intermediate == 0
            || !c.intermediate.is_multiple_of(16)
            || c.iterations == 0
            || c.warmup == 0
            || c.arena_bytes == 0
        {
            return Err(reject(
                "rows must be positive and divisible by 4; hidden/intermediate positive multiples of 16; iterations/warmup/arena-mib positive",
            ));
        }
        if c.iterations > 100_000 || c.warmup > 100_000 {
            return Err(reject(
                "iterations/warmup exceed bounded 100000 samples; reduce the request",
            ));
        }
        // Coarse admission for the major fixture/oracle tensors, not RSS accounting.
        let estimate = product(&[c.hidden, c.intermediate, 3, 32])?
            .checked_add(product(&[c.rows, c.hidden.max(c.intermediate), 64])?)
            .ok_or_else(|| reject("fixture estimate overflow"))?;
        if estimate > c.arena_bytes {
            return Err(reject(format!(
                "major fixture/oracle estimate {estimate} exceeds --arena-mib capacity {}; increase it or reduce shapes (not a process RSS limit)",
                c.arena_bytes
            )));
        }
        if c.output.as_os_str().is_empty()
            || c.output.exists()
            || c.trace
                .as_ref()
                .is_some_and(|p| p.exists() || p == &c.output)
        {
            return Err(reject(
                "--output and optional --trace must be distinct fresh paths; existing results will not be overwritten",
            ));
        }
        if [
            "ONNXRUNTIME_EP_MLX_TRACE",
            "ONNX_GENAI_PROFILE_OPS",
            "ONNXRUNTIME_EP_MLX_EXPERIMENTAL_BLOCK16_GEMV",
        ]
        .into_iter()
        .any(|key| std::env::var_os(key).is_some())
        {
            return Err(reject(
                "clear MLX trace, ONNX_GENAI_PROFILE_OPS and experimental block16 flags for trace-off production timing; --trace creates a separate Root qualification trace",
            ));
        }
        if c.plugin.is_none() {
            return Err(reject(
                "both CPU and MLX arms require --plugin pointing to the same production resource-enabled library; CPU selects the native branch of that same routed dispatch kernel",
            ));
        }
        Ok(c)
    }
}
struct Files(PathBuf);
impl Drop for Files {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
struct Data {
    graph: onnx_runtime_ir::Graph,
    banks: [onnx_runtime_ir::ValueId; 2],
    inputs: Vec<(String, Tensor)>,
    selected: onnx_runtime_ir::ValueId,
}
fn data(c: &Config) -> Result<Data> {
    let f = fixture_banks(c.rows, c.hidden, c.intermediate, [None, None]);
    let mut inputs = Vec::new();
    for &id in &f.graph.inputs {
        let v = f.graph.value(id);
        let name = v
            .name
            .clone()
            .ok_or_else(|| reject("fixture input has no name"))?;
        let shape = onnx_runtime_ir::as_static_shape(&v.shape)
            .ok_or_else(|| reject("fixture input shape is not static"))?;
        let count = product(&shape)?;
        let tensor = if v.dtype == DataType::Float32 {
            let values = (0..count)
                .map(|n| {
                    if name == "router" {
                        let row = n / 3;
                        let picked = if c.route == "clustered" {
                            row < c.rows / 4
                        } else {
                            row % 4 == 0
                        };
                        match n % 3 {
                            0 => 4.,
                            1 => {
                                if picked {
                                    3.
                                } else {
                                    -2.
                                }
                            }
                            _ => {
                                if picked {
                                    -2.
                                } else {
                                    3.
                                }
                            }
                        }
                    } else if name.starts_with('s') {
                        (1 + n % 3 + n / (count / 3)) as f32 / 128.
                    } else {
                        (n % 11) as f32 / 64. - 0.0625
                    }
                })
                .collect::<Vec<_>>();
            Tensor::from_f32(&shape, &values)?
        } else {
            let values = (0..count)
                .map(|n| {
                    if name.starts_with('z') {
                        0x77
                    } else {
                        0x88 + (n % 2 + n / (count / 3)) as u8
                    }
                })
                .collect::<Vec<_>>();
            Tensor::from_raw(v.dtype, shape, &values)?
        };
        inputs.push((name, tensor));
    }
    Ok(Data {
        graph: f.graph,
        banks: f.banks,
        inputs,
        selected: f.selected,
    })
}
fn files(data: &Data, c: &Config, owner: usize) -> Result<Files> {
    let dir = std::env::temp_dir().join(format!(
        "nxrt-expert-calibration-{}-{}-{owner}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_nanos()
    ));
    std::fs::create_dir(&dir)?;
    let files = Files(dir);
    let mut graph = data.graph.clone();
    let ids = graph
        .inputs
        .iter()
        .copied()
        .filter(|id| {
            matches!(
                graph.value(*id).name.as_deref(),
                Some("w1" | "s1" | "z1" | "w2" | "s2" | "z2")
            )
        })
        .collect::<Vec<_>>();
    if ids.len() != 6 {
        return Err(reject(
            "fixture must expose exactly six immutable bank inputs",
        ));
    }
    for &id in &ids {
        let v = graph.value(id);
        let name = v.name.as_ref().ok_or_else(|| reject("unnamed bank"))?;
        let t = &data
            .inputs
            .iter()
            .find(|(n, _)| n == name)
            .ok_or_else(|| reject("bank input missing"))?
            .1;
        let dtype = v.dtype;
        let shape = onnx_runtime_ir::as_static_shape(&v.shape)
            .ok_or_else(|| reject("bank shape unknown"))?;
        let bytes = t.as_bytes().to_vec();
        graph.initializers.insert(
            id,
            WeightRef::Inline(Arc::new(TensorData::from_raw(dtype, shape, bytes))),
        );
    }
    graph.set_inputs(
        graph
            .inputs
            .iter()
            .copied()
            .filter(|id| !ids.contains(id))
            .collect(),
    );
    let mut model =
        onnx_runtime_loader::encode_model_proto(&onnx_runtime_loader::Model::new(&graph))?;
    // 64KiB alignment is a multiple of Apple 16KiB and ordinary 4KiB pages.
    // Payload tail is padded, while external_data length remains the exact view.
    const PAGE: usize = 65536;
    for t in &mut model
        .graph
        .as_mut()
        .ok_or_else(|| reject("encoded graph missing"))?
        .initializer
    {
        if !matches!(t.name.as_str(), "w1" | "s1" | "z1" | "w2" | "s2" | "z2") {
            continue;
        }
        let filename = format!("{}.bin", t.name);
        let len = t.raw_data.len();
        let padded = len
            .checked_add(PAGE - 1)
            .and_then(|v| v.checked_div(PAGE))
            .and_then(|v| v.checked_mul(PAGE))
            .and_then(|v| v.checked_add(PAGE))
            .ok_or_else(|| reject("external bank padding overflow"))?;
        if padded > c.arena_bytes {
            return Err(reject(
                "padded bank exceeds --arena-mib; increase capacity or reduce shape",
            ));
        }
        let mut bytes = vec![0; padded];
        bytes[PAGE..PAGE + len].copy_from_slice(&t.raw_data);
        std::fs::write(files.0.join(&filename), bytes)?;
        t.raw_data.clear();
        t.data_location = 1;
        t.external_data = [
            ("location", filename),
            ("offset", PAGE.to_string()),
            ("length", len.to_string()),
        ]
        .into_iter()
        .map(
            |(key, value)| onnx_runtime_loader::proto::onnx::StringStringEntryProto {
                key: key.into(),
                value,
            },
        )
        .collect();
    }
    std::fs::write(files.0.join("model.onnx"), model.encode_to_vec())?;
    Ok(files)
}
fn session(c: &Config, files: &Files) -> Result<InferenceSession> {
    let manager = ProcessMemoryManager::new()?;
    let host_limit = u64::try_from(c.arena_bytes)?
        .checked_mul(8)
        .ok_or_else(|| reject("host capacity overflow"))?;
    let governor = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
        DeviceKey::HOST,
        0,
        host_limit,
        0,
    )));
    let host = Arc::new(CpuExecutionProvider::initialized_with_resources(
        CpuMemoryResources::default()
            .with_buffer_memory(CpuBufferMemory::governed(&manager, governor)?)?,
    )?);
    let domain = host
        .resource_domain()
        .ok_or_else(|| reject("CPU host planning domain absent"))?
        .clone();
    let funding = domain.funding(DeviceKey::HOST)?;
    let path = c
        .plugin
        .as_ref()
        .ok_or_else(|| reject("both arms require --plugin"))?;
    let (provider, resources): (Arc<dyn ExecutionProvider>, Arc<ExecutionResources>) = {
        let factory = onnx_runtime_ep_api::abi::native_arena::NativeArenaFactory::load(path)?;
        let scopes = [
            ResourceClass::Weights,
            ResourceClass::SessionWorkspace,
            ResourceClass::StepWorkspace,
        ]
        .into_iter()
        .map(|class| factory.prepare_scope(&funding, class, c.arena_bytes as u64))
        .collect::<std::result::Result<Vec<_>, _>>()?;
        let resources = Arc::new(ExecutionResources::new(domain, scopes)?);
        let plugin = Arc::new(PluginExecutionProvider::new(
            path.clone(),
            None,
            "mlx_expert_calibration",
            "mlx",
            host.clone(),
        )?);
        let (cpu, target) = if c.arm == "cpu" {
            (ExpertCostEstimate::new(0, 0), ExpertCostEstimate::new(1, 1))
        } else {
            (ExpertCostEstimate::new(1, 1), ExpertCostEstimate::new(0, 0))
        };
        let provider = host.fork_with_expert_body_provider(
            plugin,
            vec![1],
            ExpertPlacementPolicy::EstimatedCosts { cpu, target },
        )?;
        (provider, resources)
    };
    let builder = InferenceSession::builder()
        .model(files.0.join("model.onnx"))
        .execution_provider(provider)
        .external_weight_mapping_admission(Arc::new(ResourceMappingAdmission::new(funding)?))
        .option("optimization", "none");
    let session = builder.execution_resources(resources).build()?;
    if !session
        .graph()
        .nodes
        .values()
        .any(|n| n.op_type == onnx_runtime_ir::routed_moe::OP)
    {
        return Err(reject(
            "production CPU claim did not fuse the standard source MoE graph; calibration would measure the wrong path",
        ));
    }
    Ok(session)
}
#[cfg(unix)]
fn process_cpu_ns() -> Result<u64> {
    // SAFETY: getrusage writes the live, correctly sized output structure.
    let mut usage = std::mem::MaybeUninit::<libc::rusage>::uninit();
    if unsafe { libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()) } != 0 {
        return Err(std::io::Error::last_os_error().into());
    }
    // SAFETY: successful getrusage initialized the structure.
    let usage = unsafe { usage.assume_init() };
    let seconds = i128::from(usage.ru_utime.tv_sec) + i128::from(usage.ru_stime.tv_sec);
    let micros = i128::from(usage.ru_utime.tv_usec) + i128::from(usage.ru_stime.tv_usec);
    Ok(u64::try_from(seconds * 1_000_000_000 + micros * 1000)?)
}
#[cfg(not(unix))]
fn process_cpu_ns() -> Result<u64> {
    Err(reject(
        "process CPU sampling currently requires Unix getrusage; this bench does not substitute wall time",
    ))
}
fn runtime_inputs(data: &Data, c: &Config, variant: usize) -> Result<Vec<(String, Tensor)>> {
    data.inputs
        .iter()
        .filter(|(n, _)| n == "x" || n == "router")
        .map(|(n, t)| {
            if n == "x" {
                let values = t
                    .to_vec_f32()
                    .into_iter()
                    .map(|v| v + variant as f32 / 64.)
                    .collect::<Vec<_>>();
                Ok((n.clone(), Tensor::from_f32(&t.shape, &values)?))
            } else if variant == 1 {
                let values = (0..c.rows * 3)
                    .map(|index| {
                        let row = index / 3;
                        let picked = if c.route == "clustered" {
                            row % 4 == 0
                        } else {
                            row < c.rows / 4
                        };
                        match index % 3 {
                            0 => 4.,
                            1 => {
                                if picked {
                                    3.
                                } else {
                                    -2.
                                }
                            }
                            _ => {
                                if picked {
                                    -2.
                                } else {
                                    3.
                                }
                            }
                        }
                    })
                    .collect::<Vec<_>>();
                Ok((n.clone(), Tensor::from_f32(&t.shape, &values)?))
            } else {
                Ok((n.clone(), t.clone()))
            }
        })
        .collect()
}
fn run(session: &mut InferenceSession, inputs: &[(String, Tensor)]) -> Result<Vec<Tensor>> {
    Ok(session.run(
        &inputs
            .iter()
            .map(|(n, t)| (n.as_str(), t))
            .collect::<Vec<_>>(),
    )?)
}
const ORACLE_ABS_TOLERANCE: f32 = 1e-8;
const ORACLE_REL_TOLERANCE: f32 = 2e-5;

fn check(actual: &[Tensor], expected: &[f32]) -> Result<()> {
    let got = actual
        .first()
        .ok_or_else(|| reject("session returned no output"))?
        .to_vec_f32();
    if got.len() != expected.len() {
        return Err(reject(
            "output length differs from independent unfused oracle",
        ));
    }
    for (index, (a, b)) in got.iter().zip(expected).enumerate() {
        if !a.is_finite()
            || !b.is_finite()
            || (a - b).abs() > ORACLE_ABS_TOLERANCE + ORACLE_REL_TOLERANCE * b.abs()
        {
            return Err(reject(format!(
                "numerical oracle mismatch at {index}: got {a}, expected {b}"
            )));
        }
    }
    Ok(())
}
fn measure(
    session: &mut InferenceSession,
    inputs: &[(String, Tensor)],
    phase: &str,
    owner: usize,
    iteration: usize,
    variant: usize,
) -> Result<(Value, Vec<Tensor>)> {
    let cpu = process_cpu_ns()?;
    let start = Instant::now();
    let outputs = run(session, inputs)?; // Host outputs: each call completes before timer stop.
    let wall = start.elapsed().as_nanos();
    let cpu = process_cpu_ns()?
        .checked_sub(cpu)
        .ok_or_else(|| reject("process CPU clock moved backwards"))?;
    Ok((
        json!({"phase":phase,"owner":owner,"iteration":iteration,"variant":variant,"wall_ns":wall.to_string(),"process_cpu_ns":cpu}),
        outputs,
    ))
}
fn execute(c: &Config) -> Result<Value> {
    let data = data(c)?;
    let mut original = unfused_reference(&data.graph, data.banks);
    let selected = original.outputs.len();
    original.add_output(data.selected);
    let mut oracle = InferenceSession::from_graph(original)?;
    let runtime = [runtime_inputs(&data, c, 0)?, runtime_inputs(&data, c, 1)?];
    let mut expected = Vec::new();
    for inputs in &runtime {
        let all = data
            .inputs
            .iter()
            .map(|(n, t)| {
                if n == "x" || n == "router" {
                    (
                        &n[..],
                        &inputs
                            .iter()
                            .find(|(candidate, _)| candidate == n)
                            .expect("constructed runtime input")
                            .1,
                    )
                } else {
                    (&n[..], t)
                }
            })
            .collect::<Vec<_>>();
        let out = oracle.run(&all)?;
        if out[selected]
            .to_vec_i64()
            .iter()
            .filter(|&&e| e == 1)
            .count()
            != c.rows / 4
        {
            return Err(reject(
                "independent standard TopK did not select the requested expert1 row count",
            ));
        }
        let reference = out[0].to_vec_f32();
        if reference.is_empty() || reference.iter().any(|value| !value.is_finite()) {
            return Err(reject(
                "independent unfused oracle returned empty/non-finite output; reduce shape or input amplitudes before calibration",
            ));
        }
        let peak = reference
            .iter()
            .map(|value| value.abs())
            .fold(0f32, f32::max);
        if peak <= 100. * ORACLE_ABS_TOLERANCE {
            return Err(reject(format!(
                "independent unfused oracle peak {peak} is too small relative to absolute tolerance {ORACLE_ABS_TOLERANCE}; increase fixture signal before calibration so an all-zero alternative cannot pass"
            )));
        }
        expected.push(reference);
    }
    drop(oracle);
    let mut samples = Vec::new();
    let mut setup = Vec::new();
    let mut qualification_samples = Vec::new();
    let mut qualification_summary = Value::Null;
    for owner in 0..if c.owner == "new" { 2 } else { 1 } {
        let start = Instant::now();
        let files = files(&data, c, owner)?;
        let file_wall = start.elapsed().as_nanos();
        let cpu = process_cpu_ns()?;
        let start = Instant::now();
        let mut session = session(c, &files)?;
        setup.push(json!({"owner":owner,"file_creation_wall_ns":file_wall.to_string(),"session_load_compile_wall_ns":start.elapsed().as_nanos().to_string(),"session_load_compile_process_cpu_ns":process_cpu_ns()?.checked_sub(cpu).ok_or_else(||reject("process CPU clock moved backwards"))?,"model_path":files.0.join("model.onnx")}));
        let (sample, out) = measure(
            &mut session,
            &runtime[0],
            "first_current_session_run",
            owner,
            0,
            0,
        )?;
        samples.push(sample);
        check(&out, &expected[0])?;
        for n in 0..c.warmup {
            let variant = n % 2;
            check(&run(&mut session, &runtime[variant])?, &expected[variant])?;
        }
        for iteration in 0..c.iterations {
            for variant in [0, 1, 0] {
                let (sample, out) = measure(
                    &mut session,
                    &runtime[variant],
                    "warm_aba",
                    owner,
                    iteration,
                    variant,
                )?;
                samples.push(sample);
                check(&out, &expected[variant])?;
            }
        }
    }
    if let Some(path) = &c.trace {
        // Fresh Session: qualification never warms the measured Session or adds
        // observer work to its timing samples. First-run lazy work remains visible;
        // Session construction/compile is recorded separately in setup.
        let files = files(&data, c, 2)?;
        let mut qualification = session(c, &files)?;
        let (trace, events) = TraceContext::in_memory();
        let trace = trace.with_verbosity(TraceVerbosity::Full);
        qualification.set_trace_context(trace.clone());
        let phases = std::iter::once(("first_current_session_run", 0, 0))
            .chain((0..c.warmup).map(|n| ("warmup", n, n % 2)))
            .chain((0..c.iterations).flat_map(|iteration| {
                [0, 1, 0]
                    .into_iter()
                    .map(move |variant| ("warm_aba", iteration, variant))
            }));
        for (run_index, (phase, iteration, variant)) in phases.enumerate() {
            let marker = trace.span(
                format!("calibration.run.{run_index}.{phase}.variant.{variant}"),
                "calibration.control",
            );
            let (sample, out) = measure(
                &mut qualification,
                &runtime[variant],
                phase,
                2,
                iteration,
                variant,
            )?;
            drop(marker);
            qualification_samples.push(sample);
            check(&out, &expected[variant])?;
        }
        if events.dropped() != 0 {
            return Err(reject(
                "qualification trace dropped events; reduce shape/iterations",
            ));
        }
        let observed = events.events();
        let fragments = observed
            .iter()
            .filter(|event| event.name == "cpu.expert.fragment")
            .collect::<Vec<_>>();
        if fragments.is_empty() {
            return Err(reject(
                "Full qualification captured no complete expert fragments; build with --features expert-cost-calibration and verify routed dispatch tracing",
            ));
        }
        if fragments.iter().any(|event| {
            event
                .args
                .as_ref()
                .is_none_or(|args| args["outcome"] != "ok")
        }) {
            return Err(reject(
                "qualification contains incomplete fragments; do not fit failed runs",
            ));
        }
        let mut histogram = std::collections::BTreeMap::<String, usize>::new();
        let mut target_fragments = 0usize;
        for event in &fragments {
            let args = event
                .args
                .as_ref()
                .ok_or_else(|| reject("fragment event has no arguments"))?;
            if args["expert"] == 1 {
                if args["target"] != json!(c.arm == "mlx") {
                    return Err(reject(
                        "actual eligible-expert fragment selected the wrong CPU/target arm",
                    ));
                }
                target_fragments += 1;
            }
            let key = format!(
                "expert={};rows={};target={}",
                args["expert"], args["rows"], args["target"]
            );
            *histogram.entry(key).or_default() += 1;
        }
        if target_fragments == 0 {
            return Err(reject(
                "qualification contains no expert1 fragment; requested arm was not exercised",
            ));
        }
        qualification_summary = json!({"fragment_count":fragments.len(),"eligible_expert_fragment_count":target_fragments,"actual_fragment_batch_histogram":histogram});
        use std::io::Write;
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path)?;
        file.write_all(events.to_chrome_json().as_bytes())?;
    }
    let environment = [
        "RAYON_NUM_THREADS",
        "OMP_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "ONNXRUNTIME_EP_MLX_TRACE",
        "ONNXRUNTIME_EP_MLX_EXPERIMENTAL_BLOCK16_GEMV",
    ]
    .into_iter()
    .map(|k| (k, std::env::var(k).ok()))
    .collect::<std::collections::BTreeMap<_, _>>();
    Ok(
        json!({"status":"passed","arm":c.arm,"rows":c.rows,"hidden":c.hidden,"intermediate":c.intermediate,"eligible_expert":1,"eligible_rows":c.rows/4,"route":c.route,"owner_mode":c.owner,"arena_bytes_per_class":c.arena_bytes,"host_budget_bytes":c.arena_bytes*8,"iterations":c.iterations,"warmup":c.warmup,"setup":setup,"samples":samples,"qualification_samples":qualification_samples,"qualification_summary":qualification_summary,"policy":"estimated_costs both arms; coefficients are forcing controls, not measured cost estimates","variant_routes": [c.route.as_str(),if c.route=="clustered" {"sparse"}else{"clustered"}],"qualification_trace":c.trace,"pid":std::process::id(),"os":std::env::consts::OS,"arch":std::env::consts::ARCH,"plugin":c.plugin,"first_current_session_run_scope":"first run of this newly constructed Session after independent oracle/process setup; includes any lazy first-run work, not disk-cold/GPU-cold or isolated expert compile latency","absolute_tolerance":ORACLE_ABS_TOLERANCE,"relative_tolerance":ORACLE_REL_TOLERANCE,"scope":"whole Session wall/process CPU samples; complete-fragment costs require independent Full trace analysis. No GPU-time, RSS, disk-cold or speedup claim; new owner uses new actual files/mappings without purging OS cache. Cluster/sparse fragment discrimination must be verified from actual trace, not inferred from row counts.","control":"repeat identical configuration independently; interleave arms externally. Whole Session timing is an end-to-end control, not an absolute expert cost.","environment": environment }),
    )
}
fn main() -> Result<()> {
    onnx_runtime_tracer::set_global_context(None);
    let c = Config::parse()?;
    let result = execute(&c)?;
    // create_new preserves prior evidence even if another run races this path.
    use std::io::Write;
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&c.output)?;
    file.write_all(&serde_json::to_vec_pretty(&result)?)?;
    Ok(())
}
