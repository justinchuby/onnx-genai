use onnx_runtime_ep_cpu::CpuExecutionProvider;
use onnx_runtime_session::{InferenceSession, PluginExecutionProvider, Tensor};
use std::{error::Error, path::PathBuf, sync::Arc};

const MODEL: &str = "/smollm2.onnx";
const PROMPT: [i64; 8] = [1, 42, 314, 209, 15, 7, 91, 12];
const EXPECTED_TOKENS: [usize; 3] = [4093, 198, 1780];
const LOGIT_MAX_ABS_ERROR: f32 = 0.005;

fn inputs_for_step(
    metas: &[onnx_runtime_session::IoMeta],
    ids: &[i64],
    past: usize,
    prev: &std::collections::HashMap<String, Tensor>,
) -> Result<Vec<(String, Tensor)>, Box<dyn Error>> {
    let mut result = Vec::new();
    for meta in metas {
        let tensor = match meta.name.as_str() {
            "input_ids" => Tensor::from_i64(&[1, ids.len()], ids)?,
            "attention_mask" => {
                Tensor::from_i64(&[1, past + ids.len()], &vec![1; past + ids.len()])?
            }
            "position_ids" => Tensor::from_i64(
                &[1, ids.len()],
                &(past as i64..(past + ids.len()) as i64).collect::<Vec<_>>(),
            )?,
            name if name.starts_with("past_key_values.") => {
                let present = name.replacen("past_key_values.", "present.", 1);
                if let Some(value) = prev.get(&present) {
                    value.clone()
                } else {
                    let shape = meta
                        .shape
                        .iter()
                        .enumerate()
                        .map(|(axis, dim)| match axis {
                            0 => Ok(1),
                            2 => Ok(0),
                            _ => dim
                                .as_static()
                                .ok_or_else(|| format!("{name} requires concrete axis {axis}")),
                        })
                        .collect::<Result<Vec<_>, _>>()?;
                    Tensor::zeros(meta.dtype, shape)?
                }
            }
            name => return Err(format!("unsupported decoder input {name}: {meta:?}").into()),
        };
        result.push((meta.name.clone(), tensor));
    }
    Ok(result)
}

fn logits_row(tensor: &Tensor) -> Result<Vec<f32>, Box<dyn Error>> {
    let width = *tensor
        .shape
        .last()
        .ok_or("logits have no vocabulary axis")?;
    let mut scores = tensor.to_vec_f32();
    if width == 0 || scores.len() < width {
        return Err("empty decoder logits".into());
    }
    let row = scores.split_off(scores.len() - width);
    if row.iter().any(|v| !v.is_finite()) {
        return Err("non-finite decoder logits".into());
    }
    Ok(row)
}

fn greedy(row: &[f32]) -> Result<usize, Box<dyn Error>> {
    row.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(id, _)| id)
        .ok_or_else(|| "empty vocabulary".into())
}

fn max_error(expected: &[f32], actual: &[f32]) -> Result<f32, Box<dyn Error>> {
    if expected.len() != actual.len() {
        return Err(format!(
            "CPU logits have {} scores, WebGPU has {}",
            expected.len(),
            actual.len()
        )
        .into());
    }
    Ok(expected
        .iter()
        .zip(actual)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max))
}

fn forward(
    session: &mut InferenceSession,
    ids: &[i64],
    past: usize,
    previous: &std::collections::HashMap<String, Tensor>,
) -> Result<std::collections::HashMap<String, Tensor>, Box<dyn Error>> {
    let inputs = inputs_for_step(session.inputs(), ids, past, previous)?;
    let refs: Vec<_> = inputs.iter().map(|(n, t)| (n.as_str(), t)).collect();
    let outputs: Vec<_> = session
        .outputs()
        .iter()
        .map(|meta| meta.name.clone())
        .collect();
    Ok(outputs.into_iter().zip(session.run(&refs)?).collect())
}

fn run() -> Result<(), Box<dyn Error>> {
    // SAFETY: the fixture configures the single-threaded browser module before Session creation.
    unsafe {
        std::env::set_var(
            "NXRT_ML_DRIFT_BACKEND_LIBRARY",
            "/plugins/nxrt_drift_browser_backend.wasm",
        );
    }
    let ports =
        onnx_runtime_loader::declared_graph_ports(&std::fs::read(MODEL)?, &Default::default())?;
    let compare_cpu = std::fs::exists("/compare-decoder-cpu")?;
    let mut cpu = compare_cpu
        .then(|| {
            InferenceSession::builder()
                .option("optimization", "basic")
                .model(MODEL)
                .build()
        })
        .transpose()?;
    let mut cpu_previous = std::collections::HashMap::new();
    let mut prev = std::collections::HashMap::new();
    let mut past = 0;
    let mut ids = PROMPT.to_vec();
    for (stage, expected_token) in ["prefill", "decode 1", "decode 2"]
        .into_iter()
        .zip(EXPECTED_TOKENS)
    {
        let provider = PluginExecutionProvider::new(
            PathBuf::from("/plugins/onnx_runtime_ep_drift_plugin.wasm"),
            Some("ml_drift:webgpu".into()),
            "webgpu",
            "webgpu",
            Arc::new(CpuExecutionProvider::new()?),

            Default::default(),
        )?
        .without_cpu_fallback();
        let mut builder = InferenceSession::builder()
            .option("optimization", "basic")
            .model(MODEL)
            .execution_provider(Arc::new(provider));
        for port in ports
            .inputs
            .iter()
            .chain(&ports.outputs)
            .filter(|p| !p.has_initializer)
        {
            let name = port.name.as_str();
            let (axis, length) = match name {
                "input_ids" | "position_ids" | "logits" => (1, ids.len()),
                "attention_mask" => (1, ids.len() + past),
                name if name.starts_with("past_key_values.") => (2, past),
                name if name.starts_with("present.") => (2, ids.len() + past),
                name => return Err(format!("unknown decoder port {name}").into()),
            };
            builder = builder
                .dimension_override(name, 0, 1)
                .dimension_override(name, axis, length);
        }
        println!("Building strict {stage} Session");
        let mut session = builder.build()?;
        let regions: Vec<_> = session
            .graph()
            .nodes
            .values()
            .map(|n| n.op_type.as_str())
            .collect();
        if regions != ["NativePluginFused"] {
            return Err(format!("{stage} expected one Drift partition, got {regions:?}").into());
        }

        prev = forward(&mut session, &ids, past, &prev)?;
        let row = logits_row(prev.get("logits").ok_or("decoder returned no logits")?)?;
        let token = greedy(&row)?;
        if token != expected_token {
            return Err(
                format!("{stage} expected greedy token {expected_token}, got {token}").into(),
            );
        }
        let expected_caches = ports
            .inputs
            .iter()
            .filter(|p| p.name.starts_with("past_key_values."))
            .count();
        let caches = prev.keys().filter(|n| n.starts_with("present.")).count();
        if caches == 0 || caches != expected_caches {
            return Err(
                format!("{stage} expected {expected_caches} KV tensors, got {caches}").into(),
            );
        }
        drop(session);

        if let Some(cpu) = cpu.as_mut() {
            cpu_previous = forward(cpu, &ids, past, &cpu_previous)?;
            let reference =
                logits_row(cpu_previous.get("logits").ok_or("CPU returned no logits")?)?;
            let difference = max_error(&reference, &row)?;
            let cpu_token = greedy(&reference)?;
            if difference >= LOGIT_MAX_ABS_ERROR || cpu_token != token {
                return Err(format!("{stage} CPU token {cpu_token}, WebGPU token {token}, max logit error {difference} (limit {LOGIT_MAX_ABS_ERROR})").into());
            }
            println!("{stage}: max CPU/WebGPU logit error {difference}");
        }
        println!("{stage}: one Drift partition, greedy token {token}, {caches} cached tensors");
        past += ids.len();
        ids = vec![token as i64];
    }
    Ok(())
}

#[unsafe(no_mangle)]
pub extern "C-unwind" fn nxrt_browser_session_smoke() -> i32 {
    match run() {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("Strict browser SmolLM2 Session: {e}");
            1
        }
    }
}
