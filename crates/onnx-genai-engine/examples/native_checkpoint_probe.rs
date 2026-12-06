//! Export the actual compiled Native graph summary and two complete logits rows.
//! No reference math or model-specific architecture decisions live here.
//! --plan-only loads and compiles original weights, but returns before decoder forward.
use anyhow::{Context, ensure};
use onnx_genai_engine::{Engine, EngineConfig, EngineDecodeBackend, NativeDecodeDevice};
use std::{collections::BTreeMap, io::Write, num::NonZeroUsize, path::PathBuf};

fn main() -> anyhow::Result<()> {
    let mut args = std::env::args().skip(1).collect::<Vec<_>>();
    let plan_only = args.first().is_some_and(|arg| arg == "--plan-only");
    if plan_only {
        args.remove(0);
    }
    ensure!(
        args.len() >= 5,
        "usage: native_checkpoint_probe [--plan-only] MODEL OUTPUT_PREFIX HOST_ALLOWANCE_BYTES CONTEXT TOKEN_ID [TOKEN_ID ...]; Host allowance is conservative backing admission, not physical RAM or RSS"
    );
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
    let teacher = *prompt
        .last()
        .context("teacher-forced prompt must contain a token")?;
    let mut config = EngineConfig {
        decode_backend: EngineDecodeBackend::Native,
        native_device: Some(NativeDecodeDevice::Cpu),
        context_limit: Some(context),
        ..Default::default()
    };
    config.limits.host_ram_limit = onnx_genai_scheduler::ResourceLimit::Bytes(host_bytes);
    let mut engine = Engine::from_dir(std::path::Path::new(&args[0]), config).context(
        "load original checkpoint with explicit Native CPU placement and load context ceiling",
    )?;
    let provider = engine.execution_provider_status();
    let native = engine
        .native_decode_session_mut()
        .context("requested Native checkpoint has no decoder session")?;
    let graph = native.compiled_graph();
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
    plan_file.write_all(&serde_json::to_vec_pretty(&serde_json::json!({"scope":"actual_compiled_native_graph_before_forward","provider":provider,"context_ceiling":context.get(),"planned_prompt_ids":prompt,"planned_teacher_forced_id":teacher,"operators":operators,"packed_operators":packed}))?)?;
    plan_file.flush()?;
    if plan_only {
        println!(
            "{}",
            serde_json::json!({"scope":"actual_compiled_native_graph_without_forward","plan":plan_path,"provider":provider})
        );
        return Ok(());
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
        serde_json::json!({"scope":"native_cpu_actual_checkpoint_forward","prompt_ids":prompt,"consumed_ids":consumed,"context_lengths":context_lengths,"queried_logit_positions":queried_positions,"teacher_forced_id":teacher,"greedy_ids":predicted,"logits_widths":widths,"dtype":"little_endian_f32","context_ceiling":context.get(),"provider":provider})
    );
    Ok(())
}
