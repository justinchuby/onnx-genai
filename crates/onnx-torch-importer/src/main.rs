//! Standalone CLI for inspecting, converting, and running PyTorch PT2 archives (`.pt2`).

#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Parser, Subcommand};
use onnx_runtime_ir::{DataType, Dim, Graph};
use onnx_runtime_session::{DevicePreference, Tensor};
use onnx_torch_importer::{ImportOptions, MetadataPolicy, Pt2Archive, import_pt2};

#[derive(Parser)]
#[command(
    name = "onnx-torch-importer",
    about = "Import, convert, and run PyTorch PT2 archives (.pt2) via native ONNX IR"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Inspect archive metadata, model list, inputs/outputs, and stateful I/O.
    Inspect {
        /// Path to the `.pt2` archive file.
        archive: PathBuf,
        /// Model name inside a multi-model archive (`models/<name>.json`).
        #[arg(long)]
        model: Option<String>,
        /// Also print synthesized InferenceMetadata JSON when available.
        #[arg(long)]
        metadata: bool,
    },
    /// Convert a `.pt2` archive to an `.onnx` model (and optional `inference_metadata.json`).
    Convert {
        /// Path to the `.pt2` archive file.
        archive: PathBuf,
        /// Output `.onnx` file path.
        #[arg(short, long)]
        output: PathBuf,
        /// Optional path to write synthesized `inference_metadata.json`.
        #[arg(long)]
        metadata_out: Option<PathBuf>,
        /// Model name inside a multi-model archive.
        #[arg(long)]
        model: Option<String>,
        /// Disable graph optimization passes (`ConstantFolding` + `DeadNodeElimination`).
        #[arg(long)]
        no_optimize: bool,
        /// Emit `InferenceMetadata` even for stateless models.
        #[arg(long)]
        always_metadata: bool,
    },
    /// Import a `.pt2` archive and execute it on the native CPU InferenceSession.
    Run {
        /// Path to the `.pt2` archive file.
        archive: PathBuf,
        /// Model name inside a multi-model archive.
        #[arg(long)]
        model: Option<String>,
        /// Number of sequential steps to run (threads stateful I/O automatically across steps).
        #[arg(long, default_value_t = 1)]
        steps: usize,
        /// Concrete overrides for symbolic dimensions, e.g. `--dim s0=4`.
        #[arg(long = "dim", value_parser = parse_dim_override)]
        dims: Vec<(String, usize)>,
        /// Fill user inputs with constant value (default `1.0` for floats, `1` for ints).
        #[arg(long, default_value_t = 1.0)]
        fill: f32,
    },
}

fn parse_dim_override(s: &str) -> std::result::Result<(String, usize), String> {
    let (k, v) = s
        .split_once('=')
        .ok_or_else(|| format!("invalid --dim '{s}'; expected NAME=VALUE (e.g. s0=4)"))?;
    let val = v
        .parse::<usize>()
        .map_err(|e| format!("invalid integer in --dim '{s}': {e}"))?;
    Ok((k.to_string(), val))
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    if let Err(msg) = run_cli(cli) {
        eprintln!("error: {msg}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}

fn run_cli(cli: Cli) -> std::result::Result<(), String> {
    match cli.command {
        Commands::Inspect {
            archive,
            model,
            metadata,
        } => {
            let reader = Pt2Archive::open(&archive).map_err(|e| e.to_string())?;
            let info = reader.info();
            println!("Archive: {}", archive.display());
            println!("  root_prefix: {:?}", info.root_prefix);
            println!("  archive_version: {}", info.archive_version);
            if let Some(dv) = &info.data_version {
                println!("  data_version: {dv}");
            }
            println!("  byte_order: {:?}", info.byte_order);
            println!("  models: {:?}", info.model_names);

            let opts = ImportOptions {
                model_name: model,
                metadata_policy: if metadata {
                    MetadataPolicy::Always
                } else {
                    MetadataPolicy::Auto
                },
                ..ImportOptions::default()
            };
            let imported = import_pt2(&archive, &opts).map_err(|e| e.to_string())?;
            println!("Model '{}':", imported.model_name);
            println!(
                "  nodes: {}, parameters: {}, buffers: {}, constants: {}",
                imported.graph.num_nodes(),
                imported.signature.num_parameters,
                imported.signature.num_buffers,
                imported.signature.num_tensor_constants
            );
            println!("  user inputs ({}):", imported.signature.user_inputs.len());
            for inp in &imported.signature.user_inputs {
                println!(
                    "    - {}: {:?} {}",
                    inp.name,
                    inp.dtype,
                    format_shape(&imported.graph, &inp.shape)
                );
            }
            println!(
                "  user outputs ({}):",
                imported.signature.user_outputs.len()
            );
            for out in &imported.signature.user_outputs {
                println!(
                    "    - {}: {:?} {}",
                    out.name,
                    out.dtype,
                    format_shape(&imported.graph, &out.shape)
                );
            }
            println!("  stateful I/O ({}):", imported.stateful_io.len());
            for st in &imported.stateful_io {
                println!(
                    "    - {} ({:?}): {} -> {} [{:?} {}, overridable_init={}]",
                    st.fqn,
                    st.kind,
                    st.input_name,
                    st.output_name,
                    st.dtype,
                    format_shape(&imported.graph, &st.shape),
                    st.has_initial_tensor
                );
            }
            if metadata && let Some(json) = &imported.metadata_json {
                println!("\nInferenceMetadata JSON:\n{json}");
            }
            Ok(())
        }
        Commands::Convert {
            archive,
            output,
            metadata_out,
            model,
            no_optimize,
            always_metadata,
        } => {
            let artifact_name = output
                .file_name()
                .and_then(|n| n.to_str())
                .map(|s| s.to_string());
            let opts = ImportOptions {
                model_name: model,
                optimize: !no_optimize,
                metadata_policy: if always_metadata || metadata_out.is_some() {
                    MetadataPolicy::Always
                } else {
                    MetadataPolicy::Auto
                },
                artifact_name,
                ..ImportOptions::default()
            };
            let imported = import_pt2(&archive, &opts).map_err(|e| e.to_string())?;
            imported.write_onnx(&output).map_err(|e| e.to_string())?;
            println!("Wrote ONNX model to {}", output.display());
            if let Some(meta_path) = metadata_out
                && let Some(json) = &imported.metadata_json
            {
                std::fs::write(&meta_path, json).map_err(|e| {
                    format!("failed to write metadata to '{}': {e}", meta_path.display())
                })?;
                println!("Wrote InferenceMetadata to {}", meta_path.display());
            }
            Ok(())
        }
        Commands::Run {
            archive,
            model,
            steps,
            dims,
            fill,
        } => {
            let dim_map: HashMap<String, usize> = dims.into_iter().collect();
            let opts = ImportOptions {
                model_name: model,
                ..ImportOptions::default()
            };
            let imported = import_pt2(&archive, &opts).map_err(|e| e.to_string())?;
            let user_inputs = imported.signature.user_inputs.clone();
            let user_outputs = imported.signature.user_outputs.clone();
            let stateful_io = imported.stateful_io.clone();

            // Build synthetic user input tensors using static shapes and --dim overrides.
            let mut input_tensors: Vec<(String, Tensor)> = Vec::new();
            for port in &user_inputs {
                let concrete = resolve_concrete_shape(&imported.graph, &port.shape, &dim_map)?;
                let tensor = make_filled_tensor(port.dtype, &concrete, fill)?;
                input_tensors.push((port.name.clone(), tensor));
            }

            let mut session = imported
                .into_session_builder()
                .device(DevicePreference::Cpu)
                .build()
                .map_err(|e| format!("failed to build InferenceSession: {e}"))?;

            let mut carried_state: HashMap<String, Tensor> = HashMap::new();
            let total_steps = steps.max(1);
            for step in 0..total_steps {
                let mut feed: Vec<(&str, &Tensor)> =
                    input_tensors.iter().map(|(n, t)| (n.as_str(), t)).collect();
                // On step 0, omit state inputs that have ONNX IR >= 4 overridable initializers
                // so the session restores their default initial tensors automatically!
                for st in &stateful_io {
                    if let Some(prev) = carried_state.get(&st.input_name) {
                        feed.push((st.input_name.as_str(), prev));
                    }
                }
                let outputs = session
                    .run(&feed)
                    .map_err(|e| format!("step {step} execution failed: {e}"))?;
                println!("Step {step}:");
                for (i, port) in user_outputs.iter().enumerate() {
                    if let Some(out) = outputs.get(i) {
                        println!(
                            "  output '{}' ({:?}, shape={:?}): {}",
                            port.name,
                            out.dtype,
                            out.shape,
                            preview_tensor(out)
                        );
                    }
                }
                let state_offset = user_outputs.len();
                for (j, st) in stateful_io.iter().enumerate() {
                    if let Some(out) = outputs.get(state_offset + j) {
                        println!(
                            "  state '{}' ({:?}, shape={:?}): {}",
                            st.output_name,
                            out.dtype,
                            out.shape,
                            preview_tensor(out)
                        );
                        let cloned = out
                            .try_clone()
                            .map_err(|e| format!("failed to clone state tensor: {e}"))?;
                        carried_state.insert(st.input_name.clone(), cloned);
                    }
                }
            }
            Ok(())
        }
    }
}

fn format_shape(graph: &Graph, shape: &[Dim]) -> String {
    let parts: Vec<String> = shape
        .iter()
        .map(|d| match d {
            Dim::Static(n) => n.to_string(),
            Dim::Symbolic(id) => graph
                .symbol_constraints
                .get(id)
                .and_then(|c| c.name.clone())
                .unwrap_or_else(|| format!("sym_{}", id.0)),
        })
        .collect();
    format!("[{}]", parts.join(", "))
}

fn resolve_concrete_shape(
    graph: &Graph,
    shape: &[Dim],
    overrides: &HashMap<String, usize>,
) -> std::result::Result<Vec<usize>, String> {
    shape
        .iter()
        .map(|d| match d {
            Dim::Static(n) => Ok(*n),
            Dim::Symbolic(id) => {
                let name = graph
                    .symbol_constraints
                    .get(id)
                    .and_then(|c| c.name.clone())
                    .unwrap_or_else(|| format!("sym_{}", id.0));
                if let Some(&v) = overrides.get(&name) {
                    Ok(v)
                } else if let Some(min) = graph.symbol_constraints.get(id).and_then(|c| c.min) {
                    Ok(min.max(1))
                } else {
                    Ok(1)
                }
            }
        })
        .collect()
}

fn make_filled_tensor(
    dtype: DataType,
    shape: &[usize],
    fill: f32,
) -> std::result::Result<Tensor, String> {
    let numel: usize = shape.iter().product();
    match dtype {
        DataType::Float32 => Tensor::from_f32(shape, &vec![fill; numel]).map_err(|e| e.to_string()),
        DataType::Float64 => {
            let mut bytes = Vec::with_capacity(numel * 8);
            let v = f64::from(fill).to_le_bytes();
            for _ in 0..numel {
                bytes.extend_from_slice(&v);
            }
            Tensor::from_raw(DataType::Float64, shape.to_vec(), &bytes).map_err(|e| e.to_string())
        }
        DataType::Int64 => {
            Tensor::from_i64(shape, &vec![fill as i64; numel]).map_err(|e| e.to_string())
        }
        DataType::Int32 => {
            let mut bytes = Vec::with_capacity(numel * 4);
            let v = (fill as i32).to_le_bytes();
            for _ in 0..numel {
                bytes.extend_from_slice(&v);
            }
            Tensor::from_raw(DataType::Int32, shape.to_vec(), &bytes).map_err(|e| e.to_string())
        }
        DataType::Bool => {
            let bytes = vec![u8::from(fill != 0.0); numel];
            Tensor::from_raw(DataType::Bool, shape.to_vec(), &bytes).map_err(|e| e.to_string())
        }
        other => Err(format!(
            "CLI `run` does not synthesize synthetic inputs for dtype {other:?} yet"
        )),
    }
}

fn preview_tensor(t: &Tensor) -> String {
    match t.dtype {
        DataType::Float32 => {
            let v = t.to_vec_f32();
            format!("{:?}", &v[..v.len().min(6)])
        }
        DataType::Int64 => {
            let v = t.to_vec_i64();
            format!("{:?}", &v[..v.len().min(6)])
        }
        _ => format!("{} bytes", t.as_bytes().len()),
    }
}
