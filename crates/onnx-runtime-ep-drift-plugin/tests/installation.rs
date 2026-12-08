//! Validate the packaged plugin's loading and diagnostic paths without a GPU.

use std::ffi::CStr;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;

use anyhow::Context as _;
use onnx_runtime_ep_cpu::CpuExecutionProvider;
use onnx_runtime_ir::{DataType, Graph, Node, NodeId, static_shape};
use onnx_runtime_session::{InferenceSession, PluginExecutionProvider};

const PLUGIN: &str = "NXRT_ML_DRIFT_TEST_PLUGIN";
const BACKEND: &str = "NXRT_ML_DRIFT_BACKEND_LIBRARY";
const DEVICE: &str = "NXRT_ML_DRIFT_TEST_DEVICE";
const PROBE: &str = "NXRT_ML_DRIFT_INSTALLATION_PROBE";
const MISSING: &str = "NXRT_ML_DRIFT_INSTALLATION_MISSING";

fn configured_path(name: &str) -> anyhow::Result<PathBuf> {
    let path = PathBuf::from(
        std::env::var_os(name).with_context(|| format!("Set {name} to the packaged library"))?,
    );
    anyhow::ensure!(
        path.is_absolute() && path.is_file(),
        "{name} must name an existing absolute library path, got '{}'",
        path.display()
    );
    Ok(path)
}

fn graph() -> Graph {
    let mut graph = Graph::new();
    graph.opset_imports.insert(String::new(), 18);
    let left = graph.create_named_value("left", DataType::Float32, static_shape([1, 1]));
    let right = graph.create_named_value("right", DataType::Float32, static_shape([1, 1]));
    let output = graph.create_named_value("output", DataType::Float32, static_shape([1, 1]));
    graph.add_input(left);
    graph.add_input(right);
    graph.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(left), Some(right)],
        vec![output],
    ));
    graph.add_output(output);
    graph
}

fn session_error(plugin: &Path, device: &str) -> anyhow::Result<String> {
    let cpu = Arc::new(CpuExecutionProvider::new()?);
    let provider = PluginExecutionProvider::new(
        plugin.to_path_buf(),
        Some(format!("ml_drift:{device}")),
        "ml_drift",
        device,
        cpu,
    )?
    .without_cpu_fallback();
    let session = InferenceSession::builder()
        .model_graph(graph(), Arc::new(Default::default()))
        .execution_provider(Arc::new(provider))
        .build();
    match session {
        Err(error) => Ok(format!("{error:#}")),
        Ok(_) => anyhow::bail!("Session unexpectedly accepted an invalid Drift installation"),
    }
}

#[test]
#[ignore = "requires packaged Drift plugin and backend libraries"]
fn packaged_installation() -> anyhow::Result<()> {
    if std::env::var_os(PROBE).is_some() {
        return packaged_installation_probe();
    }
    let plugin = configured_path(PLUGIN)?;
    let backend = configured_path(BACKEND)?;
    let device = std::env::var(DEVICE).with_context(|| format!("Set {DEVICE} to the backend"))?;
    let missing = plugin
        .parent()
        .context("packaged plugin has no parent directory")?
        .join(format!("nxrt-drift-missing-{}", std::process::id()));
    anyhow::ensure!(
        !missing.exists(),
        "installation probe path '{}' already exists",
        missing.display()
    );

    // SAFETY: the test explicitly selects the trusted package being qualified.
    unsafe {
        let plugin_image = libloading::Library::new(&plugin)?;
        let _: libloading::Symbol<unsafe extern "C" fn()> =
            plugin_image.get(b"CreateEpFactories")?;
        let _: libloading::Symbol<unsafe extern "C" fn()> =
            plugin_image.get(b"ReleaseEpFactory")?;
        let backend_image = libloading::Library::new(&backend)?;
        let name: libloading::Symbol<unsafe extern "C" fn() -> *const std::ffi::c_char> =
            backend_image.get(b"nxrt_drift_backend_name")?;
        let name = name();
        anyhow::ensure!(!name.is_null(), "packaged backend returned a null name");
        anyhow::ensure!(
            CStr::from_ptr(name).to_bytes() == device.as_bytes(),
            "packaged backend '{}' does not match {DEVICE}={device}",
            CStr::from_ptr(name).to_string_lossy()
        );
    }

    for case in ["missing-plugin", "missing-backend", "incompatible-backend"] {
        let selected_backend = match case {
            "missing-backend" => &missing,
            "incompatible-backend" => &plugin,
            _ => &backend,
        };
        let output = Command::new(std::env::current_exe()?)
            .args([
                "--exact",
                "packaged_installation",
                "--ignored",
                "--nocapture",
            ])
            .env(PROBE, case)
            .env(MISSING, &missing)
            .env(BACKEND, selected_backend)
            .output()
            .with_context(|| format!("Run the {case} installation probe"))?;
        let stdout = String::from_utf8_lossy(&output.stdout);
        anyhow::ensure!(
            output.status.success() && stdout.contains("1 passed; 0 failed"),
            "{case} installation probe failed or selected no test:\n{stdout}\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
        println!("PASS: {case} reports an actionable Session error");
    }
    Ok(())
}

fn packaged_installation_probe() -> anyhow::Result<()> {
    let plugin = configured_path(PLUGIN)?;
    let device = std::env::var(DEVICE).with_context(|| format!("Set {DEVICE} to the backend"))?;
    let case = std::env::var(PROBE).with_context(|| format!("Set {PROBE} to a probe case"))?;
    let missing =
        PathBuf::from(std::env::var_os(MISSING).with_context(|| format!("Set {MISSING}"))?);
    anyhow::ensure!(
        !missing.exists(),
        "installation probe path '{}' already exists",
        missing.display()
    );

    let (plugin_path, expected_path, guidance) = match case.as_str() {
        "missing-plugin" => (missing.as_path(), missing.as_path(), "load"),
        "missing-backend" => (plugin.as_path(), missing.as_path(), BACKEND),
        "incompatible-backend" => (plugin.as_path(), plugin.as_path(), "rebuild"),
        _ => anyhow::bail!("Unknown {PROBE} case {case:?}"),
    };
    if case == "missing-plugin" {
        configured_path(BACKEND)?;
    }
    let error = session_error(plugin_path, &device)?;
    anyhow::ensure!(
        error.contains(&expected_path.display().to_string())
            && error
                .to_ascii_lowercase()
                .contains(&guidance.to_ascii_lowercase()),
        "{case} Session error must name '{}' and explain {guidance:?}, got: {error}",
        expected_path.display()
    );
    Ok(())
}
