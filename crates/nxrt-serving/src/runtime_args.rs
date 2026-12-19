//! Shared backend and device selection for model policies.
use nxrt_engine::{EngineConfig, EngineDecodeBackend};
use nxrt_model_io::gguf_source::GgufSourceSelection;
use std::path::PathBuf;

/// A `--device` value. `Auto` is distinct from an absent flag only in intent;
/// both defer to the model's declared providers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceChoice {
    /// Take the device from the model's declared execution providers.
    Auto,
    /// Decode on the CPU.
    Cpu,
    /// Decode on CUDA, optionally on a named device index.
    Cuda(Option<u32>),
}

/// Parse a `--device` value.
///
/// Refuses anything else rather than silently falling back: a user who asks for
/// a device they cannot have should be told, not quietly given the CPU. That
/// silent fallback is exactly what #1064 documents.
pub fn parse_device(input: &str) -> Result<DeviceChoice, String> {
    let raw = input.trim();
    let lowered = raw.to_ascii_lowercase();
    match lowered.as_str() {
        "auto" => Ok(DeviceChoice::Auto),
        "cpu" => Ok(DeviceChoice::Cpu),
        "cuda" | "gpu" => Ok(DeviceChoice::Cuda(None)),
        _ => match lowered.strip_prefix("cuda:") {
            Some(index) => index
                .parse::<u32>()
                .map(|index| DeviceChoice::Cuda(Some(index)))
                .map_err(|_| {
                    format!("'{raw}' is not a valid device: expected a CUDA index, as in 'cuda:0'")
                }),
            None => Err(format!(
                "'{raw}' is not a valid device: expected 'auto', 'cpu', 'cuda', or 'cuda:N'"
            )),
        },
    }
}

/// Parse a `--backend` value.
pub fn parse_decode_backend(name: &str) -> Result<EngineDecodeBackend, String> {
    name.parse::<EngineDecodeBackend>().map_err(|_| {
        format!(
            "What: {name:?} is not a decode backend. \
             Why: the choices are fixed by the engine, not by the model. \
             How: use auto, ort, or native."
        )
    })
}

pub fn resolved_backend(
    backend: EngineDecodeBackend,
    device: Option<DeviceChoice>,
) -> EngineDecodeBackend {
    match (backend, device) {
        (EngineDecodeBackend::Auto, Some(DeviceChoice::Cpu | DeviceChoice::Cuda(_))) => {
            EngineDecodeBackend::Native
        }
        (backend, _) => backend,
    }
}

pub fn preset_config(
    backend: EngineDecodeBackend,
    device: Option<DeviceChoice>,
    mmproj: Option<PathBuf>,
    hf_config: Option<PathBuf>,
) -> anyhow::Result<EngineConfig> {
    let mut config = EngineConfig {
        decode_backend: backend,
        mmproj: mmproj.map(GgufSourceSelection::Discover),
        ..EngineConfig::default()
    };
    config.gguf_import.hf_config = hf_config;
    #[cfg(feature = "native-backend")]
    {
        use nxrt_engine::NativeDecodeDevice;
        config.decode_backend = resolved_backend(backend, device);
        match device {
            None | Some(DeviceChoice::Auto) => {}
            Some(DeviceChoice::Cpu) => config.native_device = Some(NativeDecodeDevice::Cpu),
            Some(DeviceChoice::Cuda(index)) => {
                config.native_device = Some(NativeDecodeDevice::Cuda { index })
            }
        }
    }
    #[cfg(not(feature = "native-backend"))]
    let _ = device;
    Ok(config)
}
