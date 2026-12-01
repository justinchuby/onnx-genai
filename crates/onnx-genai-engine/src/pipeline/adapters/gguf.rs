//! Canonical, explicitly mapped GGUF scalar/packed LoRA factors normalized to F32.
#[cfg(feature = "native-backend")]
pub(super) mod inventory;

use super::{Holder, JsonTarget, MemoryGovernor, factor_storage::FactorStorage};
use anyhow::{Context, ensure};
use onnx_genai_metadata::{
    AdapterArtifact, AdapterFactorStorage, AdapterScaleEncoding, AdapterWeightArtifact,
};
use onnx_runtime_loader::GgufMetadataValue;
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::{
    collections::{HashMap, HashSet},
    io::Read,
    path::Path,
};

#[derive(Clone, Copy, Serialize)]
pub(super) struct ContainerIdentity {
    pub digest: [u8; 32],
    pub bytes: u64,
}

fn string_fact<'a>(
    metadata: &BTreeMap<&'a str, GgufMetadataValue<'a>>,
    key: &str,
) -> anyhow::Result<&'a str> {
    match metadata.get(key) {
        Some(GgufMetadataValue::String(value)) => Ok(value),
        Some(value) => anyhow::bail!(
            "GGUF LoRA metadata {key:?} must have STRING wire type, got {value:?}; repair the adapter container"
        ),
        None => anyhow::bail!(
            "GGUF LoRA metadata {key:?} is missing; supply an explicit adapter container rather than a base-model GGUF"
        ),
    }
}
/// The same semantic gate admits full materialization and header-only source
/// inspection; framing alone cannot reinterpret base weights as an adapter.
pub(super) fn validate_metadata<'a>(
    metadata: &BTreeMap<&'a str, GgufMetadataValue<'a>>,
    artifact: &AdapterArtifact,
    weight: &AdapterWeightArtifact,
) -> anyhow::Result<Option<f64>> {
    let general_type = string_fact(metadata, "general.type")?;
    ensure!(
        general_type == "adapter",
        "GGUF general.type must be 'adapter', got {general_type:?}; use a LoRA adapter rather than a model container"
    );
    let adapter_type = string_fact(metadata, "adapter.type")?;
    ensure!(
        adapter_type == "lora",
        "GGUF adapter.type must be 'lora', got {adapter_type:?}; other adapter algorithms require explicit support"
    );
    let alpha = match metadata.get("adapter.lora.alpha") {
        Some(GgufMetadataValue::Float32(alpha)) => Some(f64::from(*alpha)),
        Some(value) => anyhow::bail!(
            "GGUF adapter {}@{} adapter.lora.alpha must have FLOAT32 wire type, got {value:?}; re-export a typed alpha or omit it for explicit baked scaling",
            artifact.identity,
            artifact.version
        ),
        None => None,
    };
    match weight.scale_encoding {
        AdapterScaleEncoding::AlphaOverRank => {
            let alpha=alpha.with_context(||format!("GGUF adapter {}@{} adapter.lora.alpha is missing; alpha_over_rank requires explicit finite nonzero FLOAT32 alpha, or declare baked for an upstream unity-scale source",artifact.identity,artifact.version))?;
            ensure!(
                alpha.is_finite() && alpha != 0.0,
                "GGUF adapter {}@{} adapter.lora.alpha must be finite and nonzero for alpha_over_rank, got {alpha}; use baked only for zero/missing source alpha",
                artifact.identity,
                artifact.version
            );
        }
        AdapterScaleEncoding::Baked => ensure!(
            alpha.is_none_or(|a| a.is_finite() && a == 0.0),
            "GGUF adapter {}@{} baked scaling requires zero or missing adapter.lora.alpha, got {alpha:?}; use alpha_over_rank with matching signed manifest alpha for finite nonzero source alpha",
            artifact.identity,
            artifact.version
        ),
    }
    for key in metadata.keys().filter(|key| key.starts_with("adapter.")) {
        ensure!(
            matches!(*key, "adapter.type" | "adapter.lora.alpha"),
            "GGUF adapter metadata {key:?} has unsupported semantics; aLoRA/DoRA and other numeric/activation variants cannot be silently treated as ordinary LoRA"
        );
    }
    Ok(alpha)
}

pub(super) fn load(
    artifact: &AdapterArtifact,
    bindings: super::binding_view::AdapterBindings<'_>,
    geometry: &super::GeometryIndex<'_>,
    weight: &AdapterWeightArtifact,
    bytes: &[u8],
) -> anyhow::Result<HashMap<String, JsonTarget>> {
    let storage = FactorStorage::declared(artifact)?;
    let views = onnx_runtime_loader::gguf_views(bytes).with_context(|| {
        format!(
            "parse GGUF LoRA {}@{} source {:?}",
            artifact.identity, artifact.version, weight.location
        )
    })?;
    let alpha = validate_metadata(&views.metadata, artifact, weight)?;
    let mut used = HashSet::new();
    let mut targets = HashMap::new();
    for binding in bindings.iter() {
        let rank = binding.rank.unwrap_or(artifact.rank);
        ensure!(
            weight.scale_encoding == AdapterScaleEncoding::Baked
                || Some(binding.alpha.unwrap_or(artifact.alpha)) == alpha,
            "GGUF adapter.lora.alpha={alpha:?} disagrees with {}@{} binding {:?} alpha={}; correct the authoritative manifest instead of changing the numeric scale",
            artifact.identity,
            artifact.version,
            binding.target,
            binding.alpha.unwrap_or(artifact.alpha)
        );
        let target=geometry.get(binding.target).with_context(||format!("GGUF adapter {}@{} source {:?} binding target {:?} is undeclared; preserve its resolved component/initializer geometry in the model target catalogue",artifact.identity,artifact.version,weight.location,binding.target))?;
        let width = target
            .output_slice
            .as_ref()
            .map_or(target.output_features, |slice| slice.width);
        let mut factors = Vec::new();
        let default = match storage {
            FactorStorage::F32 => AdapterFactorStorage::Float32,
            FactorStorage::F16 => AdapterFactorStorage::Float16,
            FactorStorage::Bf16 => AdapterFactorStorage::Bfloat16,
        };
        let (a_storage, b_storage) = binding
            .factor_storage
            .map_or((default, default), |pair| (pair.a, pair.b));
        for (suffix, shape, encoding) in [
            ("lora_a", [rank, target.input_features], a_storage),
            ("lora_b", [width, rank], b_storage),
        ] {
            let name = format!("{}.{}", binding.weight_key, suffix);
            ensure!(
                used.insert(name.clone()),
                "GGUF saved tensor {name:?} is bound more than once; provide unique exact source prefixes"
            );
            let view = views.tensors.get(&name).with_context(|| format!("GGUF factor {name:?} is missing; binding.weight_key must be the exact saved parameter prefix for the standard .lora_a/.lora_b pair"))?;
            let factor = decode_factor(view, shape, encoding).with_context(|| format!("decode GGUF adapter {}@{} factor {name:?} from {:?}; correct factor_storage and exact rank/features in the binding", artifact.identity, artifact.version, weight.location))?;
            factors.push(factor);
        }
        let b = factors.pop().unwrap();
        let a = factors.pop().unwrap();
        targets.insert(binding.weight_key.to_owned(), JsonTarget { a, b });
    }
    ensure!(
        views.tensors.keys().all(|name| used.contains(name)),
        "GGUF LoRA contains tensors without exact manifest bindings; map every linear factor pair and reject embedding/norm/unknown tensor semantics"
    );
    Ok(targets)
}

fn decode_factor(
    view: &onnx_runtime_loader::KeyedTensorView<'_>,
    shape: [usize; 2],
    encoding: AdapterFactorStorage,
) -> anyhow::Result<Vec<f32>> {
    let elements = shape[0]
        .checked_mul(shape[1])
        .context("GGUF factor logical element count overflow; reduce rank/features")?;
    let scalar = match encoding {
        AdapterFactorStorage::Float32 => Some(FactorStorage::F32),
        AdapterFactorStorage::Float16 => Some(FactorStorage::F16),
        AdapterFactorStorage::Bfloat16 => Some(FactorStorage::Bf16),
        AdapterFactorStorage::GgufQ4_0
        | AdapterFactorStorage::GgufQ4_1
        | AdapterFactorStorage::GgufQ5_0
        | AdapterFactorStorage::GgufQ5_1
        | AdapterFactorStorage::GgufQ8_0
        | AdapterFactorStorage::GgufQ2K
        | AdapterFactorStorage::GgufQ3K
        | AdapterFactorStorage::GgufQ4K
        | AdapterFactorStorage::GgufQ5K
        | AdapterFactorStorage::GgufQ6K => None,
    };
    let packed = match encoding {
        AdapterFactorStorage::GgufQ4_0 => Some(onnx_runtime_ir::dequantize_packed::Format::Q4_0),
        AdapterFactorStorage::GgufQ4_1 => Some(onnx_runtime_ir::dequantize_packed::Format::Q4_1),
        AdapterFactorStorage::GgufQ5_0 => Some(onnx_runtime_ir::dequantize_packed::Format::Q5_0),
        AdapterFactorStorage::GgufQ5_1 => Some(onnx_runtime_ir::dequantize_packed::Format::Q5_1),
        AdapterFactorStorage::GgufQ8_0 => Some(onnx_runtime_ir::dequantize_packed::Format::Q8_0),
        AdapterFactorStorage::GgufQ2K => Some(onnx_runtime_ir::dequantize_packed::Format::Q2K),
        AdapterFactorStorage::GgufQ3K => Some(onnx_runtime_ir::dequantize_packed::Format::Q3K),
        AdapterFactorStorage::GgufQ4K => Some(onnx_runtime_ir::dequantize_packed::Format::Q4K),
        AdapterFactorStorage::GgufQ5K => Some(onnx_runtime_ir::dequantize_packed::Format::Q5K),
        AdapterFactorStorage::GgufQ6K => Some(onnx_runtime_ir::dequantize_packed::Format::Q6K),
        _ => None,
    };
    if let Some(storage) = scalar {
        ensure!(
            view.dtype == storage.dtype()
                && view.packed_format.is_none()
                && view.decoded_shape.is_none(),
            "saved dtype {:?}/packing {:?} must exactly match the declared storage dtype {:?}; declare the actual scalar/packed factor storage instead of casting",
            view.dtype,
            view.packed_format,
            encoding
        );
        ensure!(
            view.shape == shape,
            "canonical row-major shape {:?} must be {shape:?}; correct the exact binding geometry",
            view.shape
        );
        let bytes = elements
            .checked_mul(storage.width())
            .context("GGUF scalar factor byte count overflow")?;
        ensure!(
            view.data.len() == bytes,
            "GGUF scalar span has {} bytes, expected {bytes}; provide the complete factor",
            view.data.len()
        );
    } else {
        ensure!(
            view.dtype == onnx_runtime_ir::DataType::Uint8
                && view.packed_format == packed.map(|format| format.name()),
            "saved dtype {:?}/packing {:?} must exactly match explicitly declared {:?}; declare the actual supported factor encoding",
            view.dtype,
            view.packed_format,
            packed.map(|format| format.name())
        );
        ensure!(
            view.decoded_shape.as_deref() == Some(shape.as_slice()),
            "packed canonical decoded shape {:?} must be {shape:?}; byte count alone does not prove matrix geometry",
            view.decoded_shape
        );
        ensure!(
            view.shape.as_slice() == [view.data.len()],
            "packed physical initializer shape {:?} must match its {}-byte span",
            view.shape,
            view.data.len()
        );
    }
    let mut factor = Vec::new();
    factor.try_reserve_exact(elements).context(
        "allocate already-admitted F32 GGUF factor; free host memory or reduce rank/features",
    )?;
    if let Some(storage) = scalar {
        factor.extend(
            view.data
                .chunks_exact(storage.width())
                .map(|bytes| storage.decode(bytes)),
        );
    } else {
        // The factor cache lease is held before parsing/conversion. Initialize
        // the exact destination directly; never allocate an uncharged decoded copy.
        factor.resize(elements, 0.0);
        onnx_runtime_quantization::dequantize_gguf_rows(
            packed.expect("packed encoding selected by the exhaustive storage classification"),
            view.data,
            shape[0],
            shape[1],
            &mut factor,
        )?;
    }
    ensure!(
        factor.iter().all(|value| value.is_finite()),
        "GGUF factor contains nonfinite saved values; export finite ordinary LoRA factors"
    );
    Ok(factor)
}

/// Recheck embedded metadata and factors without allocating another container
/// vector on a cache hit. The fixed hashing scratch is governed before use.
pub(super) fn verify_identity(
    root: &Path,
    weight: &AdapterWeightArtifact,
    expected: ContainerIdentity,
    authority: &dyn MemoryGovernor,
) -> anyhow::Result<()> {
    let root = root
        .canonicalize()
        .context("resolve GGUF package root for cached source identity")?;
    let path = root
        .join(&weight.location)
        .canonicalize()
        .with_context(|| format!("resolve cached GGUF source {:?}", weight.location))?;
    ensure!(
        path.starts_with(&root),
        "cached GGUF source {} resolves outside package {}; repair the source path",
        path.display(),
        root.display()
    );
    let file = std::fs::File::open(&path)
        .with_context(|| format!("open cached GGUF source {}", path.display()))?;
    let metadata=file.metadata().with_context(||format!("inspect cached GGUF source {}; restore a readable regular container or reload the package",path.display()))?;
    ensure!(
        metadata.is_file() && metadata.len() == expected.bytes,
        "GGUF adapter source {} changed after loading; restore its immutable container or reload the package with a new adapter version",
        path.display()
    );
    let _lease = authority
        .reserve(
            onnx_runtime_memory_api::Tier::Host,
            8192,
            Holder::CpuDerivedWeights.role(),
            Holder::CpuDerivedWeights.id(),
        )
        .with_context(|| {
            format!(
                "reserve bounded cached GGUF digest scratch for {}",
                path.display()
            )
        })?;
    let mut file = file.take(
        expected
            .bytes
            .checked_add(1)
            .context("GGUF source identity length overflow")?,
    );
    let mut scratch = [0u8; 8192];
    let mut digest = Sha256::new();
    let mut total = 0u64;
    loop {
        let count = file
            .read(&mut scratch)
            .with_context(|| format!("hash cached GGUF source {}", path.display()))?;
        if count == 0 {
            break;
        }
        total = total
            .checked_add(count as u64)
            .context("GGUF digest byte count overflow")?;
        digest.update(&scratch[..count]);
    }
    let actual: [u8; 32] = digest.finalize().into();
    ensure!(
        total == expected.bytes && actual == expected.digest,
        "GGUF adapter source {} changed after loading; restore its immutable container or reload the package with a new adapter version before selecting it",
        path.display()
    );
    Ok(())
}
