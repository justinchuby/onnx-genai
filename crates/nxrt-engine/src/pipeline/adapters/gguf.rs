//! Bind normalized GGUF LoRA factors to model geometry and cache ownership.
#[cfg(feature = "native-backend")]
pub(super) mod inventory;

use super::{Holder, JsonTarget, MemoryGovernor};
use anyhow::{Context, ensure};
use nxrt_metadata::{AdapterArtifact, AdapterScaleEncoding, AdapterWeightArtifact};
use nxrt_model_io::{DecodedPair, ScalarFactorStorage, gguf_lora};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::{collections::HashMap, io::Read, path::Path};

#[derive(Clone, Copy, Serialize)]
pub(super) struct ContainerIdentity {
    pub digest: [u8; 32],
    pub bytes: u64,
}

#[cfg(feature = "native-backend")]
pub(super) fn inspect_header<T>(
    file: std::fs::File,
    authority: &dyn MemoryGovernor,
    inspect: impl FnOnce(gguf_lora::Header<'_>) -> anyhow::Result<T>,
) -> anyhow::Result<T> {
    gguf_lora::inspect_header(
        file,
        |bytes| {
            authority.reserve(
                nxrt_memory_api::Tier::Host,
                bytes,
                Holder::CpuDerivedWeights.role(),
                Holder::CpuDerivedWeights.id(),
            )
        },
        inspect,
    )
}

pub(super) struct NormalizedGguf {
    pub(super) targets: HashMap<String, JsonTarget>,
    #[cfg(feature = "native-backend")]
    pub(super) header_digest: [u8; 32],
}

pub(super) fn load(
    artifact: &AdapterArtifact,
    bindings: super::binding_view::AdapterBindings<'_>,
    geometry: &super::GeometryIndex<'_>,
    weight: &AdapterWeightArtifact,
    bytes: &[u8],
) -> anyhow::Result<NormalizedGguf> {
    let storage = ScalarFactorStorage::declared(artifact)?;
    let mut source = gguf_lora::Source::from_bytes(bytes, &weight.scale_encoding, storage)
        .with_context(|| {
            format!(
                "parse GGUF LoRA {}@{} source {:?}",
                artifact.identity, artifact.version, weight.location
            )
        })?;
    let alpha = source.alpha();
    let mut targets = HashMap::new();
    for binding in bindings.iter() {
        let rank = binding.rank.unwrap_or(artifact.rank);
        ensure!(
            weight.scale_encoding == AdapterScaleEncoding::Baked
                || Some(binding.alpha.unwrap_or(artifact.alpha)) == alpha,
            "GGUF saved alpha={alpha:?} disagrees with {}@{} binding {:?} alpha={}; correct the authoritative manifest instead of changing the numeric scale",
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
        let DecodedPair { a, b } = source
            .decode_pair(
                binding.weight_key,
                [rank, target.input_features],
                [width, rank],
                binding.factor_storage,
            )
            .with_context(|| {
                format!(
                    "load GGUF adapter {}@{} pair {:?} from {:?}",
                    artifact.identity, artifact.version, binding.weight_key, weight.location
                )
            })?;
        targets.insert(binding.weight_key.to_owned(), JsonTarget { a, b });
    }
    #[cfg(feature = "native-backend")]
    let header_digest = super::content_digest(source.header_prefix());
    source.finish()?;
    Ok(NormalizedGguf {
        targets,
        #[cfg(feature = "native-backend")]
        header_digest,
    })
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
            nxrt_memory_api::Tier::Host,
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
