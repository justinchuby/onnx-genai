//! Bind saved PEFT facts to authorized model targets and retained cache owners.
use super::{Holder, JsonTarget, MemoryGovernor, MemoryLease, ScalarFactorStorage};
use anyhow::{Context, ensure};
use nxrt_metadata::{AdapterArtifact, AdapterWeightArtifact};
use nxrt_model_io::{DecodedPair, peft_lora};
use std::{collections::HashMap, io::Read, path::Path};

#[cfg(any(test, feature = "native-backend"))]
pub(super) mod inventory;

fn reserve(authority: &dyn MemoryGovernor, bytes: u64) -> anyhow::Result<MemoryLease> {
    Ok(authority.reserve(
        nxrt_memory_api::Tier::Host,
        bytes,
        Holder::CpuDerivedWeights.role(),
        Holder::CpuDerivedWeights.id(),
    )?)
}

/// Retain the parsing grant until the owned configuration bytes are released.
pub(super) struct OwnedPeftConfiguration {
    bytes: Vec<u8>,
    _lease: MemoryLease,
}

impl OwnedPeftConfiguration {
    pub(super) fn digest(&self) -> [u8; 32] {
        super::content_digest(&self.bytes)
    }

    fn parse(
        &self,
        weight: &AdapterWeightArtifact,
        artifact: &AdapterArtifact,
    ) -> anyhow::Result<peft_lora::Config> {
        peft_lora::Config::parse(&self.bytes).with_context(|| {
            format!(
                "parse HF PEFT config {:?} for adapter {}@{}",
                weight.config_location, artifact.identity, artifact.version
            )
        })
    }
}

pub(super) fn configuration(
    root: &Path,
    weight: &AdapterWeightArtifact,
    authority: &dyn MemoryGovernor,
) -> anyhow::Result<OwnedPeftConfiguration> {
    let location = weight
        .config_location
        .as_ref()
        .context("HF PEFT weights require config_location naming adapter_config.json")?;
    let root = root.canonicalize().context("resolve PEFT package root")?;
    let path = root
        .join(location)
        .canonicalize()
        .with_context(|| format!("resolve PEFT config {location:?}"))?;
    ensure!(
        path.starts_with(&root),
        "PEFT config {} resolves outside package root {}",
        path.display(),
        root.display()
    );
    let file = std::fs::File::open(&path)
        .with_context(|| format!("open PEFT config {}", path.display()))?;
    let metadata = file
        .metadata()
        .context("inspect PEFT config before bounded read")?;
    ensure!(
        metadata.is_file(),
        "PEFT config {} must be a regular file",
        path.display()
    );
    let length = metadata.len();
    let lease = reserve(
        authority,
        length
            .checked_mul(16)
            .context("PEFT config parsing byte budget overflow")?,
    )
    .context("reserve PEFT config parsing memory")?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(
            usize::try_from(length)?
                .checked_add(1)
                .context("PEFT config length overflow")?,
        )
        .context("allocate bounded PEFT config input")?;
    file.take(
        length
            .checked_add(1)
            .context("PEFT config read length overflow")?,
    )
    .read_to_end(&mut bytes)
    .context("read PEFT config")?;
    ensure!(
        bytes.len() as u64 == length,
        "PEFT config {} changed size while loading; replace artifacts atomically",
        path.display()
    );
    Ok(OwnedPeftConfiguration {
        bytes,
        _lease: lease,
    })
}

pub(super) struct NormalizedPeft {
    pub(super) targets: HashMap<String, JsonTarget>,
    pub(super) config_digest: [u8; 32],
    #[cfg(feature = "native-backend")]
    pub(super) header_digest: [u8; 32],
}

pub(super) fn load(
    root: &Path,
    weight: &AdapterWeightArtifact,
    artifact: &AdapterArtifact,
    bindings: super::binding_view::AdapterBindings<'_>,
    geometry: &super::GeometryIndex<'_>,
    bytes: &[u8],
    authority: &dyn MemoryGovernor,
) -> anyhow::Result<NormalizedPeft> {
    peft_lora::validate_scaling(&weight.scale_encoding)?;
    let storage = ScalarFactorStorage::declared(artifact)?;
    let configuration = configuration(root, weight, authority)?;
    let config = configuration.parse(weight, artifact)?;
    let options = config.options(|bytes| reserve(authority, bytes))?;
    let mut source = peft_lora::Source::from_bytes(bytes, storage)?;
    let mut targets = HashMap::new();
    for binding in bindings.iter() {
        let prefix = binding.weight_key;
        let (rank, alpha) = options.resolve_binding(prefix)?;
        ensure!(
            binding.rank.unwrap_or(artifact.rank) == rank
                && binding.alpha.unwrap_or(artifact.alpha) == alpha,
            "PEFT module {prefix:?} r={rank}/lora_alpha={alpha} disagrees with authoritative artifact/binding rank and alpha; update the manifest instead of guessing scales"
        );
        let target = geometry
            .get(binding.target)
            .context("PEFT binding references an undeclared target")?;
        let width = target
            .output_slice
            .as_ref()
            .map_or(target.output_features, |slice| slice.width);
        let DecodedPair { a, b } = source
            .decode_pair(prefix, [rank, target.input_features], [width, rank])
            .with_context(|| {
                format!(
                    "load PEFT pair {prefix:?} for adapter {}@{} from {:?}",
                    artifact.identity, artifact.version, weight.location
                )
            })?;
        targets.insert(prefix.to_owned(), JsonTarget { a, b });
    }
    #[cfg(feature = "native-backend")]
    let header_digest = super::content_digest(source.header_prefix());
    source.finish()?;
    Ok(NormalizedPeft {
        targets,
        config_digest: configuration.digest(),
        #[cfg(feature = "native-backend")]
        header_digest,
    })
}
