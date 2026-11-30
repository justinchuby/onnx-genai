//! The JSON container has flat canonical A/B vectors and an explicit rank.
//! Stream their finite element counts; do not materialize numeric payloads just
//! to discover geometry, and never infer a parameter name from model identity.
use super::{
    source_inventory::{SourceFactor, SourceFactors},
    *,
};
use serde::de::{self, MapAccess, SeqAccess, Visitor};
use std::{
    collections::BTreeMap,
    fmt,
    io::{self, Read},
};

struct Elements(usize);
impl<'de> Deserialize<'de> for Elements {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Count;
        impl<'de> Visitor<'de> for Count {
            type Value = Elements;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("a flat finite F32 factor array")
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Elements, A::Error> {
                let mut count = 0usize;
                while let Some(value) = seq.next_element::<f32>()? {
                    if !value.is_finite() {
                        return Err(de::Error::custom(
                            "JSON LoRA factor contains a nonfinite canonical F32 value; export finite factors",
                        ));
                    }
                    count = count.checked_add(1).ok_or_else(|| {
                        de::Error::custom("JSON LoRA factor element count overflow")
                    })?;
                }
                Ok(Elements(count))
            }
        }
        deserializer.deserialize_seq(Count)
    }
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Pair {
    a: Elements,
    b: Elements,
}
struct Targets(BTreeMap<String, Pair>);
impl<'de> Deserialize<'de> for Targets {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Unique;
        impl<'de> Visitor<'de> for Unique {
            type Value = Targets;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("unique exact source parameter keys and flat A/B pairs")
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Targets, A::Error> {
                let mut targets = BTreeMap::new();
                while let Some((key, value)) = map.next_entry::<String, Pair>()? {
                    if targets.insert(key.clone(), value).is_some() {
                        return Err(de::Error::custom(format!(
                            "JSON LoRA source key {key:?} appears more than once; export unique literal parameters"
                        )));
                    }
                }
                Ok(Targets(targets))
            }
        }
        deserializer.deserialize_map(Unique)
    }
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Bundle {
    targets: Targets,
}
struct HashReader<R> {
    reader: R,
    hasher: Sha256,
    bytes: u64,
}
impl<R: Read> Read for HashReader<R> {
    fn read(&mut self, output: &mut [u8]) -> io::Result<usize> {
        let n = self.reader.read(output)?;
        self.hasher.update(&output[..n]);
        self.bytes = self
            .bytes
            .checked_add(n as u64)
            .ok_or_else(|| io::Error::other("JSON LoRA input length overflow"))?;
        Ok(n)
    }
}
pub(super) struct JsonSourceInventory {
    pub(super) factors: SourceFactors,
    pub(super) digest: [u8; 32],
}
pub(super) fn inspect_source(
    root: &Path,
    weight: &AdapterWeightArtifact,
    artifact: &AdapterArtifact,
    authority: &dyn MemoryGovernor,
) -> anyhow::Result<JsonSourceInventory> {
    anyhow::ensure!(
        weight.format == AdapterWeightFormat::Json,
        "JSON discovery requires a declared json source; preserve the actual saved format"
    );
    validate_portable_source(artifact, weight)?;
    let root = root
        .canonicalize()
        .context("resolve JSON discovery package root")?;
    let path = root
        .join(&weight.location)
        .canonicalize()
        .with_context(|| format!("resolve JSON discovery source {:?}", weight.location))?;
    anyhow::ensure!(
        path.starts_with(&root),
        "JSON discovery source {} resolves outside package {}; use a package-owned adapter",
        path.display(),
        root.display()
    );
    let file = std::fs::File::open(&path)
        .with_context(|| format!("open JSON discovery source {}", path.display()))?;
    let metadata = file
        .metadata()
        .context("inspect opened JSON discovery source")?;
    anyhow::ensure!(
        metadata.is_file(),
        "JSON discovery source {} must be a regular file",
        path.display()
    );
    let length = metadata.len();
    let bound = length
        .checked_add(1)
        .context("JSON discovery read bound overflow")?;
    // This funds bounded parser/name/index state before the first byte is
    // consumed. Numeric arrays are only counted; no factor payload is retained.
    let parse_bytes = length
        .checked_mul(16)
        .and_then(|n| n.checked_add(4096))
        .context("JSON discovery parser budget overflow")?;
    let _parse_lease=authority.reserve(onnx_runtime_memory_api::Tier::Host,parse_bytes,Holder::CpuDerivedWeights.role(),Holder::CpuDerivedWeights.id()).context("admit streaming JSON LoRA source inspection before parsing; release Host owners or increase the Host budget")?;
    let buffered = std::io::BufReader::with_capacity(4096, file.take(bound));
    let mut reader = HashReader {
        reader: buffered,
        hasher: Sha256::new(),
        bytes: 0,
    };
    let mut deserializer = serde_json::Deserializer::from_reader(&mut reader);
    let bundle=Bundle::deserialize(&mut deserializer).context("parse JSON LoRA source geometry; use unique literal target keys and flat finite a/b arrays")?;
    deserializer
        .end()
        .context("JSON LoRA source has trailing content; export one complete targets object")?;
    anyhow::ensure!(
        reader.bytes == length,
        "JSON LoRA source changed length while inspecting (opened {length}, read {}); replace immutable sources atomically and retry",
        reader.bytes
    );
    let digest = reader.hasher.finalize().into();
    let bytes = bundle
        .targets
        .0
        .keys()
        .try_fold(0usize, |total, name| {
            name.len()
                .checked_mul(2)
                .and_then(|n| {
                    n.checked_add(
                        4 * std::mem::size_of::<usize>() + std::mem::size_of::<SourceFactor>(),
                    )
                })
                .and_then(|n| total.checked_add(n))
        })
        .context("JSON source descriptor byte budget overflow")?;
    let lease = authority
        .reserve(
            onnx_runtime_memory_api::Tier::Host,
            u64::try_from(bytes)?,
            Holder::CpuDerivedWeights.role(),
            Holder::CpuDerivedWeights.id(),
        )
        .context("admit JSON discovered parameter descriptors before ownership transfer")?;
    let mut entries = Vec::new();
    entries
        .try_reserve_exact(bundle.targets.0.len())
        .context("allocate admitted JSON source descriptors")?;
    anyhow::ensure!(
        artifact.rank > 0,
        "JSON adapter rank must be positive; declare the actual canonical source rank"
    );
    for (name, pair) in bundle.targets.0 {
        anyhow::ensure!(
            !name.is_empty()
                && pair.a.0 > 0
                && pair.b.0 > 0
                && pair.a.0.is_multiple_of(artifact.rank)
                && pair.b.0.is_multiple_of(artifact.rank),
            "JSON source {name:?} flat A/B lengths {}/{} do not prove positive [rank,input]/[output,rank] for declared rank {}; export complete ordinary linear factors",
            pair.a.0,
            pair.b.0,
            artifact.rank
        );
        let identity: Arc<str> = Arc::from(name);
        entries.push(SourceFactor {
            prefix: Arc::clone(&identity),
            source_parameter: identity,
            input_features: pair.a.0 / artifact.rank,
            output_features: pair.b.0 / artifact.rank,
            rank: artifact.rank,
            alpha: artifact.alpha,
            factor_storage: None,
        });
    }
    anyhow::ensure!(
        !entries.is_empty(),
        "JSON LoRA source has no target pairs; export at least one ordinary linear A/B pair"
    );
    Ok(JsonSourceInventory {
        factors: SourceFactors {
            entries,
            _lease: lease,
        },
        digest,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use onnx_runtime_memory_api::Tier;
    use onnx_runtime_memory_governor::{LeaseLedger, LedgerGovernor};

    fn artifact() -> AdapterArtifact {
        AdapterArtifact {
            index: 0,
            identity: "literal-source".into(),
            version: "1".into(),
            rank: 2,
            alpha: -3.0,
            dtype: "float32".into(),
            weights: vec![AdapterWeightArtifact {
                location: "factors.json".into(),
                loader_capability: "onnx-genai.adapters.json@1".into(),
                config_location: None,
                scale_encoding: AdapterScaleEncoding::AlphaOverRank,
                format: AdapterWeightFormat::Json,
            }],
            bindings: vec![],
            provenance: None,
        }
    }
    #[test]
    fn json_discovery_counts_flat_factors_and_preserves_literal_unicode_identity() {
        let root = tempfile::tempdir().unwrap();
        let bytes=br#"{"targets":{"literal.no-family.weight":{"a":[1,2,3,4,5,6],"b":[-1,2,3,4,5,6,7,8]}}}   "#;
        std::fs::write(root.path().join("factors.json"), bytes).unwrap();
        let artifact = artifact();
        let books = LedgerGovernor::new(LeaseLedger::new(0, 1 << 20, 0));
        let found = inspect_source(root.path(), &artifact.weights[0], &artifact, &books).unwrap();
        assert_eq!(found.digest, content_digest(bytes));
        let factor = &found.factors.entries[0];
        assert_eq!(factor.source_parameter.as_ref(), "literal.no-family.weight");
        assert_eq!(
            (
                factor.rank,
                factor.input_features,
                factor.output_features,
                factor.alpha
            ),
            (2, 3, 4, -3.0)
        );
        assert!(artifact.bindings.is_empty() && books.used(Tier::Host) > 0);
        drop(found);
        assert_eq!(books.used(Tier::Host), 0);
        let bytes = serde_json::to_vec(
            &serde_json::json!({"targets":{"模块.未知投影":{"a":[1,2],"b":[3,4]}}}),
        )
        .unwrap();
        std::fs::write(root.path().join("factors.json"), bytes).unwrap();
        let found = inspect_source(root.path(), &artifact.weights[0], &artifact, &books).unwrap();
        assert_eq!(
            found.factors.entries[0].source_parameter.as_ref(),
            "模块.未知投影"
        );
    }
    #[test]
    fn json_discovery_refuses_duplicate_unknown_nonfinite_geometry_and_quota_then_retries() {
        let root = tempfile::tempdir().unwrap();
        let artifact = artifact();
        for (bytes, expected) in [
            (
                r#"{"targets":{"x":{"a":[1,2],"b":[1,2]},"x":{"a":[1,2],"b":[1,2]}}}"#,
                "more than once",
            ),
            (
                r#"{"targets":{"x":{"a":[1,2],"b":[1,2],"dora":true}}}"#,
                "unknown field",
            ),
            (
                r#"{"targets":{"x":{"a":[1e100,2],"b":[1,2]}}}"#,
                "nonfinite",
            ),
            (
                r#"{"targets":{"x":{"a":[1,2,3],"b":[1,2]}}}"#,
                "do not prove",
            ),
            (r#"{"targets":{}}"#, "no target pairs"),
        ] {
            std::fs::write(root.path().join("factors.json"), bytes).unwrap();
            let books = LedgerGovernor::new(LeaseLedger::new(0, 1 << 20, 0));
            let error = match inspect_source(root.path(), &artifact.weights[0], &artifact, &books) {
                Err(error) => format!("{error:#}"),
                Ok(_) => panic!("invalid JSON source accepted"),
            };
            assert!(error.contains(expected), "{error}");
            assert_eq!(books.used(Tier::Host), 0);
        }
        let bytes = r#"{"targets":{"x":{"a":[1,2],"b":[1,2]}}}"#;
        std::fs::write(root.path().join("factors.json"), bytes).unwrap();
        let books = LedgerGovernor::new(LeaseLedger::new(0, 0, 0));
        assert!(inspect_source(root.path(), &artifact.weights[0], &artifact, &books).is_err());
        assert_eq!(books.used(Tier::Host), 0);
        let books = LedgerGovernor::new(LeaseLedger::new(0, 1 << 20, 0));
        assert!(inspect_source(root.path(), &artifact.weights[0], &artifact, &books).is_ok());
        assert_eq!(books.used(Tier::Host), 0);
    }
    #[test]
    fn json_discovery_requires_an_implemented_dtype_before_source_io_and_can_retry_f32() {
        let root = tempfile::tempdir().unwrap();
        let mut artifact = artifact();
        let books = LedgerGovernor::new(LeaseLedger::new(0, 1 << 20, 0));
        for dtype in ["float16", "bfloat16"] {
            artifact.dtype = dtype.into();
            let error = match inspect_source(root.path(), &artifact.weights[0], &artifact, &books) {
                Err(error) => format!("{error:#}"),
                Ok(_) => panic!("unsupported JSON dtype advertised"),
            };
            assert!(
                error.contains("requires float32") && error.contains(dtype),
                "{error}"
            );
            assert_eq!(books.used(Tier::Host), 0);
            let error = select_portable_adapter_source(&artifact)
                .unwrap_err()
                .to_string();
            assert!(error.contains("requires float32"), "{error}");
        }
        artifact.dtype = "float32".into();
        std::fs::write(
            root.path().join("factors.json"),
            r#"{"targets":{"x":{"a":[1,2],"b":[1,2]}}}"#,
        )
        .unwrap();
        assert!(inspect_source(root.path(), &artifact.weights[0], &artifact, &books).is_ok());
        assert_eq!(books.used(Tier::Host), 0);
    }
}
