//! Content identity fixed at package load for opt-in portable state files.
//! Selective prost messages skip inline payloads without copying them; binary
//! models are mapped while hashing, including every declared external region.
use anyhow::Context;
use onnx_genai_metadata::InferenceMetadata;
use onnx_genai_model_io::Tokenizer;
use prost::Message;
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::path::PathBuf;

pub(crate) fn decoder_identity(
    directory: &onnx_genai_model_io::ModelDirectory,
    metadata: &InferenceMetadata,
    tokenizer: &Tokenizer,
    precision: onnx_runtime_session::DecodePrecision,
    graph: &onnx_runtime_ir::Graph,
    keyed: &crate::keyed_weights::GraphWeightFiles,
    limits: &onnx_runtime_loader::OnnxLoadLimits,
) -> anyhow::Result<[u8; 32]> {
    let mut hash = Sha256::new();
    hash_model_artifacts(
        &mut hash,
        &directory.model_path,
        &directory.root,
        graph,
        keyed,
        limits,
    )?;
    // The sealed product identity above already binds the complete canonical
    // generated metadata document. Its typed schema deliberately need not be
    // serializable. Only ordinary packages read metadata/config artifacts here;
    // derived decoder facts and tokenizer/precision remain independently bound.
    if keyed.prepared_identity().is_none() {
        // Canonical object ordering prevents HashMap-backed tokenizer vocabulary
        // iteration from creating different identities on a server restart.
        for path in [
            directory.metadata_path.as_ref(),
            directory.genai_config_path.as_ref(),
        ]
        .into_iter()
        .flatten()
        {
            let source = std::fs::read_to_string(path).with_context(|| {
                format!("read Native state metadata identity '{}'", path.display())
            })?;
            part(
                &mut hash,
                onnx_genai_metadata::semantic_identity_of_str(&source)?.as_bytes(),
            );
        }
    }
    canonical(&mut hash, &serde_json::to_value(metadata.decoder_io())?)?;
    canonical(
        &mut hash,
        &serde_json::from_str::<serde_json::Value>(
            &tokenizer.inner().to_string(false).map_err(|e| {
                anyhow::anyhow!("serialize tokenizer for Native state identity: {e}")
            })?,
        )?,
    )?;
    canonical(
        &mut hash,
        &serde_json::to_value(tokenizer.legacy_eos_token_ids())?,
    )?;
    part(&mut hash, format!("{precision:?}").as_bytes());
    Ok(hash.finalize().into())
}

/// Hash the actual graph artifacts without requiring decoder or tokenizer
/// metadata. Workflow components use the same artifact semantics as decoders;
/// callers fix this identity while loading immutable package files.
pub(crate) fn hash_model_artifacts(
    hash: &mut Sha256,
    model_path: &Path,
    package_root: &Path,
    graph: &onnx_runtime_ir::Graph,
    keyed: &crate::keyed_weights::GraphWeightFiles,
    limits: &onnx_runtime_loader::OnnxLoadLimits,
) -> anyhow::Result<()> {
    // A sealed prepared product already binds its admitted source digest and
    // compiler/graph/metadata identity. Resolve it before any ONNX admission,
    // file open, mmap or external-region scan; the original source can be GGUF
    // (or another converter input), not a second ONNX artifact to re-hash.
    if let Some((product, source, length)) = keyed.prepared_identity() {
        part(hash, b"nxrt.native-state.prepared-product.v2");
        part(hash, &source);
        part(hash, &product);
        part(hash, &length.to_le_bytes());
        return Ok(());
    }
    let file = std::fs::File::open(model_path).with_context(|| {
        format!(
            "open Native state identity model '{}'",
            model_path.display()
        )
    })?;
    let converted;
    let mapped;
    let bytes = if onnx_runtime_loader::is_textproto_path(model_path) {
        converted = onnx_runtime_loader::read_model_binary(model_path, limits)?;
        converted.as_slice()
    } else {
        let requested = usize::try_from(file.metadata()?.len()).unwrap_or(usize::MAX);
        if requested > limits.binary_bytes.get() {
            return Err(onnx_runtime_loader::LoaderError::LoadLimit {
                limit: "binary_bytes",
                requested,
                maximum: limits.binary_bytes.get(),
            }
            .into());
        }
        // SAFETY: As for runtime weight mappings, package artifacts are immutable
        // during loading. This read-only mapping is retained throughout hashing
        // and selective scanning; no pointer or borrowed payload escapes.
        mapped = unsafe { memmap2::MmapOptions::new().map(&file) }.with_context(|| {
            format!("map Native state identity model '{}'", model_path.display())
        })?;
        &mapped[..]
    };
    onnx_runtime_loader::proto::admit_model(bytes, limits)
        .context("admit ONNX before Native state identity projection")?;
    let model = ScanModel::decode(bytes)
        .context("scan Native state identity external-weight declarations")?;
    part(hash, b"nxrt.native-state.model.v1");
    part(hash, bytes);
    let mut regions = BTreeSet::new();
    if let Some(graph) = model.graph {
        graph.collect(&mut regions, keyed.for_graph(model_path)?.is_some())?;
    }
    for function in model.functions {
        for node in function.nodes {
            node.collect(&mut regions)?;
        }
        for attr in function.attributes {
            attr.collect(&mut regions)?;
        }
    }
    let base = model_path
        .parent()
        .context("Native model path has no parent")?;
    hash_contexts(hash, graph, base)?;
    let mut buffer = [0_u8; 64 * 1024];
    for (location, offset, length) in regions {
        let path = external_weight_path(base, package_root, &location)?;
        let mut file = std::fs::File::open(&path)
            .with_context(|| format!("open Native state identity weight '{}'", path.display()))?;
        let available = file.metadata()?.len().checked_sub(offset)
            .with_context(|| format!("external weight '{}' offset {offset} exceeds its file length; restore the original model package", path.display()))?;
        let length = length.unwrap_or(available);
        anyhow::ensure!(
            length <= available,
            "external weight '{}' region {offset}+{length} exceeds its file length; restore the original model package",
            path.display()
        );
        part(hash, location.as_bytes());
        hash.update(offset.to_le_bytes());
        hash.update(length.to_le_bytes());
        file.seek(SeekFrom::Start(offset))?;
        let mut remaining = length;
        while remaining > 0 {
            let count = usize::try_from(remaining.min(buffer.len() as u64))?;
            file.read_exact(&mut buffer[..count])
                .with_context(|| format!("hash external weight '{}' at offset {}; restore a complete immutable model package", path.display(), offset + length - remaining))?;
            hash.update(&buffer[..count]);
            remaining -= count as u64;
        }
    }
    // A keyed initializer's bytes live in its declared container rather than
    // an ONNX location/offset region. Bind state files to complete immutable
    // containers, including their directory/index metadata and encoding.
    let sources = keyed.sources();
    if !sources.is_empty() {
        let root = package_root
            .canonicalize()
            .context("resolve Native keyed-weight identity package root")?;
        let sources = sources
            .into_iter()
            .map(|path| {
                let label = path.strip_prefix(&root).with_context(|| {
                    format!(
                        "keyed-weight identity source '{}' escapes its admitted package",
                        path.display()
                    )
                })?;
                let label = label
                    .components()
                    .map(|part| {
                        part.as_os_str()
                            .to_str()
                            .map(str::to_owned)
                            .context("keyed-weight identity path must be UTF-8")
                    })
                    .collect::<anyhow::Result<Vec<_>>>()?
                    .join("/");
                Ok((label, path))
            })
            .collect::<anyhow::Result<std::collections::BTreeMap<_, _>>>()?;
        part(hash, b"nxrt.native-state.keyed-containers.v1");
        hash.update((sources.len() as u64).to_le_bytes());
        for (label, path) in sources {
            part(hash, b"nxrt.native-state.keyed-container.v1");
            part(hash, label.as_bytes());
            let mut file = std::fs::File::open(path).with_context(|| {
                format!(
                    "open Native keyed-weight identity source '{}'",
                    path.display()
                )
            })?;
            let length = file.metadata()?.len();
            hash.update(length.to_le_bytes());
            let mut remaining = length;
            while remaining > 0 {
                let count = usize::try_from(remaining.min(buffer.len() as u64))?;
                file.read_exact(&mut buffer[..count]).with_context(|| format!("hash keyed-weight identity source '{}' at byte {}; restore its complete immutable container", path.display(), length - remaining))?;
                hash.update(&buffer[..count]);
                remaining -= count as u64;
            }
        }
    }
    Ok(())
}

/// ONNX external locations are model-relative, while the admitted trust boundary
/// is the package root. Nested components may share a sibling weight directory.
fn external_weight_path(
    base: &Path,
    package_root: &Path,
    location: &str,
) -> anyhow::Result<PathBuf> {
    anyhow::ensure!(
        !Path::new(location).is_absolute(),
        "Native state identity external location {location:?} must be relative to its model; use a weight path inside the admitted package"
    );
    let root = package_root.canonicalize().with_context(|| {
        format!(
            "resolve Native state identity package root '{}'",
            package_root.display()
        )
    })?;
    let path = base.join(location).canonicalize().with_context(|| {
        format!("resolve Native state identity external location {location:?} from '{}'; restore its complete immutable model package", base.display())
    })?;
    anyhow::ensure!(
        path.starts_with(&root),
        "Native state identity external location {location:?} resolves to '{}' outside admitted package '{}'; place the weight file inside the package",
        path.display(),
        root.display()
    );
    Ok(path)
}

fn hash_contexts(
    hash: &mut Sha256,
    graph: &onnx_runtime_ir::Graph,
    base: &Path,
) -> anyhow::Result<()> {
    // The loader owns external compiled-artifact semantics too. Hash typed
    // primary external payloads, not just the path bytes in their ONNX node.
    for context in onnx_runtime_loader::ep_context_nodes(graph)
        .filter(|c| c.main_context && c.embed_mode == onnx_runtime_loader::EmbedMode::ExternalFile)
    {
        let blob = onnx_runtime_loader::resolve_ep_context(base, &context)
            .context("resolve compiled artifact for Native state identity")?;
        part(hash, blob.bytes());
    }
    let mut children = graph.subgraphs.iter().collect::<Vec<_>>();
    children.sort_by_key(|(key, _)| *key);
    for (_, child) in children {
        hash_contexts(hash, child, base)?;
    }
    Ok(())
}

pub(crate) fn part(hash: &mut Sha256, bytes: &[u8]) {
    hash.update((bytes.len() as u64).to_le_bytes());
    hash.update(bytes);
}
pub(crate) fn canonical(hash: &mut Sha256, value: &serde_json::Value) -> anyhow::Result<()> {
    match value {
        serde_json::Value::Object(map) => {
            part(hash, b"object");
            hash.update((map.len() as u64).to_le_bytes());
            let mut keys = map.keys().collect::<Vec<_>>();
            keys.sort();
            for key in keys {
                part(hash, key.as_bytes());
                canonical(hash, &map[key])?;
            }
        }
        serde_json::Value::Array(items) => {
            part(hash, b"array");
            hash.update((items.len() as u64).to_le_bytes());
            for item in items {
                canonical(hash, item)?;
            }
        }
        other => part(hash, &serde_json::to_vec(other)?),
    }
    Ok(())
}

type Regions = BTreeSet<(String, u64, Option<u64>)>;
#[derive(Clone, PartialEq, Message)]
struct ScanModel {
    #[prost(message, optional, tag = "7")]
    graph: Option<ScanGraph>,
    #[prost(message, repeated, tag = "25")]
    functions: Vec<ScanFunction>,
}
#[derive(Clone, PartialEq, Message)]
struct ScanGraph {
    #[prost(message, repeated, tag = "1")]
    nodes: Vec<ScanNode>,
    #[prost(message, repeated, tag = "5")]
    tensors: Vec<ScanTensor>,
    #[prost(message, repeated, tag = "15")]
    sparse: Vec<ScanSparse>,
}
#[derive(Clone, PartialEq, Message)]
struct ScanFunction {
    #[prost(message, repeated, tag = "7")]
    nodes: Vec<ScanNode>,
    #[prost(message, repeated, tag = "11")]
    attributes: Vec<ScanAttribute>,
}
#[derive(Clone, PartialEq, Message)]
struct ScanNode {
    #[prost(message, repeated, tag = "5")]
    attributes: Vec<ScanAttribute>,
}
#[derive(Clone, PartialEq, Message)]
struct ScanAttribute {
    #[prost(message, optional, tag = "5")]
    tensor: Option<ScanTensor>,
    #[prost(message, optional, boxed, tag = "6")]
    graph: Option<Box<ScanGraph>>,
    #[prost(message, repeated, tag = "10")]
    tensors: Vec<ScanTensor>,
    #[prost(message, repeated, tag = "11")]
    graphs: Vec<ScanGraph>,
    #[prost(message, optional, tag = "22")]
    sparse: Option<ScanSparse>,
    #[prost(message, repeated, tag = "23")]
    sparses: Vec<ScanSparse>,
}
#[derive(Clone, PartialEq, Message)]
struct ScanSparse {
    #[prost(message, optional, tag = "1")]
    values: Option<ScanTensor>,
    #[prost(message, optional, tag = "2")]
    indices: Option<ScanTensor>,
}
#[derive(Clone, PartialEq, Message)]
struct ScanTensor {
    #[prost(int64, repeated, tag = "1")]
    dims: Vec<i64>,
    #[prost(int32, tag = "2")]
    dtype: i32,
    #[prost(message, repeated, tag = "13")]
    external: Vec<ScanEntry>,
    #[prost(int32, tag = "14")]
    location: i32,
}
#[derive(Clone, PartialEq, Message)]
struct ScanEntry {
    #[prost(string, tag = "1")]
    key: String,
    #[prost(string, tag = "2")]
    value: String,
}
impl ScanGraph {
    fn collect(self, regions: &mut Regions, keyed_initializers: bool) -> anyhow::Result<()> {
        for node in self.nodes {
            node.collect(regions)?;
        }
        for tensor in self.tensors {
            tensor.collect(regions, keyed_initializers)?;
        }
        for sparse in self.sparse {
            sparse.collect(regions)?;
        }
        Ok(())
    }
}
impl ScanNode {
    fn collect(self, regions: &mut Regions) -> anyhow::Result<()> {
        for attr in self.attributes {
            attr.collect(regions)?;
        }
        Ok(())
    }
}
impl ScanAttribute {
    fn collect(self, regions: &mut Regions) -> anyhow::Result<()> {
        if let Some(t) = self.tensor {
            t.collect(regions, false)?;
        }
        if let Some(g) = self.graph {
            g.collect(regions, false)?;
        }
        for t in self.tensors {
            t.collect(regions, false)?;
        }
        for g in self.graphs {
            g.collect(regions, false)?;
        }
        if let Some(s) = self.sparse {
            s.collect(regions)?;
        }
        for s in self.sparses {
            s.collect(regions)?;
        }
        Ok(())
    }
}
impl ScanSparse {
    fn collect(self, regions: &mut Regions) -> anyhow::Result<()> {
        if let Some(t) = self.values {
            t.collect(regions, false)?;
        }
        if let Some(t) = self.indices {
            t.collect(regions, false)?;
        }
        Ok(())
    }
}
impl ScanTensor {
    fn collect(self, regions: &mut Regions, keyed: bool) -> anyhow::Result<()> {
        if self.location != 1 {
            return Ok(());
        }
        let mut fields = std::collections::BTreeMap::new();
        for item in self.external {
            anyhow::ensure!(
                fields.insert(item.key.clone(), item.value).is_none(),
                "duplicate external weight descriptor {:?}; repair the model package before enabling Native state files",
                item.key
            );
        }
        if keyed && fields.get("location").is_none_or(String::is_empty) {
            // The loaded Native graph already proved these bindings through
            // the keyed loader. Container identity is hashed separately above.
            return Ok(());
        }
        let location = fields
            .get("location")
            .context("external weight is missing location; restore the original model package")?
            .clone();
        let parse = |key: &str| -> anyhow::Result<Option<u64>> {
            fields
                .get(key)
                .map(|v| {
                    v.parse::<u64>().with_context(|| {
                        format!("invalid external weight {key}={v:?}; use an unsigned byte count")
                    })
                })
                .transpose()
        };
        let inferred = || -> anyhow::Result<u64> {
            let kind = onnx_runtime_ir::DataType::from_onnx(self.dtype)
                .context("external weight has an invalid dtype; restore its original model")?;
            let shape = self
                .dims
                .iter()
                .map(|dim| {
                    usize::try_from(*dim)
                        .context("external weight has a negative or overflowing dimension")
                })
                .collect::<anyhow::Result<Vec<_>>>()?;
            u64::try_from(onnx_runtime_ir::checked_expected_bytes(kind, &shape)
                .context("external weight has unsupported or overflowing storage geometry; declare an explicit byte length")?).map_err(Into::into)
        };
        let length = match parse("length")? {
            Some(n) => n,
            None => inferred()?,
        };
        regions.insert((location, parse("offset")?.unwrap_or(0), Some(length)));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use onnx_runtime_loader::proto::onnx::{self, StringStringEntryProto};

    fn external(location: &str, offset: u64, length: Option<u64>) -> onnx::TensorProto {
        let mut external_data = vec![
            StringStringEntryProto {
                key: "location".into(),
                value: location.into(),
            },
            StringStringEntryProto {
                key: "offset".into(),
                value: offset.to_string(),
            },
        ];
        if let Some(n) = length {
            external_data.push(StringStringEntryProto {
                key: "length".into(),
                value: n.to_string(),
            });
        }
        onnx::TensorProto {
            name: location.into(),
            data_location: 1,
            data_type: 2,
            dims: vec![2],
            external_data,
            ..Default::default()
        }
    }
    fn scan(model: &onnx::ModelProto) -> anyhow::Result<Regions> {
        let scanned = ScanModel::decode(model.encode_to_vec().as_slice())?;
        let mut result = Regions::new();
        if let Some(g) = scanned.graph {
            g.collect(&mut result, false)?;
        }
        for f in scanned.functions {
            for node in f.nodes {
                node.collect(&mut result)?;
            }
            for attr in f.attributes {
                attr.collect(&mut result)?;
            }
        }
        Ok(result)
    }
    #[test]
    fn external_weight_identity_paths_are_confined_to_the_package() -> anyhow::Result<()> {
        let fixture = tempfile::tempdir()?;
        let package = fixture.path().join("package");
        let components = package.join("components");
        std::fs::create_dir_all(&components)?;
        let weights = package.join("weights.bin");
        std::fs::write(&weights, [1, 2, 3])?;
        assert_eq!(
            external_weight_path(&components, &package, "../weights.bin")?,
            weights.canonicalize()?
        );
        let outside = fixture.path().join("outside.bin");
        std::fs::write(&outside, [4])?;
        let absolute = external_weight_path(
            &components,
            &package,
            outside.to_str().context("test path UTF-8")?,
        )
        .unwrap_err();
        assert!(absolute.to_string().contains("must be relative"));
        let error = external_weight_path(&components, &package, "../../outside.bin").unwrap_err();
        assert!(error.to_string().contains("outside admitted package"));
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(&outside, components.join("escaped.bin"))?;
            let error = external_weight_path(&components, &package, "escaped.bin").unwrap_err();
            assert!(error.to_string().contains("outside admitted package"));
            std::os::unix::fs::symlink(&weights, components.join("shared.bin"))?;
            assert_eq!(
                external_weight_path(&components, &package, "shared.bin")?,
                weights.canonicalize()?
            );
        }
        Ok(())
    }

    #[test]
    fn state_identity_scan_covers_dense_sparse_attributes_nested_graphs_and_functions()
    -> anyhow::Result<()> {
        let attr = onnx::AttributeProto {
            t: Some(external("attr", 0, Some(2))),
            tensors: vec![external("attrs", 1, None)],
            g: Some(onnx::GraphProto {
                initializer: vec![external("body", 2, None)],
                ..Default::default()
            }),
            graphs: vec![onnx::GraphProto {
                initializer: vec![external("bodies", 3, None)],
                ..Default::default()
            }],
            sparse_tensor: Some(onnx::SparseTensorProto {
                values: Some(external("attr-sparse-value", 4, None)),
                indices: Some(external("attr-sparse-index", 5, None)),
                ..Default::default()
            }),
            sparse_tensors: vec![onnx::SparseTensorProto {
                values: Some(external("attrs-sparse", 6, None)),
                ..Default::default()
            }],
            ..Default::default()
        };
        let model = onnx::ModelProto {
            graph: Some(onnx::GraphProto {
                initializer: vec![external("dense", 7, None)],
                sparse_initializer: vec![onnx::SparseTensorProto {
                    values: Some(external("sparse", 8, None)),
                    ..Default::default()
                }],
                node: vec![onnx::NodeProto {
                    attribute: vec![attr],
                    ..Default::default()
                }],
                ..Default::default()
            }),
            functions: vec![onnx::FunctionProto {
                node: vec![onnx::NodeProto {
                    attribute: vec![onnx::AttributeProto {
                        t: Some(external("function-node", 9, None)),
                        ..Default::default()
                    }],
                    ..Default::default()
                }],
                attribute_proto: vec![onnx::AttributeProto {
                    t: Some(external("function-default", 10, None)),
                    ..Default::default()
                }],
                ..Default::default()
            }],
            ..Default::default()
        };
        let found = scan(&model)?;
        assert_eq!(found.len(), 11);
        for (name, offset) in [
            ("attr", 0),
            ("attrs", 1),
            ("body", 2),
            ("bodies", 3),
            ("attr-sparse-value", 4),
            ("attr-sparse-index", 5),
            ("attrs-sparse", 6),
            ("dense", 7),
            ("sparse", 8),
            ("function-node", 9),
            ("function-default", 10),
        ] {
            assert!(
                found.contains(&(name.into(), offset, Some(2))),
                "missing {name}"
            );
        }
        Ok(())
    }

    #[test]
    fn state_identity_hashes_external_region_content_and_ignores_padding() -> anyhow::Result<()> {
        let fixture =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-native-engine");
        let root = tempfile::tempdir()?;
        let model_path = root.path().join("model.onnx");
        let model = onnx::ModelProto {
            graph: Some(onnx::GraphProto {
                initializer: vec![external("weights", 1, None)],
                ..Default::default()
            }),
            ..Default::default()
        };
        std::fs::write(&model_path, model.encode_to_vec())?;
        let weights = root.path().join("weights");
        std::fs::write(&weights, [0, 1, 2, 3])?;
        let directory = onnx_genai_model_io::ModelDirectory {
            root: root.path().into(),
            model_path,
            tokenizer_asset: onnx_genai_model_io::TokenizerAsset::json_file(
                fixture.join("tokenizer.json"),
            ),
            metadata_path: Some(fixture.join("inference_metadata.yaml")),
            genai_config_path: None,
        };
        let metadata =
            onnx_genai_metadata::load_metadata(directory.metadata_path.as_ref().unwrap())?;
        let tokenizer = directory.tokenizer_asset.load()?;
        let graph = onnx_runtime_ir::Graph::new();
        let hash = || {
            decoder_identity(
                &directory,
                &metadata,
                &tokenizer,
                onnx_runtime_session::DecodePrecision::Model,
                &graph,
                &crate::keyed_weights::GraphWeightFiles::default(),
                &onnx_runtime_loader::OnnxLoadLimits::default(),
            )
        };
        let original = hash()?;
        std::fs::write(&weights, [9, 1, 2, 8])?;
        assert_eq!(
            hash()?,
            original,
            "unreferenced prefix/trailer is not model weight state"
        );
        std::fs::write(&weights, [9, 1, 7, 8])?;
        assert_ne!(
            hash()?,
            original,
            "referenced bytes must be part of identity"
        );
        Ok(())
    }

    #[test]
    fn state_identity_canonicalizes_objects_and_hashes_external_compiled_payloads()
    -> anyhow::Result<()> {
        let mut a = Sha256::new();
        let mut b = Sha256::new();
        canonical(
            &mut a,
            &serde_json::from_str(r#"{"a":1,"b":{"x":2,"y":3}}"#)?,
        )?;
        canonical(
            &mut b,
            &serde_json::from_str(r#"{"b":{"y":3,"x":2},"a":1}"#)?,
        )?;
        assert_eq!(a.finalize(), b.finalize());
        let root = tempfile::tempdir()?;
        let file = root.path().join("compiled.bin");
        std::fs::write(&file, b"compiled-weights-a")?;
        let mut graph = onnx_runtime_ir::Graph::new();
        let mut node =
            onnx_runtime_ir::Node::new(onnx_runtime_ir::NodeId(0), "EPContext", vec![], vec![]);
        node.domain = "com.microsoft".into();
        node.attributes
            .insert("embed_mode".into(), onnx_runtime_ir::Attribute::Int(0));
        node.attributes.insert(
            "ep_cache_context".into(),
            onnx_runtime_ir::Attribute::String(b"compiled.bin".to_vec()),
        );
        graph.insert_node(node);
        let hash = || -> anyhow::Result<_> {
            let mut h = Sha256::new();
            hash_contexts(&mut h, &graph, root.path())?;
            Ok(h.finalize())
        };
        let original = hash()?;
        std::fs::write(&file, b"compiled-weights-b")?;
        assert_ne!(hash()?, original);
        Ok(())
    }
}

#[cfg(test)]
mod prepared_identity_tests {
    use super::*;
    use crate::keyed_weights::GraphWeightFiles;
    use onnx_genai_model_io::ModelDirectory;
    use onnx_genai_model_io::TokenizerAsset;
    use onnx_runtime_session::DecodePrecision;

    fn prepared(product: u8, source: u8, length: u64) -> GraphWeightFiles {
        // Unit hash witness only, not an admitted source or executable product.
        GraphWeightFiles::with_prepared_identity_for_test([product; 32], [source; 32], length)
    }
    fn fixtures() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm")
    }
    fn missing_directory(root: &Path) -> ModelDirectory {
        ModelDirectory {
            root: root.to_path_buf(),
            model_path: root.join("never-created-model"),
            tokenizer_asset: TokenizerAsset::json_file(fixtures().join("tokenizer.json")),
            metadata_path: Some(root.join("never-created-metadata.json")),
            genai_config_path: Some(root.join("never-created-genai-config.json")),
        }
    }
    #[test]
    fn prepared_artifact_identity_needs_no_onnx_file_and_frames_source_product_and_length()
    -> anyhow::Result<()> {
        let root = tempfile::tempdir()?;
        let graph = onnx_runtime_ir::Graph::new();
        let limits = onnx_runtime_loader::OnnxLoadLimits {
            binary_bytes: std::num::NonZeroUsize::new(1).unwrap(),
            ..Default::default()
        };
        let identity = |product, source, length| -> anyhow::Result<[u8; 32]> {
            let mut hash = Sha256::new();
            hash_model_artifacts(
                &mut hash,
                &root.path().join("absent.gguf"),
                &root.path().join("absent-package-root"),
                &graph,
                &prepared(product, source, length),
                &limits,
            )?;
            Ok(hash.finalize().into())
        };
        let original = identity(1, 2, 64)?;
        assert_eq!(original, identity(1, 2, 64)?);
        assert_ne!(
            original,
            identity(3, 2, 64)?,
            "compiler/product changes affect identity"
        );
        assert_ne!(
            original,
            identity(1, 3, 64)?,
            "actual source digest affects identity"
        );
        assert_ne!(
            original,
            identity(1, 2, 65)?,
            "framed source length affects identity"
        );
        assert_eq!(std::fs::read_dir(root.path())?.count(), 0);
        // Ordinary ONNX identities still require their actual immutable file.
        let mut hash = Sha256::new();
        let error = hash_model_artifacts(
            &mut hash,
            &root.path().join("absent.onnx"),
            root.path(),
            &graph,
            &GraphWeightFiles::default(),
            &limits,
        )
        .unwrap_err();
        assert!(format!("{error:#}").contains("open Native state identity model"));
        Ok(())
    }
    fn document_keyed(document: &serde_json::Value) -> GraphWeightFiles {
        // Unit witness for the product producer's canonical-document contract.
        // This is not a compiler, loaded source or executable product proof.
        let semantic = onnx_genai_metadata::semantic_identity(document);
        let product: [u8; 32] = Sha256::digest(semantic.as_bytes()).into();
        GraphWeightFiles::with_prepared_identity_for_test(product, [2; 32], 64)
    }
    #[test]
    fn prepared_decoder_identity_binds_product_metadata_precision_and_derived_decoder_without_files()
    -> anyhow::Result<()> {
        let root = tempfile::tempdir()?;
        let directory = missing_directory(root.path());
        let tokenizer = Tokenizer::from_file(fixtures().join("tokenizer.json"))?;
        let graph = onnx_runtime_ir::Graph::new();
        let document: serde_json::Value = serde_yaml::from_str(&std::fs::read_to_string(
            fixtures().join("inference_metadata.yaml"),
        )?)?;
        let keyed = document_keyed(&document);
        let mut metadata: InferenceMetadata = serde_json::from_value(document.clone())?;
        let identity = |metadata: &InferenceMetadata, precision, keyed: &GraphWeightFiles| {
            decoder_identity(
                &directory,
                metadata,
                &tokenizer,
                precision,
                &graph,
                keyed,
                &Default::default(),
            )
        };
        let original = identity(&metadata, DecodePrecision::Model, &keyed)?;
        assert_eq!(
            original,
            identity(&metadata, DecodePrecision::Model, &keyed)?
        );
        assert_ne!(
            original,
            identity(&metadata, DecodePrecision::Fp16, &keyed)?
        );
        let mut changed_document = document;
        changed_document["model"]["max_sequence_length"] = serde_json::json!(32);
        let changed_keyed = document_keyed(&changed_document);
        let changed: InferenceMetadata = serde_json::from_value(changed_document)?;
        assert_ne!(
            original,
            identity(&changed, DecodePrecision::Model, &changed_keyed)?,
            "canonical document changes must change the sealed product identity; typed metadata is not independently reserialized"
        );
        let mut decoder = metadata
            .decoder_io()
            .cloned()
            .context("actual fixture has a canonical decoder ABI")?;
        decoder.logits_output = Some("different_logits".into());
        metadata.set_derived_decoder_io(decoder);
        assert_ne!(
            original,
            identity(&metadata, DecodePrecision::Model, &keyed)?,
            "derived decoder facts remain independently bound"
        );
        assert!(!directory.model_path.exists());
        assert!(!directory.metadata_path.as_ref().unwrap().exists());
        assert!(!directory.genai_config_path.as_ref().unwrap().exists());
        Ok(())
    }
    #[test]
    fn prepared_decoder_identity_canonicalizes_objects_and_binds_actual_tokenizer()
    -> anyhow::Result<()> {
        let root = tempfile::tempdir()?;
        let directory = missing_directory(root.path());
        let tokenizer = Tokenizer::from_file(fixtures().join("tokenizer.json"))?;
        let graph = onnx_runtime_ir::Graph::new();
        let a_doc: serde_json::Value =
            serde_json::from_str(r#"{"model":{"max_sequence_length":16,"vocab_size":32}}"#)?;
        let b_doc: serde_json::Value =
            serde_json::from_str(r#"{"model":{"vocab_size":32,"max_sequence_length":16}}"#)?;
        let a_keyed = document_keyed(&a_doc);
        let b_keyed = document_keyed(&b_doc);
        let a: InferenceMetadata = serde_json::from_value(a_doc)?;
        let b: InferenceMetadata = serde_json::from_value(b_doc)?;
        let identity =
            |metadata: &InferenceMetadata, tokenizer: &Tokenizer, keyed: &GraphWeightFiles| {
                decoder_identity(
                    &directory,
                    metadata,
                    tokenizer,
                    DecodePrecision::Model,
                    &graph,
                    keyed,
                    &Default::default(),
                )
            };
        let original = identity(&a, &tokenizer, &a_keyed)?;
        assert_eq!(original, identity(&b, &tokenizer, &b_keyed)?);
        let mut program: serde_json::Value =
            serde_json::from_slice(&std::fs::read(fixtures().join("tokenizer.json"))?)?;
        let vocab = program["model"]["vocab"]
            .as_object_mut()
            .context("fixture declares vocabulary")?;
        let hello = vocab.remove("hello").context("fixture declares hello")?;
        vocab.insert("different_hello".into(), hello);
        let path = root.path().join("changed-tokenizer.json");
        std::fs::write(&path, serde_json::to_vec(&program)?)?;
        let changed = Tokenizer::from_file(&path)?;
        assert_ne!(original, identity(&a, &changed, &a_keyed)?);
        Ok(())
    }
}
