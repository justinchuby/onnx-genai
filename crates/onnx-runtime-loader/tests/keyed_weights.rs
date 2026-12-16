use onnx_runtime_loader::proto::onnx;
use onnx_runtime_loader::{KeyedWeightFile, load_model_bytes_with_keyed_weights};
use prost::Message;
use std::path::{Path, PathBuf};

fn initializer(
    name: &str,
    data_type: i32,
    dims: &[i64],
    fields: &[(&str, &str)],
) -> onnx::TensorProto {
    onnx::TensorProto {
        name: name.into(),
        data_type,
        dims: dims.to_vec(),
        data_location: onnx::tensor_proto::DataLocation::External as i32,
        external_data: fields
            .iter()
            .map(|(key, value)| onnx::StringStringEntryProto {
                key: (*key).into(),
                value: (*value).into(),
            })
            .collect(),
        ..Default::default()
    }
}

fn model(initializer: Vec<onnx::TensorProto>) -> Vec<u8> {
    onnx::ModelProto {
        ir_version: 8,
        opset_import: vec![onnx::OperatorSetIdProto {
            domain: String::new(),
            version: 21,
        }],
        graph: Some(onnx::GraphProto {
            name: "weights".into(),
            initializer,
            ..Default::default()
        }),
        ..Default::default()
    }
    .encode_to_vec()
}

fn directory(test: &str) -> PathBuf {
    let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join(test);
    std::fs::create_dir_all(&path).unwrap();
    path
}

fn mapped_bytes<'a>(
    store: &'a onnx_runtime_loader::WeightStore,
    weight: &'a onnx_runtime_ir::WeightRef,
) -> &'a [u8] {
    let (id, offset, len) = store
        .external_mmap_provenance(weight)
        .expect("must be mmap-backed");
    let file = store.mmap_full_bytes(id).unwrap();
    let bytes = store.bytes(weight).unwrap();
    assert!(std::ptr::eq(bytes, &file[offset..offset + len]));
    bytes
}

fn safetensors(dir: &Path, file: &str, header: &str, payload: &[u8]) -> KeyedWeightFile {
    let mut json = header.as_bytes().to_vec();
    json.resize(json.len().next_multiple_of(8), b' ');
    let mut bytes = (json.len() as u64).to_le_bytes().to_vec();
    bytes.extend(json);
    bytes.extend(payload);
    let path = dir.join(file);
    std::fs::write(&path, bytes).unwrap();
    KeyedWeightFile::safetensors(path)
}

fn gguf(dir: &Path, file: &str, packed_row: u64) -> (PathBuf, Vec<u8>) {
    gguf_fixture(dir, file, packed_row, 2)
}

fn gguf_fixture(dir: &Path, file: &str, packed_row: u64, rows: u64) -> (PathBuf, Vec<u8>) {
    fn string(out: &mut Vec<u8>, value: &str) {
        out.extend((value.len() as u64).to_le_bytes());
        out.extend(value.as_bytes());
    }
    let mut bytes = b"GGUF".to_vec();
    bytes.extend(3u32.to_le_bytes());
    bytes.extend(2u64.to_le_bytes());
    bytes.extend(1u64.to_le_bytes());
    string(&mut bytes, "general.quantization_version");
    bytes.extend(4u32.to_le_bytes());
    bytes.extend(2u32.to_le_bytes());
    let dense_offset = if rows == 0 { 0 } else { 64 };
    for (name, dims, kind, offset) in [
        ("packed", [packed_row, rows], 2u32, 0u64), // two 18-byte Q4_0 blocks when nonempty
        ("matrix", [3, 2], 0, dense_offset), // F32; 28 bytes of alignment padding when nonempty
    ] {
        string(&mut bytes, name);
        bytes.extend(2u32.to_le_bytes());
        for dim in dims {
            bytes.extend(dim.to_le_bytes());
        }
        bytes.extend(kind.to_le_bytes());
        bytes.extend(offset.to_le_bytes());
    }
    let base = bytes.len().next_multiple_of(32);
    bytes.resize(base, 0);
    if rows != 0 {
        bytes.extend(0u8..36);
        bytes.resize(base + 64, 0);
    }
    bytes.extend((1..=6).flat_map(|x| (x as f32).to_le_bytes()));
    let path = dir.join(file);
    std::fs::write(&path, &bytes).unwrap();
    (path, bytes)
}

#[test]
fn binds_empty_packed_gguf_sharing_an_offset_with_dense_data() {
    let dir = directory("keyed_gguf_empty");
    let (path, _) = gguf_fixture(&dir, "empty.gguf", 32, 0);
    let (graph, store) = load_model_bytes_with_keyed_weights(
        &model(vec![
            initializer("packed", 2, &[0], &[]),
            initializer("matrix", 1, &[2, 3], &[]),
        ]),
        &dir,
        &[KeyedWeightFile::gguf(path)],
        &Default::default(),
    )
    .unwrap();
    let mut lengths = graph
        .initializers()
        .values()
        .map(|w| mapped_bytes(&store, w).len())
        .collect::<Vec<_>>();
    lengths.sort_unstable();
    assert_eq!(lengths, [0, 24]);
}

#[test]
fn binds_packed_and_dense_gguf_with_exact_geometry() {
    let dir = directory("keyed_gguf");
    let (path, _) = gguf(&dir, "weights.gguf", 32);
    let files = [KeyedWeightFile::gguf(path).rename("matrix", "renamed")];
    let (graph, store) = load_model_bytes_with_keyed_weights(
        &model(vec![
            initializer("packed", 2, &[36], &[]),
            initializer("renamed", 1, &[2, 3], &[("location", ""), ("offset", "")]),
        ]),
        &dir,
        &files,
        &Default::default(),
    )
    .unwrap();
    let mut weights = graph
        .initializers()
        .values()
        .map(|w| mapped_bytes(&store, w))
        .collect::<Vec<_>>();
    weights.sort_by_key(|data| data.len());
    assert_eq!(
        weights[0],
        (1..=6)
            .flat_map(|x| (x as f32).to_le_bytes())
            .collect::<Vec<_>>()
    );
    assert_eq!(weights[1], (0u8..36).collect::<Vec<_>>());
    for (dtype, dims, message) in [
        (2, &[64][..], "Uint8 [64]"),
        (3, &[36][..], "Int8 [36]"),
        (2, &[2, 18][..], "Uint8 [2, 18]"),
    ] {
        let error = load_model_bytes_with_keyed_weights(
            &model(vec![initializer("packed", dtype, dims, &[])]),
            &dir,
            &files,
            &Default::default(),
        )
        .unwrap_err()
        .to_string();
        assert!(
            error.contains("gguf:q4_0") && error.contains(message),
            "{error}"
        );
    }
}

#[test]
fn rejects_malformed_gguf_geometry_and_endianness() {
    let dir = directory("keyed_gguf_malformed");
    let (bad_row, _) = gguf(&dir, "bad_row.gguf", 16);
    let (truncated, mut bytes) = gguf(&dir, "truncated.gguf", 32);
    bytes.pop();
    std::fs::write(&truncated, &bytes).unwrap();
    let big_endian = dir.join("big-endian.gguf");
    bytes[4..8].copy_from_slice(&3u32.to_be_bytes());
    std::fs::write(&big_endian, &bytes).unwrap();
    let bytes = model(vec![initializer("packed", 2, &[36], &[])]);
    for (path, detail) in [
        (bad_row, "block size 32"),
        (truncated, "extends beyond"),
        (big_endian, "big-endian"),
    ] {
        let error = load_model_bytes_with_keyed_weights(
            &bytes,
            &dir,
            &[KeyedWeightFile::gguf(path)],
            &Default::default(),
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains(detail), "{error}");
    }
}

#[test]
fn binds_safetensors_and_ordinary_data_with_explicit_precedence() {
    let dir = directory("keyed_safetensors");
    let same = safetensors(
        &dir,
        "implicit.safetensors",
        r#"{"weight":{"dtype":"U8","shape":[2],"data_offsets":[0,2]}}"#,
        &[9, 8],
    );
    let renamed = safetensors(
        &dir,
        "explicit.safetensors",
        r#"{"other":{"dtype":"U8","shape":[2],"data_offsets":[0,2]}}"#,
        &[1, 2],
    )
    .rename("other", "weight");
    std::fs::write(dir.join("ordinary.bin"), [0, 3]).unwrap();
    let (graph, store) = load_model_bytes_with_keyed_weights(
        &model(vec![
            initializer("weight", 2, &[2], &[("location", ""), ("offset", "")]),
            initializer(
                "ordinary",
                2,
                &[1],
                &[("location", "ordinary.bin"), ("offset", "1")],
            ),
        ]),
        &dir,
        &[same, renamed],
        &Default::default(),
    )
    .unwrap();
    let mut payloads = graph
        .initializers()
        .values()
        .map(|w| mapped_bytes(&store, w))
        .collect::<Vec<_>>();
    payloads.sort_by_key(|data| data.len());
    assert_eq!(payloads, [&[3][..], &[1, 2]]);
}

#[test]
fn binds_safetensors_float4_in_onnx_nibble_order() {
    let dir = directory("keyed_safetensors_f4");
    // safetensors.torch.save({"packed": torch.tensor([0x21, 0xf9],
    // dtype=torch.uint8).view(torch.float4_e2m1fn_x2)}) with safetensors 0.8.0.
    // ONNX encodes [0.5, 1.0, -0.5, -6.0] in these same two bytes.
    let path = dir.join("torch_float4.safetensors");
    std::fs::write(&path, b"@\0\0\0\0\0\0\0{\"packed\":{\"dtype\":\"F4\",\"shape\":[4],\"data_offsets\":[0,2]}}      \x21\xf9").unwrap();
    let file = KeyedWeightFile::safetensors(path);
    let (graph, store) = load_model_bytes_with_keyed_weights(
        &model(vec![initializer("packed", 23, &[4], &[])]),
        &dir,
        &[file],
        &Default::default(),
    )
    .unwrap();
    assert_eq!(
        mapped_bytes(&store, graph.initializers().values().next().unwrap()),
        [0x21, 0xf9]
    );

    let odd = safetensors(
        &dir,
        "odd.safetensors",
        r#"{"packed":{"dtype":"F4","shape":[3],"data_offsets":[0,2]}}"#,
        &[0x21, 0x09],
    );
    let error = load_model_bytes_with_keyed_weights(
        &model(vec![initializer("packed", 23, &[3], &[])]),
        &dir,
        &[odd],
        &Default::default(),
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("does not fill whole bytes"), "{error}");
}

#[test]
fn maps_both_float6_formats_and_rejects_partial_or_wrong_sized_tensors() {
    let dir = directory("keyed_safetensors_f6");
    for (kind, dtype, bytes) in [
        ("F6_E2M3", 27, [0x24, 0xc2, 0x40]),
        ("F6_E3M2", 28, [0x28, 0xe3, 0x40]),
    ] {
        let header =
            format!(r#"{{"packed":{{"dtype":"{kind}","shape":[4],"data_offsets":[0,3]}}}}"#);
        let file = safetensors(&dir, &format!("{kind}.safetensors"), &header, &bytes);
        let (graph, store) = load_model_bytes_with_keyed_weights(
            &model(vec![initializer("packed", dtype, &[4], &[])]),
            &dir,
            &[file],
            &Default::default(),
        )
        .unwrap();
        assert_eq!(
            mapped_bytes(&store, graph.initializers().values().next().unwrap()),
            bytes
        );
        for (numel, size, diagnostic) in [(3, 3, "does not fill whole bytes"), (4, 2, "requires 3")]
        {
            let header = format!(
                r#"{{"packed":{{"dtype":"{kind}","shape":[{numel}],"data_offsets":[0,{size}]}}}}"#
            );
            let file = safetensors(
                &dir,
                &format!("{kind}-{numel}-{size}.safetensors"),
                &header,
                &bytes[..size],
            );
            let error = load_model_bytes_with_keyed_weights(
                &model(vec![initializer("packed", dtype, &[numel], &[])]),
                &dir,
                &[file],
                &Default::default(),
            )
            .unwrap_err()
            .to_string();
            assert!(
                error.contains(kind) && error.contains(diagnostic),
                "{error}"
            );
        }
    }
}

#[test]
fn diagnoses_mapping_and_metadata_errors() {
    let dir = directory("keyed_mapping_errors");
    let header = r#"{"weight":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#;
    let a = safetensors(&dir, "a.safetensors", header, &[2]);
    let b = safetensors(&dir, "b.safetensors", header, &[3]);
    let duplicate = safetensors(
        &dir,
        "duplicate.safetensors",
        r#"{"weight":{"dtype":"U8","shape":[1],"data_offsets":[0,1]},"weight":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#,
        &[2],
    );
    let bad_range = safetensors(
        &dir,
        "bad_range.safetensors",
        r#"{"weight":{"dtype":"U8","shape":[1],"data_offsets":[1,2]}}"#,
        &[0, 1],
    );
    for (files, name, fields, detail) in [
        (
            vec![a.clone(), b.clone()],
            "weight",
            vec![],
            "matches more than one",
        ),
        (vec![a.clone()], "missing", vec![], "has no keyed weight"),
        (
            vec![a.clone().rename("unknown", "weight")],
            "weight",
            vec![],
            "absent or repeated",
        ),
        (
            vec![
                a.clone().rename("weight", "name"),
                b.clone().rename("weight", "name"),
            ],
            "name",
            vec![],
            "mapped more than once",
        ),
        (
            vec![a.clone(), b.rename("weight", "typo")],
            "weight",
            vec![],
            "is not an external initializer",
        ),
        (
            vec![a.clone()],
            "weight",
            vec![("offset", "bogus")],
            "unsupported external_data offset",
        ),
        (
            vec![a.clone()],
            "weight",
            vec![("length", "2")],
            "differs from container length",
        ),
        (
            vec![a],
            "weight",
            vec![("location", ""), ("location", "")],
            "repeats",
        ),
        (vec![duplicate], "weight", vec![], "repeated tensor name"),
        (
            vec![bad_range],
            "weight",
            vec![],
            "invalid SafeTensors byte range",
        ),
        (vec![], "weight", vec![], "missing 'location'"),
    ] {
        let error = load_model_bytes_with_keyed_weights(
            &model(vec![initializer(name, 2, &[1], &fields)]),
            &dir,
            &files,
            &Default::default(),
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains(detail), "{error}");
    }
}

fn attach_nested_subgraph(
    graph: &mut onnx_runtime_ir::Graph,
    attribute: &str,
    body: onnx_runtime_ir::Graph,
) -> onnx_runtime_ir::NodeId {
    let owner = onnx_runtime_ir::NodeId(0);
    if !graph.nodes().contains(owner) {
        graph.insert_node(onnx_runtime_ir::Node::new(owner, "If", vec![], vec![]));
    }
    graph.set_subgraph(owner, attribute, body);
    owner
}

fn typed_keyed_graph(
    name: &str,
    dtype: onnx_runtime_ir::DataType,
    dims: &[usize],
) -> onnx_runtime_ir::Graph {
    let mut graph = onnx_runtime_ir::Graph::new();
    graph.set_opset_import("", 21);
    let id = graph.create_named_value(
        name,
        dtype,
        onnx_runtime_ir::static_shape(dims.iter().copied()),
    );
    graph.set_initializer(
        id,
        onnx_runtime_ir::WeightRef::Unresolved {
            dtype,
            dims: dims.to_vec(),
        },
    );
    graph
}

#[derive(Debug, Default)]
struct TypedGraphMappingPolicy {
    maps: std::sync::atomic::AtomicUsize,
}
impl onnx_runtime_memory_api::source_mapping::ExternalMappingAdmission for TypedGraphMappingPolicy {
    fn reserve(
        &self,
        _path: &Path,
        _bytes: u64,
    ) -> Result<
        Box<dyn onnx_runtime_memory_api::source_mapping::ExternalMappingLease>,
        Box<dyn std::error::Error + Send + Sync>,
    > {
        self.maps.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Ok(Box::new(()))
    }
}

#[test]
fn typed_graph_keyed_gguf_uses_original_admitted_map_and_nested_weight_windows() {
    use onnx_runtime_ir::{DataType, WeightRef};
    use onnx_runtime_loader::{OpenedWeightSource, bind_graph_keyed_weights};
    let dir = directory("typed_keyed_original_map");
    let (_path, _) = gguf(&dir, "weights.gguf", 32);
    let policy = std::sync::Arc::new(TypedGraphMappingPolicy::default());
    let opened =
        OpenedWeightSource::open_confined(&dir, "weights.gguf", "typed GGUF test").unwrap();
    let source = opened.admit_and_map(policy.clone(), || Ok(())).unwrap();
    let mut graph = typed_keyed_graph("matrix", DataType::Float32, &[2, 3]);
    let packed = graph.create_named_value(
        "packed",
        DataType::Uint8,
        onnx_runtime_ir::static_shape([36]),
    );
    graph.set_initializer(
        packed,
        WeightRef::Unresolved {
            dtype: DataType::Uint8,
            dims: vec![36],
        },
    );
    attach_nested_subgraph(
        &mut graph,
        "nested",
        typed_keyed_graph("matrix", DataType::Float32, &[2, 3]),
    );
    let file = KeyedWeightFile::gguf_source(source.clone());
    let (graph, store) =
        bind_graph_keyed_weights(graph, &[file], Some(policy.clone()), &Default::default())
            .unwrap();
    assert_eq!(
        policy.maps.load(std::sync::atomic::Ordering::SeqCst),
        1,
        "binding must retain the original map, not reopen or re-admit it"
    );
    for weight in graph.initializers().values().chain(
        graph.subgraphs()[&(onnx_runtime_ir::NodeId(0), "nested".into())]
            .initializers()
            .values(),
    ) {
        assert_eq!(
            store.external_mmap_provenance(weight).unwrap().0,
            source.mapping().identity()
        );
        assert!(store.retained_bytes(weight).is_some());
    }
    assert_eq!(
        store.weights.len(),
        2,
        "nested ValueIds must not overwrite root initializer inventory"
    );
    let matrix = store.named_initializer("matrix").unwrap();
    assert_eq!(
        store.bytes(matrix.weight()).unwrap(),
        (1..=6)
            .flat_map(|n| (n as f32).to_le_bytes())
            .collect::<Vec<_>>()
    );
    drop(source);
    assert_eq!(
        store.bytes(matrix.weight()).unwrap().len(),
        24,
        "store keeps original backing after source handle drops"
    );
}

#[test]
fn typed_graph_keyed_weights_refuse_wrong_shape_dtype_missing_and_duplicate_then_retry() {
    use onnx_runtime_ir::DataType;
    use onnx_runtime_loader::bind_graph_keyed_weights;
    let dir = directory("typed_keyed_refusal_retry");
    let (path, _) = gguf(&dir, "weights.gguf", 32);
    for graph in [
        typed_keyed_graph("matrix", DataType::Float32, &[3, 2]),
        typed_keyed_graph("matrix", DataType::Uint8, &[24]),
        typed_keyed_graph("absent", DataType::Float32, &[2, 3]),
    ] {
        assert!(
            bind_graph_keyed_weights(
                graph,
                &[KeyedWeightFile::gguf(&path)],
                None,
                &Default::default()
            )
            .is_err()
        );
    }
    let graph = typed_keyed_graph("matrix", DataType::Float32, &[2, 3]);
    let error = bind_graph_keyed_weights(
        graph.clone(),
        &[KeyedWeightFile::gguf(&path), KeyedWeightFile::gguf(&path)],
        None,
        &Default::default(),
    )
    .unwrap_err();
    assert!(error.to_string().contains("more than one"), "{error}");
    let (graph, store) = bind_graph_keyed_weights(
        graph,
        &[KeyedWeightFile::gguf(&path)],
        None,
        &Default::default(),
    )
    .unwrap();
    assert_eq!(
        store
            .bytes(graph.initializers().values().next().unwrap())
            .unwrap()
            .len(),
        24
    );
}

#[test]
fn typed_graph_keyed_weights_refuse_unused_rename_invalid_range_and_nested_conflict() {
    use onnx_runtime_ir::{DataType, WeightRef};
    use onnx_runtime_loader::bind_graph_keyed_weights;
    let dir = directory("typed_keyed_inventory_refusal");
    let (path, _) = gguf(&dir, "weights.gguf", 32);
    let empty = onnx_runtime_ir::Graph::new();
    let error = bind_graph_keyed_weights(
        empty,
        &[KeyedWeightFile::gguf(&path).rename("matrix", "unused")],
        None,
        &Default::default(),
    )
    .unwrap_err();
    assert!(error.to_string().contains("unused"), "{error}");
    let mut graph = typed_keyed_graph("matrix", DataType::Float32, &[2, 3]);
    let id = *graph.initializers().keys().next().unwrap();
    graph.set_initializer(
        id,
        WeightRef::External {
            path: path.clone(),
            offset: usize::MAX,
            length: 24,
            dtype: DataType::Float32,
            dims: vec![2, 3],
        },
    );
    let error = bind_graph_keyed_weights(
        graph,
        &[KeyedWeightFile::gguf(&path)],
        None,
        &Default::default(),
    )
    .unwrap_err();
    assert!(error.to_string().contains("external window"), "{error}");
    let mut graph = typed_keyed_graph("matrix", DataType::Float32, &[2, 3]);
    attach_nested_subgraph(
        &mut graph,
        "nested",
        typed_keyed_graph("matrix", DataType::Float32, &[3, 2]),
    );
    let error = bind_graph_keyed_weights(
        graph,
        &[KeyedWeightFile::gguf(&path)],
        None,
        &Default::default(),
    )
    .unwrap_err();
    assert!(error.to_string().contains("lexical graph"), "{error}");
}

#[test]
fn typed_graph_keyed_weights_preserve_coarse_depth_and_inline_limits_and_explicit_rename_errors() {
    use onnx_runtime_ir::{DataType, TensorData, WeightRef};
    use onnx_runtime_loader::{OnnxLoadLimits, bind_graph_keyed_weights};
    let dir = directory("typed_keyed_coarse_limits");
    let (path, _) = gguf(&dir, "weights.gguf", 32);
    let graph = typed_keyed_graph("matrix", DataType::Float32, &[2, 3]);
    let error = bind_graph_keyed_weights(
        graph.clone(),
        &[
            KeyedWeightFile::gguf(&path).rename("matrix", "matrix"),
            KeyedWeightFile::gguf(&path).rename("matrix", "matrix"),
        ],
        None,
        &Default::default(),
    )
    .unwrap_err();
    assert!(
        error.to_string().contains("mapped more than once"),
        "{error}"
    );
    let mut inline = graph.clone();
    let id = inline.create_named_value(
        "small",
        DataType::Float32,
        onnx_runtime_ir::static_shape([1]),
    );
    inline.set_initializer(
        id,
        WeightRef::Inline(
            TensorData::from_raw(DataType::Float32, vec![1], 1f32.to_le_bytes().to_vec()).into(),
        ),
    );
    let limits = OnnxLoadLimits {
        inline_tensor_bytes: std::num::NonZeroUsize::new(3).unwrap(),
        ..Default::default()
    };
    assert!(matches!(
        bind_graph_keyed_weights(
            inline.clone(),
            &[KeyedWeightFile::gguf(&path)],
            None,
            &limits
        ),
        Err(onnx_runtime_loader::LoaderError::LoadLimit {
            limit: "inline_tensor_bytes",
            ..
        })
    ));
    let (_, store) = bind_graph_keyed_weights(
        inline,
        &[KeyedWeightFile::gguf(&path)],
        None,
        &Default::default(),
    )
    .unwrap();
    assert_eq!(
        store.named_initializer("small").unwrap().weight().dims(),
        [1]
    );
    let mut nested = graph.clone();
    let mut middle = graph.clone();
    attach_nested_subgraph(&mut middle, "inner", graph);
    attach_nested_subgraph(&mut nested, "middle", middle);
    let limits = OnnxLoadLimits {
        nesting_depth: std::num::NonZeroUsize::new(1).unwrap(),
        ..Default::default()
    };
    assert!(matches!(
        bind_graph_keyed_weights(nested, &[KeyedWeightFile::gguf(&path)], None, &limits),
        Err(onnx_runtime_loader::LoaderError::LoadLimit {
            limit: "nesting_depth",
            ..
        })
    ));
}

#[test]
fn typed_graph_keyed_weights_refuse_foreign_mapping_policy_and_retry_original_source() {
    use onnx_runtime_ir::DataType;
    use onnx_runtime_loader::{OpenedWeightSource, bind_graph_keyed_weights};
    let dir = directory("typed_keyed_foreign_authority");
    let (path, _) = gguf(&dir, "weights.gguf", 32);
    let policy = std::sync::Arc::new(TypedGraphMappingPolicy::default());
    let foreign = std::sync::Arc::new(TypedGraphMappingPolicy::default());
    let opened =
        OpenedWeightSource::open_confined(&dir, "weights.gguf", "typed mapping retry").unwrap();
    let source = opened.admit_and_map(policy.clone(), || Ok(())).unwrap();
    let error = bind_graph_keyed_weights(
        typed_keyed_graph("matrix", DataType::Float32, &[2, 3]),
        &[KeyedWeightFile::gguf_source(source.clone())],
        Some(foreign.clone()),
        &Default::default(),
    )
    .unwrap_err();
    assert!(
        error.to_string().contains("another mapping admission"),
        "{error}"
    );
    assert_eq!(foreign.maps.load(std::sync::atomic::Ordering::SeqCst), 0);
    let (graph, store) = bind_graph_keyed_weights(
        typed_keyed_graph("matrix", DataType::Float32, &[2, 3]),
        &[KeyedWeightFile::gguf_source(source.clone())],
        Some(policy.clone()),
        &Default::default(),
    )
    .unwrap();
    assert_eq!(policy.maps.load(std::sync::atomic::Ordering::SeqCst), 1);
    assert_eq!(
        store
            .external_mmap_provenance(graph.initializers().values().next().unwrap())
            .unwrap()
            .0,
        source.mapping().identity()
    );
    assert!(path.exists());
}
