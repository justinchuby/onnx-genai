use super::*;
use crate::{KeyedWeightFile, weights::WeightStore};
use nxrt_memory_api::source_mapping::ExternalMappingLease;
use std::sync::atomic::{AtomicUsize, Ordering};
mod wire {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../nxrt-mobius/tests/support/build_gguf_lora.rs"
    ));
}
#[derive(Debug)]
struct Grant {
    active: Arc<AtomicUsize>,
    bytes: usize,
}
impl Drop for Grant {
    fn drop(&mut self) {
        self.active.fetch_sub(self.bytes, Ordering::SeqCst);
    }
}
#[derive(Debug)]
struct Policy {
    active: Arc<AtomicUsize>,
    calls: AtomicUsize,
    limit: usize,
}
impl ExternalMappingAdmission for Policy {
    fn reserve(
        &self,
        _: &Path,
        bytes: u64,
    ) -> Result<Box<dyn ExternalMappingLease>, SourceCheckError> {
        let bytes = usize::try_from(bytes)?;
        self.active
            .try_update(Ordering::SeqCst, Ordering::SeqCst, |n| {
                n.checked_add(bytes).filter(|n| *n <= self.limit)
            })
            .map_err(|_| std::io::Error::other("opened mapping quota denied"))?;
        self.calls.fetch_add(1, Ordering::SeqCst);
        Ok(Box::new(Grant {
            active: Arc::clone(&self.active),
            bytes,
        }))
    }
}
struct Directory(PathBuf);
impl Directory {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let p = std::env::temp_dir().join(format!(
            "nxrt-opened-source-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::SeqCst)
        ));
        std::fs::create_dir(&p).unwrap();
        Self(p)
    }
}
impl Drop for Directory {
    fn drop(&mut self) {
        std::fs::remove_dir_all(&self.0).unwrap();
    }
}
fn policy(limit: usize) -> Arc<Policy> {
    Arc::new(Policy {
        active: Arc::new(AtomicUsize::new(0)),
        calls: AtomicUsize::new(0),
        limit,
    })
}
#[test]
fn opened_gguf_keyed_binding_uses_original_mapping_after_path_replacement_and_last_alias() {
    let directory = Directory::new();
    let path = directory.0.join("source.gguf");
    let original = wire::container(
        &[],
        &[(
            "w".into(),
            0,
            vec![2],
            [1f32, 2.].into_iter().flat_map(f32::to_le_bytes).collect(),
        )],
    );
    std::fs::write(&path, &original).unwrap();
    let opened =
        OpenedWeightSource::open_confined(&directory.0, "source.gguf", "source.gguf").unwrap();
    // The original descriptor must survive removal of its pathname before map.
    std::fs::rename(&path, directory.0.join("old.gguf")).unwrap();
    std::fs::write(&path, b"not the opened GGUF").unwrap();
    let accounting = policy(original.len());
    let admission: Arc<dyn ExternalMappingAdmission> = accounting.clone();
    let admitted = opened
        .admit_and_map(Arc::clone(&admission), || Ok(()))
        .unwrap();
    assert_eq!(
        admitted.digest(),
        <[u8; 32]>::from(Sha256::digest(&original))
    );
    assert_eq!(admitted.gguf_index().unwrap().tensors.len(), 1);
    let mut header_checks = 0;
    assert_eq!(
        admitted
            .gguf_index_with_limits(original.len(), || {
                header_checks += 1;
                Ok(())
            })
            .unwrap()
            .tensors
            .len(),
        1
    );
    assert!(header_checks > 3);
    let limit_error = admitted.gguf_index_with_limits(1, || Ok(())).unwrap_err();
    assert!(matches!(
        limit_error,
        LoaderError::OpenedSourceValidation { .. }
    ));
    assert!(limit_error.to_string().contains("max_header_bytes=1"));
    let mut header_checks = 0;
    let cancel_error = admitted
        .gguf_index_with_limits(original.len(), || {
            header_checks += 1;
            if header_checks == 3 {
                Err(Box::new(Cancelled) as SourceCheckError)
            } else {
                Ok(())
            }
        })
        .unwrap_err();
    assert!(
        matches!(cancel_error,LoaderError::OpenedSourceControl {ref source,..} if source.downcast_ref::<Cancelled>().is_some())
    );
    assert_eq!(
        accounting.active.load(Ordering::SeqCst),
        original.len(),
        "borrowed header failure retains only its caller-owned original map"
    );

    let identity = admitted.mapping().identity();
    let mut same = WeightStore::with_mapping_admission(Arc::clone(&admission));
    same.map_admitted_source(&admitted).unwrap();
    same.map_admitted_source(&admitted).unwrap();
    assert_eq!(
        same.checked_mapped_external_bytes().unwrap(),
        original.len() as u64
    );
    assert_eq!(
        same.retained_external_mappings().next().unwrap().identity(),
        identity
    );
    assert_eq!(accounting.calls.load(Ordering::SeqCst), 1);
    let foreign = policy(original.len());
    let mut denied = WeightStore::with_mapping_admission(foreign.clone());
    assert!(
        denied
            .map_admitted_source(&admitted)
            .unwrap_err()
            .to_string()
            .contains("another mapping admission")
    );
    assert_eq!(foreign.calls.load(Ordering::SeqCst), 0);
    let graph=crate::proto::textproto_to_binary("ir_version:10 opset_import{version:23} graph{name:\"opened\" initializer{name:\"w\" data_type:1 dims:2 data_location:EXTERNAL external_data{key:\"length\" value:\"8\"}} output{name:\"w\" type{tensor_type{elem_type:1 shape{dim{dim_value:2}}}}}} ", &Default::default()).unwrap();
    let files = vec![KeyedWeightFile::gguf_source(admitted.clone())];
    let (graph, store) = crate::load_model_bytes_with_keyed_weights(
        &graph,
        &directory.0,
        &files,
        &Default::default(),
    )
    .unwrap();
    let named = store.named_initializer("w").unwrap();
    assert_eq!(
        named.bytes().unwrap(),
        [1f32.to_le_bytes(), 2f32.to_le_bytes()].concat()
    );
    assert_eq!(
        store
            .retained_external_mappings()
            .next()
            .unwrap()
            .identity(),
        identity
    );
    drop(graph);
    drop(store);
    drop(same);
    drop(files);
    drop(admitted);
    drop(opened);
    assert_eq!(
        accounting.active.load(Ordering::SeqCst),
        original.len(),
        "only final initializer alias retains original full-file grant"
    );
    assert_eq!(named.bytes().unwrap().len(), 8);
    drop(named);
    assert_eq!(accounting.active.load(Ordering::SeqCst), 0);
}
#[derive(Debug)]
struct Cancelled;
impl std::fmt::Display for Cancelled {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "load ticket cancelled")
    }
}
impl std::error::Error for Cancelled {}
#[test]
fn opened_source_hash_checks_each_block_and_cancellation_returns_original_capacity() {
    let directory = Directory::new();
    let bytes = vec![7; 200000];
    std::fs::write(directory.0.join("source"), &bytes).unwrap();
    let opened = OpenedWeightSource::open_confined(&directory.0, "source", "source.gguf").unwrap();
    let accounting = policy(bytes.len());
    let mut checkpoints = 0;
    let error = opened
        .admit_and_map(accounting.clone(), || {
            checkpoints += 1;
            if checkpoints == 3 {
                assert_eq!(accounting.active.load(Ordering::SeqCst), bytes.len());
                Err(Box::new(Cancelled) as SourceCheckError)
            } else {
                Ok(())
            }
        })
        .unwrap_err();
    assert!(
        matches!(error,LoaderError::OpenedSourceControl {ref source,..} if source.downcast_ref::<Cancelled>().is_some())
    );
    assert_eq!(checkpoints, 3);
    assert_eq!(accounting.active.load(Ordering::SeqCst), 0);
    let source = opened.admit_and_map(accounting.clone(), || Ok(())).unwrap();
    assert_eq!(source.digest(), <[u8; 32]>::from(Sha256::digest(&bytes)));
    drop(source);
    assert_eq!(accounting.active.load(Ordering::SeqCst), 0);
    let mut changed = false;
    let change_error = opened
        .admit_and_map(accounting.clone(), || {
            if !changed && accounting.active.load(Ordering::SeqCst) > 0 {
                use std::io::Write;
                std::fs::OpenOptions::new()
                    .append(true)
                    .open(directory.0.join("source"))?
                    .write_all(&[9])?;
                changed = true;
            }
            Ok(())
        })
        .unwrap_err();
    assert!(matches!(
        change_error,
        LoaderError::OpenedSourceValidation { .. }
    ));
    assert_eq!(
        accounting.active.load(Ordering::SeqCst),
        0,
        "post-hash source change cannot retain a mapping grant"
    );
    let corrected =
        OpenedWeightSource::open_confined(&directory.0, "source", "source.gguf").unwrap();
    let corrected = corrected
        .admit_and_map(policy(bytes.len() + 1), || Ok(()))
        .unwrap();
    assert_ne!(corrected.digest(), <[u8; 32]>::from(Sha256::digest(&bytes)));
}
#[test]
fn opened_source_refuses_escape_changed_file_and_quota_then_retries() {
    let directory = Directory::new();
    std::fs::write(directory.0.join("source"), b"original").unwrap();
    assert!(OpenedWeightSource::open_confined(&directory.0, "../source", "source").is_err());
    assert!(OpenedWeightSource::open_confined(&directory.0, "source", "../source").is_err());
    let source = OpenedWeightSource::open_confined(&directory.0, "source", "source").unwrap();
    let denied = policy(0);
    assert!(matches!(
        source.admit_and_map(denied.clone(), || Ok(())),
        Err(LoaderError::ExternalMappingAdmission { .. })
    ));
    assert_eq!(denied.active.load(Ordering::SeqCst), 0);
    std::fs::write(directory.0.join("source"), b"different length").unwrap();
    let changed_policy = policy(100);
    assert!(
        source
            .admit_and_map(changed_policy.clone(), || Ok(()))
            .unwrap_err()
            .to_string()
            .contains("changed after opening")
    );
    assert_eq!(
        changed_policy.calls.load(Ordering::SeqCst),
        0,
        "changed opened metadata refuses before a new mapping grant"
    );
    let corrected = OpenedWeightSource::open_confined(&directory.0, "source", "source").unwrap();
    let admitted = corrected.admit_and_map(policy(100), || Ok(())).unwrap();
    assert_eq!(admitted.bytes(), b"different length");
    #[cfg(unix)]
    {
        std::fs::write(directory.0.join("foreign:name.gguf"), b"container").unwrap();
        let named =
            OpenedWeightSource::open_confined(&directory.0, "foreign:name.gguf", "source.gguf")
                .unwrap();
        assert_eq!(named.logical_label(), "source.gguf");
        let outside = Directory::new();
        std::fs::write(outside.0.join("secret"), b"outside").unwrap();
        std::os::unix::fs::symlink(outside.0.join("secret"), directory.0.join("escape")).unwrap();
        assert!(
            OpenedWeightSource::open_confined(&directory.0, "escape", "source")
                .unwrap_err()
                .to_string()
                .contains("escapes source root")
        );
    }
}

// Linux directory entries preserve arbitrary non-NUL/non-slash bytes. Darwin
// APFS rejects this filename in std::fs before the production source API runs;
// do not turn that filesystem refusal into a successful source-API oracle.
#[cfg(target_os = "linux")]
#[test]
fn opened_source_linux_non_utf8_physical_member_preserves_logical_identity() {
    let directory = Directory::new();
    use std::os::unix::ffi::OsStringExt;
    let non_utf8 = PathBuf::from(std::ffi::OsString::from_vec(b"foreign-\xff.gguf".to_vec()));
    let non_utf8_bytes = wire::container(
        &[],
        &[("w".into(), 0, vec![1], 2f32.to_le_bytes().to_vec())],
    );
    std::fs::write(directory.0.join(&non_utf8), &non_utf8_bytes).unwrap();
    let non_utf8_source =
        OpenedWeightSource::open_confined(&directory.0, &non_utf8, "source.gguf").unwrap();
    assert_eq!(non_utf8_source.member(), non_utf8.as_path());
    let non_utf8_source = non_utf8_source
        .admit_and_map(policy(non_utf8_bytes.len()), || Ok(()))
        .unwrap();
    assert_eq!(non_utf8_source.gguf_index().unwrap().tensors.len(), 1);
    assert_eq!(
        non_utf8_source.digest(),
        <[u8; 32]>::from(Sha256::digest(&non_utf8_bytes))
    );
}

#[test]
fn admitted_gguf_split_group_binds_both_original_maps_after_source_paths_removed() {
    let directory = Directory::new();
    let facts = |no: u16| {
        vec![
            ("split.no".into(), 2, no.to_le_bytes().to_vec()),
            ("split.count".into(), 2, 3u16.to_le_bytes().to_vec()),
            ("split.tensors.count".into(), 5, 2i32.to_le_bytes().to_vec()),
        ]
    };
    let mut sources = Vec::new();
    let admission: Arc<dyn ExternalMappingAdmission> = policy(4096);
    for (no, name, data) in [
        (0, None, vec![]),
        (1, Some("a"), vec![1f32, 2.]),
        (2, Some("b"), vec![3f32, 4.]),
    ] {
        let tensors = name
            .map(|name| {
                (
                    name.into(),
                    0,
                    vec![2],
                    data.into_iter().flat_map(f32::to_le_bytes).collect(),
                )
            })
            .into_iter()
            .collect::<Vec<_>>();
        let bytes = wire::container(&facts(no), &tensors);
        let file = format!("part-{no}.gguf");
        std::fs::write(directory.0.join(&file), bytes).unwrap();
        let source = OpenedWeightSource::open_confined(&directory.0, &file, &file)
            .unwrap()
            .admit_and_map(admission.clone(), || Ok(()))
            .unwrap();
        sources.push(source);
    }
    sources.swap(0, 2);
    let group = AdmittedGgufGroup::from_sources(&sources, 3, 4096, || Ok(())).unwrap();
    assert_eq!(group.index().source_order, [2, 1, 0]);
    assert_eq!(group.index().index.tensors.len(), 2);
    let ids = sources
        .iter()
        .map(|s| s.mapping().identity())
        .collect::<Vec<_>>();
    let files = group.keyed_files();
    drop(group);
    for no in 0..3 {
        std::fs::remove_file(directory.0.join(format!("part-{no}.gguf"))).unwrap()
    }
    drop(sources);
    let bytes = crate::proto::textproto_to_binary(
        r#"
        ir_version: 10
        opset_import { version: 29 }
        graph {
            name: "split"
            initializer {
                name: "a" data_type: 1 dims: 2 data_location: EXTERNAL
                external_data { key: "length" value: "8" }
            }
            initializer {
                name: "b" data_type: 1 dims: 2 data_location: EXTERNAL
                external_data { key: "length" value: "8" }
            }
            output {
                name: "a"
                type { tensor_type { elem_type: 1 shape { dim { dim_value: 2 } } } }
            }
        }
        "#,
        &Default::default(),
    )
    .unwrap();
    let (_graph, store) = crate::load_model_bytes_with_keyed_weights(
        &bytes,
        &directory.0,
        &files,
        &Default::default(),
    )
    .unwrap();
    drop(files);
    assert_eq!(
        store.named_initializer("a").unwrap().bytes().unwrap(),
        [1f32, 2.]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect::<Vec<_>>()
    );
    assert_eq!(
        store.named_initializer("b").unwrap().bytes().unwrap(),
        [3f32, 4.]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect::<Vec<_>>()
    );
    let retained = store
        .retained_external_mappings()
        .map(|m| m.identity())
        .collect::<Vec<_>>();
    assert_eq!(retained.len(), 3);
    for identity in ids {
        assert!(retained.contains(&identity))
    }
}
#[test]
fn admitted_gguf_split_group_limits_cancel_and_healthy_retry() {
    let directory = Directory::new();
    let bytes = wire::container(
        &[],
        &[("w".into(), 0, vec![1], 1f32.to_le_bytes().to_vec())],
    );
    std::fs::write(directory.0.join("w.gguf"), &bytes).unwrap();
    let source = OpenedWeightSource::open_confined(&directory.0, "w.gguf", "w.gguf")
        .unwrap()
        .admit_and_map(policy(4096), || Ok(()))
        .unwrap();
    let sources = [source];
    assert!(AdmittedGgufGroup::from_sources(&sources, 0, 4096, || Ok(())).is_err());
    assert!(AdmittedGgufGroup::from_sources(&sources, 1, 1, || Ok(())).is_err());
    assert!(matches!(
        AdmittedGgufGroup::from_sources(&sources, 1, 4096, || Err(Box::new(Cancelled))),
        Err(LoaderError::OpenedSourceControl { .. })
    ));
    assert_eq!(
        AdmittedGgufGroup::from_sources(&sources, 1, 4096, || Ok(()))
            .unwrap()
            .index()
            .index
            .tensors
            .len(),
        1
    );
}

#[test]
fn admitted_quantized_split_binding_inherits_actual_alignment_and_version_without_standalone_bypass()
 {
    #[allow(dead_code)]
    mod encoding_wire {
        include!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/support/gguf_split_encoding.rs"
        ));
    }
    let directory = Directory::new();
    let bytes = encoding_wire::group(64);
    let admission: Arc<dyn ExternalMappingAdmission> = policy(4096);
    let mut sources = Vec::new();
    for (no, bytes) in bytes.iter().enumerate() {
        let file = format!("quant-{no}.gguf");
        std::fs::write(directory.0.join(&file), bytes).unwrap();
        let source = OpenedWeightSource::open_confined(&directory.0, &file, &file)
            .unwrap()
            .admit_and_map(admission.clone(), || Ok(()))
            .unwrap();
        if no > 0 {
            assert!(source.gguf_index().is_err());
            assert_eq!(
                source
                    .gguf_split_info_with_limits(4096, || Ok(()))
                    .unwrap()
                    .unwrap()
                    .number,
                no
            );
        }
        sources.push(source);
    }
    let group = AdmittedGgufGroup::from_sources(&sources, 3, 4096, || Ok(())).unwrap();
    let mappings = sources
        .iter()
        .map(|s| s.mapping().identity())
        .collect::<Vec<_>>();
    assert_eq!(group.index().index.tensors["a"].storage.offset, 192);
    let files = group.keyed_files();
    let standalone = files
        .iter()
        .map(|f| KeyedWeightFile::gguf_source(f.admitted_source().unwrap().clone()))
        .collect::<Vec<_>>();
    let graph=crate::proto::textproto_to_binary(r#"
      ir_version:10 opset_import {version:29}
      graph {name:"packed_split"
        initializer {name:"a" data_type:2 dims:34 data_location:EXTERNAL external_data{key:"length" value:"34"}}
        initializer {name:"b" data_type:2 dims:34 data_location:EXTERNAL external_data{key:"length" value:"34"}}
        output {name:"a" type{tensor_type{elem_type:2 shape{dim{dim_value:34}}}}}
      }"#,&Default::default()).unwrap();
    let error = crate::load_model_bytes_with_keyed_weights(
        &graph,
        &directory.0,
        &standalone,
        &Default::default(),
    )
    .err()
    .unwrap();
    assert!(
        error.to_string().contains("general.quantization_version"),
        "{error}"
    );
    drop(standalone);
    // Both ordinary public constructors remain strict, including explicitv1.
    for version in [None, Some(1)] {
        let separate = Directory::new();
        let payload = encoding_wire::member(0, 1, 1, Some("a"), version, None, 32);
        let path = separate.0.join("standalone.gguf");
        std::fs::write(&path, payload).unwrap();
        let file = KeyedWeightFile::gguf(&path);
        let error = crate::load_model_bytes_with_keyed_weights(
            &graph,
            &separate.0,
            &[file],
            &Default::default(),
        )
        .err()
        .unwrap();
        assert!(
            error.to_string().contains("general.quantization_version"),
            "{error}"
        );
        let source =
            OpenedWeightSource::open_confined(&separate.0, "standalone.gguf", "standalone.gguf")
                .unwrap()
                .admit_and_map(admission.clone(), || Ok(()))
                .unwrap();
        let file = KeyedWeightFile::gguf_source(source).rename("a", "renamed");
        let error = crate::load_model_bytes_with_keyed_weights(
            &graph,
            &separate.0,
            &[file],
            &Default::default(),
        )
        .err()
        .unwrap();
        assert!(
            error.to_string().contains("general.quantization_version"),
            "{error}"
        );
    }

    drop(group);
    for no in 0..3 {
        std::fs::remove_file(directory.0.join(format!("quant-{no}.gguf"))).unwrap();
    }
    drop(sources);
    let (_, store) = crate::load_model_bytes_with_keyed_weights(
        &graph,
        &directory.0,
        &files,
        &Default::default(),
    )
    .unwrap();
    drop(files);
    for (name, no) in [("a", 1u16), ("b", 2)] {
        let weight = store.named_initializer(name).unwrap();
        assert_eq!(weight.bytes().unwrap(), encoding_wire::payload(no));
        assert_eq!(
            store.external_mmap_provenance(weight.weight()).unwrap().1,
            192
        );
    }
    let retained = store
        .retained_external_mappings()
        .map(|m| m.identity())
        .collect::<Vec<_>>();
    assert_eq!(retained.len(), 3);
    for id in mappings {
        assert!(retained.contains(&id));
    }
}

#[test]
fn admitted_gguf_group_semantic_errors_preserve_original_ordered_source_labels_paths_and_cause() {
    #[allow(dead_code)]
    mod encoding_wire {
        include!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/support/gguf_split_encoding.rs"
        ));
    }
    let directory = Directory::new();
    let mut bytes = encoding_wire::group(64);
    bytes[1] = encoding_wire::member(1, 3, 2, Some("a"), Some(1), None, 64);
    let admission: Arc<dyn ExternalMappingAdmission> = policy(4096);
    let mut sources = Vec::new();
    for (no, file, label) in [
        (2usize, "upper.gguf", "selected-upper.gguf"),
        (0, "root.gguf", "selected-root.gguf"),
        (1, "lower.gguf", "selected-lower.gguf"),
    ] {
        std::fs::write(directory.0.join(file), &bytes[no]).unwrap();
        sources.push(
            OpenedWeightSource::open_confined(&directory.0, file, label)
                .unwrap()
                .admit_and_map(admission.clone(), || Ok(()))
                .unwrap(),
        );
    }
    let error = AdmittedGgufGroup::from_sources(&sources, 3, 4096, || Ok(()))
        .err()
        .unwrap();
    let LoaderError::OpenedSourceValidation { label, source } = error else {
        panic!("semantic group parsing must retain opened-source validation context")
    };
    for (ordinal, name) in [
        (0, "selected-upper.gguf"),
        (1, "selected-root.gguf"),
        (2, "selected-lower.gguf"),
    ] {
        assert!(label.contains(&format!("member {ordinal}:")), "{label}");
        assert!(
            label.contains(name)
                && label.contains(&sources[ordinal].source().path().display().to_string()),
            "{label}"
        );
    }
    assert!(
        source.downcast_ref::<LoaderError>().is_some(),
        "preserve original boxed parser cause"
    );
    assert!(
        source.to_string().contains("quantization_version"),
        "{source}"
    );
    assert!(
        source.to_string().contains("member 2"),
        "ordinal remains original caller order: {source}"
    );
}

#[test]
fn admitted_gguf_tensor_view_preserves_nonzero_member_owner_offset_and_shared_encoding() {
    #[allow(dead_code)]
    mod encoding_wire {
        include!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/support/gguf_split_encoding.rs"
        ));
    }
    let directory = Directory::new();
    let bytes = encoding_wire::group(64);
    let accounting = policy(4096);
    let admission: Arc<dyn ExternalMappingAdmission> = accounting.clone();
    let mut sources = Vec::new();
    for no in [2usize, 0, 1] {
        let file = format!("tensor-view-{no}.gguf");
        std::fs::write(directory.0.join(&file), &bytes[no]).unwrap();
        let source = OpenedWeightSource::open_confined(&directory.0, &file, &file)
            .unwrap()
            .admit_and_map(admission.clone(), || Ok(()))
            .unwrap();
        if no > 0 {
            assert!(
                source.gguf_index().is_err(),
                "standalone parsing must retain its missing shared quantization-version refusal"
            );
        }
        sources.push(source);
    }
    let group = AdmittedGgufGroup::from_sources(&sources, 3, 4096, || Ok(())).unwrap();
    assert_eq!(group.index().source_order, [1, 2, 0]);
    let mapping_calls = accounting.calls.load(Ordering::SeqCst);
    for no in 0..3 {
        std::fs::remove_file(directory.0.join(format!("tensor-view-{no}.gguf"))).unwrap();
    }
    for (key, source_ordinal, original_split) in [("a", 2usize, 1u16), ("b", 0, 2)] {
        assert_eq!(group.index().tensor_sources[key], source_ordinal);
        let tensor = group.tensor_view(key).unwrap();
        let storage = &group.index().index.tensors[key].storage;
        assert_eq!(storage.offset, 192);
        assert_eq!(tensor.dtype, nxrt_ir::DataType::Uint8);
        assert_eq!(tensor.shape, [34]);
        assert_eq!(
            tensor.decoded_shape.as_deref(),
            Some([1usize, 32].as_slice())
        );
        assert_eq!(tensor.packed_format, Some("gguf:q8_0"));
        assert_eq!(tensor.data, encoding_wire::payload(original_split));
        let original_window =
            &sources[source_ordinal].bytes()[storage.offset..storage.offset + storage.bytes];
        assert_eq!(
            tensor.data.as_ptr(),
            original_window.as_ptr(),
            "view must borrow the exact original retained mapping window, not equal copied bytes"
        );
        assert_ne!(
            tensor.data.as_ptr(),
            sources[1].bytes().as_ptr(),
            "split-zero metadata owner is not the payload owner"
        );
    }
    assert_eq!(
        accounting.calls.load(Ordering::SeqCst),
        mapping_calls,
        "tensor reads do not acquire another mapping"
    );
    let error = group.tensor_view("missing.original.weight").err().unwrap();
    assert!(matches!(&error, LoaderError::GraphBuild(_)));
    let text = error.to_string();
    assert!(
        text.contains("missing.original.weight")
            && text.contains("absent from the original tensor inventory")
            && text.contains("select an existing original tensor key"),
        "{text}"
    );
    for no in 0..3 {
        assert!(text.contains(&format!("tensor-view-{no}.gguf")), "{text}");
    }
    assert_eq!(
        group.tensor_view("a").unwrap().data,
        encoding_wire::payload(1)
    );
}

#[test]
fn admitted_gguf_tensor_view_scalar_bytes_follow_public_range_refusal_and_healthy_retry() {
    let directory = Directory::new();
    let raw = wire::container(
        &[],
        &[(
            "factors".into(),
            0,
            vec![3],
            [1f32, 2., 3.5]
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect(),
        )],
    );
    let mut truncated = raw.clone();
    truncated.truncate(truncated.len() - 4);
    std::fs::write(directory.0.join("truncated.gguf"), &truncated).unwrap();
    let invalid =
        OpenedWeightSource::open_confined(&directory.0, "truncated.gguf", "bad-factor-source.gguf")
            .unwrap()
            .admit_and_map(policy(4096), || Ok(()))
            .unwrap();
    let invalid_sources = [invalid];
    let error = AdmittedGgufGroup::from_sources(&invalid_sources, 1, 4096, || Ok(()))
        .err()
        .unwrap();
    match error {
        LoaderError::OpenedSourceValidation { label, source } => {
            assert!(
                label.contains("bad-factor-source.gguf") && label.contains("truncated.gguf"),
                "{label}"
            );
            let cause = source.to_string();
            assert!(
                cause.contains("factors") && cause.contains("extends beyond the file"),
                "{cause}"
            );
        }
        other => {
            panic!("truncated public source range must fail canonical group admission, got {other}")
        }
    }
    std::fs::write(directory.0.join("valid.gguf"), &raw).unwrap();
    let valid =
        OpenedWeightSource::open_confined(&directory.0, "valid.gguf", "valid-factor-source.gguf")
            .unwrap()
            .admit_and_map(policy(4096), || Ok(()))
            .unwrap();
    let sources = [valid];
    let group = AdmittedGgufGroup::from_sources(&sources, 1, 4096, || Ok(())).unwrap();
    let view = group.tensor_view("factors").unwrap();
    assert_eq!(view.dtype, nxrt_ir::DataType::Float32);
    assert_eq!(view.shape, [3]);
    assert!(view.packed_format.is_none() && view.decoded_shape.is_none());
    let offset = group.index().index.tensors["factors"].storage.offset;
    assert_eq!(view.data.as_ptr(), sources[0].bytes()[offset..].as_ptr());
    assert_eq!(view.data, &raw[offset..offset + 12]);
    let actual = view
        .data
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes(chunk.try_into().unwrap()))
        .collect::<Vec<_>>();
    assert_eq!(actual, [1., 2., 3.5]);
}

#[test]
fn opened_source_digest_matches_independent_padding_and_chunk_boundary_vectors() {
    let directory = Directory::new();
    // Fixed answers generated independently with Python hashlib, not the Rust
    // backend selected by this build. Cover SHA padding and source read chunks.
    let vectors = [
        (
            55usize,
            "0c43a30970ee9525a6603d5656803c325bded148fa65bbd363df54cb3ac3dee5",
        ),
        (
            56usize,
            "f4dcdc09c846d1b3621701516b300055c1e7875e216ba019dd4423f5a420f2d0",
        ),
        (
            63usize,
            "ba3bb62c4369fe74e7b94392d0f04ed284a7b5d7295bfa48fabdb25c01d85ab7",
        ),
        (
            64usize,
            "cb6862268ca7c02e7b6af558f0e3d236ce9ec7ff41cc746b2848c04c582da94e",
        ),
        (
            65usize,
            "b68af55df9ce8ee60870e45d10e36b2e8363c9896f6e62478dcb6f593a4d7133",
        ),
        (
            65535usize,
            "bbd612f3115d5867b8c6a32d12161ca09c9825f0c85a2f1809bf33fa31b08398",
        ),
        (
            65536usize,
            "0bca3b5b2577c1341e7c61a10d9b664333ab04ed8976c8b594a75353dc2fb0ef",
        ),
        (
            65537usize,
            "3de64cc9b10cf0ea75ae16e504038ad9fccc779afbf5e5dad18324b5511e12db",
        ),
    ];
    for (length, expected) in vectors {
        let bytes: Vec<_> = (0..length)
            .map(|i| (i.wrapping_mul(73) + 19) as u8)
            .collect();
        std::fs::write(directory.0.join("source"), &bytes).unwrap();
        let opened =
            OpenedWeightSource::open_confined(&directory.0, "source", "vectors.bin").unwrap();
        let source = opened.admit_and_map(policy(length), || Ok(())).unwrap();
        let digest: String = source.digest().iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(digest, expected, "source length {length}");
    }
}

#[cfg(windows)]
#[test]
fn positioned_digest_read_requires_the_complete_requested_block() {
    let dir = Directory::new();
    let path = dir.0.join("digest-source.bin");
    std::fs::write(&path, b"01234567").unwrap();
    let file = std::fs::File::open(path).unwrap();
    let mut block = [0; 4];

    super::read_digest_block(&file, &mut block, 4).unwrap();
    assert_eq!(&block, b"4567");
    super::read_digest_block(&file, &mut block, 0).unwrap();
    assert_eq!(&block, b"0123");
    let truncated = super::read_digest_block(&file, &mut block, 6).unwrap_err();
    assert_eq!(truncated.kind(), std::io::ErrorKind::UnexpectedEof);
}
