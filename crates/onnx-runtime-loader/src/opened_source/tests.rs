use super::*;
use crate::{
    KeyedWeightFile,
    weights::{ExternalMappingLease, WeightStore},
};
use std::sync::atomic::{AtomicUsize, Ordering};
mod wire {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../onnx-genai-mobius/tests/support/build_gguf_lora.rs"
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
            .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |n| {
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
