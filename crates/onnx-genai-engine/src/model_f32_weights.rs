//! Immutable auxiliary dense F32 weights. Managed Native resources admit final backing
//! before payload open/read; reference/standalone construction is explicit.
use anyhow::Context as _;
use std::{
    io::Read,
    path::{Path, PathBuf},
    sync::Arc,
};

trait FloatWeightStorage: std::fmt::Debug + Send + Sync {
    fn values(&self) -> &[f32];
}
impl FloatWeightStorage for Vec<f32> {
    fn values(&self) -> &[f32] {
        self
    }
}

#[derive(Clone)]
pub(crate) struct F32Weights(Arc<dyn FloatWeightStorage>);
impl F32Weights {
    /// Transfer existing standalone values without creating an admission claim.
    pub(crate) fn standalone(values: Vec<f32>) -> Self {
        Self(Arc::new(values))
    }
}
impl std::ops::Deref for F32Weights {
    type Target = [f32];
    fn deref(&self) -> &[f32] {
        self.0.values()
    }
}
impl std::fmt::Debug for F32Weights {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.0.values().fmt(f)
    }
}

#[cfg(feature = "native-backend")]
#[derive(Debug)]
struct ManagedF32Weights {
    backing: onnx_runtime_ep_cpu::CpuOwnedBytes,
    elements: usize,
}
#[cfg(feature = "native-backend")]
impl ManagedF32Weights {
    fn new(backing: onnx_runtime_ep_cpu::CpuOwnedBytes, path: &Path) -> anyhow::Result<Self> {
        let bytes = backing.as_slice();
        anyhow::ensure!(
            bytes.len().is_multiple_of(size_of::<f32>())
                && (bytes.as_ptr() as usize).is_multiple_of(align_of::<f32>()),
            "dense f32 weight backing for '{}' has {} bytes at an address not aligned for f32; fix the CPU owned-byte allocator's size/alignment contract",
            path.display(),
            bytes.len()
        );
        let elements = bytes.len() / size_of::<f32>();
        Ok(Self { backing, elements })
    }
    fn values_mut(&mut self) -> &mut [f32] {
        // SAFETY: new proved full span/alignment; CpuOwnedBytes initialized all
        // bytes, every f32 bit pattern is valid, and backing is uniquely owned.
        unsafe {
            std::slice::from_raw_parts_mut(
                self.backing.as_mut_slice().as_mut_ptr().cast(),
                self.elements,
            )
        }
    }
}
#[cfg(feature = "native-backend")]
impl FloatWeightStorage for ManagedF32Weights {
    fn values(&self) -> &[f32] {
        // SAFETY: the constructor's checked span/alignment remains immutable.
        // Stream writes use f32 values, stored in native endian representation.
        unsafe {
            std::slice::from_raw_parts(self.backing.as_slice().as_ptr().cast(), self.elements)
        }
    }
}

#[derive(Debug, thiserror::Error)]
enum WeightFileError {
    #[error(
        "dense f32 weight file '{path}' geometry [{rows}, {columns}] overflows addressable F32 storage; reduce the declared matrix dimensions"
    )]
    Geometry {
        path: PathBuf,
        rows: usize,
        columns: usize,
    },
    #[error(
        "dense f32 weight file '{path}' has {bytes} bytes, which is not divisible by 4; provide complete little-endian F32 scalars"
    )]
    ScalarLength { path: PathBuf, bytes: u64 },
    #[error(
        "dense f32 weight file '{path}' has {actual} bytes but declared matrix needs {expected}; repair the file or its matrix dimensions"
    )]
    Length {
        path: PathBuf,
        expected: u64,
        actual: u64,
    },
    #[error(
        "dense f32 weight file '{path}' contains trailing data after its {expected}-byte matrix; stop mutating the artifact and provide exactly the declared matrix"
    )]
    Trailing { path: PathBuf, expected: usize },
}

#[derive(Clone)]
pub(crate) struct F32WeightAllocator {
    #[cfg(feature = "native-backend")]
    domain: Option<onnx_runtime_ep_cpu::CpuBufferMemory>,
}
impl F32WeightAllocator {
    pub(crate) fn standalone() -> Self {
        Self {
            #[cfg(feature = "native-backend")]
            domain: None,
        }
    }
    /// Inherit the actual optional buffer capability; explicitly ungoverned
    /// resources preserve standalone construction rather than inventing books.
    #[cfg(feature = "native-backend")]
    pub(crate) fn from_cpu_resources(resources: &onnx_runtime_ep_cpu::CpuMemoryResources) -> Self {
        Self {
            domain: resources.buffer_memory().cloned(),
        }
    }
    pub(crate) fn read_matrix(
        &self,
        path: &Path,
        rows: usize,
        columns: usize,
    ) -> anyhow::Result<F32Weights> {
        let geometry = || WeightFileError::Geometry {
            path: path.into(),
            rows,
            columns,
        };
        let elements = rows.checked_mul(columns).ok_or_else(geometry)?;
        let bytes = elements
            .checked_mul(size_of::<f32>())
            .filter(|&n| n <= isize::MAX as usize)
            .ok_or_else(geometry)?;
        let expected = u64::try_from(bytes).map_err(|_| geometry())?;
        let metadata=std::fs::metadata(path).with_context(||format!("inspect dense f32 weight file '{}' before allocating its [{rows}, {columns}] target",path.display()))?;
        validate_length(path, metadata.len(), expected)?;
        #[cfg(feature = "native-backend")]
        if let Some(domain) = &self.domain {
            let backing=domain.owned_bytes(bytes,onnx_runtime_memory_api::MemoryRole::Weights).with_context(||format!("admit {bytes} Host/process weight bytes before opening dense f32 payload '{}'; release retained weights or increase Host/process headroom",path.display()))?;
            let mut storage = ManagedF32Weights::new(backing, path)?;
            read_file_into(path, expected, storage.values_mut())?;
            return Ok(F32Weights(Arc::new(storage)));
        }
        // Explicit reference/standalone policy. No model-specific funding is
        // claimed here; even this path avoids source-sized raw byte staging.
        let mut values = Vec::new();
        values.try_reserve_exact(elements).with_context(||format!("allocate {elements} standalone F32 weights for '{}'; release memory or provide governed CPU resources",path.display()))?;
        values.resize(elements, 0.0);
        read_file_into(path, expected, &mut values)?;
        Ok(F32Weights::standalone(values))
    }
}
fn validate_length(path: &Path, actual: u64, expected: u64) -> anyhow::Result<()> {
    if !actual.is_multiple_of(4) {
        return Err(WeightFileError::ScalarLength {
            path: path.into(),
            bytes: actual,
        }
        .into());
    }
    if actual != expected {
        return Err(WeightFileError::Length {
            path: path.into(),
            expected,
            actual,
        }
        .into());
    }
    Ok(())
}
fn read_file_into(path: &Path, expected: u64, target: &mut [f32]) -> anyhow::Result<()> {
    // Payload open follows allocation admission. Revalidate the actual opened
    // file too, so a replacement between path metadata and open cannot silently
    // change geometry. Read/EOF checks additionally catch later truncation/growth.
    let mut file = std::fs::File::open(path).with_context(|| {
        format!(
            "open dense f32 payload '{}' after preparing final storage; restore the file and retry",
            path.display()
        )
    })?;
    let actual = file
        .metadata()
        .with_context(|| format!("inspect opened dense f32 payload '{}'", path.display()))?
        .len();
    validate_length(path, actual, expected)?;
    read_payload(&mut file, path, target)
}
fn read_payload(source: &mut impl Read, path: &Path, target: &mut [f32]) -> anyhow::Result<()> {
    // Fixed 8 KiB stack scratch, independent of model/source size.
    let mut scratch = [0_u8; 8192];
    let total = target.len().checked_mul(size_of::<f32>()).context(
        "validated dense f32 target byte count overflow; report an internal geometry mismatch",
    )?;
    let mut offset = 0_usize;
    for chunk in target.chunks_mut(scratch.len() / 4) {
        let count = chunk.len() * 4;
        source.read_exact(&mut scratch[..count]).with_context(||format!("read dense f32 payload '{}' at byte {offset} of {total}; restore a complete immutable file and retry",path.display()))?;
        for (destination, raw) in chunk.iter_mut().zip(scratch[..count].chunks_exact(4)) {
            *destination = f32::from_le_bytes(raw.try_into().expect("exact four-byte chunks"));
        }
        offset += count;
    }
    let mut probe = [0_u8; 1];
    loop {
        match source.read(&mut probe) {
            Ok(0) => return Ok(()),
            Ok(_) => {
                return Err(WeightFileError::Trailing {
                    path: path.into(),
                    expected: total,
                }
                .into());
            }
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(error) => {
                return Err(error).with_context(|| {
                    format!(
                        "check final EOF of dense f32 weight file '{}'; restore the file and retry",
                        path.display()
                    )
                });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn dense_file_geometry_lengths_and_io_causes_are_actionable_and_retryable() -> anyhow::Result<()>
    {
        let directory = tempfile::tempdir()?;
        let path = directory.path().join("matrix.f32");
        let allocator = F32WeightAllocator::standalone();
        let missing = allocator.read_matrix(&path, 2, 2).unwrap_err();
        assert!(missing.chain().any(|e| {
            e.downcast_ref::<std::io::Error>()
                .is_some_and(|e| e.kind() == std::io::ErrorKind::NotFound)
        }));
        assert!(format!("{missing:#}").contains("matrix.f32"));
        assert!(
            allocator
                .read_matrix(&path, usize::MAX, 2)
                .unwrap_err()
                .is::<WeightFileError>()
        );
        std::fs::write(&path, [0; 3])?;
        assert!(matches!(
            allocator
                .read_matrix(&path, 2, 2)
                .unwrap_err()
                .downcast_ref::<WeightFileError>(),
            Some(WeightFileError::ScalarLength { .. })
        ));
        std::fs::write(&path, [0; 4])?;
        assert!(matches!(
            allocator
                .read_matrix(&path, 2, 2)
                .unwrap_err()
                .downcast_ref::<WeightFileError>(),
            Some(WeightFileError::Length { .. })
        ));
        let bits = [0x3f80_0000_u32, 0xc000_0000, 0x7f80_0000, 0x7fc0_1234];
        std::fs::write(
            &path,
            bits.into_iter()
                .flat_map(u32::to_le_bytes)
                .collect::<Vec<_>>(),
        )?;
        let values = allocator.read_matrix(&path, 2, 2)?;
        assert_eq!(values.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), bits);
        Ok(())
    }

    #[test]
    fn dense_payload_stream_detects_short_trailing_and_bounded_chunk_reads() -> anyhow::Result<()> {
        let path = Path::new("streamed-matrix.f32");
        let mut target = [0.0; 2];
        let error = read_payload(&mut Cursor::new([0; 7]), path, &mut target).unwrap_err();
        assert!(error.chain().any(|e| {
            e.downcast_ref::<std::io::Error>()
                .is_some_and(|e| e.kind() == std::io::ErrorKind::UnexpectedEof)
        }));
        assert!(format!("{error:#}").contains("byte 0 of 8"));
        let trailing = read_payload(&mut Cursor::new([0; 9]), path, &mut target).unwrap_err();
        assert!(matches!(
            trailing.downcast_ref::<WeightFileError>(),
            Some(WeightFileError::Trailing { .. })
        ));
        struct BoundedRead {
            source: Cursor<Vec<u8>>,
            maximum: usize,
            calls: usize,
        }
        impl Read for BoundedRead {
            fn read(&mut self, target: &mut [u8]) -> std::io::Result<usize> {
                self.maximum = self.maximum.max(target.len());
                self.calls += 1;
                self.source.read(target)
            }
        }
        let bytes = (0..5001).flat_map(|i| (i as f32).to_le_bytes()).collect();
        let mut source = BoundedRead {
            source: Cursor::new(bytes),
            maximum: 0,
            calls: 0,
        };
        let mut target = vec![0.0; 5001];
        read_payload(&mut source, path, &mut target)?;
        assert_eq!(source.maximum, 8192);
        assert!(source.calls >= 4);
        assert!(
            target
                .iter()
                .enumerate()
                .all(|(i, &value)| value == i as f32)
        );
        Ok(())
    }

    #[cfg(feature = "native-backend")]
    #[test]
    fn managed_dense_file_admits_before_open_and_retains_shared_typed_consumers()
    -> anyhow::Result<()> {
        use crate::speculative::{LinearEmbedder, LinearLmHead, LmHead, TokenEmbedder};
        use onnx_runtime_memory_api::{DeviceKey, MemoryError, MemoryRole, Tier};
        use onnx_runtime_memory_governor::{
            HolderId, LeaseLedger, LedgerGovernor, MemoryAuthorityId, MemoryGovernor, MemoryLease,
            ProcessMemoryManager,
        };
        use std::sync::Mutex;
        // A real LedgerGovernor with one deterministic post-grant action. If
        // payload open preceded admission, the read would retain the old inode
        // and see zeros rather than the newly published independent wire data.
        enum Action {
            Replace(PathBuf),
            Remove(PathBuf),
        }
        struct ActAfterGrant {
            inner: Arc<LedgerGovernor>,
            action: Mutex<Option<Action>>,
        }
        impl MemoryGovernor for ActAfterGrant {
            fn authority_id(&self, tier: Tier) -> MemoryAuthorityId {
                self.inner.authority_id(tier)
            }
            fn reserve(
                &self,
                tier: Tier,
                bytes: u64,
                role: MemoryRole,
                holder: HolderId,
            ) -> Result<MemoryLease, MemoryError> {
                let lease = self.inner.reserve(tier, bytes, role, holder)?;
                if role == MemoryRole::Weights {
                    if let Some(action) = self.action.lock().unwrap().take() {
                        match action {
                            Action::Replace(path) => {
                                std::fs::rename(&path, path.with_extension("old")).unwrap();
                                std::fs::write(
                                    path,
                                    [1.0_f32, 2.0, 3.0, 4.0]
                                        .into_iter()
                                        .flat_map(f32::to_le_bytes)
                                        .collect::<Vec<_>>(),
                                )
                                .unwrap();
                            }
                            Action::Remove(path) => std::fs::remove_file(path).unwrap(),
                        }
                    }
                }
                Ok(lease)
            }
            fn available(&self, tier: Tier) -> u64 {
                self.inner.available(tier)
            }
            fn used(&self, tier: Tier) -> u64 {
                self.inner.used(tier)
            }
        }
        let directory = tempfile::tempdir()?;
        let path = directory.path().join("matrix.f32");
        std::fs::write(&path, [0; 16])?;
        let inner = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
            DeviceKey::HOST,
            0,
            16,
            0,
        )));
        let governor = Arc::new(ActAfterGrant {
            inner: Arc::clone(&inner),
            action: Mutex::new(Some(Action::Replace(path.clone()))),
        });
        let manager = ProcessMemoryManager::new()?;
        let domain = onnx_runtime_ep_cpu::CpuBufferMemory::governed(&manager, governor.clone())?;
        let resources = onnx_runtime_ep_cpu::CpuMemoryResources::default()
            .with_buffer_memory(domain.clone())?;
        let allocator = F32WeightAllocator::from_cpu_resources(&resources);
        let blocker = domain.owned_bytes(1, MemoryRole::Activation)?;
        let error = allocator.read_matrix(&path, 2, 2).unwrap_err();
        assert!(format!("{error:#}").contains("before opening"));
        assert!(error.chain().any(|e| e.is::<MemoryError>()));
        assert_eq!(std::fs::read(&path)?, [0; 16]);
        assert_eq!(inner.used(Tier::Host), 1);
        assert_eq!(manager.process_used(Tier::Host), 1);
        drop(blocker);
        let weights = allocator.read_matrix(&path, 2, 2)?;
        assert_eq!(&*weights, &[1.0, 2.0, 3.0, 4.0]);
        assert!((weights.as_ptr() as usize).is_multiple_of(align_of::<f32>()));
        assert_eq!(manager.snapshot()?.allocations[0].role, MemoryRole::Weights);
        let embedder = LinearEmbedder::from_weights(weights.clone(), 2, 2)?;
        let head = LinearLmHead::from_weights(weights.clone(), 2, 2)?;
        let retained = embedder.clone();
        let shared = weights.clone();
        assert_eq!(
            shared.as_ptr(),
            weights.as_ptr(),
            "typed clones must share the physical payload"
        );
        drop(shared);
        drop(weights);
        drop(allocator);
        drop(resources);
        drop(domain);
        std::fs::remove_file(&path)?;
        let mut output = [0.0; 2];
        embedder.embed(1, &mut output)?;
        assert_eq!(output, [3.0, 4.0]);
        head.logits(&[1.0, 2.0], &mut output)?;
        assert_eq!(output, [7.0, 10.0]);
        drop(embedder);
        drop(head);
        assert_eq!(inner.used(Tier::Host), 16);
        assert_eq!(manager.process_used(Tier::Host), 16);
        retained.embed(0, &mut output)?;
        assert_eq!(output, [1.0, 2.0]);
        // Only the shared typed consumer remains; the same physical payload
        // and all capacity funding survive source handles and source-file drop.
        drop(retained);
        assert_eq!(inner.used(Tier::Host), 0);
        assert_eq!(manager.process_used(Tier::Host), 0);
        assert!(manager.snapshot()?.allocations.is_empty());
        // The same authority/process books also refund allocation if payload open fails
        // after a successful grant, then accepts a corrected source on retry.
        std::fs::write(&path, [0; 16])?;
        *governor.action.lock().unwrap() = Some(Action::Remove(path.clone()));
        let domain = onnx_runtime_ep_cpu::CpuBufferMemory::governed(&manager, governor.clone())?;
        let resources =
            onnx_runtime_ep_cpu::CpuMemoryResources::default().with_buffer_memory(domain)?;
        let allocator = F32WeightAllocator::from_cpu_resources(&resources);
        let error = allocator.read_matrix(&path, 2, 2).unwrap_err();
        assert!(error.chain().any(|e| {
            e.downcast_ref::<std::io::Error>()
                .is_some_and(|e| e.kind() == std::io::ErrorKind::NotFound)
        }));
        assert_eq!(inner.used(Tier::Host), 0);
        assert_eq!(manager.process_used(Tier::Host), 0);
        std::fs::write(
            &path,
            [5.0_f32, 6.0, 7.0, 8.0]
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect::<Vec<_>>(),
        )?;
        let retry = allocator.read_matrix(&path, 2, 2)?;
        assert_eq!(&*retry, &[5.0, 6.0, 7.0, 8.0]);
        drop(retry);
        assert_eq!(inner.used(Tier::Host), 0);
        assert_eq!(manager.process_used(Tier::Host), 0);
        Ok(())
    }
}
