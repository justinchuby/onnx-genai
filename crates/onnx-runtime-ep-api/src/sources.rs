//! Immutable source ownership certified by the original mapping's actual funding.
//! Preparation is cold; lookup/retain never maps, copies, or requests quota.
use crate::{
    EpError, Result, TensorBacking, TensorView,
    resources::{ResourceClass, ResourceDomain, ResourceFunding, ResourceGrant},
};
use onnx_runtime_memory_api::source_mapping::ImmutableSourceMapping;
use onnx_runtime_memory_api::source_mapping::{ExternalMappingAdmission, ExternalMappingLease};
use onnx_runtime_memory_api::{DeviceKey, Tier};
use std::path::Path;
use std::sync::Arc;

/// Admission before the loader opens/maps a source. Its private receipt is the
/// certificate: arbitrary user provenance flags or numeric limits cannot mint it.
pub struct ResourceMappingAdmission {
    funding: ResourceFunding,
}
impl std::fmt::Debug for ResourceMappingAdmission {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ResourceMappingAdmission")
            .field("source", &self.funding.device())
            .finish_non_exhaustive()
    }
}
impl ResourceMappingAdmission {
    pub fn new(funding: ResourceFunding) -> Result<Self> {
        if funding.device().tier != Tier::Host {
            return Err(EpError::KernelFailed(format!(
                "read-only Host mmap admission requires a registered Host source, supplied {:?}; explicitly select the model's actual Host authority",
                funding.device()
            )));
        }
        Ok(Self { funding })
    }
}
struct MappingGrant {
    grant: ResourceGrant,
}
impl std::fmt::Debug for MappingGrant {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MappingGrant")
            .field("bytes", &self.grant.bytes())
            .finish_non_exhaustive()
    }
}
impl ExternalMappingAdmission for ResourceMappingAdmission {
    fn reserve(
        &self,
        _path: &Path,
        bytes: u64,
    ) -> std::result::Result<Box<dyn ExternalMappingLease>, Box<dyn std::error::Error + Send + Sync>>
    {
        Ok(Box::new(MappingGrant {
            grant: self.funding.reserve(ResourceClass::Weights, bytes)?,
        }))
    }
}
#[derive(Clone)]
struct SourceEntry {
    mapping: Arc<dyn ImmutableSourceMapping>,
    funded_bytes: u64,
    funding_device: DeviceKey,
}
/// Catalog is owned by ExecutionResources, never by ResourceDomain. A mapping
/// receipt already owns its domain; adding a domain->catalog edge would cycle.
#[derive(Default)]
pub(crate) struct SourceCatalog {
    entries: Vec<SourceEntry>,
}
impl SourceCatalog {
    pub(crate) fn merged_mappings<M: ImmutableSourceMapping + 'static>(
        &self,
        domain: &ResourceDomain,
        mappings: impl IntoIterator<Item = M>,
    ) -> Result<Self> {
        let mut entries = Vec::new();
        for mapping in mappings {
            let Some(receipt) = mapping
                .admission_lease()
                .and_then(|lease| lease.as_any().downcast_ref::<MappingGrant>())
            else {
                // Immutable owner is not automatically governed by these books.
                // Unsupported policies/inline bytes remain eligible only for copy.
                continue;
            };
            if !receipt.grant.uses_domain(domain) {
                return Err(EpError::KernelFailed(format!(
                    "external source mapping {} belongs to another model domain; map it under this model's ResourceMappingAdmission before preparing its source catalog",
                    mapping.identity()
                )));
            }
            if receipt.grant.class() != ResourceClass::Weights
                || receipt.grant.source_device().tier != Tier::Host
                || receipt.grant.bytes() != mapping.bytes().len() as u64
            {
                return Err(EpError::KernelFailed(format!(
                    "external source mapping {} has inconsistent original funding; require Weights on the actual Host source covering the complete mapped backing",
                    mapping.identity()
                )));
            }
            let funded_bytes = receipt.grant.bytes();
            let funding_device = receipt.grant.source_device();
            entries.push(SourceEntry {
                mapping: Arc::new(mapping),
                funded_bytes,
                funding_device,
            });
        }
        // The source contract requires process-unique, non-recycled identities.
        // Defend this cold merge against an invalid implementation before dedup:
        // equal identities must name identical actual bytes and original receipt.
        entries.extend(self.entries.iter().cloned());
        entries.sort_unstable_by_key(|entry| entry.mapping.identity());
        for pair in entries.windows(2) {
            let [left, right] = pair else {
                unreachable!("two-entry window")
            };
            if left.mapping.identity() != right.mapping.identity() {
                continue;
            }
            let original_receipt = |entry: &SourceEntry| {
                entry
                    .mapping
                    .admission_lease()
                    .and_then(|lease| lease.as_any().downcast_ref::<MappingGrant>())
                    .map(std::ptr::from_ref)
            };
            if left.mapping.bytes().as_ptr() != right.mapping.bytes().as_ptr()
                || left.mapping.bytes().len() != right.mapping.bytes().len()
                || left.mapping.import_backing_len() != right.mapping.import_backing_len()
                || original_receipt(left) != original_receipt(right)
            {
                return Err(EpError::KernelFailed(format!(
                    "immutable source identity {} collides with a different backing or original admission receipt; assign a process-unique non-recycled identity to each actual mapping before merging sources",
                    left.mapping.identity()
                )));
            }
        }
        entries.dedup_by_key(|entry| entry.mapping.identity());
        Ok(Self { entries })
    }
    pub(crate) fn lookup(&self, input: &TensorView<'_>) -> Result<Option<SourceView<'_>>> {
        let TensorBacking::ExternalMmap(region) = input.backing else {
            return Ok(None);
        };
        let entry = if self.entries.len() <= 4 {
            let Some(entry) = self
                .entries
                .iter()
                .find(|entry| entry.mapping.identity() == region.mapping_id)
            else {
                return Ok(None);
            };
            entry
        } else {
            let Ok(index) = self
                .entries
                .binary_search_by_key(&region.mapping_id, |entry| entry.mapping.identity())
            else {
                return Ok(None);
            };
            &self.entries[index]
        };
        let invalid = |why: &str| {
            EpError::KernelFailed(format!(
                "immutable input source mapping {} rejected: {why}; preserve the original bank provenance, apply byte_offset once, and bind only its actual protected Host bytes",
                region.mapping_id
            ))
        };
        if !input.device.is_host_accessible()
            || !onnx_runtime_ir::is_contiguous(input.shape, input.strides)
        {
            return Err(invalid("view must be contiguous and Host-accessible"));
        }
        input.validate()?;
        let backing = entry.mapping.bytes();
        let region_end = region
            .offset
            .checked_add(region.len)
            .ok_or_else(|| invalid("declared backing range overflows"))?;
        if region_end > backing.len() {
            return Err(invalid("declared backing range exceeds original mapping"));
        }
        let bytes = input.byte_size();
        let relative_end = input
            .byte_offset
            .checked_add(bytes)
            .ok_or_else(|| invalid("view byte_offset/span overflows"))?;
        if relative_end > region.len {
            return Err(invalid("view extends outside original tensor range"));
        }
        let expected = (backing.as_ptr() as usize)
            .checked_add(region.offset)
            .ok_or_else(|| invalid("base address overflows"))?;
        if input.data.0 as usize != expected {
            return Err(invalid(
                "base address does not match the certified original mapping",
            ));
        }
        let offset = region
            .offset
            .checked_add(input.byte_offset)
            .ok_or_else(|| invalid("absolute view offset overflows"))?;
        Ok(Some(SourceView {
            entry,
            offset,
            len: bytes,
        }))
    }
}
/// Borrowed inspection of an actual original source; copying this view is not
/// ownership. Retain explicitly before escaping the originating Compute.
pub struct SourceView<'a> {
    entry: &'a SourceEntry,
    offset: usize,
    len: usize,
}
impl SourceView<'_> {
    pub fn identity(&self) -> usize {
        self.entry.mapping.identity()
    }
    pub fn backing_bytes(&self) -> &[u8] {
        self.entry.mapping.bytes()
    }
    #[cfg(feature = "ort-bridge")]
    pub(crate) fn import_backing_len(&self) -> usize {
        self.entry.mapping.import_backing_len()
    }
    pub fn offset(&self) -> usize {
        self.offset
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn funded_bytes(&self) -> u64 {
        self.entry.funded_bytes
    }
    pub fn funding_device(&self) -> DeviceKey {
        self.entry.funding_device
    }
    pub fn retain(&self) -> SourceLease {
        SourceLease {
            mapping: self.entry.mapping.clone(),
            offset: self.offset,
            len: self.len,
            funded_bytes: self.entry.funded_bytes,
            funding_device: self.entry.funding_device,
        }
    }
}
/// Original map/grant/policy owner, independent of Session/Plan/catalog. No new
/// payload grant is issued: native imported storage borrows this same backing.
#[derive(Clone)]
pub struct SourceLease {
    mapping: Arc<dyn ImmutableSourceMapping>,
    offset: usize,
    len: usize,
    funded_bytes: u64,
    funding_device: DeviceKey,
}
impl SourceLease {
    pub fn identity(&self) -> usize {
        self.mapping.identity()
    }
    pub fn backing_bytes(&self) -> &[u8] {
        self.mapping.bytes()
    }
    #[cfg(feature = "ort-bridge")]
    pub(crate) fn import_backing_len(&self) -> usize {
        self.mapping.import_backing_len()
    }
    pub fn bytes(&self) -> &[u8] {
        &self.mapping.bytes()[self.offset..self.offset + self.len]
    }
    pub fn offset(&self) -> usize {
        self.offset
    }
    pub fn funded_bytes(&self) -> u64 {
        self.funded_bytes
    }
    pub fn funding_device(&self) -> DeviceKey {
        self.funding_device
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        DevicePtr, ExternalMmapRegion,
        resources::{ExecutionResources, KernelExecutionContext},
    };
    use onnx_runtime_ir::{DataType, DeviceId};
    use onnx_runtime_loader::WeightStore;
    use onnx_runtime_memory_governor::{
        LeaseLedger, LedgerGovernor, MemoryGovernor, ProcessMemoryManager,
    };
    use std::sync::Arc;
    fn fixture() -> (
        ProcessMemoryManager,
        Arc<LedgerGovernor>,
        ResourceDomain,
        ResourceFunding,
    ) {
        let manager = ProcessMemoryManager::new().unwrap();
        let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
            DeviceKey::HOST,
            0,
            1024,
            0,
        )));
        let authority = manager
            .register_authority(
                DeviceKey::HOST,
                "actual source books",
                Arc::new(()),
                books.clone(),
            )
            .unwrap();
        let domain = ResourceDomain::new(&manager);
        let funding = domain
            .register_funding(authority, "original mapped sources")
            .unwrap();
        (manager, books, domain, funding)
    }
    fn path(label: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!(
            "nxrt-certified-{label}-{}-{}.bin",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ))
    }
    #[test]
    fn actual_source_grant_is_shared_across_windows_and_outlives_model_catalog() {
        let (manager, books, domain, funding) = fixture();
        let path = path("lifetime");
        std::fs::write(&path, [0u8, 1, 2, 3, 4, 5, 6, 7]).unwrap();
        let mut store = WeightStore::with_mapping_admission(Arc::new(
            ResourceMappingAdmission::new(funding).unwrap(),
        ));
        store.map_external(&path).unwrap();
        let map = store.retained_external_mappings().next().unwrap();
        let id = map.identity();
        let base = map.bytes().as_ptr();
        drop(map);
        let resources = ExecutionResources::new(domain.clone(), vec![])
            .unwrap()
            .with_initializer_sources(store.retained_external_mappings())
            .unwrap();
        let shape = [2usize];
        let strides = [1i64];
        let first = TensorView::new(
            DevicePtr(base.cast()),
            DataType::Uint8,
            &shape,
            &strides,
            DeviceId::cpu(),
        )
        .with_backing(TensorBacking::ExternalMmap(ExternalMmapRegion {
            mapping_id: id,
            offset: 0,
            len: 2,
        }));
        let second = TensorView::new(
            DevicePtr(base.wrapping_add(3).cast()),
            DataType::Uint8,
            &shape,
            &strides,
            DeviceId::cpu(),
        )
        .with_byte_offset(2)
        .with_backing(TensorBacking::ExternalMmap(ExternalMmapRegion {
            mapping_id: id,
            offset: 3,
            len: 4,
        }));
        let context = KernelExecutionContext::new(None, Some(&resources));
        for _ in 0..32 {
            let source = context.input_source(&first).unwrap().unwrap();
            assert_eq!(source.identity(), id);
            assert_eq!(source.offset(), 0);
            assert_eq!(source.funded_bytes(), 8);
            assert_eq!(source.backing_bytes().as_ptr(), base);
        }
        let source = context.input_source(&second).unwrap().unwrap();
        assert_eq!(source.offset(), 5);
        assert_eq!(source.len(), 2);
        assert_eq!(source.funding_device(), DeviceKey::HOST);
        let escaped = source.retain();
        assert_eq!(escaped.bytes(), &[5, 6]);
        assert_eq!(
            manager.snapshot().unwrap().external_capacities.len(),
            1,
            "lookup/retain never issue another grant"
        );
        drop(resources);
        drop(store);
        drop(domain);
        #[cfg(unix)]
        std::fs::remove_file(&path).unwrap();
        assert_eq!(books.used(Tier::Host), 8);
        assert_eq!(manager.process_used(Tier::Host), 8);
        std::thread::spawn(move || {
            assert_eq!(escaped.bytes(), &[5, 6]);
            drop(escaped);
        })
        .join()
        .unwrap();
        #[cfg(not(unix))]
        std::fs::remove_file(&path).unwrap();
        assert_eq!(books.used(Tier::Host), 0);
        assert_eq!(manager.process_used(Tier::Host), 0);
        assert!(manager.snapshot().unwrap().external_capacities.is_empty());
    }
    #[test]
    fn source_catalog_merge_rejects_identity_collisions_without_replacing_original() {
        let (manager, books, domain, funding) = fixture();
        let first_path = path("identity-first");
        let other_path = path("identity-other");
        std::fs::write(&first_path, [1u8; 8]).unwrap();
        std::fs::write(&other_path, [2u8; 8]).unwrap();
        let mut store = WeightStore::with_mapping_admission(Arc::new(
            ResourceMappingAdmission::new(funding).unwrap(),
        ));
        store.map_external(&first_path).unwrap();
        store.map_external(&other_path).unwrap();
        let mappings = store.retained_external_mappings().collect::<Vec<_>>();
        let first = mappings[0].clone();
        let other = mappings[1].clone();
        let resources = ExecutionResources::new(domain, vec![])
            .unwrap()
            .with_initializer_sources([first.clone()])
            .unwrap();
        let used = books.used(Tier::Host);
        let process_used = manager.process_used(Tier::Host);
        let shape = [8usize];
        let strides = [1i64];
        let view = TensorView::new(
            DevicePtr(first.bytes().as_ptr().cast()),
            DataType::Uint8,
            &shape,
            &strides,
            DeviceId::cpu(),
        )
        .with_backing(TensorBacking::ExternalMmap(ExternalMmapRegion {
            mapping_id: first.identity(),
            offset: 0,
            len: 8,
        }));

        #[derive(Debug)]
        struct Collision {
            identity: usize,
            bytes: onnx_runtime_loader::RetainedExternalMapping,
            receipt: onnx_runtime_loader::RetainedExternalMapping,
        }
        // SAFETY: this adversarial fixture intentionally corrupts identity/receipt metadata
        // to test the cold validator. Both actual immutable backing owners remain
        // alive; no forged address or invalid reference enters the test. It is used
        // only at the cold rejection boundary, never published to an import consumer.
        unsafe impl ImmutableSourceMapping for Collision {
            fn identity(&self) -> usize {
                self.identity
            }
            fn bytes(&self) -> &[u8] {
                self.bytes.bytes()
            }
            fn admission_lease(&self) -> Option<&dyn ExternalMappingLease> {
                self.receipt.admission_lease()
            }
        }
        for (bytes, receipt) in [
            (other.clone(), other.clone()),
            (first.clone(), other.clone()),
        ] {
            let error = match resources.with_initializer_sources([Collision {
                identity: first.identity(),
                bytes,
                receipt,
            }]) {
                Ok(_) => panic!("colliding mapping replaced the original source"),
                Err(error) => error,
            };
            assert!(
                error
                    .to_string()
                    .contains("collides with a different backing or original admission receipt"),
                "{error}"
            );
            assert_eq!(
                resources
                    .input_source(&view)
                    .unwrap()
                    .unwrap()
                    .retain()
                    .bytes(),
                first.bytes()
            );
            assert_eq!(books.used(Tier::Host), used);
            assert_eq!(manager.process_used(Tier::Host), process_used);
        }
        let healthy = resources.with_initializer_sources([first.clone()]).unwrap();
        assert_eq!(
            healthy
                .input_source(&view)
                .unwrap()
                .unwrap()
                .retain()
                .bytes(),
            first.bytes()
        );
        assert_eq!(books.used(Tier::Host), used);
        drop(healthy);
        drop(resources);
        drop(first);
        drop(other);
        drop(mappings);
        drop(store);
        std::fs::remove_file(first_path).unwrap();
        std::fs::remove_file(other_path).unwrap();
        assert_eq!(books.used(Tier::Host), 0);
    }

    #[test]
    fn source_catalog_rejects_foreign_books_wrong_addresses_and_invalid_ranges() {
        let (manager, books, domain, funding) = fixture();
        let path = path("guards");
        std::fs::write(&path, [1u8; 8]).unwrap();
        let mut store = WeightStore::with_mapping_admission(Arc::new(
            ResourceMappingAdmission::new(funding).unwrap(),
        ));
        store.map_external(&path).unwrap();
        let other = ResourceDomain::new(&manager);
        let error = match ExecutionResources::new(other, vec![])
            .unwrap()
            .with_initializer_sources(store.retained_external_mappings())
        {
            Ok(_) => panic!("foreign funding accepted"),
            Err(error) => error,
        };
        assert!(
            error.to_string().contains("another model domain"),
            "{error}"
        );
        let map = store.retained_external_mappings().next().unwrap();
        let id = map.identity();
        let base = map.bytes().as_ptr();
        drop(map);
        let resources = ExecutionResources::new(domain, vec![])
            .unwrap()
            .with_initializer_sources(store.retained_external_mappings())
            .unwrap();
        let shape = [3usize];
        let strides = [1i64];
        let view = TensorView::new(
            DevicePtr(base.cast()),
            DataType::Uint8,
            &shape,
            &strides,
            DeviceId::cpu(),
        );
        assert!(
            resources.input_source(&view).unwrap().is_none(),
            "Opaque does not authorize import"
        );
        let tag = ExternalMmapRegion {
            mapping_id: id,
            offset: 0,
            len: 8,
        };
        for (candidate, message) in [
            (
                view.with_backing(TensorBacking::ExternalMmap(tag))
                    .with_byte_offset(7),
                "outside original tensor range",
            ),
            (
                view.with_backing(TensorBacking::ExternalMmap(ExternalMmapRegion {
                    offset: usize::MAX,
                    ..tag
                })),
                "overflows",
            ),
            (
                TensorView::new(
                    DevicePtr(base.wrapping_add(1).cast()),
                    DataType::Uint8,
                    &shape,
                    &strides,
                    DeviceId::cpu(),
                )
                .with_backing(TensorBacking::ExternalMmap(tag)),
                "base address",
            ),
        ] {
            let error = match resources.input_source(&candidate) {
                Ok(_) => panic!("invalid source accepted"),
                Err(error) => error,
            };
            assert!(error.to_string().contains(message), "{error}");
        }
        assert!(
            resources
                .input_source(
                    &view.with_backing(TensorBacking::ExternalMmap(ExternalMmapRegion {
                        mapping_id: id + 1,
                        ..tag
                    }))
                )
                .unwrap()
                .is_none(),
            "unknown ID is not proof"
        );
        let mut unfunded = WeightStore::new();
        unfunded.map_external(&path).unwrap();
        let map = unfunded.retained_external_mappings().next().unwrap();
        let fake = TensorView::new(
            DevicePtr(map.bytes().as_ptr().cast()),
            DataType::Uint8,
            &shape,
            &strides,
            DeviceId::cpu(),
        )
        .with_backing(TensorBacking::ExternalMmap(ExternalMmapRegion {
            mapping_id: map.identity(),
            offset: 0,
            len: 8,
        }));
        let unproven = ExecutionResources::new(ResourceDomain::new(&manager), vec![])
            .unwrap()
            .with_initializer_sources(unfunded.retained_external_mappings())
            .unwrap();
        assert!(
            unproven.input_source(&fake).unwrap().is_none(),
            "immutable bytes without actual funding receipt cannot be imported as governed storage"
        );
        assert_eq!(books.used(Tier::Host), 8);
        assert_eq!(manager.snapshot().unwrap().external_capacities.len(), 1);
        drop(resources);
        drop(store);
        assert_eq!(books.used(Tier::Host), 0);
        drop(map);
        drop(unproven);
        drop(unfunded);
        std::fs::remove_file(path).unwrap();
    }
}
