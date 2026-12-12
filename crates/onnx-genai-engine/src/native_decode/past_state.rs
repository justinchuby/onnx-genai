//! Persistent Host past metadata follows its actual map/tensor backing.
//! Tensor owners are immutable so a partial state replacement can share an
//! unchanged value without copying its payload or refunding its metadata.
use super::*;
use crate::{ProcessorAllocationRole, ProcessorExternalAdmission};
use std::mem::{align_of, size_of};
use std::ops::Deref;

pub(super) enum MetadataFunding {
    // Explicit low-level constructors outside an Engine state-allocation scope.
    Unscoped,
    Intrinsic(ProcessorExternalAdmission),
    Imported { _funding: Arc<NativeReadFunding> },
}
impl MetadataFunding {
    fn bytes(&self) -> u64 {
        match self {
            Self::Intrinsic(owner) => owner.bytes(),
            _ => 0,
        }
    }
    fn audit(&mut self, bytes: usize, what: &str) -> anyhow::Result<()> {
        if let Self::Intrinsic(owner) = self {
            let bytes = u64::try_from(bytes)?;
            anyhow::ensure!(
                bytes <= owner.bytes(),
                "Native {what} metadata needs {bytes} bytes beyond its pre-admitted {} bytes; use exact-capacity state storage",
                owner.bytes()
            );
            owner.shrink_to(bytes);
        }
        Ok(())
    }
}

enum PastPublication {
    Pending(Option<onnx_runtime_session::PendingHostTensor>),
    Ready(Tensor),
}
pub(super) struct NativePastTensor {
    value: PastPublication,
    // Last: shape/stride vectors and the value header drop before their credit.
    metadata: MetadataFunding,
}
impl NativePastTensor {
    pub(super) fn ready_mut(&mut self) -> Option<&mut Tensor> {
        match &mut self.value {
            PastPublication::Ready(tensor) => Some(tensor),
            PastPublication::Pending(_) => None,
        }
    }
}
impl Drop for NativePastTensor {
    fn drop(&mut self) {
        if matches!(&self.metadata, MetadataFunding::Imported { _funding } if _funding.publication.is_pending())
        {
            let value = std::mem::replace(&mut self.value, PastPublication::Pending(None));
            if let PastPublication::Ready(tensor) = value {
                drop(onnx_runtime_session::PendingHostTensor::new(tensor));
            }
        }
    }
}
impl Deref for NativePastTensor {
    type Target = Tensor;
    fn deref(&self) -> &Tensor {
        match &self.value {
            PastPublication::Pending(value) => value
                .as_ref()
                .expect("private pending tensor remains owned")
                .tensor(),
            PastPublication::Ready(value) => value,
        }
    }
}

struct NativePastBacking {
    entries: HashMap<String, Arc<NativePastTensor>>,
    // Last: map slots and key strings drop before their credit.
    metadata: MetadataFunding,
}
pub(super) struct NativePastVersion(std::sync::Weak<NativePastBacking>);

impl NativePastVersion {
    pub(super) fn matches(&self, map: &NativePastMap) -> bool {
        map.backing
            .as_ref()
            .is_some_and(|backing| std::ptr::eq(self.0.as_ptr(), Arc::as_ptr(backing)))
    }
}
#[derive(Clone)]
pub(super) struct NativePastMap {
    backing: Option<Arc<NativePastBacking>>,
}
impl Deref for NativePastMap {
    type Target = HashMap<String, Arc<NativePastTensor>>;
    fn deref(&self) -> &Self::Target {
        static EMPTY: std::sync::OnceLock<HashMap<String, Arc<NativePastTensor>>> =
            std::sync::OnceLock::new();
        self.backing.as_ref().map_or_else(
            || EMPTY.get_or_init(HashMap::new),
            |backing| &backing.entries,
        )
    }
}
impl<'a> IntoIterator for &'a NativePastMap {
    type Item = (&'a String, &'a Arc<NativePastTensor>);
    type IntoIter = std::collections::hash_map::Iter<'a, String, Arc<NativePastTensor>>;
    fn into_iter(self) -> Self::IntoIter {
        self.deref().iter()
    }
}
impl NativePastMap {
    pub(super) fn version(&self) -> Option<NativePastVersion> {
        self.backing
            .as_ref()
            .map(|backing| NativePastVersion(Arc::downgrade(backing)))
    }

    pub(super) fn empty() -> Self {
        Self { backing: None }
    }
    pub(super) fn require_host_completion(&self) -> anyhow::Result<()> {
        for state in self.values() {
            state.require_host_cache_completion()?;
        }
        Ok(())
    }
    pub(super) fn has_exclusive_entries(&self) -> bool {
        self.backing
            .as_ref()
            .is_some_and(|backing| Arc::strong_count(backing) == 1 && Arc::weak_count(backing) == 0)
    }

    pub(super) fn exclusive_entries(
        &mut self,
    ) -> Option<&mut HashMap<String, Arc<NativePastTensor>>> {
        Some(&mut Arc::get_mut(self.backing.as_mut()?)?.entries)
    }

    pub(super) fn descriptor_bytes(&self) -> anyhow::Result<u64> {
        let Some(backing) = &self.backing else {
            return Ok(0);
        };
        backing
            .entries
            .values()
            .try_fold(backing.metadata.bytes(), |sum, value| {
                sum.checked_add(value.metadata.bytes())
                    .context("Native past descriptor charge overflows; reduce retained state")
            })
    }
    #[cfg(test)]
    pub(super) fn set_layout_for_test(
        &mut self,
        name: &str,
        layout: onnx_runtime_ir::TensorLayout,
    ) -> anyhow::Result<()> {
        let backing = self
            .backing
            .as_mut()
            .and_then(Arc::get_mut)
            .context("test mutation requires a unique physical map owner")?;
        let value = backing
            .entries
            .get_mut(name)
            .with_context(|| format!("test fixture missing Native tensor '{name}'"))?;
        let value =
            Arc::get_mut(value).context("test mutation requires a unique physical tensor owner")?;
        let PastPublication::Ready(tensor) = &mut value.value else {
            anyhow::bail!("test layout mutation requires published state")
        };
        tensor.layout = layout;
        Ok(())
    }
    pub(super) fn from_imported(
        entries: HashMap<String, onnx_runtime_session::PendingHostTensor>,
        funding: Arc<NativeReadFunding>,
    ) -> Self {
        let entries: HashMap<String, Arc<NativePastTensor>> = entries
            .into_iter()
            .map(|(name, value)| {
                (
                    name,
                    Arc::new(NativePastTensor {
                        value: PastPublication::Ready(value.publish()),
                        metadata: MetadataFunding::Imported {
                            _funding: Arc::clone(&funding),
                        },
                    }),
                )
            })
            .collect();
        if entries.is_empty() {
            return Self::empty();
        }
        Self {
            backing: Some(Arc::new(NativePastBacking {
                entries,
                metadata: MetadataFunding::Imported { _funding: funding },
            })),
        }
    }
    pub(super) fn clone_admitted(
        &self,
        scope: Option<&crate::ProcessorAllocationScope>,
    ) -> anyhow::Result<Self> {
        let mut pending = PendingPastMap::new(
            scope,
            self.iter()
                .map(|(name, value)| Ok((name.as_str(), value.shape.len(), true))),
        )?;
        for (name, value) in self {
            pending.insert_owned(name, value.try_clone()?, value.shape.len())?;
        }
        pending.finish()
    }
}
fn add(a: usize, b: usize) -> anyhow::Result<usize> {
    a.checked_add(b)
        .context("Native past descriptor size overflows; reduce state names/ranks")
}
fn times(a: usize, b: usize) -> anyhow::Result<usize> {
    a.checked_mul(b)
        .context("Native past descriptor capacity overflows; reduce the retained inventory")
}
fn table_bytes(capacity: usize) -> anyhow::Result<usize> {
    if capacity == 0 {
        return Ok(0);
    }
    add(
        size_of::<NativePastBacking>() + 2 * size_of::<usize>(),
        add(
            times(
                times(capacity, 2)?,
                size_of::<(String, Arc<NativePastTensor>)>(),
            )?,
            add(
                size_of::<[usize; 4]>(),
                align_of::<(String, Arc<NativePastTensor>)>() - 1,
            )?,
        )?,
    )
}
fn tensor_bound(rank: usize) -> anyhow::Result<usize> {
    add(
        add(size_of::<NativePastTensor>(), 2 * size_of::<usize>())?,
        add(
            times(rank, size_of::<usize>())?,
            times(rank, size_of::<i64>())?,
        )?,
    )
}
fn tensor_actual(value: &Tensor) -> anyhow::Result<usize> {
    add(
        add(size_of::<NativePastTensor>(), 2 * size_of::<usize>())?,
        add(
            times(value.shape.capacity(), size_of::<usize>())?,
            times(
                value.layout.strides.as_ref().map_or(0, Vec::capacity),
                size_of::<i64>(),
            )?,
        )?,
    )
}

pub(super) struct PendingPastMap {
    entries: HashMap<String, Arc<NativePastTensor>>,
    table: MetadataFunding,
    // Unassigned preflight credit remains until every staged value is dropped.
    credit: Option<ProcessorExternalAdmission>,
    capacity_limit: usize,
}
impl PendingPastMap {
    #[cfg(test)]
    pub(super) fn inventory_bytes<'a>(
        inventory: impl IntoIterator<Item = anyhow::Result<(&'a str, usize, bool)>>,
    ) -> anyhow::Result<u64> {
        let mut count = 0;
        let mut names = 0;
        let mut values = 0;
        for item in inventory {
            let (name, rank, copied) = item?;
            count = add(count, 1)?;
            names = add(names, name.len())?;
            if copied {
                values = add(values, tensor_bound(rank)?)?;
            }
        }
        let capacity_limit = times(count, 4)?;
        let map_bytes = add(table_bytes(capacity_limit)?, names)?;
        let total = add(map_bytes, values)?;
        u64::try_from(total).context("Native test descriptor inventory exceeds u64")
    }

    pub(super) fn new<'a>(
        scope: Option<&crate::ProcessorAllocationScope>,
        inventory: impl IntoIterator<Item = anyhow::Result<(&'a str, usize, bool)>>,
    ) -> anyhow::Result<Self> {
        let mut count = 0;
        let mut names = 0;
        let mut values = 0;
        for item in inventory {
            let (name, rank, copied) = item?;
            count = add(count, 1)?;
            names = add(names, name.len())?;
            if copied {
                values = add(values, tensor_bound(rank)?)?;
            }
        }
        let capacity_limit = times(count, 4)?;
        let map_bytes = add(table_bytes(capacity_limit)?, names)?;
        let total = add(map_bytes, values)?;
        let mut credit = scope.map(|scope| scope.reserve_external(u64::try_from(total)?, ProcessorAllocationRole::SemanticState)).transpose()
            .context("admit the complete Native past map/name/tensor descriptor inventory before allocating or executing its copy")?;
        let table = match credit.as_mut() {
            Some(credit) => {
                MetadataFunding::Intrinsic(credit.split_off(u64::try_from(map_bytes)?)?)
            }
            None => MetadataFunding::Unscoped,
        };
        let mut entries = HashMap::new();
        entries
            .try_reserve(count)
            .context("reserve admitted Native past map slots")?;
        Ok(Self {
            entries,
            table,
            credit,
            capacity_limit,
        })
    }
    pub(super) fn insert_owned(
        &mut self,
        name: &str,
        value: Tensor,
        rank: usize,
    ) -> anyhow::Result<()> {
        let value = onnx_runtime_session::PendingHostTensor::new(value);
        anyhow::ensure!(
            value.tensor().shape.len() == rank,
            "Native state '{name}' output rank {} differs from its declared input rank {rank}; export matching recurrent/KV geometry",
            value.tensor().shape.len()
        );
        let metadata = match self.credit.as_mut() {
            Some(credit) => {
                MetadataFunding::Intrinsic(credit.split_off(u64::try_from(tensor_bound(rank)?)?)?)
            }
            None => MetadataFunding::Unscoped,
        };
        // Seal backing with its credit before the following fallible audit.
        let mut owned = NativePastTensor {
            value: PastPublication::Pending(Some(value)),
            metadata,
        };
        if let PastPublication::Pending(Some(value)) = &mut owned.value {
            value.shrink_metadata_to_fit();
        }
        let actual = tensor_actual(&owned)?;
        owned.metadata.audit(actual, "past tensor")?;
        self.entries.insert(name.to_owned(), Arc::new(owned));
        Ok(())
    }
    pub(super) fn contains_key(&self, name: &str) -> bool {
        self.entries.contains_key(name)
    }
    pub(super) fn insert_shared(&mut self, name: &str, value: Arc<NativePastTensor>) {
        self.entries.insert(name.to_owned(), value);
    }
    pub(super) fn finish(mut self) -> anyhow::Result<NativePastMap> {
        anyhow::ensure!(
            self.entries.capacity() <= self.capacity_limit,
            "Native past map capacity {} exceeds admitted {}; use the checked container inventory",
            self.entries.capacity(),
            self.capacity_limit
        );
        let names = self
            .entries
            .keys()
            .try_fold(0usize, |sum, name| add(sum, name.capacity()))?;
        self.table.audit(
            add(table_bytes(self.entries.capacity())?, names)?,
            "past map",
        )?;
        if self.entries.is_empty() {
            return Ok(NativePastMap::empty());
        }
        // New candidates never escape this private builder. Verify every one
        // before publishing any; unchanged shared old values remain untouched.
        for (name, value) in &self.entries {
            if matches!(value.value, PastPublication::Pending(_)) {
                anyhow::ensure!(
                    Arc::strong_count(value) == 1 && Arc::weak_count(value) == 0,
                    "unpublished Native state '{name}' escaped its private builder; keep candidate aliases private until every map audit completes"
                );
            }
        }
        // Allocate the final map owner while every new tensor is still pending.
        // No fallible validation follows the publication transition.
        let mut backing = Arc::new(NativePastBacking {
            entries: self.entries,
            metadata: self.table,
        });
        let private =
            Arc::get_mut(&mut backing).expect("new map owner has not escaped its private builder");
        for value in private.entries.values_mut() {
            if matches!(value.value, PastPublication::Pending(_)) {
                let value = Arc::get_mut(value)
                    .expect("private candidate uniqueness was completely preflighted");
                let PastPublication::Pending(pending) = &mut value.value else {
                    unreachable!("checked candidate variant")
                };
                let tensor = pending
                    .take()
                    .expect("pending map owns its candidate")
                    .publish();
                value.value = PastPublication::Ready(tensor);
            }
        }
        Ok(NativePastMap {
            backing: Some(backing),
        })
    }
}

#[test]
fn pending_tensor_inventory_includes_actual_publication_wrapper_and_arc_backing() {
    for rank in [0, 1, 3, 9] {
        let actual_header = size_of::<NativePastTensor>() + 2 * size_of::<usize>();
        let expected = actual_header + rank * (size_of::<usize>() + size_of::<i64>());
        assert_eq!(tensor_bound(rank).unwrap(), expected);
        let owned = PendingPastMap::inventory_bytes([Ok(("same", rank, true))]).unwrap();
        let shared = PendingPastMap::inventory_bytes([Ok(("same", rank, false))]).unwrap();
        assert_eq!(owned - shared, u64::try_from(expected).unwrap());
    }
}
