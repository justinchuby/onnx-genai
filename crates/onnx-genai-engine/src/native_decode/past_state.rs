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

pub(super) struct NativePastTensor {
    value: Tensor,
    // Last: shape/stride vectors and the value header drop before their credit.
    metadata: MetadataFunding,
}
impl Deref for NativePastTensor {
    type Target = Tensor;
    fn deref(&self) -> &Tensor {
        &self.value
    }
}

struct NativePastBacking {
    entries: HashMap<String, Arc<NativePastTensor>>,
    // Last: map slots and key strings drop before their credit.
    metadata: MetadataFunding,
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
    pub(super) fn empty() -> Self {
        Self { backing: None }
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
        value.value.layout = layout;
        Ok(())
    }
    pub(super) fn from_imported(
        entries: HashMap<String, Tensor>,
        funding: Arc<NativeReadFunding>,
    ) -> Self {
        let entries: HashMap<String, Arc<NativePastTensor>> = entries
            .into_iter()
            .map(|(name, value)| {
                (
                    name,
                    Arc::new(NativePastTensor {
                        value,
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
        anyhow::ensure!(
            value.shape.len() == rank,
            "Native state '{name}' output rank {} differs from its declared input rank {rank}; export matching recurrent/KV geometry",
            value.shape.len()
        );
        let metadata = match self.credit.as_mut() {
            Some(credit) => {
                MetadataFunding::Intrinsic(credit.split_off(u64::try_from(tensor_bound(rank)?)?)?)
            }
            None => MetadataFunding::Unscoped,
        };
        // Seal backing with its credit before the following fallible audit.
        let mut owned = NativePastTensor { value, metadata };
        owned.value.shape.shrink_to_fit();
        if let Some(strides) = owned.value.layout.strides.as_mut() {
            strides.shrink_to_fit();
        }
        let actual = tensor_actual(&owned.value)?;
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
        Ok(NativePastMap {
            backing: Some(Arc::new(NativePastBacking {
                entries: self.entries,
                metadata: self.table,
            })),
        })
    }
}
