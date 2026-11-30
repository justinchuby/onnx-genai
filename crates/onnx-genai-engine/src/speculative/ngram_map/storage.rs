//! Primitive column storage funded by the Engine processor memory authority.
//! All retained arrays use the existing admitted primitive allocation API.
use crate::{ProcessorAllocationRole, ProcessorAllocationScope, ProcessorArray};
use anyhow::Context as _;
const VALUES: usize = 4;
const HASH_ENTRIES: usize = 262_144;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ValueRecord {
    pub index: usize,
    pub count: u16,
    pub accepted: i16,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KeyRecord {
    pub index: usize,
    pub statistics: usize,
    pub count: u16,
    pub values: [ValueRecord; VALUES],
}
struct KeyColumns {
    indices: ProcessorArray<usize>,
    statistics: ProcessorArray<usize>,
    counts: ProcessorArray<u16>,
    value_indices: ProcessorArray<usize>,
    value_counts: ProcessorArray<u16>,
    value_accepted: ProcessorArray<i16>,
}
impl KeyColumns {
    fn allocate(scope: &ProcessorAllocationScope, capacity: usize) -> anyhow::Result<Self> {
        let values = capacity
            .checked_mul(VALUES)
            .context("n-gram map value capacity overflow; reduce the admitted history/key limit")?;
        let role = ProcessorAllocationRole::History;
        Ok(Self {
            indices: scope
                .allocate(capacity, role)
                .context("admit n-gram map key indices")?,
            statistics: scope
                .allocate(capacity, role)
                .context("admit n-gram map statistics indices")?,
            counts: scope
                .allocate(capacity, role)
                .context("admit n-gram map hit counts")?,
            value_indices: scope
                .allocate(values, role)
                .context("admit n-gram map value indices")?,
            value_counts: scope
                .allocate(values, role)
                .context("admit n-gram map value hit counts")?,
            value_accepted: scope
                .allocate(values, role)
                .context("admit n-gram map accepted-width state")?,
        })
    }
    fn try_clone(&self) -> anyhow::Result<Self> {
        Ok(Self {
            indices: self.indices.try_clone()?,
            statistics: self.statistics.try_clone()?,
            counts: self.counts.try_clone()?,
            value_indices: self.value_indices.try_clone()?,
            value_counts: self.value_counts.try_clone()?,
            value_accepted: self.value_accepted.try_clone()?,
        })
    }
}
/// No Clone implementation: a mutable copy must admit its real old+new peak.
pub struct FundedMapStorage {
    hashes: ProcessorArray<u32>,
    keys: KeyColumns,
    length: usize,
    limit: usize,
    scope: ProcessorAllocationScope,
}
impl FundedMapStorage {
    pub fn new(
        scope: ProcessorAllocationScope,
        limit: usize,
        hash_enabled: bool,
    ) -> anyhow::Result<Self> {
        anyhow::ensure!(
            limit > 0,
            "n-gram map key limit must be positive; provide the admitted history bound"
        );
        let hashes=scope.allocate(if hash_enabled { HASH_ENTRIES } else { 0 },ProcessorAllocationRole::History)
            .context("admit n-gram map hash index before allocation; release retained Host state or disable map speculation")?;
        let keys = KeyColumns::allocate(&scope, 0)?;
        Ok(Self {
            hashes,
            keys,
            length: 0,
            limit,
            scope,
        })
    }
    pub fn len(&self) -> usize {
        self.length
    }
    #[cfg(test)]
    pub fn is_empty(&self) -> bool {
        self.length == 0
    }
    pub fn capacity(&self) -> usize {
        self.keys.indices.len()
    }
    pub fn hashes(&self) -> &[u32] {
        self.hashes.as_slice()
    }
    pub fn hashes_mut(&mut self) -> &mut [u32] {
        self.hashes.as_mut_slice()
    }
    pub fn reserve(&mut self, required: usize) -> anyhow::Result<()> {
        anyhow::ensure!(
            required <= self.limit,
            "n-gram map requires {required} keys but its admitted history bound is {}; reduce speculation/history or use the matching session state",
            self.limit
        );
        if required <= self.capacity() {
            return Ok(());
        }
        let capacity = self
            .capacity()
            .checked_mul(2)
            .unwrap_or(self.limit)
            .max(required)
            .min(self.limit);
        // Keep the complete old owner live while all replacement columns are
        // admitted and allocated. A failure drops only provisional new arrays.
        let mut next = KeyColumns::allocate(&self.scope, capacity)?;
        let n = self.length;
        let v = n
            .checked_mul(VALUES)
            .context("n-gram map retained value count overflow")?;
        next.indices.as_mut_slice()[..n].copy_from_slice(&self.keys.indices.as_slice()[..n]);
        next.statistics.as_mut_slice()[..n].copy_from_slice(&self.keys.statistics.as_slice()[..n]);
        next.counts.as_mut_slice()[..n].copy_from_slice(&self.keys.counts.as_slice()[..n]);
        next.value_indices.as_mut_slice()[..v]
            .copy_from_slice(&self.keys.value_indices.as_slice()[..v]);
        next.value_counts.as_mut_slice()[..v]
            .copy_from_slice(&self.keys.value_counts.as_slice()[..v]);
        next.value_accepted.as_mut_slice()[..v]
            .copy_from_slice(&self.keys.value_accepted.as_slice()[..v]);
        self.keys = next;
        Ok(())
    }
    pub fn push(&mut self, record: KeyRecord) -> anyhow::Result<usize> {
        let next = self
            .length
            .checked_add(1)
            .context("n-gram map key count overflow")?;
        self.reserve(next)?;
        let index = self.length;
        self.write(index, record);
        self.length = next;
        Ok(index)
    }
    pub fn replace(&mut self, index: usize, record: KeyRecord) -> anyhow::Result<()> {
        anyhow::ensure!(
            index < self.length,
            "n-gram map key {index} exceeds live key count {}; use a key from this map generation",
            self.length
        );
        self.write(index, record);
        Ok(())
    }
    fn write(&mut self, index: usize, record: KeyRecord) {
        self.keys.indices.as_mut_slice()[index] = record.index;
        self.keys.statistics.as_mut_slice()[index] = record.statistics;
        self.keys.counts.as_mut_slice()[index] = record.count;
        for (slot, value) in record.values.iter().enumerate() {
            let offset = index * VALUES + slot;
            self.keys.value_indices.as_mut_slice()[offset] = value.index;
            self.keys.value_counts.as_mut_slice()[offset] = value.count;
            self.keys.value_accepted.as_mut_slice()[offset] = value.accepted;
        }
    }
    pub fn get(&self, index: usize) -> anyhow::Result<KeyRecord> {
        anyhow::ensure!(
            index < self.length,
            "n-gram map key {index} exceeds live key count {}; discard stale candidate state",
            self.length
        );
        Ok(KeyRecord {
            index: self.keys.indices.as_slice()[index],
            statistics: self.keys.statistics.as_slice()[index],
            count: self.keys.counts.as_slice()[index],
            values: std::array::from_fn(|slot| {
                let offset = index * VALUES + slot;
                ValueRecord {
                    index: self.keys.value_indices.as_slice()[offset],
                    count: self.keys.value_counts.as_slice()[offset],
                    accepted: self.keys.value_accepted.as_slice()[offset],
                }
            }),
        })
    }
    pub fn remove(&mut self, index: usize) -> anyhow::Result<()> {
        anyhow::ensure!(
            index < self.length,
            "n-gram map cannot remove stale key {index} from {} live keys",
            self.length
        );
        let n = self.length;
        self.keys
            .indices
            .as_mut_slice()
            .copy_within(index + 1..n, index);
        self.keys
            .statistics
            .as_mut_slice()
            .copy_within(index + 1..n, index);
        self.keys
            .counts
            .as_mut_slice()
            .copy_within(index + 1..n, index);
        self.keys
            .value_indices
            .as_mut_slice()
            .copy_within((index + 1) * VALUES..n * VALUES, index * VALUES);
        self.keys
            .value_counts
            .as_mut_slice()
            .copy_within((index + 1) * VALUES..n * VALUES, index * VALUES);
        self.keys
            .value_accepted
            .as_mut_slice()
            .copy_within((index + 1) * VALUES..n * VALUES, index * VALUES);
        self.length -= 1;
        Ok(())
    }
    pub fn try_clone(&self) -> anyhow::Result<Self> {
        let hashes = self.hashes.try_clone().context(
            "admit n-gram map transaction hash snapshot without releasing its committed owner",
        )?;
        let keys = self.keys.try_clone().context(
            "admit n-gram map transaction key snapshot without releasing its committed owner",
        )?;
        Ok(Self {
            hashes,
            keys,
            length: self.length,
            limit: self.limit,
            scope: self.scope.clone(),
        })
    }
}
