//! Worker-owned table buckets and separately owned session-key backing.
use crate::{ProcessorAllocationRole, ProcessorAllocationScope, ProcessorExternalAdmission};
use anyhow::Context;
use std::collections::{HashMap, hash_map::Entry};
use std::hash::Hash;
use std::sync::Arc;

// Original snapshot names can move into table keys without copying their heap
// backing. Newly authored session/name strings have an independent admission.
enum KeyFunding {
    Fresh {
        _fresh: ProcessorExternalAdmission,
    },
    Rekeyed {
        _fresh: ProcessorExternalAdmission,
        _source: Arc<super::committed_state::WorkflowSnapshotFunding>,
    },
}
pub(crate) struct PreparedSessionKey<K> {
    key: K,
    funding: KeyFunding,
}
struct FundedEntry<V> {
    value: V,
    // HashMap drops tuple key backing before its value; preserve its funding
    // while occupied-entry updates replace only `value`, never this owner.
    _key_funding: KeyFunding,
}
pub(crate) struct SessionTable<K, V> {
    entries: HashMap<K, FundedEntry<V>>,
    authority: Option<ProcessorAllocationScope>,
    // Real bucket backing drops before this worker-lifetime admission.
    capacity_funding: Option<ProcessorExternalAdmission>,
}
impl<K, V> Default for SessionTable<K, V> {
    fn default() -> Self {
        Self {
            entries: HashMap::new(),
            authority: None,
            capacity_funding: None,
        }
    }
}

// Conservative allocation model for this Rust std HashMap, not an RSS claim:
// twice exposed capacity covers sparse slots, with separate checked control
// and alignment allowances. Strings have independent exact capacity owners.
fn table_bytes<K, V>(capacity: usize) -> anyhow::Result<u64> {
    if capacity == 0 {
        return Ok(0);
    }
    let bytes = capacity
        .checked_mul(2)
        .and_then(|n| n.checked_mul(std::mem::size_of::<(K, FundedEntry<V>)>()))
        .and_then(|n| n.checked_add(capacity.checked_mul(2)?))
        .and_then(|n| n.checked_add(128))
        .and_then(|n| n.checked_add(std::mem::align_of::<(K, FundedEntry<V>)>().checked_mul(2)?))
        .context("workflow table capacity descriptor size overflows; reduce session inventory")?;
    Ok(u64::try_from(bytes)?)
}
pub(super) fn owned_string(source: &str) -> anyhow::Result<String> {
    let mut value = String::new();
    value
        .try_reserve_exact(source.len())
        .context("reserve pre-admitted workflow key bytes")?;
    value.push_str(source);
    Ok(value)
}
fn names_bytes(parts: &[&str]) -> anyhow::Result<u64> {
    parts.iter().try_fold(0u64, |total, part| {
        total
            .checked_add(u64::try_from(part.len())?)
            .context("workflow key copy size overflows; shorten session/name identifiers")
    })
}
impl PreparedSessionKey<(String, String)> {
    pub(super) fn cell(
        scope: &ProcessorAllocationScope,
        session: &str,
        cell: &str,
    ) -> anyhow::Result<Self> {
        let mut funding = scope
            .reserve_external(
                names_bytes(&[session, cell])?,
                ProcessorAllocationRole::History,
            )
            .context("admit new workflow session/cell key backing before copying")?;
        let key = (owned_string(session)?, owned_string(cell)?);
        // Audit borrows the grant: an error must drop the later key before it.
        let actual = u64::try_from(
            key.0
                .capacity()
                .checked_add(key.1.capacity())
                .context("workflow cell key capacity overflows")?,
        )?;
        anyhow::ensure!(
            actual <= funding.bytes(),
            "workflow cell key capacity exceeds its pre-admission; use exact-capacity key storage"
        );
        funding.shrink_to(actual);
        Ok(Self {
            key,
            funding: KeyFunding::Fresh { _fresh: funding },
        })
    }
    pub(super) fn rekey_cell(
        source: Arc<super::committed_state::WorkflowSnapshotFunding>,
        scope: &ProcessorAllocationScope,
        session: &str,
        cell: String,
    ) -> anyhow::Result<Self> {
        let mut funding = scope
            .reserve_external(
                u64::try_from(session.len())?,
                ProcessorAllocationRole::History,
            )
            .context("admit destination workflow session key before copying")?;
        let key = (owned_string(session)?, cell);
        anyhow::ensure!(
            u64::try_from(key.0.capacity())? <= funding.bytes(),
            "workflow destination key capacity exceeds admission; use exact-capacity key storage"
        );
        funding.shrink_to(u64::try_from(key.0.capacity())?);
        Ok(Self {
            key,
            funding: KeyFunding::Rekeyed {
                _fresh: funding,
                _source: source,
            },
        })
    }
}
impl PreparedSessionKey<(String, String, super::OutputStreamId)> {
    pub(super) fn output(
        scope: &ProcessorAllocationScope,
        session: &str,
        output: &str,
        stream: &super::OutputStreamId,
    ) -> anyhow::Result<Self> {
        let mut funding = scope
            .reserve_external(
                names_bytes(&[session, output, &stream.0])?,
                ProcessorAllocationRole::History,
            )
            .context("admit new workflow output/stream key backing before copying")?;
        let key = (
            owned_string(session)?,
            owned_string(output)?,
            super::OutputStreamId(owned_string(&stream.0)?),
        );
        let actual = key
            .0
            .capacity()
            .checked_add(key.1.capacity())
            .and_then(|n| n.checked_add(key.2.0.capacity()))
            .context("workflow output key capacity overflows")?;
        anyhow::ensure!(
            u64::try_from(actual)? <= funding.bytes(),
            "workflow output key capacity exceeds admission; use exact-capacity key storage"
        );
        funding.shrink_to(u64::try_from(actual)?);
        Ok(Self {
            key,
            funding: KeyFunding::Fresh { _fresh: funding },
        })
    }
    pub(super) fn rekey_output(
        source: Arc<super::committed_state::WorkflowSnapshotFunding>,
        scope: &ProcessorAllocationScope,
        session: &str,
        output: String,
        stream: super::OutputStreamId,
    ) -> anyhow::Result<Self> {
        let mut funding = scope
            .reserve_external(
                u64::try_from(session.len())?,
                ProcessorAllocationRole::History,
            )
            .context("admit destination workflow output session key before copying")?;
        let key = (owned_string(session)?, output, stream);
        anyhow::ensure!(
            u64::try_from(key.0.capacity())? <= funding.bytes(),
            "workflow output destination key capacity exceeds admission; use exact-capacity key storage"
        );
        funding.shrink_to(u64::try_from(key.0.capacity())?);
        Ok(Self {
            key,
            funding: KeyFunding::Rekeyed {
                _fresh: funding,
                _source: source,
            },
        })
    }
}

impl<K: Eq + Hash, V> SessionTable<K, V> {
    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        self.entries.len()
    }
    #[cfg(test)]
    pub(super) fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
    #[cfg(test)]
    pub(super) fn capacity(&self) -> usize {
        self.entries.capacity()
    }
    #[cfg(test)]
    pub(super) fn get(&self, key: &K) -> Option<&V> {
        self.entries.get(key).map(|entry| &entry.value)
    }
    pub(super) fn keys(&self) -> impl Iterator<Item = &K> {
        self.entries.keys()
    }
    #[cfg(test)]
    pub(super) fn contains_key(&self, key: &K) -> bool {
        self.entries.contains_key(key)
    }
    pub(super) fn iter(&self) -> impl Iterator<Item = (&K, &V)> {
        self.entries.iter().map(|(key, entry)| (key, &entry.value))
    }
    pub(super) fn retain(&mut self, mut keep: impl FnMut(&K, &V) -> bool) {
        self.entries.retain(|key, entry| keep(key, &entry.value));
        if self.entries.is_empty() {
            // retain may leave deleted control bytes that reduce advertised
            // usable capacity even to zero. Draining the empty table clears
            // those tombstones while retaining its original bucket allocation;
            // its existing worker-owned grant remains unchanged.
            drop(self.entries.drain());
        }
    }
    #[cfg(test)]
    pub(super) fn clear(&mut self) {
        self.entries.clear();
    }

    #[cfg(test)]
    pub(super) fn retained_capacity_bytes(&self) -> u64 {
        self.capacity_funding
            .as_ref()
            .map_or(0, ProcessorExternalAdmission::bytes)
    }

    fn reserve(
        &mut self,
        scope: &ProcessorAllocationScope,
        additional: usize,
        role: ProcessorAllocationRole,
    ) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.authority
                .as_ref()
                .is_none_or(|authority| authority.same_scope(scope)),
            "workflow table writes used another worker allocation scope; prepare through the owning runtime's bound scope"
        );
        let needed = self
            .entries
            .len()
            .checked_add(additional)
            .context("workflow table entry count overflows")?;
        if needed <= self.entries.capacity() {
            return Ok(());
        }
        let envelope = needed
            .checked_mul(4)
            .context("workflow table capacity envelope overflows")?;
        let mut funding = scope.reserve_external(table_bytes::<K, V>(envelope)?, role)
            .context("admit replacement workflow table capacity before allocation; release Host headroom")?;
        let mut replacement = HashMap::new();
        replacement
            .try_reserve(needed)
            .context("reserve admitted replacement workflow table")?;
        let actual = table_bytes::<K, V>(replacement.capacity())?;
        anyhow::ensure!(
            replacement.capacity() <= envelope && actual <= funding.bytes(),
            "workflow table exposed capacity exceeds its admitted envelope; reject this replacement before moving live entries"
        );
        funding.shrink_to(actual);
        std::mem::swap(&mut self.entries, &mut replacement);
        self.entries.extend(replacement.drain());
        // The original table allocation is actually gone before its lease.
        drop(replacement);
        self.capacity_funding = Some(funding);
        self.authority = Some(scope.clone());
        Ok(())
    }
    fn insert_moved(&mut self, key: K, incoming: FundedEntry<V>) {
        match self.entries.entry(key) {
            Entry::Occupied(mut previous) => {
                // std keeps the original equal key. Its original funding must
                // therefore survive; only the value can be replaced here.
                previous.get_mut().value = incoming.value;
            }
            Entry::Vacant(slot) => {
                slot.insert(incoming);
            }
        }
    }
    pub(super) fn prepare<'a>(
        &'a mut self,
        staged: StagedSessionWrites<K, V>,
    ) -> anyhow::Result<PreparedSessionWrites<'a, K, V>> {
        let missing = staged
            .table
            .entries
            .keys()
            .filter(|key| !self.entries.contains_key(*key))
            .count();
        self.reserve(&staged.scope, missing, ProcessorAllocationRole::History)?;
        Ok(PreparedSessionWrites {
            staged,
            target: self,
        })
    }
}
impl<K: Eq + Hash, V> std::ops::Index<&K> for SessionTable<K, V> {
    type Output = V;
    fn index(&self, key: &K) -> &V {
        &self.entries[key].value
    }
}
pub(crate) struct StagedSessionWrites<K, V> {
    table: SessionTable<K, V>,
    scope: ProcessorAllocationScope,
}
impl<K: Eq + Hash, V> StagedSessionWrites<K, V> {
    pub(super) fn new(scope: &ProcessorAllocationScope) -> Self {
        Self {
            table: SessionTable::default(),
            scope: scope.clone(),
        }
    }
    pub(super) fn append(&mut self, mut other: Self) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.scope.same_scope(&other.scope),
            "cannot merge workflow writes from another allocation authority; prepare all writes through this worker"
        );
        let additional = other
            .table
            .entries
            .keys()
            .filter(|key| !self.table.entries.contains_key(*key))
            .count();
        self.table
            .reserve(&self.scope, additional, ProcessorAllocationRole::Scratch)?;
        for (key, value) in other.table.entries.drain() {
            self.table.insert_moved(key, value);
        }
        Ok(())
    }
    pub(super) fn push(&mut self, prepared: PreparedSessionKey<K>, value: V) -> anyhow::Result<()> {
        let additional = usize::from(!self.table.entries.contains_key(&prepared.key));
        self.table
            .reserve(&self.scope, additional, ProcessorAllocationRole::Scratch)?;
        let PreparedSessionKey { key, funding } = prepared;
        self.table.insert_moved(
            key,
            FundedEntry {
                value,
                _key_funding: funding,
            },
        );
        Ok(())
    }
}
pub(super) struct PreparedSessionWrites<'a, K, V> {
    staged: StagedSessionWrites<K, V>,
    target: &'a mut SessionTable<K, V>,
}
impl<K: Eq + Hash, V> PreparedSessionWrites<'_, K, V> {
    pub(super) fn publish_replacing(self, keep: impl FnMut(&K, &V) -> bool) {
        self.target.retain(keep);
        self.publish();
    }
    pub(super) fn publish(mut self) {
        for (key, value) in self.staged.table.entries.drain() {
            self.target.insert_moved(key, value);
        }
    }
}

impl<V> PreparedSessionWrites<'_, (String, String), V> {
    pub(super) fn publish_state_changes<'a>(
        self,
        session: &str,
        absent: impl IntoIterator<Item = &'a str>,
    ) {
        for name in absent {
            self.target.remove_cell(session, name);
        }
        self.publish();
    }
}

// Composite borrowed lookups do not allocate temporary String keys.
trait CellLookup {
    fn session(&self) -> &str;
    fn cell(&self) -> &str;
}
impl CellLookup for (String, String) {
    fn session(&self) -> &str {
        &self.0
    }
    fn cell(&self) -> &str {
        &self.1
    }
}
struct CellQuery<'a>(&'a str, &'a str);
impl CellLookup for CellQuery<'_> {
    fn session(&self) -> &str {
        self.0
    }
    fn cell(&self) -> &str {
        self.1
    }
}
impl std::hash::Hash for dyn CellLookup + '_ {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.session().hash(state);
        self.cell().hash(state);
    }
}
impl PartialEq for dyn CellLookup + '_ {
    fn eq(&self, other: &Self) -> bool {
        self.session() == other.session() && self.cell() == other.cell()
    }
}
impl Eq for dyn CellLookup + '_ {}
impl<'a> std::borrow::Borrow<dyn CellLookup + 'a> for (String, String) {
    fn borrow(&self) -> &(dyn CellLookup + 'a) {
        self
    }
}
impl<V> SessionTable<(String, String), V> {
    pub(super) fn remove_cell(&mut self, session: &str, cell: &str) -> Option<V> {
        self.entries
            .remove::<dyn CellLookup + '_>(&CellQuery(session, cell))
            .map(|entry| entry.value)
    }
    pub(super) fn get_cell(&self, session: &str, cell: &str) -> Option<&V> {
        self.entries
            .get::<dyn CellLookup + '_>(&CellQuery(session, cell))
            .map(|entry| &entry.value)
    }
}
trait OutputLookup {
    fn session(&self) -> &str;
    fn output(&self) -> &str;
    fn stream(&self) -> &str;
}
impl OutputLookup for (String, String, super::OutputStreamId) {
    fn session(&self) -> &str {
        &self.0
    }
    fn output(&self) -> &str {
        &self.1
    }
    fn stream(&self) -> &str {
        &self.2.0
    }
}
#[cfg(test)]
struct OutputQuery<'a>(&'a str, &'a str, &'a str);
#[cfg(test)]
impl OutputLookup for OutputQuery<'_> {
    fn session(&self) -> &str {
        self.0
    }
    fn output(&self) -> &str {
        self.1
    }
    fn stream(&self) -> &str {
        self.2
    }
}
impl std::hash::Hash for dyn OutputLookup + '_ {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.session().hash(state);
        self.output().hash(state);
        self.stream().hash(state);
    }
}
impl PartialEq for dyn OutputLookup + '_ {
    fn eq(&self, other: &Self) -> bool {
        self.session() == other.session()
            && self.output() == other.output()
            && self.stream() == other.stream()
    }
}
impl Eq for dyn OutputLookup + '_ {}
impl<'a> std::borrow::Borrow<dyn OutputLookup + 'a> for (String, String, super::OutputStreamId) {
    fn borrow(&self) -> &(dyn OutputLookup + 'a) {
        self
    }
}
impl<V> SessionTable<(String, String, super::OutputStreamId), V> {
    #[cfg(test)]
    pub(super) fn get_output(
        &self,
        session: &str,
        output: &str,
        stream: &super::OutputStreamId,
    ) -> Option<&V> {
        self.entries
            .get::<dyn OutputLookup + '_>(&OutputQuery(session, output, &stream.0))
            .map(|entry| &entry.value)
    }
}

#[cfg(test)]
pub(super) fn fixture_scope() -> ProcessorAllocationScope {
    thread_local! {
        static SCOPE: ProcessorAllocationScope = ProcessorAllocationScope::standalone(16 * 1024 * 1024);
    }
    SCOPE.with(Clone::clone)
}

#[cfg(test)]
pub(crate) trait FixtureKey: Eq + Hash + Sized {
    fn copy_for_fixture(
        &self,
        scope: &ProcessorAllocationScope,
    ) -> anyhow::Result<PreparedSessionKey<Self>>;
}
#[cfg(test)]
impl FixtureKey for (String, String) {
    fn copy_for_fixture(
        &self,
        scope: &ProcessorAllocationScope,
    ) -> anyhow::Result<PreparedSessionKey<Self>> {
        PreparedSessionKey::cell(scope, &self.0, &self.1)
    }
}
#[cfg(test)]
impl FixtureKey for (String, String, super::OutputStreamId) {
    fn copy_for_fixture(
        &self,
        scope: &ProcessorAllocationScope,
    ) -> anyhow::Result<PreparedSessionKey<Self>> {
        PreparedSessionKey::output(scope, &self.0, &self.1, &self.2)
    }
}
#[cfg(test)]
pub(super) trait FixtureValue {
    type Owned;
    fn copy_for_fixture(&self, scope: &ProcessorAllocationScope) -> anyhow::Result<Self::Owned>;
}
#[cfg(test)]
impl FixtureValue for onnx_genai_model_io::Value {
    type Owned = super::WorkflowStateValue;
    fn copy_for_fixture(&self, scope: &ProcessorAllocationScope) -> anyhow::Result<Self::Owned> {
        super::WorkflowStateValue::capture(self, scope)
    }
}
#[cfg(test)]
impl FixtureValue for u64 {
    type Owned = u64;
    fn copy_for_fixture(&self, _: &ProcessorAllocationScope) -> anyhow::Result<u64> {
        Ok(*self)
    }
}
#[cfg(test)]
impl FixtureValue for super::turn_transaction::CommittedOutputState {
    type Owned = Self;
    fn copy_for_fixture(&self, scope: &ProcessorAllocationScope) -> anyhow::Result<Self> {
        Ok(Self {
            head: self.head,
            cursor: self.cursor,
            lineage: self.lineage,
            closed: self.closed,
            legacy_event_sequence: self.legacy_event_sequence,
            payload: self
                .payload
                .as_ref()
                .map(|value| value.try_clone(scope))
                .transpose()?,
        })
    }
}
#[cfg(test)]
impl FixtureValue for super::WorkflowStateValue {
    type Owned = Self;
    fn copy_for_fixture(&self, scope: &ProcessorAllocationScope) -> anyhow::Result<Self> {
        self.try_clone(scope)
    }
}
#[cfg(test)]
impl FixtureValue for i32 {
    type Owned = u64;
    fn copy_for_fixture(&self, _: &ProcessorAllocationScope) -> anyhow::Result<u64> {
        Ok(u64::try_from(*self)?)
    }
}
#[cfg(test)]
impl<K: FixtureKey, V> SessionTable<K, V> {
    pub(super) fn seed_fixture<T: FixtureValue<Owned = V>>(
        &mut self,
        key: K,
        value: T,
        scope: &ProcessorAllocationScope,
    ) {
        let mut writes = StagedSessionWrites::new(scope);
        writes
            .push(
                key.copy_for_fixture(scope).unwrap(),
                value.copy_for_fixture(scope).unwrap(),
            )
            .unwrap();
        self.prepare(writes).unwrap().publish();
    }
}
#[cfg(test)]
pub(super) fn fixture_value<T: FixtureValue<Owned = super::WorkflowStateValue>>(
    value: T,
) -> super::WorkflowStateValue {
    value.copy_for_fixture(&fixture_scope()).unwrap()
}

#[cfg(test)]
pub(super) fn fixture_table<K: FixtureKey, V: FixtureValue>(
    entries: impl IntoIterator<Item = (K, V)>,
    scope: &ProcessorAllocationScope,
) -> SessionTable<K, V::Owned> {
    let mut staged = StagedSessionWrites::new(scope);
    for (key, value) in entries {
        staged
            .push(
                key.copy_for_fixture(scope).unwrap(),
                value.copy_for_fixture(scope).unwrap(),
            )
            .unwrap();
    }
    let mut table = SessionTable::default();
    table.prepare(staged).unwrap().publish();
    table
}

#[cfg(test)]
mod tests {
    use super::*;
    use onnx_runtime_memory_api::Tier;
    fn write(
        scope: &ProcessorAllocationScope,
        value: u64,
    ) -> anyhow::Result<StagedSessionWrites<(String, String), u64>> {
        let mut writes = StagedSessionWrites::new(scope);
        writes.push(PreparedSessionKey::cell(scope, "session", "cell")?, value)?;
        Ok(writes)
    }
    #[test]
    fn occupied_updates_keep_real_original_keys_and_refund_new_key_copies() -> anyhow::Result<()> {
        let scope = ProcessorAllocationScope::standalone(1024 * 1024);
        let mut table = SessionTable::default();
        table.prepare(write(&scope, 1)?)?.publish();
        let old_key = table.entries.keys().next().unwrap();
        let original = (old_key.0.as_ptr(), old_key.1.as_ptr());
        let baseline = scope.memory_governor().used(Tier::Host);
        let original_capacity = table.capacity();
        for value in 2..5 {
            let staged = write(&scope, value)?;
            let fresh = staged.table.entries.keys().next().unwrap();
            assert_ne!(
                original.0,
                fresh.0.as_ptr(),
                "both nonempty key allocations are live"
            );
            assert_ne!(original.1, fresh.1.as_ptr());
            assert!(scope.memory_governor().used(Tier::Host) > baseline);
            table.prepare(staged)?.publish();
            let key = table.entries.keys().next().unwrap();
            assert_eq!(original, (key.0.as_ptr(), key.1.as_ptr()));
            assert_eq!(table.get(key), Some(&value));
            assert_eq!(
                table.capacity(),
                original_capacity,
                "occupied updates must not allocate new bucket backing"
            );
            assert_eq!(scope.memory_governor().used(Tier::Host), baseline);
        }
        let capacity = table.capacity();
        table.clear();
        assert_eq!(table.capacity(), capacity);
        assert!(table.retained_capacity_bytes() > 0);
        assert_eq!(
            scope.memory_governor().used(Tier::Host),
            table.retained_capacity_bytes()
        );
        drop(table);
        assert_eq!(scope.memory_governor().used(Tier::Host), 0);
        Ok(())
    }
    #[test]
    fn later_table_admission_failure_keeps_earlier_real_capacity_funded() -> anyhow::Result<()> {
        let scope = ProcessorAllocationScope::standalone(1024 * 1024);
        let mut first = SessionTable::default();
        let mut second = SessionTable::default();
        let a = write(&scope, 1)?;
        let b = write(&scope, 2)?;
        let pending = first.prepare(a)?;
        assert!(pending.target.capacity() > 0);
        let blocker = scope.reserve_external(
            scope.memory_governor().available(Tier::Host),
            ProcessorAllocationRole::Scratch,
        )?;
        assert!(second.prepare(b).is_err());
        drop(blocker);
        drop(pending);
        assert!(first.is_empty());
        assert!(first.capacity() > 0);
        assert!(second.is_empty());
        assert_eq!(second.capacity(), 0);
        assert!(first.retained_capacity_bytes() > 0);
        assert_eq!(
            scope.memory_governor().used(Tier::Host),
            first.retained_capacity_bytes()
        );
        first.clear();
        assert!(first.retained_capacity_bytes() > 0);
        assert_eq!(
            scope.memory_governor().used(Tier::Host),
            first.retained_capacity_bytes()
        );
        drop(first);
        drop(second);
        assert_eq!(scope.memory_governor().used(Tier::Host), 0);
        Ok(())
    }
    #[test]
    fn zero_payload_empty_names_still_pay_for_allocated_table_capacity() -> anyhow::Result<()> {
        let scope = ProcessorAllocationScope::standalone(1024 * 1024);
        let mut table = SessionTable::default();
        let mut staged = StagedSessionWrites::new(&scope);
        staged.push(PreparedSessionKey::cell(&scope, "", "")?, 0u64)?;
        table.prepare(staged)?.publish();
        assert_eq!(table.get(&(String::new(), String::new())), Some(&0));
        assert!(table.capacity() > 0);
        assert!(scope.memory_governor().used(Tier::Host) > 0);
        drop(table);
        assert_eq!(scope.memory_governor().used(Tier::Host), 0);
        Ok(())
    }
    #[test]
    fn borrowed_queries_match_owned_composite_key_hashes_without_new_admissions()
    -> anyhow::Result<()> {
        let scope = ProcessorAllocationScope::standalone(1024 * 1024);
        let mut cells = SessionTable::default();
        cells.prepare(write(&scope, 7)?)?.publish();
        let mut outputs = SessionTable::default();
        let mut writes = StagedSessionWrites::new(&scope);
        let stream = super::super::OutputStreamId("stream-λ".into());
        writes.push(
            PreparedSessionKey::output(&scope, "session", "output-λ", &stream)?,
            9u64,
        )?;
        outputs.prepare(writes)?.publish();
        let charged = scope.memory_governor().used(Tier::Host);
        assert_eq!(cells.get_cell("session", "cell"), Some(&7));
        assert_eq!(cells.get_cell("other", "cell"), None);
        assert_eq!(outputs.get_output("session", "output-λ", &stream), Some(&9));
        assert_eq!(outputs.get_output("other", "output-λ", &stream), None);
        assert_eq!(scope.memory_governor().used(Tier::Host), charged);
        assert_eq!(cells.remove_cell("session", "cell"), Some(7));
        assert!(cells.get_cell("session", "cell").is_none());
        drop(cells);
        drop(outputs);
        assert_eq!(scope.memory_governor().used(Tier::Host), 0);
        Ok(())
    }
}
