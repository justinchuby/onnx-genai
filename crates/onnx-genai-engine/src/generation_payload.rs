//! Immutable result payloads backed by admitted primitive arrays. Shared views
//! retain the complete physical owner and its funding until the last view drops.
use crate::{
    ProcessorAllocationRole, ProcessorAllocationScope, ProcessorArray, ProcessorElement, TokenId,
};
use anyhow::Context as _;
use std::{ops::Range, sync::Arc};

trait PayloadBacking<T: ProcessorElement>: Send + Sync {
    fn as_slice(&self) -> &[T];
    fn capacity(&self) -> usize;
    fn is_array(&self) -> bool;
    fn array_mut(&mut self) -> Option<&mut ProcessorArray<T>>;
    #[cfg(feature = "native-backend")]
    fn require_backing_release(&self);
}
impl<T: ProcessorElement> PayloadBacking<T> for ProcessorArray<T> {
    #[cfg(feature = "native-backend")]
    fn require_backing_release(&self) {
        ProcessorArray::require_backing_release(self);
    }

    fn as_slice(&self) -> &[T] {
        ProcessorArray::as_slice(self)
    }
    fn capacity(&self) -> usize {
        self.len()
    }
    fn is_array(&self) -> bool {
        true
    }
    fn array_mut(&mut self) -> Option<&mut ProcessorArray<T>> {
        Some(self)
    }
}
#[cfg(feature = "native-backend")]
impl<T: ProcessorElement> PayloadBacking<T>
    for crate::native_file_publication::NativeFilePayload<ProcessorArray<T>>
{
    fn as_slice(&self) -> &[T] {
        self.get().as_slice()
    }
    fn capacity(&self) -> usize {
        self.get().len()
    }
    // Imported views are immutable. A later builder creates its own new array.
    fn is_array(&self) -> bool {
        false
    }
    fn array_mut(&mut self) -> Option<&mut ProcessorArray<T>> {
        None
    }
    fn require_backing_release(&self) {
        self.get().require_backing_release();
    }
}
// A new output wrapper owns only a new candidate. Old snapshots retain their
// original wrapper/decision; no read-only capture is relabelled provisional.
#[cfg(feature = "native-backend")]
struct OutputArray<T: ProcessorElement> {
    array: ProcessorArray<T>,
    lease: crate::output_transaction::OutputReadLease,
}
#[cfg(feature = "native-backend")]
impl<T: ProcessorElement> Drop for OutputArray<T> {
    fn drop(&mut self) {
        if self.lease.is_pending() {
            self.array.require_backing_release();
        }
    }
}
#[cfg(feature = "native-backend")]
impl<T: ProcessorElement> PayloadBacking<T> for OutputArray<T> {
    fn as_slice(&self) -> &[T] {
        self.array.as_slice()
    }
    fn capacity(&self) -> usize {
        self.array.len()
    }
    fn is_array(&self) -> bool {
        true
    }
    fn array_mut(&mut self) -> Option<&mut ProcessorArray<T>> {
        Some(&mut self.array)
    }
    fn require_backing_release(&self) {
        self.array.require_backing_release();
    }
}
type FreshPayload<T> = (
    Arc<dyn PayloadBacking<T>>,
    Option<Arc<crate::ProcessorExternalAdmission>>,
);
fn fresh_payload<T: ProcessorElement>(
    candidate: crate::processor_memory::PendingProcessorArray<T>,
    scope: &ProcessorAllocationScope,
) -> anyhow::Result<FreshPayload<T>> {
    #[cfg(feature = "native-backend")]
    if let Some(lease) = crate::output_transaction::current(scope)? {
        let metadata = scope.reserve_external(
            crate::shared_owner::arc_allocation_bytes::<OutputArray<T>>()?,
            ProcessorAllocationRole::SemanticState,
        ).context("admit actual provisional output owner before allocating its Arc; release retained output or increase Host/process metadata headroom")?;
        return Ok((
            Arc::new(OutputArray {
                array: candidate.publish(),
                lease,
            }),
            Some(Arc::new(metadata)),
        ));
    }
    #[cfg(not(feature = "native-backend"))]
    let _ = scope;
    Ok((Arc::new(candidate.publish()), None))
}
/// An actual third-party String, not an unused allocation standing in for it.
/// Payload drops before the real process/authority admission is refunded.
struct AdmittedString {
    data: String,
    admission: Arc<crate::ProcessorExternalAdmission>,
}
impl PayloadBacking<u8> for AdmittedString {
    #[cfg(feature = "native-backend")]
    fn require_backing_release(&self) {
        // Actual String backing and its admission already retire at last drop.
    }

    fn as_slice(&self) -> &[u8] {
        self.data.as_bytes()
    }
    fn capacity(&self) -> usize {
        self.data.capacity()
    }
    fn is_array(&self) -> bool {
        false
    }
    fn array_mut(&mut self) -> Option<&mut ProcessorArray<u8>> {
        None
    }
}

struct SharedPayload<T: ProcessorElement> {
    data: Option<Arc<dyn PayloadBacking<T>>>,
    read_metadata: Option<Arc<crate::ProcessorExternalAdmission>>,
    start: usize,
    length: usize,
}
impl<T: ProcessorElement> Clone for SharedPayload<T> {
    fn clone(&self) -> Self {
        Self {
            data: self.data.clone(),
            read_metadata: self.read_metadata.clone(),
            start: self.start,
            length: self.length,
        }
    }
}
impl<T: ProcessorElement> SharedPayload<T> {
    fn empty() -> Self {
        Self {
            data: None,
            read_metadata: None,
            start: 0,
            length: 0,
        }
    }
    fn as_slice(&self) -> &[T] {
        self.data.as_ref().map_or(&[], |data| {
            &data.as_slice()[self.start..self.start + self.length]
        })
    }
    fn slice(&self, range: Range<usize>) -> anyhow::Result<Self> {
        anyhow::ensure!(
            range.start <= range.end && range.end <= self.length,
            "output payload slice {}..{} exceeds its {}-element logical view; select a valid output range",
            range.start,
            range.end,
            self.length
        );
        Ok(Self {
            data: self.data.clone(),
            read_metadata: self.read_metadata.clone(),
            start: self.start + range.start,
            length: range.end - range.start,
        })
    }
}

struct PayloadBuilder<T: ProcessorElement> {
    data: Option<Arc<dyn PayloadBacking<T>>>,
    read_metadata: Option<Arc<crate::ProcessorExternalAdmission>>,
    start: usize,
    revision: u64,
    identity: Arc<()>,
    length: usize,
    limit: usize,
    role: ProcessorAllocationRole,
    scope: ProcessorAllocationScope,
}
struct PreparedAppend<T: ProcessorElement> {
    replacement: Option<crate::processor_memory::PendingProcessorArray<T>>,
    identity: Arc<()>,
    baseline_revision: u64,
    baseline_length: usize,
    baseline_capacity: usize,
    additional: usize,
}
impl<T: ProcessorElement> PayloadBuilder<T> {
    fn new(scope: ProcessorAllocationScope, limit: usize, role: ProcessorAllocationRole) -> Self {
        Self {
            data: None,
            read_metadata: None,
            start: 0,
            revision: 0,
            identity: Arc::new(()),
            length: 0,
            limit,
            role,
            scope,
        }
    }
    fn as_slice(&self) -> &[T] {
        self.data.as_ref().map_or(&[], |data| {
            &data.as_slice()[self.start..self.start + self.length]
        })
    }
    fn prepare_append(&self, additional: usize) -> anyhow::Result<PreparedAppend<T>> {
        let required = self
            .length
            .checked_add(additional)
            .context("generation payload length overflows address space; shorten the output")?;
        anyhow::ensure!(
            required <= self.limit,
            "generation payload needs {required} elements, exceeding its explicit {}-element output limit; shorten output or increase the declared limit",
            self.limit
        );
        let capacity = self.capacity();
        let copy_on_write = additional > 0
            && self.data.as_ref().is_some_and(|data| {
                self.start != 0 || !data.is_array() || Arc::strong_count(data) != 1
            });
        let replacement = if required > capacity || copy_on_write {
            let next = if required > capacity {
                required.max(if capacity == 0 {
                    32.min(self.limit)
                } else {
                    capacity.saturating_mul(2).min(self.limit)
                })
            } else {
                capacity.min(self.limit).max(required)
            };
            let mut candidate=self.scope.allocate(next,self.role).with_context(||format!("admit generation payload growth from {capacity} to {next} elements while keeping its old owner; release retained results or increase Host headroom"))?;
            candidate.as_mut_slice()[..self.length].copy_from_slice(self.as_slice());
            Some(crate::processor_memory::PendingProcessorArray::new(
                candidate,
            ))
        } else {
            None
        };
        Ok(PreparedAppend {
            replacement,
            identity: self.identity.clone(),
            baseline_revision: self.revision,
            baseline_length: self.length,
            baseline_capacity: capacity,
            additional,
        })
    }
    fn capacity(&self) -> usize {
        self.data
            .as_ref()
            .map_or(0, |data| data.capacity() - self.start)
    }
    fn commit_append(&mut self, prepared: PreparedAppend<T>, values: &[T]) -> anyhow::Result<()> {
        anyhow::ensure!(
            Arc::ptr_eq(&prepared.identity, &self.identity)
                && prepared.baseline_revision == self.revision
                && prepared.baseline_length == self.length
                && prepared.baseline_capacity == self.capacity()
                && values.len() <= prepared.additional,
            "generation payload append proof is stale, belongs to another owner, or does not admit this output length; prepare all output owners before publishing a token"
        );
        let next_revision = self.revision.checked_add(1).context(
            "generation payload mutation counter overflow; start a fresh output builder",
        )?;
        let needed = self.length + values.len();
        if let Some(mut candidate) = prepared.replacement {
            candidate.as_mut_slice()[self.length..needed].copy_from_slice(values);
            let backing = fresh_payload(candidate, &self.scope)?;
            self.data = Some(backing.0);
            self.read_metadata = backing.1;
            self.start = 0;
        } else if !values.is_empty() {
            Arc::get_mut(self.data.as_mut().context("prepared generation payload lost its backing; report this invariant failure")?).context("generation payload acquired a shared view after write preparation; prepare after capturing snapshots and before native execution")?.array_mut().context("prepared output no longer has writable admitted array backing; prepare this owner again before native execution")?.as_mut_slice()[self.start+self.length..self.start+needed].copy_from_slice(values);
        }
        self.length = needed;
        self.revision = next_revision;
        Ok(())
    }
    fn snapshot(&self) -> SharedPayload<T> {
        SharedPayload {
            data: self.data.clone(),
            read_metadata: self.read_metadata.clone(),
            start: self.start,
            length: self.length,
        }
    }
    fn from_snapshot(
        scope: ProcessorAllocationScope,
        snapshot: SharedPayload<T>,
        limit: usize,
        role: ProcessorAllocationRole,
    ) -> anyhow::Result<Self> {
        anyhow::ensure!(
            snapshot.length <= limit,
            "output snapshot has {} elements, exceeding its {limit}-element builder limit; increase the explicit output limit",
            snapshot.length
        );
        Ok(Self {
            data: snapshot.data,
            read_metadata: snapshot.read_metadata,
            start: snapshot.start,
            revision: 0,
            identity: Arc::new(()),
            length: snapshot.length,
            limit,
            role,
            scope,
        })
    }
    fn truncate(&mut self, length: usize) -> anyhow::Result<()> {
        let revision = self.revision.checked_add(1).context(
            "generation payload mutation counter overflow; start a fresh output builder",
        )?;
        self.length = self.length.min(length);
        self.revision = revision;
        Ok(())
    }

    fn append(&mut self, values: &[T]) -> anyhow::Result<()> {
        let prepared = self.prepare_append(values.len())?;
        self.commit_append(prepared, values)
    }
    fn freeze(self) -> SharedPayload<T> {
        SharedPayload {
            data: self.data,
            read_metadata: self.read_metadata,
            start: self.start,
            length: self.length,
        }
    }
}

/// Private newly allocated token candidate, never an old shared capture.
#[must_use = "keep new token candidates pending through aggregate validation"]
#[cfg(feature = "native-backend")]
pub(crate) struct PendingTokenIds(Option<TokenIds>);
#[cfg(feature = "native-backend")]
impl PendingTokenIds {
    pub(crate) fn new(tokens: TokenIds) -> Self {
        Self(Some(tokens))
    }
    pub(crate) fn publish(mut self) -> TokenIds {
        self.0.take().expect("token candidate publishes once")
    }
}
#[cfg(feature = "native-backend")]
impl std::ops::Deref for PendingTokenIds {
    type Target = TokenIds;
    fn deref(&self) -> &TokenIds {
        self.0
            .as_ref()
            .expect("pending token candidate remains owned")
    }
}
#[cfg(feature = "native-backend")]
impl Drop for PendingTokenIds {
    fn drop(&mut self) {
        if let Some(tokens) = &self.0 {
            tokens.require_backing_release();
        }
    }
}
/// An immutable contiguous token-ID view. Cloning or slicing shares the actual
/// allocation; a short view retains its full original capacity and funding.
#[derive(Clone)]
pub struct TokenIds(SharedPayload<TokenId>);
impl TokenIds {
    #[cfg(feature = "native-backend")]
    pub(crate) fn require_backing_release(&self) {
        if let Some(data) = &self.0.data {
            data.require_backing_release();
        }
    }
    #[cfg(feature = "native-backend")]
    pub(crate) fn shares_backing(&self, other: &Self) -> bool {
        match (&self.0.data, &other.0.data) {
            (None, None) => true,
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            _ => false,
        }
    }

    #[cfg(any(feature = "native-backend", test))]
    pub(crate) fn retained_capacity_bytes(&self) -> usize {
        self.0
            .data
            .as_ref()
            .map_or(0, |data| data.capacity() * std::mem::size_of::<TokenId>())
    }
    /// Transfer an already admitted complete token buffer without copying or
    /// releasing its original allocation authority.
    #[cfg(feature = "native-backend")]
    pub(crate) fn from_owned_array(data: ProcessorArray<TokenId>) -> Self {
        let length = data.len();
        Self(SharedPayload {
            data: Some(Arc::new(data)),
            read_metadata: None,
            start: 0,
            length,
        })
    }
    #[cfg(feature = "native-backend")]
    pub(crate) fn from_read_array(
        data: ProcessorArray<TokenId>,
        publication: crate::native_file_publication::NativeFileReadLease,
        scope: &ProcessorAllocationScope,
    ) -> anyhow::Result<Self> {
        let length = data.len();
        let payload =
            crate::native_file_publication::NativeFilePayload::new(data, Some(publication.clone()));
        publication.verify_scope(scope)?;
        if length == 0 {
            return Ok(Self::empty());
        }
        let metadata = scope.reserve_external(
            crate::shared_owner::arc_allocation_bytes::<crate::native_file_publication::NativeFilePayload<ProcessorArray<TokenId>>>()?,
            ProcessorAllocationRole::SemanticState,
        ).context("admit actual Native file token-owner wrapper before its allocation; release Host/process metadata headroom")?;
        Ok(Self(SharedPayload {
            data: Some(Arc::new(payload)),
            read_metadata: Some(Arc::new(metadata)),
            start: 0,
            length,
        }))
    }
    pub fn empty() -> Self {
        Self(SharedPayload::empty())
    }
    pub fn as_slice(&self) -> &[TokenId] {
        self.0.as_slice()
    }
    pub fn slice(&self, range: Range<usize>) -> anyhow::Result<Self> {
        self.0.slice(range).map(Self)
    }
    pub fn copy_from(
        scope: ProcessorAllocationScope,
        tokens: &[TokenId],
        role: ProcessorAllocationRole,
    ) -> anyhow::Result<Self> {
        let mut builder = TokenIdsBuilder::new(scope, tokens.len(), role);
        builder.append(tokens)?;
        Ok(builder.freeze())
    }
    pub fn copy_from_slices(
        scope: ProcessorAllocationScope,
        first: &[TokenId],
        second: &[TokenId],
        role: ProcessorAllocationRole,
    ) -> anyhow::Result<Self> {
        let length = first
            .len()
            .checked_add(second.len())
            .context("combined token output length overflows; shorten prompt or generation")?;
        if length == 0 {
            return Ok(Self::empty());
        }
        let mut data=crate::processor_memory::PendingProcessorArray::new(scope.allocate::<TokenId>(length,role).context("admit the complete contiguous prompt/generated token owner before copying; release retained results or increase Host headroom")?);
        data.as_mut_slice()[..first.len()].copy_from_slice(first);
        data.as_mut_slice()[first.len()..].copy_from_slice(second);
        let (data, metadata) = fresh_payload(data, &scope)?;
        Ok(Self(SharedPayload {
            data: Some(data),
            read_metadata: metadata,
            start: 0,
            length,
        }))
    }

    pub fn from_i64_value(
        scope: ProcessorAllocationScope,
        value: &onnx_genai_ort::Value,
        output: &str,
        role: ProcessorAllocationRole,
    ) -> anyhow::Result<Self> {
        anyhow::ensure!(
            value.dtype() == onnx_genai_ort::DataType::Int64,
            "generation output '{output}' has dtype {:?}, expected Int64 token IDs; repair its declared graph output contract",
            value.dtype()
        );
        let length = value.numel();
        let expected = length
            .checked_mul(std::mem::size_of::<i64>())
            .context("generation token tensor byte count overflow; emit an addressable output")?;
        let bytes=value.as_raw_bytes().with_context(||format!("borrow generation token output '{output}' on Host; preserve the existing host-output binding or explicitly transfer device output before materialization"))?;
        anyhow::ensure!(
            bytes.len() == expected,
            "generation output '{output}' has {} bytes for {length} Int64 IDs ({expected} required); repair its shape/storage contract",
            bytes.len()
        );
        if length == 0 {
            return Ok(Self::empty());
        }
        let mut data=crate::processor_memory::PendingProcessorArray::new(scope.allocate::<TokenId>(length,role).with_context(||format!("admit output '{output}' token IDs before materialization; release retained results or increase Host headroom"))?);
        for (index, (destination, source)) in data
            .as_mut_slice()
            .iter_mut()
            .zip(bytes.chunks_exact(std::mem::size_of::<i64>()))
            .enumerate()
        {
            let raw=i64::from_ne_bytes(source.try_into().context("Int64 token output chunk lost its validated width; report this storage invariant failure")?);
            *destination=TokenId::try_from(raw).with_context(||format!("generation output '{output}' token {index} has out-of-range ID {raw}; emit representable uint32 tokenizer IDs"))?;
        }
        let (data, metadata) = fresh_payload(data, &scope)?;
        Ok(Self(SharedPayload {
            data: Some(data),
            read_metadata: metadata,
            start: 0,
            length,
        }))
    }
    pub fn truncate(&mut self, length: usize) {
        self.0.length = self.0.length.min(length);
    }
    pub fn clear(&mut self) {
        *self = Self::empty();
    }
}
impl Default for TokenIds {
    fn default() -> Self {
        Self::empty()
    }
}
impl std::ops::Deref for TokenIds {
    type Target = [TokenId];
    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}
impl AsRef<[TokenId]> for TokenIds {
    fn as_ref(&self) -> &[TokenId] {
        self.as_slice()
    }
}
impl<Rhs: AsRef<[TokenId]> + ?Sized> PartialEq<Rhs> for TokenIds {
    fn eq(&self, other: &Rhs) -> bool {
        self.as_slice() == other.as_ref()
    }
}
impl Eq for TokenIds {}
impl std::fmt::Debug for TokenIds {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.as_slice().fmt(f)
    }
}
impl serde::Serialize for TokenIds {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serde::Serialize::serialize(self.as_slice(), serializer)
    }
}

impl PartialEq<TokenIds> for Vec<TokenId> {
    fn eq(&self, other: &TokenIds) -> bool {
        self.as_slice() == other.as_slice()
    }
}
impl<const N: usize> PartialEq<TokenIds> for [TokenId; N] {
    fn eq(&self, other: &TokenIds) -> bool {
        self.as_slice() == other.as_slice()
    }
}
impl<'a> IntoIterator for &'a TokenIds {
    type Item = &'a TokenId;
    type IntoIter = std::slice::Iter<'a, TokenId>;
    fn into_iter(self) -> Self::IntoIter {
        self.as_slice().iter()
    }
}
pub struct TokenIdsIntoIter {
    owner: TokenIds,
    range: Range<usize>,
}
impl Iterator for TokenIdsIntoIter {
    type Item = TokenId;
    fn next(&mut self) -> Option<TokenId> {
        self.range.next().map(|index| self.owner.as_slice()[index])
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.range.size_hint()
    }
}
impl DoubleEndedIterator for TokenIdsIntoIter {
    fn next_back(&mut self) -> Option<TokenId> {
        self.range
            .next_back()
            .map(|index| self.owner.as_slice()[index])
    }
}
impl ExactSizeIterator for TokenIdsIntoIter {}
impl std::iter::FusedIterator for TokenIdsIntoIter {}
impl IntoIterator for TokenIds {
    type Item = TokenId;
    type IntoIter = TokenIdsIntoIter;
    fn into_iter(self) -> Self::IntoIter {
        let length = self.len();
        TokenIdsIntoIter {
            owner: self,
            range: 0..length,
        }
    }
}

/// A prepared append owns any replacement allocation separately from the live
/// builder. Dropping it before commit releases every candidate payload grant.
pub struct PreparedTokenAppend(PreparedAppend<TokenId>);
pub struct TokenIdsBuilder(PayloadBuilder<TokenId>);
impl TokenIdsBuilder {
    pub fn new(
        scope: ProcessorAllocationScope,
        limit: usize,
        role: ProcessorAllocationRole,
    ) -> Self {
        Self(PayloadBuilder::new(scope, limit, role))
    }
    pub fn as_slice(&self) -> &[TokenId] {
        self.0.as_slice()
    }
    pub fn snapshot(&self) -> TokenIds {
        TokenIds(self.0.snapshot())
    }
    pub fn from_snapshot(
        scope: ProcessorAllocationScope,
        snapshot: TokenIds,
        limit: usize,
        role: ProcessorAllocationRole,
    ) -> anyhow::Result<Self> {
        PayloadBuilder::from_snapshot(scope, snapshot.0, limit, role).map(Self)
    }
    pub fn truncate(&mut self, length: usize) -> anyhow::Result<()> {
        self.0.truncate(length)
    }
    pub fn push(&mut self, token: TokenId) -> anyhow::Result<()> {
        self.append(&[token])
    }
    pub fn prepare_append(&self, additional: usize) -> anyhow::Result<PreparedTokenAppend> {
        self.0.prepare_append(additional).map(PreparedTokenAppend)
    }
    pub fn commit_append(
        &mut self,
        prepared: PreparedTokenAppend,
        tokens: &[TokenId],
    ) -> anyhow::Result<()> {
        self.0.commit_append(prepared.0, tokens)
    }
    pub fn append(&mut self, tokens: &[TokenId]) -> anyhow::Result<()> {
        self.0.append(tokens)
    }
    pub fn freeze(self) -> TokenIds {
        TokenIds(self.0.freeze())
    }
}

impl std::ops::Deref for TokenIdsBuilder {
    type Target = [TokenId];
    fn deref(&self) -> &[TokenId] {
        self.as_slice()
    }
}

/// Initialized binary payload. UTF-8 is checked only when explicitly promoting
/// this owner to Utf8Text; partial decoder scalars remain representable here.
#[derive(Clone)]
pub struct OwnedBytes(SharedPayload<u8>);
impl OwnedBytes {
    pub fn empty() -> Self {
        Self(SharedPayload::empty())
    }
    pub fn as_slice(&self) -> &[u8] {
        self.0.as_slice()
    }
    pub fn slice(&self, range: Range<usize>) -> anyhow::Result<Self> {
        self.0.slice(range).map(Self)
    }
    pub fn copy_from(
        scope: ProcessorAllocationScope,
        bytes: &[u8],
        role: ProcessorAllocationRole,
    ) -> anyhow::Result<Self> {
        let mut builder = OwnedBytesBuilder::new(scope, bytes.len(), role);
        builder.append(bytes)?;
        Ok(builder.freeze())
    }
}
impl Default for OwnedBytes {
    fn default() -> Self {
        Self::empty()
    }
}
impl std::ops::Deref for OwnedBytes {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        self.as_slice()
    }
}
impl AsRef<[u8]> for OwnedBytes {
    fn as_ref(&self) -> &[u8] {
        self.as_slice()
    }
}
impl<Rhs: AsRef<[u8]> + ?Sized> PartialEq<Rhs> for OwnedBytes {
    fn eq(&self, other: &Rhs) -> bool {
        self.as_slice() == other.as_ref()
    }
}
impl Eq for OwnedBytes {}
impl std::fmt::Debug for OwnedBytes {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.as_slice().fmt(f)
    }
}
pub struct PreparedBytesAppend(PreparedAppend<u8>);
pub struct OwnedBytesBuilder(PayloadBuilder<u8>);
impl OwnedBytesBuilder {
    pub fn new(
        scope: ProcessorAllocationScope,
        max_bytes: usize,
        role: ProcessorAllocationRole,
    ) -> Self {
        Self(PayloadBuilder::new(scope, max_bytes, role))
    }
    /// Admit and initialize the actual destination before an external decoder
    /// fills it. No unused allocation is created as a stand-in for another Vec.
    pub fn with_length(
        scope: ProcessorAllocationScope,
        length: usize,
        max_bytes: usize,
        role: ProcessorAllocationRole,
    ) -> anyhow::Result<Self> {
        anyhow::ensure!(
            length <= max_bytes,
            "binary destination length {length} exceeds its {max_bytes}-byte limit; increase the explicit bound or decode a smaller payload"
        );
        let data: Option<Arc<dyn PayloadBacking<u8>>> = if length == 0 {
            None
        } else {
            Some(Arc::new(scope.allocate::<u8>(length, role)?))
        };
        Ok(Self(PayloadBuilder {
            data,
            read_metadata: None,
            start: 0,
            revision: 0,
            identity: Arc::new(()),
            length,
            limit: max_bytes,
            role,
            scope,
        }))
    }
    pub fn as_slice(&self) -> &[u8] {
        self.0.as_slice()
    }
    /// Only a genuinely unique initialized array is writable. Shared or opaque
    /// immutable backing must first be replaced through admitted COW append or
    /// an explicit new destination; no hidden allocation occurs in this method.
    pub fn try_as_mut_slice(&mut self) -> anyhow::Result<&mut [u8]> {
        let revision =
            self.0.revision.checked_add(1).context(
                "binary destination mutation counter overflow; allocate a new destination",
            )?;
        if self.0.length == 0 {
            self.0.revision = revision;
            return Ok(&mut []);
        }
        let start = self.0.start;
        let end = start + self.0.length;
        let data=Arc::get_mut(self.0.data.as_mut().context("nonempty binary destination lost its backing; allocate a new admitted destination")?).context("binary destination shares its physical owner with a readonly snapshot; allocate a new admitted destination before writing")?;
        let array=data.array_mut().context("binary destination is backed by immutable external data; allocate a new admitted destination before writing")?;
        self.0.revision = revision;
        Ok(&mut array.as_mut_slice()[start..end])
    }
    pub fn prepare_append(&self, additional: usize) -> anyhow::Result<PreparedBytesAppend> {
        self.0.prepare_append(additional).map(PreparedBytesAppend)
    }
    pub fn commit_append(
        &mut self,
        prepared: PreparedBytesAppend,
        bytes: &[u8],
    ) -> anyhow::Result<()> {
        self.0.commit_append(prepared.0, bytes)
    }
    pub fn append(&mut self, bytes: &[u8]) -> anyhow::Result<()> {
        self.0.append(bytes)
    }
    pub fn snapshot(&self) -> OwnedBytes {
        OwnedBytes(self.0.snapshot())
    }
    pub fn from_snapshot(
        scope: ProcessorAllocationScope,
        snapshot: OwnedBytes,
        max_bytes: usize,
        role: ProcessorAllocationRole,
    ) -> anyhow::Result<Self> {
        PayloadBuilder::from_snapshot(scope, snapshot.0, max_bytes, role).map(Self)
    }
    pub fn truncate(&mut self, bytes: usize) -> anyhow::Result<()> {
        self.0.truncate(bytes)
    }
    pub fn clear(&mut self) -> anyhow::Result<()> {
        self.0.truncate(0)
    }
    pub fn freeze(self) -> OwnedBytes {
        OwnedBytes(self.0.freeze())
    }
}

/// Immutable valid UTF-8 with retained allocation funding. No mutable byte view
/// or ungoverned String/Vec conversion is exposed by this owner.
#[derive(Clone)]
pub struct Utf8Text(SharedPayload<u8>);
impl Utf8Text {
    #[cfg(test)]
    pub(crate) fn retained_capacity_bytes(&self) -> usize {
        self.0.data.as_ref().map_or(0, |data| data.capacity())
    }
    pub fn empty() -> Self {
        Self(SharedPayload::empty())
    }
    pub fn from_bytes(bytes: OwnedBytes) -> anyhow::Result<Self> {
        std::str::from_utf8(bytes.as_slice()).context(
            "cannot promote binary payload to UTF-8; complete pending scalars or use its byte view",
        )?;
        Ok(Self(bytes.0))
    }
    pub fn as_bytes_owner(&self) -> OwnedBytes {
        OwnedBytes(self.0.clone())
    }
    pub fn into_bytes(self) -> OwnedBytes {
        OwnedBytes(self.0)
    }
    pub fn as_str(&self) -> &str {
        // SAFETY: only Utf8TextBuilder can create nonempty text. It writes valid
        // str values at UTF-8 boundaries; slicing validates both boundaries.
        unsafe { std::str::from_utf8_unchecked(self.0.as_slice()) }
    }
    pub fn slice(&self, range: Range<usize>) -> anyhow::Result<Self> {
        self.as_str().get(range.clone()).context(
            "UTF-8 output slice is out of bounds or splits a code point; use valid byte boundaries",
        )?;
        self.0.slice(range).map(Self)
    }
    /// Run an opaque String producer only after real authority/process capacity
    /// is held. The caller supplies a checked canonical payload bound; arbitrary
    /// third-party internal heap bookkeeping is not thereby claimed as governed.
    pub fn produce<F>(
        scope: &ProcessorAllocationScope,
        bytes: u64,
        role: ProcessorAllocationRole,
        producer: F,
    ) -> anyhow::Result<Self>
    where
        F: FnOnce() -> anyhow::Result<String>,
    {
        let admission = scope.reserve_external(bytes, role)?;
        let text = producer()?;
        Self::from_admitted_string(text, admission)
    }
    pub(crate) fn from_admitted_string(
        text: String,
        admission: crate::ProcessorExternalAdmission,
    ) -> anyhow::Result<Self> {
        // Keep backing before funding in one owner even on bound-check errors.
        let mut owner = (text, admission);
        let retained_bytes = u64::try_from(owner.0.capacity())?;
        anyhow::ensure!(
            retained_bytes <= owner.1.bytes(),
            "canonical UTF-8 String has capacity {retained_bytes} but only {} external bytes were admitted; reserve its actual decoder payload before allocating",
            owner.1.bytes()
        );
        // The producer has returned and its temporary decode payloads have
        // dropped. Retain the complete String capacity, not the historical
        // decoder peak, without copying or a second fallible admission. Shared
        // batch grants cannot be reduced here and use the separate constructor.
        owner.1.shrink_to(retained_bytes);
        Self::from_shared_admitted_string(owner.0, Arc::new(owner.1))
    }
    pub(crate) fn from_shared_admitted_string(
        text: String,
        admission: Arc<crate::ProcessorExternalAdmission>,
    ) -> anyhow::Result<Self> {
        let owner = AdmittedString {
            data: text,
            admission,
        };
        anyhow::ensure!(
            u64::try_from(owner.data.capacity())? <= owner.admission.bytes(),
            "canonical UTF-8 String has capacity {} but only {} external bytes were admitted; reserve its actual decoder payload before allocating",
            owner.data.capacity(),
            owner.admission.bytes()
        );
        let length = owner.data.len();
        Ok(Self(SharedPayload {
            data: Some(Arc::new(owner)),
            read_metadata: None,
            start: 0,
            length,
        }))
    }
    pub fn copy_from(
        scope: ProcessorAllocationScope,
        text: &str,
        role: ProcessorAllocationRole,
    ) -> anyhow::Result<Self> {
        let mut builder = Utf8TextBuilder::new(scope, text.len(), role);
        builder.append(text)?;
        Ok(builder.freeze())
    }
}
impl Default for Utf8Text {
    fn default() -> Self {
        Self::empty()
    }
}
impl std::ops::Deref for Utf8Text {
    type Target = str;
    fn deref(&self) -> &str {
        self.as_str()
    }
}
impl AsRef<str> for Utf8Text {
    fn as_ref(&self) -> &str {
        self.as_str()
    }
}
impl<Rhs: AsRef<str> + ?Sized> PartialEq<Rhs> for Utf8Text {
    fn eq(&self, other: &Rhs) -> bool {
        self.as_str() == other.as_ref()
    }
}
impl Eq for Utf8Text {}
impl std::fmt::Debug for Utf8Text {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.as_str().fmt(f)
    }
}
impl std::fmt::Display for Utf8Text {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}
impl serde::Serialize for Utf8Text {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(self.as_str())
    }
}

impl PartialEq<Utf8Text> for String {
    fn eq(&self, other: &Utf8Text) -> bool {
        self.as_str() == other.as_str()
    }
}
impl PartialEq<Utf8Text> for str {
    fn eq(&self, other: &Utf8Text) -> bool {
        self == other.as_str()
    }
}
impl PartialEq<Utf8Text> for &str {
    fn eq(&self, other: &Utf8Text) -> bool {
        *self == other.as_str()
    }
}

pub struct PreparedTextAppend(PreparedAppend<u8>);
pub struct Utf8TextBuilder(PayloadBuilder<u8>);
impl Utf8TextBuilder {
    pub fn new(
        scope: ProcessorAllocationScope,
        max_bytes: usize,
        role: ProcessorAllocationRole,
    ) -> Self {
        Self(PayloadBuilder::new(scope, max_bytes, role))
    }
    pub fn as_str(&self) -> &str {
        // SAFETY: private bytes are appended only from &str at the existing
        // valid boundary; capacity padding and mutable byte views never escape.
        unsafe { std::str::from_utf8_unchecked(self.0.as_slice()) }
    }
    pub fn prepare_append(&self, additional_bytes: usize) -> anyhow::Result<PreparedTextAppend> {
        self.0
            .prepare_append(additional_bytes)
            .map(PreparedTextAppend)
    }
    pub fn commit_append(
        &mut self,
        prepared: PreparedTextAppend,
        text: &str,
    ) -> anyhow::Result<()> {
        self.0.commit_append(prepared.0, text.as_bytes())
    }
    pub fn append(&mut self, text: &str) -> anyhow::Result<()> {
        self.0.append(text.as_bytes())
    }
    pub fn snapshot(&self) -> Utf8Text {
        Utf8Text(self.0.snapshot())
    }
    pub fn from_snapshot(
        scope: ProcessorAllocationScope,
        snapshot: Utf8Text,
        max_bytes: usize,
        role: ProcessorAllocationRole,
    ) -> anyhow::Result<Self> {
        PayloadBuilder::from_snapshot(scope, snapshot.0, max_bytes, role).map(Self)
    }
    pub fn truncate(&mut self, bytes: usize) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.as_str().is_char_boundary(bytes.min(self.0.length)),
            "UTF-8 output truncation splits a code point; use a valid byte boundary"
        );
        self.0.truncate(bytes)
    }
    pub fn freeze(self) -> Utf8Text {
        Utf8Text(self.0.freeze())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const ROLE: ProcessorAllocationRole = ProcessorAllocationRole::History;
    #[test]
    #[cfg(feature = "native-backend")]
    fn output_wrapper_metadata_refusal_retires_unpublished_array_before_same_owner_retry()
    -> anyhow::Result<()> {
        use crate::pipeline::{TurnTransaction, TurnTransactionId};
        use onnx_runtime_memory_api::{DeviceKey, Tier};
        use onnx_runtime_memory_governor::{
            LeaseLedger, LedgerGovernor, MemoryGovernor, ProcessMemoryManager,
        };
        let manager = ProcessMemoryManager::new()?;
        let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
            DeviceKey::HOST,
            0,
            1 << 20,
            0,
        )));
        let memory = onnx_runtime_ep_cpu::CpuBufferMemory::governed(&manager, books.clone())?;
        let scope = ProcessorAllocationScope::host(
            books.clone(),
            &manager,
            crate::processor_memory::tests::allocator_in_memory(memory.clone()),
        )?;
        let old = TokenIds::copy_from(scope.clone(), &[11, 13], ROLE)?;
        let pointer = old.as_slice().as_ptr();
        let original_ids = manager
            .snapshot()?
            .allocations
            .iter()
            .map(|a| a.identity)
            .collect::<Vec<_>>();
        {
            let mut turn = TurnTransaction::admit_runtime_participant(TurnTransactionId(21));
            let _binding = turn.output_preparation().bind(&scope)?;
            // Leave exactly enough for the fresh numeric payload, not its
            // real Arc owner. The refusal must precede candidate.publish().
            let pressure = scope
                .reserve_external(books.available(Tier::Host).checked_sub(8).unwrap(), ROLE)?;
            let governor = books.used(Tier::Host);
            let process = manager.process_used(Tier::Host);
            let identities = manager
                .snapshot()?
                .allocations
                .iter()
                .map(|a| a.identity)
                .collect::<Vec<_>>();
            let error = TokenIds::copy_from(scope.clone(), &[3, 5], ROLE).unwrap_err();
            assert!(format!("{error:#}").contains("provisional output owner"));
            assert_eq!(books.used(Tier::Host), governor);
            assert_eq!(manager.process_used(Tier::Host), process);
            assert_eq!(memory.retained_bytes(), 0);
            assert_eq!(
                manager
                    .snapshot()?
                    .allocations
                    .iter()
                    .map(|a| a.identity)
                    .collect::<Vec<_>>(),
                identities
            );
            assert_eq!(old.as_slice().as_ptr(), pointer);
            assert_eq!(old.as_slice(), &[11, 13]);
            drop(pressure);
            // Exact same scope/turn can retry once actual metadata is funded.
            let retry = TokenIds::copy_from(scope.clone(), &[3, 5], ROLE)?;
            assert_eq!(retry.as_slice(), &[3, 5]);
            // Leave this turn uncommitted: even the successful retry is private.
        }
        assert_eq!(books.used(Tier::Host), 8);
        assert_eq!(manager.process_used(Tier::Host), 8);
        assert_eq!(memory.retained_bytes(), 0);
        assert_eq!(
            manager
                .snapshot()?
                .allocations
                .iter()
                .map(|a| a.identity)
                .collect::<Vec<_>>(),
            original_ids
        );
        assert_eq!(old.as_slice().as_ptr(), pointer);
        Ok(())
    }

    #[test]
    #[cfg(feature = "native-backend")]
    fn output_epoch_nested_commit_and_closed_binding_preserve_real_quantum_ownership()
    -> anyhow::Result<()> {
        use crate::pipeline::{TurnTransaction, TurnTransactionId};
        use onnx_runtime_memory_api::{DeviceKey, Tier};
        use onnx_runtime_memory_governor::{
            LeaseLedger, LedgerGovernor, MemoryGovernor, ProcessMemoryManager,
        };
        let manager = ProcessMemoryManager::new()?;
        let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
            DeviceKey::HOST,
            0,
            1 << 20,
            0,
        )));
        let memory = onnx_runtime_ep_cpu::CpuBufferMemory::governed(&manager, books.clone())?;
        let scope = ProcessorAllocationScope::host(
            books.clone(),
            &manager,
            crate::processor_memory::tests::allocator_in_memory(memory.clone()),
        )?;
        let old = TokenIds::copy_from(scope.clone(), &[11, 13], ROLE)?;
        let pointer = old.as_slice().as_ptr();
        let original_ids = manager
            .snapshot()?
            .allocations
            .iter()
            .map(|a| a.identity)
            .collect::<Vec<_>>();
        let baseline = || -> anyhow::Result<()> {
            assert_eq!(old.as_slice(), &[11, 13]);
            assert_eq!(old.as_slice().as_ptr(), pointer);
            assert_eq!(books.used(Tier::Host), 8);
            assert_eq!(manager.process_used(Tier::Host), 8);
            assert_eq!(memory.retained_bytes(), 0);
            assert_eq!(
                manager
                    .snapshot()?
                    .allocations
                    .iter()
                    .map(|a| a.identity)
                    .collect::<Vec<_>>(),
                original_ids
            );
            Ok(())
        };
        {
            let mut parent = TurnTransaction::admit_runtime_participant(TurnTransactionId(1));
            let parent_binding = parent.output_preparation().bind(&scope)?;
            let mut child = TurnTransaction::admit_runtime_participant(TurnTransactionId(2));
            let child_binding = child.output_preparation().bind(&scope)?;
            let candidate = TokenIds::copy_from(scope.clone(), &[3, 5, 7], ROLE)?;
            let alias = candidate.clone();
            child.commit_runtime_participant()?;
            let error = TokenIds::copy_from(scope.clone(), &[17, 19], ROLE).unwrap_err();
            assert!(format!("{error:#}").contains("already committed"));
            drop(candidate);
            drop(child_binding);
            drop(child);
            drop(parent_binding);
            drop(parent); // No parent commit: child success cannot authorize its payload.
            assert_eq!(alias.as_slice(), &[3, 5, 7]);
            drop(alias);
        }
        baseline()?;
        let published = {
            let mut first = TurnTransaction::admit_runtime_participant(TurnTransactionId(3));
            let binding = first.output_preparation().bind(&scope)?;
            let published = TokenIds::copy_from(scope.clone(), &[23, 29], ROLE)?;
            first.commit_runtime_participant()?;
            let governor = books.used(Tier::Host);
            let process = manager.process_used(Tier::Host);
            let ids = manager
                .snapshot()?
                .allocations
                .iter()
                .map(|a| a.identity)
                .collect::<Vec<_>>();
            let error = TokenIds::copy_from(scope.clone(), &[31, 37], ROLE).unwrap_err();
            assert!(format!("{error:#}").contains("already committed"));
            assert_eq!(books.used(Tier::Host), governor);
            assert_eq!(manager.process_used(Tier::Host), process);
            assert_eq!(memory.retained_bytes(), 0);
            assert_eq!(
                manager
                    .snapshot()?
                    .allocations
                    .iter()
                    .map(|a| a.identity)
                    .collect::<Vec<_>>(),
                ids
            );
            drop(binding);
            published
        };
        let published_pointer = published.as_slice().as_ptr();
        let governor = books.used(Tier::Host);
        let process = manager.process_used(Tier::Host);
        let ids = manager
            .snapshot()?
            .allocations
            .iter()
            .map(|a| a.identity)
            .collect::<Vec<_>>();
        {
            let mut later = TurnTransaction::admit_runtime_participant(TurnTransactionId(4));
            let _binding = later.output_preparation().bind(&scope)?;
            let candidate = Utf8Text::copy_from(scope.clone(), "later🙂", ROLE)?;
            assert_eq!(candidate.as_str(), "later🙂");
            // Simulate refusal before the later quantum's actual commit.
        }
        assert_eq!(published.as_slice(), &[23, 29]);
        assert_eq!(published.as_slice().as_ptr(), published_pointer);
        assert_eq!(books.used(Tier::Host), governor);
        assert_eq!(manager.process_used(Tier::Host), process);
        assert_eq!(memory.retained_bytes(), 0);
        assert_eq!(
            manager
                .snapshot()?
                .allocations
                .iter()
                .map(|a| a.identity)
                .collect::<Vec<_>>(),
            ids
        );
        drop(published);
        assert!(
            memory.retained_bytes() >= 8,
            "previously committed quantum retains its ordinary idle policy"
        );
        memory.trim_idle(u64::MAX)?;
        baseline()?;
        Ok(())
    }

    #[test]
    #[cfg(feature = "native-backend")]
    fn actual_turn_output_refusal_and_unwind_retire_only_fresh_shared_payloads_and_retry()
    -> anyhow::Result<()> {
        use crate::pipeline::{TurnTransaction, TurnTransactionId};
        use onnx_runtime_memory_api::{DeviceKey, Tier};
        use onnx_runtime_memory_governor::{
            LeaseLedger, LedgerGovernor, MemoryGovernor, ProcessMemoryManager,
        };
        let manager = ProcessMemoryManager::new()?;
        let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
            DeviceKey::HOST,
            0,
            1 << 20,
            0,
        )));
        let memory = onnx_runtime_ep_cpu::CpuBufferMemory::governed(&manager, books.clone())?;
        let scope = ProcessorAllocationScope::host(
            books.clone(),
            &manager,
            crate::processor_memory::tests::allocator_in_memory(memory.clone()),
        )?;
        let old = TokenIds::copy_from(scope.clone(), &[11, 13], ROLE)?;
        let pointer = old.as_slice().as_ptr();
        let ids = manager
            .snapshot()?
            .allocations
            .iter()
            .map(|a| a.identity)
            .collect::<Vec<_>>();
        let baseline = || -> anyhow::Result<()> {
            assert_eq!(old.as_slice(), &[11, 13]);
            assert_eq!(old.as_slice().as_ptr(), pointer);
            assert_eq!(books.used(Tier::Host), 8);
            assert_eq!(manager.process_used(Tier::Host), 8);
            assert_eq!(memory.retained_bytes(), 0);
            assert_eq!(
                manager
                    .snapshot()?
                    .allocations
                    .iter()
                    .map(|a| a.identity)
                    .collect::<Vec<_>>(),
                ids
            );
            Ok(())
        };
        for panic in [false, true] {
            let outcome =
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> anyhow::Result<()> {
                    let mut turn =
                        TurnTransaction::admit_runtime_participant(TurnTransactionId(17));
                    let _binding = turn.output_preparation().bind(&scope)?;
                    let new = TokenIds::copy_from(scope.clone(), &[3, 5, 7], ROLE)?;
                    let alias = new.slice(1..2)?;
                    let bytes = Utf8Text::copy_from(scope.clone(), "é🙂", ROLE)?;
                    assert_eq!(alias.as_slice(), &[5]);
                    drop(new);
                    assert_eq!(bytes.as_str(), "é🙂");
                    if panic {
                        panic!("actual late output publication panic");
                    }
                    anyhow::bail!("actual late output publication refusal")
                }));
            if panic {
                assert!(outcome.is_err());
            } else {
                assert!(outcome.unwrap().is_err());
            }
            baseline()?;
        }
        // An abandoned fresh append proof must also retire before publication.
        let builder = TokenIdsBuilder::from_snapshot(scope.clone(), old.clone(), 64, ROLE)?;
        let candidate = builder.prepare_append(32)?;
        drop(candidate);
        baseline()?;
        assert_eq!(builder.as_slice().as_ptr(), pointer);
        drop(builder);
        let mut turn = TurnTransaction::admit_runtime_participant(TurnTransactionId(18));
        let binding = turn.output_preparation().bind(&scope)?;
        let retry = TokenIds::copy_from(scope.clone(), &[3, 5, 7], ROLE)?;
        let alias = retry.clone();
        turn.commit_runtime_participant()?;
        drop(binding);
        drop(turn);
        drop(retry);
        assert_eq!(alias.as_slice(), &[3, 5, 7]);
        drop(alias);
        assert!(
            memory.retained_bytes() >= 12,
            "a truly committed payload retains ordinary funded idle policy"
        );
        memory.trim_idle(u64::MAX)?;
        baseline()?;
        Ok(())
    }

    #[test]
    fn shared_ranges_retain_full_funding_and_utf8_boundaries_after_parent_drop()
    -> anyhow::Result<()> {
        let scope = ProcessorAllocationScope::standalone(24);
        let tokens = TokenIds::copy_from(scope.clone(), &[7, 11, 13, 17], ROLE)?;
        let short = tokens.slice(1..2)?;
        let text = Utf8Text::copy_from(scope.clone(), "é🙂", ROLE)?;
        let smile = text.slice(2..6)?;
        assert!(text.slice(1..2).is_err());
        assert_eq!(short, [11]);
        assert_eq!(smile, "🙂");
        assert_eq!(serde_json::to_string(&short)?, "[11]");
        assert_eq!(serde_json::to_string(&smile)?, r#""🙂""#);
        drop(tokens);
        drop(text);
        assert!(
            scope.allocate::<u8>(3, ROLE).is_err(),
            "short views retain all16 token bytes and all6 UTF-8 bytes"
        );
        assert_eq!(short, [11]);
        assert_eq!(smile, "🙂");
        drop(short);
        drop(smile);
        let full = scope.allocate::<u8>(24, ROLE)?;
        assert_eq!(full.len(), 24);
        Ok(())
    }
    #[test]
    fn staged_growth_failure_drop_and_cross_owner_proofs_preserve_live_payloads()
    -> anyhow::Result<()> {
        let scope = ProcessorAllocationScope::standalone(128);
        let mut tokens = TokenIdsBuilder::new(scope.clone(), 64, ROLE);
        tokens.append(&[5; 32])?;
        let pointer = tokens.as_slice().as_ptr();
        assert!(tokens.prepare_append(1).is_err());
        assert_eq!(tokens.as_slice(), [5; 32]);
        assert_eq!(tokens.as_slice().as_ptr(), pointer);
        drop(tokens);
        let mut text = Utf8TextBuilder::new(scope.clone(), 64, ROLE);
        text.append(&"é".repeat(16))?;
        let before = text.as_str().as_ptr();
        let candidate = text.prepare_append(1)?;
        assert!(
            scope.allocate::<u8>(33, ROLE).is_err(),
            "old32 and separately admitted replacement64 coexist"
        );
        drop(candidate);
        assert_eq!(text.as_str().as_ptr(), before);
        assert_eq!(text.as_str(), "é".repeat(16));
        let mut foreign = Utf8TextBuilder::new(scope.clone(), 64, ROLE);
        let stale = text.prepare_append(1)?;
        assert!(foreign.commit_append(stale, "!").is_err());
        assert!(foreign.as_str().is_empty());
        assert_eq!(text.as_str().as_ptr(), before);
        let candidate = text.prepare_append(1)?;
        text.commit_append(candidate, "!")?;
        assert_eq!(text.as_str(), format!("{}!", "é".repeat(16)));
        drop(text);
        drop(foreign);
        assert_eq!(scope.allocate::<u8>(128, ROLE)?.len(), 128);
        Ok(())
    }
    #[test]
    fn builder_snapshots_share_one_owner_and_failed_cow_keeps_every_view_unchanged()
    -> anyhow::Result<()> {
        let scope = ProcessorAllocationScope::standalone(96);
        let mut builder = TokenIdsBuilder::new(scope.clone(), 8, ROLE);
        builder.append(&[3, 5, 7, 11])?;
        let alias = builder.snapshot();
        let pointer = builder.as_slice().as_ptr();
        let pressure = scope.allocate::<u8>(64, ROLE)?;
        assert!(builder.prepare_append(1).is_err());
        assert_eq!(builder.as_slice(), [3, 5, 7, 11]);
        assert_eq!(alias, [3, 5, 7, 11]);
        assert_eq!(builder.as_slice().as_ptr(), pointer);
        drop(pressure);
        let prepared = builder.prepare_append(1)?;
        builder.commit_append(prepared, &[13])?;
        assert_eq!(builder.as_slice(), [3, 5, 7, 11, 13]);
        assert_eq!(alias, [3, 5, 7, 11]);
        assert_ne!(builder.as_slice().as_ptr(), pointer);
        drop(builder);
        assert_eq!(alias, [3, 5, 7, 11]);
        drop(alias);
        assert_eq!(scope.allocate::<u8>(96, ROLE)?.len(), 96);
        Ok(())
    }

    #[test]
    fn unique_opaque_output_settles_temporary_peak_without_copy_or_second_admission()
    -> anyhow::Result<()> {
        let scope = ProcessorAllocationScope::standalone(64);
        let pointer = std::cell::Cell::new(std::ptr::null());
        let text = Utf8Text::produce(&scope, 64, ROLE, || {
            assert!(
                scope.allocate::<u8>(1, ROLE).is_err(),
                "the full peak is held before production"
            );
            let mut text = String::with_capacity(16);
            text.push_str("word");
            pointer.set(text.as_ptr());
            Ok(text)
        })?;
        assert_eq!(text.as_str().as_ptr(), pointer.get());
        let alias = text.slice(1..2)?;
        let pressure = scope.allocate::<u8>(48, ROLE)?;
        assert!(
            scope.allocate::<u8>(1, ROLE).is_err(),
            "all16 backing bytes stay funded, including unused String capacity"
        );
        drop(text);
        assert_eq!(alias.as_str(), "o");
        assert!(scope.allocate::<u8>(1, ROLE).is_err());
        drop(alias);
        assert_eq!(scope.allocate::<u8>(16, ROLE)?.len(), 16);
        drop(pressure);
        assert_eq!(scope.allocate::<u8>(64, ROLE)?.len(), 64);
        Ok(())
    }
    #[test]
    fn opaque_string_is_admitted_before_production_and_mutable_forks_keep_readonly_views_valid()
    -> anyhow::Result<()> {
        let scope = ProcessorAllocationScope::standalone(64);
        let pressure = scope.allocate::<u8>(64, ROLE)?;
        let called = std::cell::Cell::new(false);
        assert!(
            Utf8Text::produce(&scope, 16, ROLE, || {
                called.set(true);
                Ok("é🙂".to_owned())
            })
            .is_err()
        );
        assert!(!called.get());
        drop(pressure);
        let text = Utf8Text::produce(&scope, 16, ROLE, || {
            let mut text = String::with_capacity(16);
            text.push_str("é🙂");
            Ok(text)
        })?;
        let smile = text.slice(2..6)?;
        let original = text.as_str().as_ptr();
        let mut builder = Utf8TextBuilder::from_snapshot(scope.clone(), text, 64, ROLE)?;
        let append = builder.prepare_append(1)?;
        builder.commit_append(append, "!")?;
        assert_eq!(builder.as_str(), "é🙂!");
        assert_eq!(smile, "🙂");
        assert_eq!(smile.as_str().as_ptr(), original.wrapping_add(2));
        drop(builder);
        assert!(
            scope.allocate::<u8>(49, ROLE).is_err(),
            "substring keeps the complete16-byte actual String capacity alive"
        );
        drop(smile);
        assert_eq!(scope.allocate::<u8>(64, ROLE)?.len(), 64);
        Ok(())
    }
    #[test]
    fn initialized_binary_destination_and_cow_cannot_invalidate_utf8_aliases_or_stale_prepared_prefixes()
    -> anyhow::Result<()> {
        let scope = ProcessorAllocationScope::standalone(32);
        let mut bytes = OwnedBytesBuilder::with_length(scope.clone(), 2, 8, ROLE)?;
        bytes.try_as_mut_slice()?.copy_from_slice(&[0xE2, 0x82]);
        let prefix = bytes.snapshot();
        assert!(Utf8Text::from_bytes(prefix.clone()).is_err());
        let prepared = bytes.prepare_append(1)?;
        bytes.commit_append(prepared, &[0xAC])?;
        let text = Utf8Text::from_bytes(bytes.freeze())?;
        assert_eq!(text, "€");
        assert_eq!(prefix.as_slice(), [0xE2, 0x82]);
        let mut raw =
            OwnedBytesBuilder::from_snapshot(scope.clone(), text.as_bytes_owner(), 8, ROLE)?;
        assert!(
            raw.try_as_mut_slice().is_err(),
            "a mutable byte writer must not bypass a readonly UTF-8 alias"
        );
        let prepared = raw.prepare_append(1)?;
        raw.commit_append(prepared, &[0xFF])?;
        assert_eq!(text, "€");
        assert!(std::str::from_utf8(raw.as_slice()).is_err());
        drop(raw);
        drop(text);
        drop(prefix);
        let mut bytes = OwnedBytesBuilder::with_length(scope.clone(), 2, 8, ROLE)?;
        let stale = bytes.prepare_append(1)?;
        bytes.try_as_mut_slice()?.copy_from_slice(&[1, 2]);
        assert!(bytes.commit_append(stale, &[3]).is_err());
        assert_eq!(bytes.as_slice(), [1, 2]);
        drop(bytes);
        assert_eq!(scope.allocate::<u8>(32, ROLE)?.len(), 32);
        Ok(())
    }
    #[test]
    fn token_tensor_materializes_directly_into_admitted_u32_owner_and_invalid_values_release_capacity()
    -> anyhow::Result<()> {
        let scope = ProcessorAllocationScope::standalone(64);
        let input = onnx_genai_ort::Value::from_slice_i64(&[0, u32::MAX as i64, 42], &[1, 3])?;
        let pressure = scope.allocate::<u8>(64, ROLE)?;
        assert!(TokenIds::from_i64_value(scope.clone(), &input, "tokens", ROLE).is_err());
        assert_eq!(input.to_vec_i64()?, [0, u32::MAX as i64, 42]);
        drop(pressure);
        let wrong_dtype = onnx_genai_ort::Value::from_slice_f32(&[1.], &[1])?;
        let error = TokenIds::from_i64_value(scope.clone(), &wrong_dtype, "chosen_tokens", ROLE)
            .unwrap_err();
        assert!(format!("{error:#}").contains("chosen_tokens"));
        assert!(format!("{error:#}").contains("Int64"));
        let negative = onnx_genai_ort::Value::from_slice_i64(&[1, -1], &[1, 2])?;
        let error =
            TokenIds::from_i64_value(scope.clone(), &negative, "chosen_tokens", ROLE).unwrap_err();
        let message = format!("{error:#}");
        assert!(message.contains("chosen_tokens"));
        assert!(message.contains("token 1"));
        assert!(message.contains("-1"));
        let overflow = onnx_genai_ort::Value::from_slice_i64(&[u32::MAX as i64 + 1], &[1])?;
        assert!(TokenIds::from_i64_value(scope.clone(), &overflow, "tokens", ROLE).is_err());
        assert_eq!(
            scope.allocate::<u8>(64, ROLE)?.len(),
            64,
            "failed integer materialization releases its actual destination"
        );
        let ids = TokenIds::from_i64_value(scope.clone(), &input, "tokens", ROLE)?;
        assert_eq!(ids, [0, u32::MAX, 42]);
        let retained = ids.slice(1..2)?;
        drop(ids);
        drop(input);
        assert_eq!(retained, [u32::MAX]);
        assert!(
            scope.allocate::<u8>(64, ROLE).is_err(),
            "one-token view retains the complete three-token physical owner"
        );
        drop(retained);
        assert_eq!(scope.allocate::<u8>(64, ROLE)?.len(), 64);
        Ok(())
    }
}
