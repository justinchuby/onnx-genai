use super::*;

/// One provisional logical append to a fixed-capacity Host cache. The
/// cursor comes from the actual bound position tensor. Admission neither
/// publishes the outgoing version nor authorizes asynchronous writes.
#[derive(Clone, Copy)]
struct FixedKvAppend {
    start_row: usize,
    row_count: usize,
}

impl FixedKvAppend {
    fn admit(positions: &Tensor, committed_len: usize, next_len: usize) -> Option<Self> {
        let &[1, rows] = positions.shape.as_slice() else {
            return None;
        };
        if rows == 0
            || !positions.layout.is_contiguous(&positions.shape)
            || committed_len.checked_add(rows)? != next_len
        {
            return None;
        }
        let bytes = positions.try_as_host_bytes().ok()?;
        let matches = |(offset, pos): (usize, i64)| {
            usize::try_from(pos).ok() == committed_len.checked_add(offset)
        };
        let valid = match positions.dtype {
            DataType::Int32 => bytes
                .chunks_exact(4)
                .map(|chunk| i64::from(i32::from_le_bytes(chunk.try_into().unwrap())))
                .enumerate()
                .all(matches),
            DataType::Int64 => bytes
                .chunks_exact(8)
                .map(|chunk| i64::from_le_bytes(chunk.try_into().unwrap()))
                .enumerate()
                .all(matches),
            _ => return None,
        };
        valid.then_some(Self {
            start_row: committed_len,
            row_count: rows,
        })
    }

    /// Covers exactly `row_count` contiguous new rows in each head. Check the
    /// entire backing before lending any mutable range to the synchronous binding.
    fn byte_ranges(
        &self,
        shape: &[usize],
        element_bytes: usize,
        backing_bytes: usize,
    ) -> Option<impl ExactSizeIterator<Item = std::ops::Range<usize>> + use<>> {
        let &[1, heads, capacity, width] = shape else {
            return None;
        };
        if self.start_row.checked_add(self.row_count)? > capacity
            || heads == 0
            || width == 0
            || element_bytes == 0
        {
            return None;
        }
        let row_bytes = width.checked_mul(element_bytes)?;
        let span_bytes = self.row_count.checked_mul(row_bytes)?;
        let head_bytes = capacity.checked_mul(row_bytes)?;
        if heads.checked_mul(head_bytes)? != backing_bytes {
            return None;
        }
        let start = self.start_row * row_bytes;
        Some((0..heads).map(move |head| {
            let offset = head * head_bytes + start;
            offset..offset + span_bytes
        }))
    }
}

/// One record per aliased tensor. For a proven clean tail the original
/// bytes are implicit. Dirty or unknown state still gets an exact backup.
struct FixedKvUndo {
    name: Arc<str>,
    append: FixedKvAppend,
    saved: Option<Vec<u8>>,
}

impl FixedKvUndo {
    fn capture(
        name: Arc<str>,
        append: FixedKvAppend,
        tensor: &mut Tensor,
        dirty_rows: usize,
        zero_seed: bool,
    ) -> Option<Self> {
        let mut ranges = append.byte_ranges(
            &tensor.shape,
            tensor.dtype.byte_size(),
            tensor.try_as_host_bytes().ok()?.len(),
        )?;
        let bytes = tensor.unique_host_bytes_mut().ok()?;
        let saved = if zero_seed && dirty_rows <= append.start_row {
            None
        } else {
            // Validated head spans are equal, disjoint and within backing.
            let first = ranges.next()?;
            let mut saved = Vec::with_capacity(first.len() * (1 + ranges.len()));
            saved.extend_from_slice(&bytes[first]);
            for range in ranges {
                saved.extend_from_slice(&bytes[range]);
            }
            Some(saved)
        };
        Some(Self {
            name,
            append,
            saved,
        })
    }

    fn restore(self, tensor: &mut Tensor) {
        let ranges = self
            .append
            .byte_ranges(
                &tensor.shape,
                tensor.dtype.byte_size(),
                tensor
                    .try_as_host_bytes()
                    .expect("fixed-slot undo retains readable backing")
                    .len(),
            )
            .expect("fixed-slot undo preserves tensor geometry");
        let bytes = tensor
            .unique_host_bytes_mut()
            .expect("fixed-slot undo retains writable backing");
        let mut offset = 0;
        for range in ranges {
            let dst = &mut bytes[range];
            if let Some(saved) = &self.saved {
                dst.copy_from_slice(&saved[offset..offset + dst.len()]);
                offset += dst.len();
            } else {
                dst.fill(0);
            }
        }
    }
}

fn scoped_native_host_inputs<'input>(
    inputs: &[(&'input str, &'input Tensor)],
) -> anyhow::Result<Vec<(&'input str, nxrt_session::HostTensorRef<'input>)>> {
    inputs
        .iter()
        .map(|&(name, tensor)| scoped_native_host_input(name, tensor, false))
        .collect()
}

#[cfg(target_os = "macos")]
pub(super) fn retained_cache_alignment() -> anyhow::Result<usize> {
    // SAFETY: this sysconf query takes no pointer arguments.
    usize::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) })
        .context("query page alignment for the fixed Host KV allocation")
}

fn scoped_native_host_input<'input>(
    name: &'input str,
    tensor: &'input Tensor,
    retain_original: bool,
) -> anyhow::Result<(&'input str, nxrt_session::HostTensorRef<'input>)> {
    let borrow_context = || {
        format!(
            "borrow Native input '{name}' {:?} {:?} for this synchronous forward",
            tensor.dtype, tensor.shape
        )
    };
    let input = if retain_original {
        tensor.borrow_host().with_context(borrow_context)?
    } else {
        let bytes = tensor.try_as_host_bytes().with_context(borrow_context)?;
        nxrt_session::HostTensorRef::new(tensor.dtype, &tensor.shape, bytes)
            .with_context(borrow_context)?
    };
    Ok((name, input))
}

/// Explicit invocation lifetime, independent of model family or cache profile.
#[derive(Clone, Copy)]
pub(super) enum NativeCpuForwardPurpose<'a> {
    Generation,
    NextToken,
    HistoricalReplay(&'a nxrt_session::HostArenaTicket),
}

pub(crate) enum NativeCpuDecodeResult {
    Logits(LogitsBatch),
    Token(TokenId),
}

pub(crate) struct NativeCpuVerifyTail<'draft> {
    origin: Arc<()>,
    history: past_state::NativePastVersion,
    base: usize,
    draft: &'draft [TokenId],
    tails: Vec<VerifyTailBinding>,
    replacements: Vec<(String, Tensor)>,
    conditioning: Option<NativeConditioningOutputs>,
}

struct VerifyTailBinding {
    past: String,
    heads: usize,
    capacity: usize,
    row_bytes: usize,
    bytes: Vec<u8>,
}

impl VerifyTailBinding {
    fn publish(&self, history: &mut [u8], base: usize, rows: usize, accepted: usize) {
        for head in 0..self.heads {
            let dst = (head * self.capacity + base) * self.row_bytes;
            let src = head * rows * self.row_bytes;
            let len = accepted * self.row_bytes;
            history[dst..dst + len].copy_from_slice(&self.bytes[src..src + len]);
        }
    }
}

#[cfg(feature = "staged-kv-tail-test-probe")]
fn trace_verify_commit(
    tails: &[VerifyTailBinding],
    base: usize,
    rows: usize,
    accepted: usize,
    inplace: &HashSet<&str>,
) {
    if std::env::var("NXRT_STAGED_KV_TAIL_REPEAT_TEST").as_deref() != Ok("1") {
        return;
    }
    for tail in tails {
        let row = tail.heads * tail.row_bytes;
        println!(
            "{}",
            serde_json::json!({
                "phase":"staged_kv_commit", "binding":tail.past, "base":base,
                "accepted":accepted, "draft":rows, "commit_bytes":row * accepted,
                "history_copy_bytes":if accepted != 0 && !inplace.contains(tail.past.as_str()) {
                    row * tail.capacity
                } else { 0 }
            })
        );
    }
}

impl NativeCpuVerifyTail<'_> {
    fn needs_prefix_replay(&self, accepted: usize) -> bool {
        accepted > 0
            && accepted < self.draft.len()
            && (!self.replacements.is_empty() || self.conditioning.is_some())
    }

    fn verify_positions(positions: &Tensor, base: usize, rows: usize) -> bool {
        if positions.shape != [1, rows] {
            return false;
        }
        let Ok(bytes) = positions.try_as_host_bytes() else {
            return false;
        };
        let matches = |(index, position): (usize, i64)| {
            usize::try_from(position).ok() == base.checked_add(index)
        };
        match positions.dtype {
            DataType::Int32 => bytes
                .chunks_exact(4)
                .map(|b| i64::from(i32::from_le_bytes(b.try_into().unwrap())))
                .enumerate()
                .all(matches),
            DataType::Int64 => bytes
                .chunks_exact(8)
                .map(|b| i64::from_le_bytes(b.try_into().unwrap()))
                .enumerate()
                .all(matches),
            _ => false,
        }
    }
}

/// Default persistent CPU KV cache capacity (sequence positions) when the
/// `ONNX_GENAI_CPU_KV_MAX_LEN` override is unset. Matches the CUDA default.
pub(crate) const DEFAULT_CPU_KV_MAX_LEN: usize = 4096;

/// Persistent in-place CPU KV cache — the CPU analogue of [`DecodeCudaState`]'s
/// present==past device bindings.
///
/// Reusable per-session host step input buffers for Native CPU decode.
///
/// Avoids rebuilding the `O(context)` all-ones `attention_mask` and small
/// single-token `input_ids`/`position_ids`/`logits_indices` tensors on every
/// decode step. All allocations come from the session's `HostTensorAllocator`
/// and are released on [`Self::clear`] (called by `NativeDecodeSession::reset`)
/// and on session drop.
#[derive(Default)]
pub(super) struct CpuStepInputCache {
    ones_mask: Option<Arc<Tensor>>,
    last_logits_index: Option<Arc<Tensor>>,
    single_valid_tokens: Option<Arc<Tensor>>,
    single_token: Option<Tensor>,
    single_position: Option<Tensor>,
}

impl CpuStepInputCache {
    pub(super) fn clear(&mut self) {
        self.ones_mask = None;
        self.last_logits_index = None;
        self.single_valid_tokens = None;
        self.single_token = None;
        self.single_position = None;
    }

    fn attention_mask(
        &mut self,
        allocator: &nxrt_session::HostTensorAllocator,
        total_len: usize,
    ) -> anyhow::Result<Tensor> {
        let current_cap = self.ones_mask.as_ref().map_or(0, |t| t.numel());
        if total_len > current_cap {
            // Release the undersized mask before allocating its replacement so
            // tight Host budgets never have to hold both buffers simultaneously.
            self.ones_mask = None;
            // Allocate exact `total_len` on the first call (respecting tight
            // memory budgets), then double on subsequent growths for amortized
            // O(1) allocation cost across long decodes.
            let target_cap = if current_cap == 0 {
                total_len
            } else {
                current_cap.saturating_mul(2).max(total_len)
            };
            let grown = match tensor::i64_tensor_with(allocator, vec![1, target_cap], |_| 1) {
                Ok(tensor) => tensor,
                Err(_) if target_cap > total_len => {
                    tensor::i64_tensor_with(allocator, vec![1, total_len], |_| 1)?
                }
                Err(error) => return Err(error),
            };
            self.ones_mask = Some(Arc::new(grown));
        }
        let backing = self
            .ones_mask
            .as_ref()
            .expect("ones_mask backing was initialized above");
        Ok(Tensor::borrowed_prefix_view(backing, vec![1, total_len])?)
    }

    fn last_logits_index(
        &mut self,
        allocator: &nxrt_session::HostTensorAllocator,
    ) -> anyhow::Result<Tensor> {
        if self.last_logits_index.is_none() {
            let tensor = tensor::i64_tensor_with(allocator, vec![1], |_| -1)?;
            self.last_logits_index = Some(Arc::new(tensor));
        }
        let backing = self
            .last_logits_index
            .as_ref()
            .expect("last_logits_index backing was initialized above");
        Ok(Tensor::borrowed_prefix_view(backing, vec![1])?)
    }

    fn single_valid_tokens(
        &mut self,
        allocator: &nxrt_session::HostTensorAllocator,
    ) -> anyhow::Result<Tensor> {
        if self.single_valid_tokens.is_none() {
            let tensor = tensor::i64_tensor_with(allocator, vec![1], |_| 1)?;
            self.single_valid_tokens = Some(Arc::new(tensor));
        }
        let backing = self
            .single_valid_tokens
            .as_ref()
            .expect("single_valid_tokens backing was initialized above");
        Ok(Tensor::borrowed_prefix_view(backing, vec![1])?)
    }

    fn single_token(
        &mut self,
        allocator: &nxrt_session::HostTensorAllocator,
        token: TokenId,
    ) -> anyhow::Result<Tensor> {
        if let Some(mut tensor) = self.single_token.take()
            && tensor.dtype == DataType::Int64
            && tensor.shape == [1, 1]
            && let Ok(bytes) = tensor.unique_host_bytes_mut()
        {
            bytes.copy_from_slice(&i64::from(token).to_le_bytes());
            return Ok(tensor);
        }
        tensor::i64_tensor_with(allocator, vec![1, 1], |_| i64::from(token))
    }

    fn single_position(
        &mut self,
        allocator: &nxrt_session::HostTensorAllocator,
        rank: usize,
        dtype: DataType,
        name: &str,
        position: usize,
    ) -> anyhow::Result<Tensor> {
        let pos_i64 = i64::try_from(position).context("position id exceeds i64 range")?;
        anyhow::ensure!(
            matches!(dtype, DataType::Int32 | DataType::Int64),
            "Native position input '{name}' requires Int32 or Int64, got {dtype:?}; correct the graph dtype"
        );
        anyhow::ensure!(
            dtype != DataType::Int32 || i32::try_from(pos_i64).is_ok(),
            "Native position input '{name}' declared Int32 cannot represent range [{pos_i64}, {pos_i64}]; require coordinates within [{}, {}] or use an Int64 graph port",
            i32::MIN,
            i32::MAX
        );
        let dims = if rank == 1 {
            vec![1, 1]
        } else {
            vec![rank, 1, 1]
        };
        if let Some(mut tensor) = self.single_position.take()
            && tensor.dtype == dtype
            && tensor.shape == dims
            && let Ok(bytes) = tensor.unique_host_bytes_mut()
        {
            if dtype == DataType::Int64 {
                let le = pos_i64.to_le_bytes();
                for chunk in bytes.chunks_exact_mut(8) {
                    chunk.copy_from_slice(&le);
                }
            } else {
                let le = (pos_i64 as i32).to_le_bytes();
                for chunk in bytes.chunks_exact_mut(4) {
                    chunk.copy_from_slice(&le);
                }
            }
            return Ok(tensor);
        }
        tensor::position_tensor_with(allocator, dims, dtype, name, pos_i64, pos_i64, |_| pos_i64)
    }

    fn reclaim(
        &mut self,
        owned: Vec<(String, Tensor)>,
        token_port: Option<&str>,
        position_port: Option<&str>,
        position_rank: usize,
        position_dtype: DataType,
    ) {
        for (name, tensor) in owned {
            if self.single_token.is_none()
                && token_port == Some(name.as_str())
                && tensor.dtype == DataType::Int64
                && tensor.shape == [1, 1]
            {
                self.single_token = Some(tensor);
            } else if self.single_position.is_none()
                && position_port == Some(name.as_str())
                && tensor.dtype == position_dtype
                && ((position_rank == 1 && tensor.shape == [1, 1])
                    || (position_rank > 1 && tensor.shape == [position_rank, 1, 1]))
            {
                self.single_position = Some(tensor);
            }
        }
    }
}

/// Each growable attention KV pair is bound to ONE persistent host buffer of
/// full physical capacity `[1, H, max_len, Dh]`, with the present output aliased
/// onto the past input. The CPU GroupQueryAttention kernel detects that aliasing
/// and appends each step's K/V rows in place (see `group_query_attention.rs`),
/// so the decode loop no longer re-feeds the growing past as freshly-copied host
/// inputs nor round-trips the full present cache to host every step. `input_ids`,
/// `attention_mask` and `position_ids` remain ordinary per-step host inputs, and
/// `logits`/`hidden` still materialize normally, so only the KV traffic changes.
pub(crate) struct DecodeCpuKvState {
    /// One present==past binding per growable KV pair, sorted by past name.
    bindings: Vec<DeviceIoBinding>,
    /// `(present, past)` port names, index-aligned with `bindings`, retained so
    /// a grown cache can be re-bound to the same ports.
    pairs: Vec<(String, String)>,
    pub(crate) max_len: usize,
    logical_len: usize,
    // All backing fields precede the grants that fund them.
    binding_metadata: Vec<Option<crate::ProcessorExternalAdmission>>,
    state_metadata: Option<crate::ProcessorExternalAdmission>,
    metadata_scope: Option<crate::ProcessorAllocationScope>,
}

/// Only live rows are copied; unused physical capacity is not durable state.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct CpuKvSnapshot {
    pub(super) logical_len: usize,
    pub(super) entries: Vec<CpuKvSnapshotEntry>,
}

#[derive(Debug, PartialEq, Eq)]
pub(super) struct CpuKvSnapshotEntry {
    pub(super) pair: (String, String),
    pub(super) shape: Vec<usize>,
    pub(super) dtype: DataType,
    pub(super) rows: CpuKvSnapshotRows,
}

/// One allocation owns every live row; empty snapshots allocate no payload.
#[derive(Debug)]
pub(super) struct CpuKvSnapshotRows {
    blocks: usize,
    row_bytes: usize,
    backing:
        Option<crate::native_file_publication::NativeFilePayload<nxrt_session::OwnedHostArray<u8>>>,
}
/// Rows copied for an incomplete snapshot or a private binding-growth step.
struct PendingCpuKvRows(Option<CpuKvSnapshotRows>);
impl PendingCpuKvRows {
    fn new(rows: CpuKvSnapshotRows) -> Self {
        Self(Some(rows))
    }
    fn rows_mut(&mut self) -> &mut CpuKvSnapshotRows {
        self.0.as_mut().expect("row candidate remains owned")
    }
    fn publish(mut self) -> CpuKvSnapshotRows {
        self.0.take().expect("row candidate publishes once")
    }
}
impl std::ops::Deref for PendingCpuKvRows {
    type Target = CpuKvSnapshotRows;
    fn deref(&self) -> &CpuKvSnapshotRows {
        self.0.as_ref().expect("row candidate remains owned")
    }
}
impl Drop for PendingCpuKvRows {
    fn drop(&mut self) {
        if let Some(rows) = &self.0
            && let Some(backing) = &rows.backing
        {
            backing.require_backing_release();
        }
    }
}
impl PartialEq for CpuKvSnapshotRows {
    fn eq(&self, other: &Self) -> bool {
        self.blocks == other.blocks
            && self.row_bytes == other.row_bytes
            && self.bytes() == other.bytes()
    }
}
impl Eq for CpuKvSnapshotRows {}
impl CpuKvSnapshotRows {
    pub(super) fn descriptor_bytes(&self) -> usize {
        // OwnedHostArray::array constructs one exact-length byte-shape Vec.
        usize::from(self.backing.is_some()) * std::mem::size_of::<usize>()
    }
    pub(super) fn new(
        allocator: &nxrt_session::HostTensorAllocator,
        blocks: usize,
        row_bytes: usize,
    ) -> anyhow::Result<Self> {
        Self::new_with_publication(allocator, blocks, row_bytes, None)
    }
    pub(super) fn read_candidate(
        allocator: &nxrt_session::HostTensorAllocator,
        blocks: usize,
        row_bytes: usize,
        publication: crate::native_file_publication::NativeFileReadLease,
    ) -> anyhow::Result<Self> {
        Self::new_with_publication(allocator, blocks, row_bytes, Some(publication))
    }
    fn new_with_publication(
        allocator: &nxrt_session::HostTensorAllocator,
        blocks: usize,
        row_bytes: usize,
        publication: Option<crate::native_file_publication::NativeFileReadLease>,
    ) -> anyhow::Result<Self> {
        let bytes=blocks.checked_mul(row_bytes).context("CPU KV snapshot row allocation overflows; reduce live context or restore intact geometry")?;
        let backing = if bytes == 0 {
            None
        } else {
            Some(crate::native_file_publication::NativeFilePayload::new(allocator.array(bytes).context("admit contiguous CPU KV snapshot rows before copying; release snapshots or increase Host headroom")?, publication))
        };
        Ok(Self {
            blocks,
            row_bytes,
            backing,
        })
    }
    pub(super) fn len(&self) -> usize {
        self.blocks
    }
    fn bytes(&self) -> &[u8] {
        self.backing.as_ref().map_or(&[], |data| data.as_slice())
    }
    pub(super) fn iter(&self) -> impl ExactSizeIterator<Item = &[u8]> {
        (0..self.blocks)
            .map(|block| &self.bytes()[block * self.row_bytes..(block + 1) * self.row_bytes])
    }
    pub(super) fn fill(
        &mut self,
        mut write: impl FnMut(&mut [u8]) -> anyhow::Result<()>,
    ) -> anyhow::Result<()> {
        if let Some(data) = &mut self.backing {
            for row in data.as_mut_slice().chunks_exact_mut(self.row_bytes) {
                write(row)?;
            }
        }
        Ok(())
    }
    fn capture(
        allocator: &nxrt_session::HostTensorAllocator,
        binding: &mut DeviceIoBinding,
        live: usize,
        purpose: super::NativeSnapshotPurpose,
    ) -> anyhow::Result<Self> {
        let (blocks, capacity, row_bytes) = live_kv_geometry(binding, live)?;
        let mut rows = PendingCpuKvRows::new(Self::new(
            allocator,
            blocks,
            live.checked_mul(row_bytes)
                .context("CPU KV live row byte size overflow")?,
        )?);
        if matches!(purpose, super::NativeSnapshotPurpose::InstallationUndo)
            && let Some(backing) = &rows.backing
        {
            // Only this fresh serialized row copy; the live binding is untouched.
            backing.require_backing_release();
        }
        let mut block = 0;
        rows.rows_mut().fill(|row| {
            binding.read_bytes_range_into(block_offset(block, capacity, row_bytes), row)?;
            block += 1;
            Ok(())
        })?;
        Ok(rows.publish())
    }
}

fn admit_cpu_metadata(
    scope: Option<&crate::ProcessorAllocationScope>,
    bytes: usize,
) -> anyhow::Result<Option<crate::ProcessorExternalAdmission>> {
    scope.map(|scope| scope.reserve_external(u64::try_from(bytes)?, crate::ProcessorAllocationRole::SemanticState)).transpose()
        .context("admit Native CPU KV descriptor backing before allocation; release retained state or increase Host headroom")
}
fn binding_metadata_bound(past: &str, present: &str, rank: usize) -> anyhow::Result<usize> {
    past.len()
        .checked_add(present.len())
        .and_then(|bytes| bytes.checked_add(rank.checked_mul(2 * std::mem::size_of::<usize>())?))
        .context("Native CPU KV descriptor size overflows; reduce names or rank")
}
fn audit_cpu_metadata(
    grant: &mut Option<crate::ProcessorExternalAdmission>,
    actual: usize,
) -> anyhow::Result<()> {
    if let Some(grant) = grant {
        let actual = u64::try_from(actual)?;
        anyhow::ensure!(
            actual <= grant.bytes(),
            "Native CPU KV descriptor capacity {actual} exceeds admitted {}; use exact-capacity storage",
            grant.bytes()
        );
        grant.shrink_to(actual);
    }
    Ok(())
}

impl DecodeCpuKvState {
    fn container_descriptor_bytes(
        bindings: &Vec<DeviceIoBinding>,
        pairs: &Vec<(String, String)>,
        grants: &Vec<Option<crate::ProcessorExternalAdmission>>,
    ) -> anyhow::Result<usize> {
        bindings
            .capacity()
            .checked_mul(std::mem::size_of::<DeviceIoBinding>())
            .and_then(|bytes| {
                bytes.checked_add(
                    pairs
                        .capacity()
                        .checked_mul(std::mem::size_of::<(String, String)>())?,
                )
            })
            .and_then(|bytes| {
                bytes.checked_add(grants.capacity().checked_mul(std::mem::size_of::<
                    Option<crate::ProcessorExternalAdmission>,
                >())?)
            })
            .and_then(|bytes| {
                pairs.iter().try_fold(bytes, |sum, (present, past)| {
                    sum.checked_add(present.capacity())?
                        .checked_add(past.capacity())
                })
            })
            .context("Native CPU KV container descriptor capacity overflows")
    }
    pub(super) fn bind_metadata_scope(
        &mut self,
        scope: &crate::ProcessorAllocationScope,
    ) -> anyhow::Result<()> {
        if let Some(bound) = &self.metadata_scope {
            anyhow::ensure!(
                bound.same_scope(scope),
                "Native CPU KV metadata belongs to another scope; retain the original owner"
            );
            return Ok(());
        }
        let state_metadata = admit_cpu_metadata(
            Some(scope),
            Self::container_descriptor_bytes(&self.bindings, &self.pairs, &self.binding_metadata)?,
        )?;
        let mut grants = Vec::with_capacity(self.bindings.len());
        for binding in &self.bindings {
            grants.push(admit_cpu_metadata(
                Some(scope),
                binding
                    .descriptor_capacity_bytes()
                    .context("Native CPU KV descriptor capacity overflows")?,
            )?);
        }
        self.binding_metadata = grants;
        self.state_metadata = state_metadata;
        self.metadata_scope = Some(scope.clone());
        Ok(())
    }
    pub(super) fn state_layout(
        &self,
    ) -> impl Iterator<Item = (&(String, String), &[usize], DataType)> {
        self.pairs
            .iter()
            .zip(&self.bindings)
            .map(|(pair, binding)| (pair, binding.physical_shape(), binding.dtype))
    }
    pub(super) fn snapshot_bytes(&self) -> anyhow::Result<u64> {
        self.bindings.iter().try_fold(0u64, |total, binding| {
            let (blocks, _, row_bytes) = live_kv_geometry(binding, self.logical_len)?;
            let bytes = blocks
                .checked_mul(self.logical_len)
                .and_then(|rows| rows.checked_mul(row_bytes))
                .context("CPU KV snapshot live byte count overflow")?;
            total
                .checked_add(u64::try_from(bytes)?)
                .context("CPU KV snapshot total byte count overflow")
        })
    }

    pub(super) fn snapshot(
        &mut self,
        allocator: &nxrt_session::HostTensorAllocator,
        purpose: super::NativeSnapshotPurpose,
    ) -> anyhow::Result<CpuKvSnapshot> {
        let mut entries = Vec::new();
        entries
            .try_reserve_exact(self.bindings.len())
            .context("reserve admitted Native CPU KV snapshot entry descriptors before copying")?;
        for (binding, pair) in self.bindings.iter_mut().zip(&self.pairs) {
            let rows = CpuKvSnapshotRows::capture(allocator, binding, self.logical_len, purpose)
                .with_context(|| format!("snapshot live CPU KV input '{}'", pair.1))?;
            entries.push(CpuKvSnapshotEntry {
                pair: pair.clone(),
                shape: binding.physical_shape().to_vec(),
                dtype: binding.dtype,
                rows,
            });
        }
        Ok(CpuKvSnapshot {
            logical_len: self.logical_len,
            entries,
        })
    }

    pub(super) fn validate_snapshot_layout(&self, snapshot: &CpuKvSnapshot) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.bindings.len() == snapshot.entries.len()
                && self.pairs.len() == snapshot.entries.len(),
            "CPU KV snapshot binding count differs from the live decoder; restore with the original decoder"
        );
        // Check the complete destination before the first write. Capacity may
        // have grown, but the pair, dtype and non-sequence axes must agree.
        for ((binding, pair), entry) in self.bindings.iter().zip(&self.pairs).zip(&snapshot.entries)
        {
            let (blocks, _, row_bytes) = live_kv_geometry(binding, 0)?;
            let shape = binding.physical_shape();
            let live_bytes = snapshot
                .logical_len
                .checked_mul(row_bytes)
                .context("CPU KV snapshot live row size overflow")?;
            anyhow::ensure!(
                pair == &entry.pair
                    && binding.dtype == entry.dtype
                    && shape.len() == entry.shape.len()
                    && shape
                        .iter()
                        .zip(&entry.shape)
                        .enumerate()
                        .all(|(axis, (a, b))| axis == 2 || a == b)
                    && entry.rows.len() == blocks
                    && entry.rows.iter().all(|rows| rows.len() == live_bytes),
                "CPU KV snapshot for '{}' has mismatched ports, dtype, geometry or live rows; restore with its original decoder",
                pair.1
            );
        }
        Ok(())
    }

    pub(super) fn restore_snapshot(&mut self, snapshot: &CpuKvSnapshot) -> anyhow::Result<()> {
        self.validate_snapshot_layout(snapshot)?;
        for binding in &self.bindings {
            live_kv_geometry(binding, snapshot.logical_len)?;
        }
        for (binding, entry) in self.bindings.iter_mut().zip(&snapshot.entries) {
            let (_, capacity, row_bytes) = live_kv_geometry(binding, snapshot.logical_len)?;
            for (block, rows) in entry.rows.iter().enumerate() {
                binding
                    .write_bytes(block_offset(block, capacity, row_bytes), rows)
                    .with_context(|| format!("restore live CPU KV input '{}'", entry.pair.1))?;
            }
        }
        self.set_logical_len(snapshot.logical_len)
    }

    pub(super) fn contains_past(&self, past: &str) -> bool {
        self.pairs.iter().any(|(_, p)| p == past)
    }

    pub(super) fn contains_present(&self, present: &str) -> bool {
        self.pairs.iter().any(|(p, _)| p == present)
    }

    /// Build persistent fixed-stride CPU KV bindings for every growable
    /// `pkg.nxrt._private::StorageAttention` KV pair in a pure-attention or
    /// hybrid decoder. Non-append states (recurrent ShortConv, bounded SWA
    /// caches) remain in `self.past` and continue to flow normally.
    pub(crate) fn new_storage_attention(
        session: &mut InferenceSession,
        present_to_past: &HashMap<String, String>,
        state_bindings: &state_bindings::NativeStateBindings,
        max_len: usize,
        metadata_scope: Option<&crate::ProcessorAllocationScope>,
    ) -> anyhow::Result<Option<Self>> {
        let initial_cap = max_len.clamp(1, 512);
        let eligible =
            eligible_storage_attention_kv_pairs(session.graph(), present_to_past, state_bindings);
        if eligible.is_empty() {
            return Ok(None);
        }
        let mut pairs = Vec::with_capacity(eligible.len());
        for (present, past) in eligible {
            let Some(past_meta) = session.inputs().iter().find(|meta| meta.name == past) else {
                continue;
            };
            let present_meta = session.outputs().iter().find(|meta| meta.name == present);
            if CpuKvBindingGeometry::resolve(past_meta, present_meta, initial_cap).is_ok() {
                pairs.push((present, past));
            }
        }
        if pairs.is_empty() {
            return Ok(None);
        }
        pairs.sort_unstable_by(|left, right| left.1.cmp(&right.1));
        let count = pairs.len();
        let names = pairs
            .iter()
            .try_fold(0usize, |sum, (present, past)| {
                sum.checked_add(present.len())?.checked_add(past.len())
            })
            .context("Native CPU StorageAttention KV name inventory overflows")?;
        let slot = std::mem::size_of::<DeviceIoBinding>()
            + std::mem::size_of::<Option<crate::ProcessorExternalAdmission>>()
            + 2 * std::mem::size_of::<(String, String)>();
        let state_bound = count
            .checked_mul(slot)
            .and_then(|v| v.checked_add(names.checked_mul(2)?))
            .context("Native CPU StorageAttention KV container inventory overflows")?;
        let mut state_metadata = admit_cpu_metadata(metadata_scope, state_bound)?;
        let mut binding_metadata = Vec::with_capacity(count);
        let mut bound_pairs = Vec::with_capacity(count);
        let mut bindings = Vec::with_capacity(count);
        for (present, past) in pairs {
            let past_meta = session
                .inputs()
                .iter()
                .find(|meta| meta.name == past)
                .with_context(|| format!("missing native KV input metadata for '{past}'"))?;
            let present_meta = session.outputs().iter().find(|meta| meta.name == present);
            let geometry = CpuKvBindingGeometry::resolve(past_meta, present_meta, initial_cap)
                .map_err(|reason| {
                    anyhow::anyhow!(
                        "validated CPU StorageAttention KV geometry changed during binding construction ({reason})"
                    )
                })?;
            let mut descriptor = admit_cpu_metadata(
                metadata_scope,
                binding_metadata_bound(&past, &present, geometry.physical.len())?,
            )?;
            let physical_shape = geometry.physical.to_vec();
            let mut logical_shape = physical_shape.clone();
            logical_shape[2] = 0;
            let binding = session.allocate_device_binding_fixed_strides(
                past.clone(),
                present.clone(),
                past_meta.dtype,
                physical_shape,
                logical_shape,
            )?;
            audit_cpu_metadata(
                &mut descriptor,
                binding
                    .descriptor_capacity_bytes()
                    .context("Native CPU KV descriptor capacity overflows")?,
            )?;
            bindings.push(binding);
            binding_metadata.push(descriptor);
            bound_pairs.push((present, past));
        }
        let actual = Self::container_descriptor_bytes(&bindings, &bound_pairs, &binding_metadata)?;
        audit_cpu_metadata(&mut state_metadata, actual)?;
        tracing::debug!(
            kv_pairs = bound_pairs.len(),
            initial_cap,
            "enabled fixed-stride in-place CPU KV cache for StorageAttention"
        );
        Ok(Some(Self {
            bindings,
            pairs: bound_pairs,
            max_len: initial_cap,
            logical_len: 0,
            binding_metadata,
            state_metadata,
            metadata_scope: metadata_scope.cloned(),
        }))
    }

    /// Build persistent CPU KV bindings, or `Ok(None)` when the model is not
    /// eligible for the in-place path (any KV input that is not rank-4
    /// f32/f16/bf16 with matching present/past dtypes, static head geometry,
    /// and exclusive `com.microsoft::GroupQueryAttention` past/present
    /// consumers). `present_to_past` must contain only growable attention KV
    /// pairs — recurrent state pairs are handled by the host copy path and
    /// their presence disables this fast path upstream.
    pub(crate) fn new(
        session: &mut InferenceSession,
        present_to_past: &HashMap<String, String>,
        max_len: usize,
        metadata_scope: Option<&crate::ProcessorAllocationScope>,
    ) -> anyhow::Result<Option<Self>> {
        // Optional in-place eligibility reads the declared inventory without
        // allocating or consuming capacity for a profile that cannot be used.
        if let Err(reason) = all_pasts_consumed_by_gqa(session.graph(), present_to_past) {
            tracing::debug!(
                kv_pairs = present_to_past.len(),
                reason = %reason,
                "declining native CPU in-place KV cache"
            );
            return Ok(None);
        }
        for (present, past) in present_to_past {
            let past_meta = session
                .inputs()
                .iter()
                .find(|meta| &meta.name == past)
                .with_context(|| format!("missing native KV input metadata for '{past}'"))?;
            let present_meta = session.outputs().iter().find(|meta| &meta.name == present);
            if let Err(reason) = CpuKvBindingGeometry::resolve(past_meta, present_meta, max_len) {
                tracing::debug!(
                    past = %past,
                    present = %present,
                    reason = %reason,
                    "declining native CPU in-place KV cache"
                );
                return Ok(None);
            }
        }
        let count = present_to_past.len();
        let names = present_to_past
            .iter()
            .try_fold(0usize, |sum, (present, past)| {
                sum.checked_add(present.len())?.checked_add(past.len())
            })
            .context("Native CPU KV name inventory overflows; reduce the binding inventory")?;
        let slot = std::mem::size_of::<DeviceIoBinding>()
            + std::mem::size_of::<Option<crate::ProcessorExternalAdmission>>()
            + 2 * std::mem::size_of::<(String, String)>();
        let state_bound = count
            .checked_mul(slot)
            .and_then(|v| v.checked_add(names.checked_mul(2)?))
            .context("Native CPU KV container inventory overflows; reduce the binding inventory")?;
        let mut state_metadata = admit_cpu_metadata(metadata_scope, state_bound)?;
        let mut pairs = present_to_past
            .iter()
            .map(|(present, past)| (present.clone(), past.clone()))
            .collect::<Vec<_>>();
        pairs.sort_unstable_by(|left, right| left.1.cmp(&right.1));
        let mut binding_metadata = Vec::with_capacity(count);
        let mut bound_pairs = Vec::with_capacity(pairs.len());
        let mut bindings = Vec::with_capacity(pairs.len());
        for (present, past) in pairs {
            let past_meta = session
                .inputs()
                .iter()
                .find(|meta| meta.name == past)
                .with_context(|| format!("missing native KV input metadata for '{past}'"))?;
            let present_meta = session.outputs().iter().find(|meta| meta.name == present);
            let geometry = CpuKvBindingGeometry::resolve(past_meta, present_meta, max_len)
                .map_err(|reason| anyhow::anyhow!("validated CPU KV geometry changed during binding construction ({reason}); retain immutable graph I/O metadata"))?;
            let mut descriptor = admit_cpu_metadata(
                metadata_scope,
                binding_metadata_bound(&past, &present, geometry.physical.len())?,
            )?;
            let physical_shape = geometry.physical.to_vec();
            let mut logical_shape = physical_shape.clone();
            logical_shape[2] = 0;
            let binding = session.allocate_device_binding(
                past.clone(),
                Some(present.clone()),
                past_meta.dtype,
                physical_shape,
                logical_shape,
            )?;
            audit_cpu_metadata(
                &mut descriptor,
                binding
                    .descriptor_capacity_bytes()
                    .context("Native CPU KV descriptor capacity overflows")?,
            )?;
            bindings.push(binding);
            binding_metadata.push(descriptor);
            bound_pairs.push((present, past));
        }
        if bindings.is_empty() {
            return Ok(None);
        }
        let actual = Self::container_descriptor_bytes(&bindings, &bound_pairs, &binding_metadata)?;
        audit_cpu_metadata(&mut state_metadata, actual)?;
        Ok(Some(Self {
            bindings,
            pairs: bound_pairs,
            max_len,
            logical_len: 0,
            binding_metadata,
            state_metadata,
            metadata_scope: metadata_scope.cloned(),
        }))
    }

    /// Grow every KV binding so the cache can hold at least `needed` positions,
    /// preserving the first `live` positions already written.
    ///
    /// Capacity is the *third* axis of a `[B, H, capacity, Dh]` cache, not the
    /// outermost one, so a larger capacity relocates every head: head `i` starts
    /// at `i * capacity * Dh`. The live prefix is therefore carried over as one
    /// contiguous run per `(batch, head)` block rather than a single memcpy, and
    /// the trailing slots of each block are left untouched because only the
    /// first `logical_len` rows of a block are ever read back.
    ///
    /// Growth doubles (bounded below by `needed`), so re-binding is amortised
    /// O(1) per token and a decode that runs to length `n` copies O(n) rows in
    /// total rather than O(n) per step. Old binding, owned live-row staging
    /// and replacement coexist until the copy succeeds; all retain their owners.
    ///
    /// `live` is the caller's history length, which is expected to equal
    /// `self.logical_len`; it is passed explicitly rather than read from the
    /// field so the rows actually preserved are the caller's decision, and
    /// clamped so a stale value cannot read past the buffer it is leaving.
    ///
    /// On failure no binding is replaced and `max_len` stays at the old value,
    /// so every K/V pair keeps identical physical capacity and GQA never sees
    /// mismatched extents after a failed grow or restore.
    pub(crate) fn grow_to(
        &mut self,
        session: &InferenceSession,
        needed: usize,
        live: usize,
    ) -> anyhow::Result<()> {
        if needed <= self.max_len {
            return Ok(());
        }
        let new_max = needed.max(self.max_len.saturating_mul(2));
        let live = live.min(self.max_len);
        // Stage every replacement before publishing any of them so a mid-loop
        // allocation failure leaves all live K/V bindings at identical capacity.
        let mut staged: Vec<(
            usize,
            DeviceIoBinding,
            Option<crate::ProcessorExternalAdmission>,
        )> = Vec::with_capacity(self.bindings.len());
        for (index, binding) in self.bindings.iter_mut().enumerate() {
            if binding.physical_shape()[2] >= new_max {
                continue;
            }
            let (replacement, metadata) = Self::regrow(
                session,
                binding,
                &self.pairs[index],
                new_max,
                live,
                self.metadata_scope.as_ref(),
            )?;
            staged.push((index, replacement, metadata));
        }
        for (index, replacement, metadata) in staged {
            self.bindings[index] = replacement;
            self.binding_metadata[index] = metadata;
        }
        self.max_len = new_max;
        Ok(())
    }

    /// Allocate only the bindings of an admitted slot, never the history
    /// or the high-water capacity of an earlier conversation.
    pub(super) fn empty_slot(&self, session: &InferenceSession) -> anyhow::Result<Self> {
        let scope = self.metadata_scope.as_ref();
        let mut state_metadata = admit_cpu_metadata(
            scope,
            Self::container_descriptor_bytes(&self.bindings, &self.pairs, &self.binding_metadata)?,
        )?;
        let pairs = self.pairs.clone();
        let mut bindings = Vec::with_capacity(pairs.len());
        let mut binding_metadata = Vec::with_capacity(pairs.len());
        let capacity = self.max_len.min(512);
        for (binding, pair) in self.bindings.iter().zip(&pairs) {
            let (empty, grant) = Self::allocate_like(session, binding, pair, capacity, 0, scope)?;
            bindings.push(empty);
            binding_metadata.push(grant);
        }
        audit_cpu_metadata(
            &mut state_metadata,
            Self::container_descriptor_bytes(&bindings, &pairs, &binding_metadata)?,
        )?;
        Ok(Self {
            bindings,
            pairs,
            max_len: capacity,
            logical_len: 0,
            binding_metadata,
            state_metadata,
            metadata_scope: scope.cloned(),
        })
    }

    /// Re-bind one KV pair at `capacity`, carrying its first `live` rows over.
    fn regrow(
        session: &InferenceSession,
        binding: &mut DeviceIoBinding,
        pair: &(String, String),
        capacity: usize,
        live: usize,
        metadata_scope: Option<&crate::ProcessorAllocationScope>,
    ) -> anyhow::Result<(DeviceIoBinding, Option<crate::ProcessorExternalAdmission>)> {
        // Staging shapes and the OwnedHostArray byte shape are temporary,
        // separately admitted and retained until their backing is dropped.
        let _scratch = admit_cpu_metadata(metadata_scope, std::mem::size_of::<usize>())?;
        let physical = binding.physical_shape();
        let dtype = binding.dtype;
        let row_bytes = physical[3] * dtype.byte_size();
        // Both the old binding and owned live-row staging remain funded
        // while the replacement is admitted and filled.
        let carried = PendingCpuKvRows::new(CpuKvSnapshotRows::capture(
            &session.host_tensor_allocator()?,
            binding,
            live,
            super::NativeSnapshotPurpose::Independent,
        )?);
        let (mut grown, metadata) =
            Self::allocate_like(session, binding, pair, capacity, live, metadata_scope)?;
        for (block, rows) in carried.iter().enumerate() {
            grown.write_bytes(block_offset(block, capacity, row_bytes), rows)?;
        }
        Ok((grown, metadata))
    }

    fn allocate_like(
        session: &InferenceSession,
        binding: &DeviceIoBinding,
        (present, past): &(String, String),
        capacity: usize,
        live: usize,
        metadata_scope: Option<&crate::ProcessorAllocationScope>,
    ) -> anyhow::Result<(DeviceIoBinding, Option<crate::ProcessorExternalAdmission>)> {
        let mut metadata = admit_cpu_metadata(
            metadata_scope,
            binding_metadata_bound(past, present, binding.physical_shape().len())?,
        )?;
        let dtype = binding.dtype;
        let mut grown_physical = binding.physical_shape().to_vec();
        grown_physical[2] = capacity;
        let mut logical = grown_physical.clone();
        logical[2] = live;
        let grown = if binding.fixed_physical_strides() {
            session.allocate_device_binding_fixed_strides(
                past.clone(),
                present.clone(),
                dtype,
                grown_physical,
                logical,
            )?
        } else {
            session.allocate_device_binding(
                past.clone(),
                Some(present.clone()),
                dtype,
                grown_physical,
                logical,
            )?
        };
        audit_cpu_metadata(
            &mut metadata,
            grown
                .descriptor_capacity_bytes()
                .context("grown Native CPU KV descriptor capacity overflows")?,
        )?;
        Ok((grown, metadata))
    }

    /// Assemble a state directly from already-allocated bindings.
    ///
    /// Test-only: [`Self::new`] additionally requires a GQA-shaped graph, and
    /// the growth logic is independent of how the bindings were obtained.
    #[cfg(test)]
    pub(crate) fn from_parts_for_test(
        bindings: Vec<DeviceIoBinding>,
        pairs: Vec<(String, String)>,
        max_len: usize,
        logical_len: usize,
    ) -> Self {
        let binding_metadata = (0..bindings.len()).map(|_| None).collect();
        Self {
            bindings,
            pairs,
            max_len,
            logical_len,
            binding_metadata,
            state_metadata: None,
            metadata_scope: None,
        }
    }

    #[cfg(test)]
    pub(crate) fn binding_for_test(&mut self, index: usize) -> &mut DeviceIoBinding {
        &mut self.bindings[index]
    }

    /// Validate that every KV binding can adopt logical length `len` without
    /// mutating any binding.
    pub(crate) fn validate_logical_len(&self, len: usize) -> anyhow::Result<()> {
        for binding in &self.bindings {
            binding.validate_logical_axis(2, len)?;
        }
        Ok(())
    }

    /// Advance every KV binding's logical sequence length to `len`, exposing the
    /// freshly-appended rows to the next step's consumers.
    pub(crate) fn set_logical_len(&mut self, len: usize) -> anyhow::Result<()> {
        self.validate_logical_len(len)?;
        for binding in &mut self.bindings {
            binding.set_logical_axis(2, len)?;
        }
        self.logical_len = len;
        Ok(())
    }
}

fn live_kv_geometry(
    binding: &DeviceIoBinding,
    live: usize,
) -> anyhow::Result<(usize, usize, usize)> {
    let shape = binding.physical_shape();
    anyhow::ensure!(
        shape.len() == 4 && live <= shape[2],
        "CPU KV snapshot requires rank-4 storage with capacity >= {live}, got {shape:?}; grow the cache before restoration"
    );
    let blocks = shape[0]
        .checked_mul(shape[1])
        .context("CPU KV snapshot batch/head extent overflow")?;
    let row_bytes = shape[3]
        .checked_mul(binding.dtype.byte_size())
        .context("CPU KV snapshot row byte count overflow")?;
    blocks
        .checked_mul(shape[2])
        .and_then(|rows| rows.checked_mul(row_bytes))
        .context("CPU KV snapshot storage byte count overflow")?;
    Ok((blocks, shape[2], row_bytes))
}

/// Byte offset of `block`'s first row in a `[B, H, capacity, Dh]` cache, where
/// a "block" is one `(batch, head)` pair and `row_bytes == Dh * element_size`.
///
/// Capacity sits on the third axis, so each block owns `capacity` rows and
/// changing the capacity moves every block but the first. This is the whole
/// reason a grow cannot be a single memcpy.
fn block_offset(block: usize, capacity: usize, row_bytes: usize) -> usize {
    block * capacity * row_bytes
}

/// Read the persistent CPU KV cache capacity override, falling back to
/// [`DEFAULT_CPU_KV_MAX_LEN`].
pub(crate) fn cpu_inplace_kv_max_len_from_env() -> anyhow::Result<usize> {
    match std::env::var("ONNX_GENAI_CPU_KV_MAX_LEN") {
        Ok(value) => {
            let parsed = value.trim().parse::<usize>().with_context(|| {
                format!("invalid ONNX_GENAI_CPU_KV_MAX_LEN={value:?}: expected a positive integer")
            })?;
            if parsed == 0 {
                bail!("ONNX_GENAI_CPU_KV_MAX_LEN must be greater than zero");
            }
            Ok(parsed)
        }
        Err(std::env::VarError::NotPresent) => Ok(DEFAULT_CPU_KV_MAX_LEN),
        Err(error) => Err(error).context("read ONNX_GENAI_CPU_KV_MAX_LEN"),
    }
}

/// Verify every `(present, past)` KV pair is exclusively consumed and produced
/// by `com.microsoft::GroupQueryAttention` at its physical-capacity past/present
/// slots (`inputs[3] -> outputs[1]` for key, `inputs[4] -> outputs[2]` for
/// value).
///
/// Checking *every* consumer of `past` (not just "at least one GQA node") is
/// load-bearing: an extra logical-shape consumer (e.g. `Shape` on `past_key`
/// alone) causes the executor to expose logical extent 0 on K while exposing
/// physical capacity on V, which GQA rejects as mismatched cache extents.
pub(crate) fn all_pasts_consumed_by_gqa(
    graph: &nxrt_ir::Graph,
    present_to_past: &HashMap<String, String>,
) -> Result<(), String> {
    if present_to_past.is_empty() {
        return Err("decoder has no growable KV pairs".to_string());
    }
    fn subgraph_mentions_name(graph: &nxrt_ir::Graph, name: &str) -> bool {
        graph.subgraphs().values().any(|sub| {
            sub.values()
                .values()
                .any(|v| v.name.as_deref() == Some(name))
                || subgraph_mentions_name(sub, name)
        })
    }
    let mut matched_gqa: HashMap<nxrt_ir::NodeId, (bool, bool)> = HashMap::new();
    for (present, past) in present_to_past {
        let Some(&past_id) = graph
            .inputs()
            .iter()
            .find(|&&id| graph.value(id).name.as_deref() == Some(past.as_str()))
        else {
            return Err(format!("past KV '{past}' is not a top-level graph input"));
        };
        if graph.outputs().contains(&past_id) {
            return Err(format!(
                "past KV '{past}' is also a graph output and cannot alias physical capacity"
            ));
        }
        if subgraph_mentions_name(graph, past) {
            return Err(format!(
                "past KV '{past}' is referenced by a nested subgraph and cannot alias physical capacity"
            ));
        }
        let Some(&present_id) = graph
            .outputs()
            .iter()
            .find(|&&id| graph.value(id).name.as_deref() == Some(present.as_str()))
        else {
            return Err(format!(
                "present KV '{present}' is not a top-level graph output"
            ));
        };
        if !graph.uses(present_id).is_empty() || subgraph_mentions_name(graph, present) {
            return Err(format!(
                "present KV '{present}' has internal or nested-subgraph consumers that may expect logical length"
            ));
        }
        let uses = graph.uses(past_id);
        let &[(consumer_id, slot)] = uses.as_slice() else {
            return Err(format!(
                "past KV '{past}' has {} consumers; in-place binding requires a single owning GroupQueryAttention consumer",
                uses.len()
            ));
        };
        let node = graph.node(consumer_id);
        if node.domain() != "com.microsoft"
            || node.op_type != "GroupQueryAttention"
            || !matches!(slot, 3 | 4)
        {
            return Err(format!(
                "past KV '{past}' is consumed by {}::{} at slot {slot}, which requires logical length",
                node.domain(),
                node.op_type
            ));
        }
        let expected_output_slot = if slot == 3 { 1 } else { 2 };
        if node.outputs().get(expected_output_slot).copied().flatten() != Some(present_id) {
            return Err(format!(
                "present KV '{present}' is not produced by the GroupQueryAttention node consuming '{past}'"
            ));
        }
        let entry = matched_gqa.entry(consumer_id).or_insert((false, false));
        if slot == 3 {
            entry.0 = true;
        } else {
            entry.1 = true;
        }
    }
    for (node_id, (has_k, has_v)) in matched_gqa {
        if !(has_k && has_v) {
            return Err(format!(
                "GroupQueryAttention node {node_id:?} binds only one side of its KV cache (key={has_k}, value={has_v}); in-place binding requires both K and V"
            ));
        }
    }
    Ok(())
}

/// Find every append-only `(present, past)` KV pair exclusively consumed and
/// produced by a `pkg.nxrt._private::StorageAttention` node (`inputs[4] -> outputs[1]`
/// for key, `inputs[5] -> outputs[2]` for value) with both K and V present on
/// that node. Non-append replacement/bounded states are excluded so hybrid
/// decoders keep them in `self.past` while appending full-attention KV in place.
fn eligible_storage_attention_kv_pairs(
    graph: &nxrt_ir::Graph,
    present_to_past: &HashMap<String, String>,
    state_bindings: &state_bindings::NativeStateBindings,
) -> Vec<(String, String)> {
    fn subgraph_mentions_name(graph: &nxrt_ir::Graph, name: &str) -> bool {
        graph.subgraphs().values().any(|sub| {
            sub.values()
                .values()
                .any(|v| v.name.as_deref() == Some(name))
                || subgraph_mentions_name(sub, name)
        })
    }
    type KvPair = (String, String);
    let mut by_node: HashMap<nxrt_ir::NodeId, (Option<KvPair>, Option<KvPair>)> = HashMap::new();
    for (present, past) in present_to_past {
        if !matches!(
            state_bindings.get(past).map(|s| &s.update),
            Some(nxrt_metadata::StateUpdate::Append)
        ) {
            continue;
        }
        let Some(&past_id) = graph
            .inputs()
            .iter()
            .find(|&&id| graph.value(id).name.as_deref() == Some(past.as_str()))
        else {
            continue;
        };
        if graph.outputs().contains(&past_id) || subgraph_mentions_name(graph, past) {
            continue;
        }
        let Some(&present_id) = graph
            .outputs()
            .iter()
            .find(|&&id| graph.value(id).name.as_deref() == Some(present.as_str()))
        else {
            continue;
        };
        if !graph.uses(present_id).is_empty() || subgraph_mentions_name(graph, present) {
            continue;
        }
        let uses = graph.uses(past_id);
        let &[(consumer_id, slot)] = uses.as_slice() else {
            continue;
        };
        let node = graph.node(consumer_id);
        let is_storage_attn = node.domain() == nxrt_ir::RUNTIME_DOMAIN
            && node.op_type == nxrt_ir::storage_attention::OP;
        let is_standard_f32_attn = node.is_default_domain()
            && node.op_type == "Attention"
            && graph.value(past_id).dtype() == nxrt_ir::DataType::Float32
            && graph.value(present_id).dtype() == nxrt_ir::DataType::Float32
            && node
                .inputs()
                .first()
                .copied()
                .flatten()
                .is_some_and(|q| graph.value(q).dtype() == nxrt_ir::DataType::Float32);
        if (!is_storage_attn && !is_standard_f32_attn) || !matches!(slot, 4 | 5) {
            continue;
        }
        let expected_output_slot = if slot == 4 { 1 } else { 2 };
        if node.outputs().get(expected_output_slot).copied().flatten() != Some(present_id) {
            continue;
        }
        let entry = by_node.entry(consumer_id).or_insert((None, None));
        if slot == 4 {
            entry.0 = Some((present.clone(), past.clone()));
        } else {
            entry.1 = Some((present.clone(), past.clone()));
        }
    }
    let mut pairs = Vec::new();
    for (k, v) in by_node.into_values() {
        if let (Some(k), Some(v)) = (k, v) {
            pairs.push(k);
            pairs.push(v);
        }
    }
    pairs
}

/// Resolved geometry of the CPU kernel's explicit rank-4 f32/f16/bf16 in-place
/// profile. This stack value owns no allocation and can be computed before
/// admission.
pub(super) struct CpuKvBindingGeometry {
    physical: [usize; 4],
}
impl CpuKvBindingGeometry {
    pub(super) fn resolve(
        past: &nxrt_session::IoMeta,
        present: Option<&nxrt_session::IoMeta>,
        max_len: usize,
    ) -> Result<Self, String> {
        if !matches!(
            past.dtype,
            DataType::Float32 | DataType::Float16 | DataType::BFloat16
        ) {
            return Err(format!(
                "unsupported KV dtype {:?} (expected Float32, Float16, or BFloat16)",
                past.dtype
            ));
        }
        let Some(present) = present else {
            return Err("paired present KV output metadata is missing".to_string());
        };
        if present.dtype != past.dtype {
            return Err(format!(
                "present KV dtype {:?} does not match past KV dtype {:?}",
                present.dtype, past.dtype
            ));
        }
        if past.shape.len() != 4 {
            return Err(format!(
                "expected rank-4 KV shape [B, H, S, D], got rank {}",
                past.shape.len()
            ));
        }
        let mut physical = [0; 4];
        for (axis, dim) in past.shape.iter().copied().enumerate() {
            physical[axis] = match axis {
                0 => 1,
                2 => max_len,
                _ => {
                    if let Dim::Static(value) = dim {
                        value
                    } else {
                        return Err(format!(
                            "KV axis {axis} is dynamic ({dim:?}); in-place binding requires static head geometry"
                        ));
                    }
                }
            };
        }
        Ok(Self { physical })
    }
}

#[derive(Clone, Copy)]
pub(super) enum NativeCpuSelection<'a> {
    Logits,
    Greedy,
    Sampled(&'a nxrt_ort::DeviceSampleParams),
}

impl NativeDecodeSession {
    /// No committed state changes until the caller accepts a prefix.
    pub(crate) fn stage_cpu_verify_tail<'draft>(
        &mut self,
        draft: &'draft [TokenId],
        base: usize,
    ) -> anyhow::Result<Option<(LogitsBatch, NativeCpuVerifyTail<'draft>)>> {
        let rows = draft.len();
        if rows == 0
            || base != self.current_len
            || self.cuda.is_some()
            || self.cpu_kv.is_some()
            || !self.compressed_state.is_empty()
            || self.has_request_static_inputs()
            || self.has_eager_step_inputs()
            || !self.session.device_id().is_host_accessible()
        {
            return Ok(None);
        }
        let Some(history) = self.past.version() else {
            return Ok(None);
        };
        let Some(position_name) = self
            .step_input_name(NativeStepInputSource::PositionIds)
            .map(str::to_owned)
        else {
            return Ok(None);
        };
        let total = base.checked_add(rows).context(
            "Native verification exceeds the Host position range; reduce the draft width",
        )?;
        let mut plans = Vec::new();
        let mut output_policy = None;
        for (present, past) in &self.present_to_past {
            let Some(state) = self.state_bindings.get(past) else {
                return Ok(None);
            };
            let Some(tensor) = self.past.get(past) else {
                return Ok(None);
            };
            let (limit, policy) = match state.verify_state {
                state_bindings::VerifyState::CompactKv(limit, policy) => (limit as usize, policy),
                state_bindings::VerifyState::WholeReplacement => continue,
                state_bindings::VerifyState::Unsupported => {
                    tracing::debug!(
                        past,
                        present,
                        "compact Native KV verification declined: state has neither a proven compact contract nor a declared whole-replacement carry"
                    );
                    return Ok(None);
                }
            };
            if output_policy
                .replace(policy)
                .is_some_and(|prior| prior != policy)
            {
                tracing::debug!(
                    "compact Native KV verification declined: bindings mix incompatible compiled output policies"
                );
                return Ok(None);
            }
            let &[1, heads, capacity, width] = tensor.shape.as_slice() else {
                return Ok(None);
            };
            if rows > limit
                || total > capacity
                || rows >= capacity
                || heads == 0
                || width == 0
                || tensor.dtype != DataType::Float16
                || tensor.device() != self.session.device_id()
            {
                tracing::debug!(
                    past,
                    present,
                    rows,
                    base,
                    capacity,
                    limit,
                    "compact Native KV verification declined: compiled contract or physical bounds do not cover this append"
                );
                return Ok(None);
            }
            let Ok(bytes) = tensor.try_as_host_bytes() else {
                return Ok(None);
            };
            if !(bytes.as_ptr() as usize).is_multiple_of(2)
                || nxrt_ir::checked_expected_bytes(tensor.dtype, &tensor.shape) != Some(bytes.len())
            {
                return Ok(None);
            }
            plans.push((past.clone(), present.clone(), heads, capacity, width));
        }
        if plans.is_empty() {
            return Ok(None);
        }
        let owned = self.prepare_cpu_step_inputs(draft, base, total, &[], false)?;
        let Some((owned_position_name, positions)) =
            owned.iter().find(|(name, _)| name == &position_name)
        else {
            tracing::debug!(
                "compact Native KV verification declined: prepared inputs omit position input '{position_name}'"
            );
            return Ok(None);
        };
        if !NativeCpuVerifyTail::verify_positions(positions, base, rows) {
            tracing::debug!(
                "compact Native KV verification declined: position input '{owned_position_name}' does not name a contiguous append at {base}"
            );
            return Ok(None);
        }
        let inputs = owned
            .iter()
            .map(|(name, tensor)| (name.as_str(), tensor))
            .chain(
                self.past
                    .iter()
                    .map(|(name, owner)| (name.as_str(), &***owner)),
            )
            .map(|(name, tensor)| {
                let retain_original = plans.iter().any(|(past, ..)| past == name);
                scoped_native_host_input(name, tensor, retain_original)
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        if output_policy == Some(state_bindings::VerifyOutputPolicy::CallerSizedRetained) {
            for (name, view) in &inputs {
                if plans.iter().any(|(past, ..)| past == name) && !view.has_live_retained_backing()
                {
                    tracing::debug!(
                        past = name,
                        "compact Native KV verification declined: no live original retained Host backing"
                    );
                    return Ok(None);
                }
            }
        }
        let mut outputs = Vec::with_capacity(plans.len());
        for (_, present, heads, _, width) in &plans {
            let shape = vec![1, *heads, rows, *width];
            let output = self
                .session
                .allocate_device_output_binding(
                    present.clone(),
                    DataType::Float16,
                    shape.clone(),
                    shape,
                )
                .context("allocate draft-sized Native KV outputs; reduce speculative width or disable speculation")?;
            outputs.push(output);
        }
        let forward = crate::execution_metrics::ForwardObservation::new(
            crate::execution_metrics::ExecutedTokens(rows),
            crate::execution_metrics::SequenceLength(total),
            crate::execution_metrics::ForwardRows(1),
        );
        let pairs = || {
            plans
                .iter()
                .map(|(past, present, ..)| (past.as_str(), present.as_str()))
                .collect::<Vec<_>>()
        };
        let result = match output_policy.expect("nonempty compact plans have a policy") {
            state_bindings::VerifyOutputPolicy::CallerSizedRetained => {
                self.session.run_host_inputs_with_retained_kv_tails(
                    &inputs,
                    &mut outputs,
                    &pairs(),
                    owned_position_name,
                )
            }
            #[cfg(feature = "staged-kv-tail-test-probe")]
            state_bindings::VerifyOutputPolicy::CallerSizedProbe => self
                .session
                .run_host_inputs_with_caller_sized_kv_tails_for_test(
                    &inputs,
                    &mut outputs,
                    &pairs(),
                    owned_position_name,
                ),
            state_bindings::VerifyOutputPolicy::KernelSized => self
                .session
                .run_host_inputs_with_device_bindings(&inputs, &mut outputs),
        };
        let result = result
            .context("run Native compact KV verification; committed history was not lent for writing, recreate the provider if completion failed")?;
        forward.completed();
        let mut tails = Vec::with_capacity(plans.len());
        let mut replacements = Vec::new();
        let mut logits = None;
        let mut hidden = std::collections::BTreeMap::new();
        for (meta, tensor) in self.session.outputs().iter().zip(result) {
            if let Some(index) = plans
                .iter()
                .position(|(_, present, ..)| present == &meta.name)
            {
                anyhow::ensure!(
                    tensor.is_none(),
                    "compact Native KV output '{}' returned a separate tensor; fix the provider's v1 bound output implementation",
                    meta.name
                );
                let (past, _, heads, capacity, width) = &plans[index];
                let bytes = outputs[index].read_bytes().with_context(|| {
                    format!(
                        "read completed compact Native KV output '{}'; discard this verification",
                        meta.name
                    )
                })?;
                anyhow::ensure!(
                    nxrt_ir::checked_expected_bytes(DataType::Float16, &[1, *heads, rows, *width])
                        == Some(bytes.len()),
                    "compact Native KV output '{}' does not cover exactly {rows} draft rows; fix the provider's v1 output geometry",
                    meta.name
                );
                tails.push(VerifyTailBinding {
                    past: past.clone(),
                    heads: *heads,
                    capacity: *capacity,
                    row_bytes: *width * 2,
                    bytes,
                });
                continue;
            }

            let Some(tensor) = tensor else {
                bail!(
                    "compact Native verification omitted output '{}'; return every unbound graph output",
                    meta.name
                );
            };
            if meta.name == self.logits {
                logits = Some(tensor);
            } else if self.conditioning_outputs.contains(&meta.name) {
                hidden.insert(meta.name.clone(), tensor);
            } else if let Some(past) = self.present_to_past.get(&meta.name) {
                let state = self
                    .state_bindings
                    .get(past)
                    .expect("all pairs preflighted");
                state.validate_shape(past, tensor.dtype, &tensor.shape, total)?;
                state.validate_transition(past, &self.past[past].shape, &tensor.shape)?;
                replacements.push((past.clone(), tensor));
            }
        }
        anyhow::ensure!(
            tails.len() == plans.len(),
            "compact Native verification omitted a KV binding; return all compiled outputs"
        );
        let (result, conditioning) = self.prepare_cpu_logits_and_hidden(
            logits,
            hidden,
            false,
            NativeCpuForwardPurpose::Generation,
        )?;
        let NativeCpuDecodeResult::Logits(logits) = result else {
            unreachable!("compact verification requests all logits");
        };
        Ok(Some((
            logits,
            NativeCpuVerifyTail {
                origin: self.physical_output_origin.clone(),
                history,
                base,
                draft,
                tails,
                replacements,
                conditioning,
            },
        )))
    }

    #[cfg(feature = "staged-kv-tail-test-probe")]
    #[doc(hidden)]
    pub fn exercise_caller_sized_verify_for_test(
        &mut self,
        draft: &[TokenId],
        accepted: usize,
    ) -> anyhow::Result<(LogitsBatch, usize, usize)> {
        anyhow::ensure!(
            self.present_to_past
                .values()
                .any(
                    |past| self.state_bindings.get(past).is_some_and(|b| matches!(
                        b.verify_state,
                        state_bindings::VerifyState::CompactKv(
                            _,
                            state_bindings::VerifyOutputPolicy::CallerSizedProbe
                        )
                    ))
                ),
            "caller-sized staged verification has no certified Native state bindings; inspect the compiled writer proofs and load a staged probe plugin"
        );
        if let Some((present, past)) = self.present_to_past.iter().find(|(_, past)| {
            self.state_bindings
                .get(past)
                .is_none_or(|b| matches!(b.verify_state, state_bindings::VerifyState::Unsupported))
        }) {
            bail!(
                "caller-sized staged verification cannot prove state '{past}' -> '{present}'; check the decoder state declarations and the compiled writer topology"
            );
        }
        let (logits, staged) = self.stage_cpu_verify_tail(draft, self.current_len)?
            .context("caller-sized staged verification declined the real draft; inspect Native state admission and compiled output limits")?;
        let counts = (staged.tails.len(), staged.replacements.len());
        let verify_unique = std::env::var("NXRT_STAGED_KV_TAIL_REPEAT_TEST").as_deref() == Ok("1");
        let original: Vec<_> = if verify_unique {
            staged
                .tails
                .iter()
                .map(|tail| {
                    let bytes = self.past[&tail.past].as_bytes();
                    (tail.past.clone(), bytes.as_ptr())
                })
                .collect()
        } else {
            Vec::new()
        };
        self.finish_cpu_verify_tail(staged, accepted)?;
        for (binding, before) in original {
            anyhow::ensure!(
                self.past[&binding].as_bytes().as_ptr() == before,
                "repeated compact verification replaced uniquely owned history '{binding}'; inspect the acceptance path for retained owners"
            );
        }
        Ok((logits, counts.0, counts.1))
    }

    pub(crate) fn finish_cpu_verify_tail(
        &mut self,
        stage: NativeCpuVerifyTail<'_>,
        accepted: usize,
    ) -> anyhow::Result<()> {
        self.validate_cpu_verify_tail(&stage, accepted)?;
        if !stage.needs_prefix_replay(accepted) {
            return self.commit_cpu_verify_tail(stage, accepted);
        }
        // Whole replacement state (or a retained feature row) cannot be sliced
        // out of the batched forward. Replay only accepted tokens using the
        // same compact contract, and publish nothing if any replay step fails.
        let base = stage.base;
        let accepted = &stage.draft[..accepted];
        drop(stage);
        // One replay stage can fail before commit but cannot fail after any
        // write. A rollback owner is needed only across multiple commits.
        if accepted.len() == 1 {
            let (_, tail) = self.stage_cpu_verify_tail(accepted, base)?
                .context("compact Native KV verification could not replay the accepted row; check the provider's v1 row capability")?;
            return self.commit_cpu_verify_tail(tail, 1);
        }
        let history = self.past.clone();
        let conditioning = self.last_conditioning.clone();
        let result = (|| {
            for &token in accepted {
                let (_, tail) = self.stage_cpu_verify_tail(std::slice::from_ref(&token), self.current_len)?
                    .context("compact Native KV verification could not replay one accepted row; preserve the original boundary and check the provider's v1 row capability")?;
                self.commit_cpu_verify_tail(tail, 1)?;
            }
            Ok(())
        })();
        if result.is_err() {
            self.past = history;
            self.current_len = base;
            self.last_conditioning = conditioning;
        }
        result
    }

    fn validate_cpu_verify_tail(
        &self,
        stage: &NativeCpuVerifyTail<'_>,
        accepted: usize,
    ) -> anyhow::Result<()> {
        anyhow::ensure!(
            stage.history.matches(&self.past)
                && Arc::ptr_eq(&stage.origin, &self.physical_output_origin)
                && stage.base == self.current_len
                && accepted <= stage.draft.len(),
            "compact Native KV commit no longer matches its verified boundary or accepted width {accepted}; replay from the original committed boundary"
        );
        Ok(())
    }

    fn commit_cpu_verify_tail(
        &mut self,
        stage: NativeCpuVerifyTail<'_>,
        accepted: usize,
    ) -> anyhow::Result<()> {
        self.validate_cpu_verify_tail(&stage, accepted)?;
        anyhow::ensure!(
            !stage.needs_prefix_replay(accepted),
            "compact Native KV prefix {accepted} requires replay of non-sliceable output state; finish through the accepted-token path"
        );
        let NativeCpuVerifyTail {
            history,
            base,
            draft,
            tails,
            replacements,
            conditioning,
            ..
        } = stage;
        let rows = draft.len();
        drop(history);
        if accepted == 0 {
            #[cfg(feature = "staged-kv-tail-test-probe")]
            trace_verify_commit(&tails, base, rows, accepted, &HashSet::new());
            return Ok(());
        }
        let mut inplace = HashSet::new();
        if let Some(entries) = self.past.exclusive_entries() {
            for tail in &tails {
                if entries
                    .get_mut(&tail.past)
                    .and_then(Arc::get_mut)
                    .and_then(past_state::NativePastTensor::ready_mut)
                    .is_some_and(|tensor| tensor.unique_host_bytes_mut().is_ok())
                {
                    inplace.insert(tail.past.as_str());
                }
            }
        }
        let mut next = PendingPastMap::new(
            self.semantic_payload_scope.as_ref(),
            self.past.iter().map(|(name, state)| {
                Ok((
                    name.as_str(),
                    state.shape.len(),
                    !inplace.contains(name.as_str()),
                ))
            }),
        )?;
        for tail in &tails {
            let old = &self.past[&tail.past];
            if inplace.contains(tail.past.as_str()) {
                next.insert_shared(&tail.past, Arc::clone(old));
            } else {
                // An independently retained state version must remain immutable.
                let allocator = old.host_tensor_allocator()?;
                #[cfg(target_os = "macos")]
                let mut copy = if self
                    .state_bindings
                    .get(&tail.past)
                    .is_some_and(state_bindings::NativeStateBinding::has_retained_kv_tail)
                {
                    allocator
                        .try_copy_retained_host_cache(old, retained_cache_alignment()?)?
                        .with_context(|| format!(
                            "copy shared KV history '{}' into retained Host storage; use a provider with registered Host allocations",
                            tail.past
                        ))?
                } else {
                    allocator.copy_tensor(old)?
                };
                #[cfg(not(target_os = "macos"))]
                let mut copy = allocator.copy_tensor(old)?;
                tail.publish(copy.unique_host_bytes_mut()?, base, rows, accepted);
                next.insert_owned(&tail.past, copy, old.shape.len())?;
            }
        }
        for (name, tensor) in replacements {
            let rank = self.past[&name].shape.len();
            next.insert_owned(&name, tensor, rank)?;
        }
        let mut next = next.finish()?;
        // No fallible operation or other observer between retiring the previous
        // map and writing verified intervals into its unshared tensor owners.
        self.past = NativePastMap::empty();
        let entries = next.exclusive_entries().expect("private committed map");
        for tail in tails
            .iter()
            .filter(|tail| inplace.contains(tail.past.as_str()))
        {
            let bytes = entries
                .get_mut(&tail.past)
                .and_then(Arc::get_mut)
                .and_then(past_state::NativePastTensor::ready_mut)
                .expect("preflighted exclusive KV owner")
                .unique_host_bytes_mut()
                .expect("preflighted writable KV backing");
            tail.publish(bytes, base, rows, accepted);
        }
        self.past = next;
        self.current_len = base + accepted;
        self.kv_dirty_rows = usize::MAX;
        self.last_conditioning = conditioning;
        #[cfg(feature = "staged-kv-tail-test-probe")]
        trace_verify_commit(&tails, base, rows, accepted, &inplace);
        Ok(())
    }

    /// Build the non-KV step input tensors (token ids, attention mask, position
    /// ids, and routed / inputs_embeds ports) shared by both CPU decode paths,
    /// validating that every supplied routed tensor maps to a declared graph
    /// port. KV inputs are appended by the caller: `decode_cpu` adds growable
    /// host past tensors, while `decode_cpu_inplace` binds them on-device.
    pub(super) fn prepare_cpu_step_inputs(
        &mut self,
        token_ids: &[TokenId],
        past_len: usize,
        total_len: usize,
        supplied_inputs: &[(String, Tensor)],
        last_logits: bool,
    ) -> anyhow::Result<Vec<(String, Tensor)>> {
        self.prepare_cpu_step_inputs_with_cache(
            token_ids,
            token_ids.len(),
            past_len,
            total_len,
            supplied_inputs,
            last_logits,
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_cpu_step_inputs_with_cache(
        &mut self,
        token_ids: &[TokenId],
        valid_rows: usize,
        past_len: usize,
        total_len: usize,
        supplied_inputs: &[(String, Tensor)],
        last_logits: bool,
        use_step_cache: bool,
    ) -> anyhow::Result<Vec<(String, Tensor)>> {
        self.ensure_request_binding_scope()?;
        let allocator = tensor::host_tensors_for_session(&self.session)?;
        let mut supplied = HashMap::with_capacity(supplied_inputs.len());
        for (name, tensor) in supplied_inputs {
            if supplied.insert(name.as_str(), tensor).is_some() {
                bail!("native decode received duplicate routed step input '{name}'");
            }
        }

        let mut owned = Vec::with_capacity(self.step_inputs.len());
        for binding in &self.step_inputs {
            if let Some(compact) = self
                .compact_gqa
                .iter()
                .find(|compact| binding.name == compact.positions || binding.name == compact.query)
            {
                anyhow::ensure!(
                    !supplied.contains_key(binding.name.as_str()),
                    "compact GQA position input '{}' is runtime-owned; remove the caller-supplied tensor",
                    binding.name
                );
                let cursor = i64::try_from(past_len).context("compact GQA cursor exceeds Int64")?;
                let tensor = if binding.name == compact.query {
                    tensor::i64_tensor_with(&allocator, vec![], |_| cursor)?
                } else {
                    let rows = past_len.min(compact.max_rows);
                    let start = i64::try_from(past_len - rows)?;
                    tensor::i64_tensor_with(&allocator, vec![rows], |row| start + row as i64)?
                };
                owned.push((binding.name.clone(), tensor));
                continue;
            }
            if self
                .request_bindings
                .as_ref()
                .is_some_and(|frame| frame.contains_input(&binding.name))
            {
                anyhow::ensure!(
                    !supplied.contains_key(binding.name.as_str()),
                    "Native input '{}' is both request-static and routed per-step; choose one explicit source",
                    binding.name
                );
                continue;
            }
            // Initializer-backed formal inputs are optional defaults, including
            // the private low-rank ports generated by the IR lowering.
            if binding.source == NativeStepInputSource::Routed
                && !supplied.contains_key(binding.name.as_str())
                && binding.has_default
            {
                continue;
            }
            let tensor = match binding.source {
                NativeStepInputSource::TokenIds => {
                    if use_step_cache && token_ids.len() == 1 {
                        self.cpu_step_cache.single_token(&allocator, token_ids[0])
                    } else {
                        tensor::i64_tensor_with(&allocator, vec![1, token_ids.len()], |index| {
                            i64::from(token_ids[index])
                        })
                    }
                    .with_context(|| format!("construct native CPU token input '{}'", binding.name))?
                }
                NativeStepInputSource::AttentionMask => {
                    if use_step_cache {
                        self.cpu_step_cache.attention_mask(&allocator, total_len)
                    } else {
                        tensor::i64_tensor_with(&allocator, vec![1, total_len], |_| 1)
                    }
                    .with_context(|| {
                        format!(
                            "construct native CPU attention-mask input '{}'",
                            binding.name
                        )
                    })?
                }
                NativeStepInputSource::PositionIds => {
                    match supplied.remove(binding.name.as_str()) {
                        Some(source) => self.build_routed_positions(source, total_len - past_len),
                        None if use_step_cache && total_len.checked_sub(past_len) == Some(1) => {
                            self.cpu_step_cache.single_position(
                                &allocator,
                                self.position_rank,
                                self.position_dtype,
                                &binding.name,
                                past_len,
                            )
                        }
                        None => self.build_step_positions(past_len, total_len),
                    }
                    .with_context(|| {
                        format!("construct native CPU position input '{}'", binding.name)
                    })?
                }
                NativeStepInputSource::LogitsIndices => {
                    if last_logits && valid_rows > 0 && valid_rows < token_ids.len() {
                        tensor::i64_tensor_with(&allocator, vec![1], |_| (valid_rows - 1) as i64)
                    } else if use_step_cache && last_logits {
                        self.cpu_step_cache.last_logits_index(&allocator)
                    } else {
                        let rows = if last_logits { 1 } else { total_len - past_len };
                        tensor::i64_tensor_with(&allocator, vec![rows], |index| {
                            if last_logits { -1 } else { index as i64 }
                        })
                    }
                    .with_context(|| {
                        format!(
                            "construct native CPU logits-indices input '{}'",
                            binding.name
                        )
                    })?
                }
                NativeStepInputSource::ValidTokens => {
                    let count = valid_rows.max(1);
                    if use_step_cache && count == 1 {
                        self.cpu_step_cache.single_valid_tokens(&allocator)
                    } else {
                        tensor::i64_tensor_with(&allocator, vec![1], |_| count as i64)
                    }
                    .with_context(|| {
                        format!(
                            "construct native CPU valid-tokens input '{}'",
                            binding.name
                        )
                    })?
                }
                NativeStepInputSource::InputsEmbeds => supplied
                    .remove(binding.name.as_str())
                    .map(|source| tensor::copy_step_tensor(&allocator, source)
                        .with_context(|| format!("materialize native CPU step input '{}'", binding.name)))
                    .transpose()?
                    .with_context(|| {
                        format!(
                            "declared inputs_embeds input '{}' was not supplied to the native decode step; route the current embedding component output to this exact decoder port",
                            binding.name
                        )
                    })?,
                NativeStepInputSource::Routed => supplied
                    .remove(binding.name.as_str())
                    .map(|source| tensor::copy_step_tensor(&allocator, source)
                        .with_context(|| format!("materialize native CPU step input '{}'", binding.name)))
                    .transpose()?
                    .with_context(|| {
                        format!(
                            "native decode graph input '{}' has no generated role and no routed step tensor; declare a pipeline dataflow edge to this exact decoder port",
                            binding.name
                        )
                    })?,
            };
            owned.push((binding.name.clone(), tensor));
        }
        if !supplied.is_empty() {
            let mut unknown = supplied.keys().copied().collect::<Vec<_>>();
            unknown.sort_unstable();
            bail!(
                "native decode received routed step inputs that are not declared graph ports: {unknown:?}"
            );
        }
        Ok(owned)
    }

    pub(super) fn reclaim_cpu_step_inputs(&mut self, owned: Vec<(String, Tensor)>) {
        let token_port = self
            .step_input_name(NativeStepInputSource::TokenIds)
            .map(str::to_owned);
        let position_port = self
            .step_input_name(NativeStepInputSource::PositionIds)
            .map(str::to_owned);
        self.cpu_step_cache.reclaim(
            owned,
            token_port.as_deref(),
            position_port.as_deref(),
            self.position_rank,
            self.position_dtype,
        );
    }

    fn pending_historical_token(
        &self,
        owned: &mut Vec<(String, Tensor)>,
        purpose: NativeCpuForwardPurpose<'_>,
    ) -> Option<(String, nxrt_session::PendingHostTensor)> {
        if !matches!(purpose, NativeCpuForwardPurpose::HistoricalReplay(_)) {
            return None;
        }
        let token = self
            .step_inputs
            .iter()
            .find(|binding| binding.source == NativeStepInputSource::TokenIds)?;
        let index = owned.iter().position(|(name, _)| name == &token.name)?;
        let (name, tensor) = owned.swap_remove(index);
        Some((name, nxrt_session::PendingHostTensor::new(tensor)))
    }

    /// Turn the raw logits / hidden outputs of a CPU forward pass into a decode
    /// candidate: greedy argmax or full logits plus the owned
    /// declared hidden state. Shared by both CPU decode paths; per-mode KV
    /// output handling stays in each caller.
    fn prepare_cpu_logits_and_hidden(
        &self,
        logits: Option<Tensor>,
        hidden: std::collections::BTreeMap<String, Tensor>,
        greedy: bool,
        purpose: NativeCpuForwardPurpose<'_>,
    ) -> anyhow::Result<(NativeCpuDecodeResult, Option<NativeConditioningOutputs>)> {
        self.prepare_cpu_logits_and_hidden_at_row(logits, hidden, greedy, purpose, None)
    }

    fn prepare_cpu_logits_and_hidden_at_row(
        &self,
        logits: Option<Tensor>,
        hidden: std::collections::BTreeMap<String, Tensor>,
        greedy: bool,
        purpose: NativeCpuForwardPurpose<'_>,
        conditioning_row: Option<usize>,
    ) -> anyhow::Result<(NativeCpuDecodeResult, Option<NativeConditioningOutputs>)> {
        let selection = if greedy {
            NativeCpuSelection::Greedy
        } else {
            NativeCpuSelection::Logits
        };
        self.prepare_cpu_logits_and_hidden_with_selection_at_row(
            logits,
            hidden,
            selection,
            purpose,
            conditioning_row,
        )
    }

    fn prepare_cpu_logits_and_hidden_with_selection(
        &self,
        logits: Option<Tensor>,
        hidden: std::collections::BTreeMap<String, Tensor>,
        selection: NativeCpuSelection<'_>,
        purpose: NativeCpuForwardPurpose<'_>,
    ) -> anyhow::Result<(NativeCpuDecodeResult, Option<NativeConditioningOutputs>)> {
        self.prepare_cpu_logits_and_hidden_with_selection_at_row(
            logits, hidden, selection, purpose, None,
        )
    }

    fn prepare_cpu_logits_and_hidden_with_selection_at_row(
        &self,
        logits: Option<Tensor>,
        mut hidden: std::collections::BTreeMap<String, Tensor>,
        selection: NativeCpuSelection<'_>,
        purpose: NativeCpuForwardPurpose<'_>,
        conditioning_row: Option<usize>,
    ) -> anyhow::Result<(NativeCpuDecodeResult, Option<NativeConditioningOutputs>)> {
        let logits = logits
            .with_context(|| format!("native decoder omitted logits output '{}'", self.logits))?;
        let result = match selection {
            NativeCpuSelection::Greedy => {
                let _sampling_span = nxrt_ort::prof_span!("native.sampling");
                let token = if let Some(sampler) = self.device_sampler.as_ref()
                    && let Some(token) = sampler.try_sample(&logits, None)?
                {
                    token
                } else {
                    argmax_logits_tensor(&logits)?
                };
                NativeCpuDecodeResult::Token(token)
            }
            NativeCpuSelection::Sampled(params) => {
                let _sampling_span = nxrt_ort::prof_span!("native.sampling");
                let token = if let Some(sampler) = self.device_sampler.as_ref()
                    && let Some(token) = sampler.try_sample(&logits, Some(params))?
                {
                    token
                } else {
                    tensor::sample_logits_tensor(&logits, params)?
                };
                NativeCpuDecodeResult::Token(token)
            }
            NativeCpuSelection::Logits => {
                let logits = tensor::extract_owned_logits(
                    logits,
                    &tensor::host_tensors_for_session(&self.session)?,
                )?;
                if has_non_finite_logits(&logits) {
                    bail!("native decoder produced non-finite logits");
                }
                NativeCpuDecodeResult::Logits(logits)
            }
        };
        let conditioning = if self.conditioning_outputs.is_empty() {
            None
        } else {
            let tensors = self.conditioning_outputs.iter().map(|name| {
                hidden.remove(name).with_context(|| format!("native decoder omitted declared conditioning output '{name}'; export all bound target feature outputs"))
            }).collect::<anyhow::Result<Vec<_>>>()?;
            let allocator = self.session.host_tensor_allocator()?;
            Some(match purpose {
                NativeCpuForwardPurpose::Generation | NativeCpuForwardPurpose::NextToken => {
                    NativeConditioningOutputs::from_cpu_tensors_at_row(
                        self.conditioning_outputs.clone(),
                        &tensors,
                        &allocator,
                        conditioning_row,
                    )?
                }
                NativeCpuForwardPurpose::HistoricalReplay(_) => {
                    NativeConditioningOutputs::from_historical_cpu_tensors(
                        self.conditioning_outputs.clone(),
                        &tensors,
                        &allocator,
                    )?
                }
            })
        };
        Ok((result, conditioning))
    }

    pub(crate) fn embedding_hidden_sequence(
        &mut self,
        token_ids: &[TokenId],
        requested: Option<&str>,
    ) -> anyhow::Result<(Vec<usize>, Vec<f32>, String)> {
        anyhow::ensure!(
            self.cuda.is_none(),
            "native embedding extraction requires host-accessible outputs; select the native CPU device for this operation"
        );
        self.check_fixed_attention_context(0, token_ids.len())?;
        let name = requested.or(self.hidden_output.as_deref()).with_context(|| format!(
            "model does not expose a usable per-token hidden-state output; declare hidden_output or EmbeddingOptions::hidden_state_output (available outputs: {:?})",
            self.session.outputs().iter().map(|output| &output.name).collect::<Vec<_>>()
        ))?.to_owned();
        let index = self
            .session
            .outputs()
            .iter()
            .position(|output| output.name == name)
            .with_context(|| {
                format!("model does not expose requested hidden-state output '{name}'")
            })?;
        let output = &self.session.outputs()[index];
        anyhow::ensure!(
            matches!(
                output.dtype,
                DataType::Float32 | DataType::Float16 | DataType::BFloat16
            ),
            "hidden-state output '{name}' must be floating point, got {:?}",
            output.dtype
        );
        let mut owned = self.prepare_cpu_step_inputs(token_ids, 0, token_ids.len(), &[], false)?;
        for past in &self.kv_inputs {
            owned.push((past.clone(), self.make_empty_past(past)?));
        }
        let mut bindings = owned
            .iter()
            .map(|(name, tensor)| (name.as_str(), tensor))
            .collect::<Vec<_>>();
        if let Some(frame) = &self.request_bindings {
            bindings.extend(
                frame
                    .inputs
                    .iter()
                    .map(|(name, tensor)| (name.as_str(), tensor.as_ref())),
            );
        }
        let execution = crate::execution_metrics::ForwardObservation::new(
            crate::execution_metrics::ExecutedTokens(token_ids.len()),
            crate::execution_metrics::SequenceLength(token_ids.len()),
            crate::execution_metrics::ForwardRows(1),
        );
        let scoped = self.has_request_static_inputs();
        let outputs = if scoped {
            let inputs = scoped_native_host_inputs(&bindings)?;
            self.session.run_host_inputs(&inputs)
        } else {
            self.session.run(&bindings)
        }
        .with_context(|| format!("native embedding forward pass for output '{name}'"))?;
        execution.completed();
        let hidden = outputs
            .get(index)
            .with_context(|| format!("native embedding forward omitted output '{name}'"))?;
        Ok((
            hidden.shape.clone(),
            super::tensor::tensor_to_f32(hidden)?,
            name,
        ))
    }

    /// Sequence positions come from the declared sequence input. An embedding
    /// producer may insert media rows without inventing tokenizer IDs.
    pub(super) fn invocation_sequence_rows(
        &self,
        token_ids: &[TokenId],
        supplied: &[(String, Tensor)],
    ) -> anyhow::Result<usize> {
        let Some(name) = self.step_input_name(NativeStepInputSource::InputsEmbeds) else {
            return Ok(token_ids.len());
        };
        let embeddings = supplied.iter().find(|(port, _)| port == name)
            .map(|(_, tensor)| tensor).with_context(|| format!("Native inputs_embeds port '{name}' has no actual sequence tensor; bind the current producer output"))?;
        let rows = match embeddings.shape.as_slice() {
            [1, rows, _] if *rows > 0 => *rows,
            shape => anyhow::bail!(
                "Native inputs_embeds '{name}' requires nonempty single-sequence [1,S,H], got {shape:?}; batch requests through the declared batching contract"
            ),
        };
        if self
            .step_input_name(NativeStepInputSource::TokenIds)
            .is_some()
        {
            anyhow::ensure!(
                rows == token_ids.len(),
                "Native graph declares both token and embedding sequence inputs with different lengths ({} token IDs, {rows} embedding rows); bind position-aligned sequences",
                token_ids.len()
            );
        }
        Ok(rows)
    }

    /// Execute a fixed-shape native plugin decoder with caller-owned KV state.
    ///
    /// All present ports must be bound. For a nonempty prefix, all past ports
    /// must also be bound. The caller advances its prefix and retains the
    /// buffers on success. This entry point leaves the decoder's internal KV
    /// history empty and can reuse the compiled executor with another prefix
    /// matching its input shape. Discard the output buffers if the step fails.
    ///
    /// # Safety
    /// All bound allocations must belong to the selected device and context.
    /// The plugin must finish accessing them before returning even on failure.
    pub unsafe fn decode_with_external_kv(
        &mut self,
        token_ids: &[TokenId],
        past_len: usize,
        kv: &mut [nxrt_session::ExternalTensorBinding<'_>],
    ) -> anyhow::Result<(LogitsBatch, Vec<nxrt_session::DeviceBindingTransferStats>)> {
        anyhow::ensure!(
            !token_ids.is_empty(),
            "external KV decode requires at least one token"
        );
        anyhow::ensure!(
            self.has_plugin_fused
                && self.cuda.is_none()
                && self.cpu_kv.is_none()
                && self.current_len == 0
                && self.past.is_empty()
                && !self.has_recurrent_state()
                && self.conditioning_outputs.is_empty()
                && self.request_bindings.is_none(),
            "external KV requires an idle native plugin decoder with append-only state, no conditioning outputs, and no active request bindings"
        );
        anyhow::ensure!(
            !self.has_semantic_node_state()?,
            "external KV requires a stateless plugin plan with all history in the declared cache tensors"
        );
        let total_len = past_len
            .checked_add(token_ids.len())
            .context("external KV decode sequence length overflow")?;
        let mut inputs = std::collections::HashSet::new();
        let mut outputs = std::collections::HashSet::new();
        for binding in kv.iter() {
            let (past, length) = if binding.is_output() {
                let output = binding.name();
                anyhow::ensure!(
                    outputs.insert(output),
                    "external KV output '{output}' must be output-only and bound once"
                );
                (
                    self.present_to_past
                        .get(output)
                        .with_context(|| {
                            format!("external output '{output}' is not a declared present KV port")
                        })?
                        .as_str(),
                    total_len,
                )
            } else {
                let past = binding.name();
                anyhow::ensure!(
                    self.kv_inputs.iter().any(|name| name == past) && inputs.insert(past),
                    "external KV input '{past}' must be a declared past port bound once"
                );
                (past, past_len)
            };
            self.state_bindings
                .get(past)
                .with_context(|| {
                    format!("external KV port '{past}' has no resolved append contract")
                })?
                .validate_shape(past, binding.dtype(), binding.shape(), length)?;
        }
        anyhow::ensure!(
            outputs.len() == self.present_to_past.len()
                && (if past_len == 0 {
                    inputs.is_empty()
                } else {
                    inputs.len() == self.kv_inputs.len()
                }),
            "external KV requires all present ports and, for a nonempty prefix, all past ports; received {} past and {} present bindings",
            inputs.len(),
            outputs.len()
        );

        let mut owned = self.prepare_cpu_step_inputs(token_ids, past_len, total_len, &[], false)?;
        if past_len == 0 {
            for name in &self.kv_inputs {
                owned.push((name.clone(), self.make_empty_past(name)?));
            }
        }
        let step_inputs: Vec<_> = owned
            .iter()
            .map(|(name, tensor)| (name.as_str(), tensor))
            .collect();
        // SAFETY: the caller guarantees affinity and synchronous completion.
        let (tensors, stats) = unsafe {
            self.session
                .run_with_external_tensor_bindings(&step_inputs, kv)
        }
        .context("run native decoder with external KV bindings")?;
        let logit_index = self
            .session
            .outputs()
            .iter()
            .position(|meta| meta.name == self.logits)
            .with_context(|| {
                format!(
                    "external KV decoder is missing logits output '{}'",
                    self.logits
                )
            })?;
        anyhow::ensure!(
            tensors
                .iter()
                .enumerate()
                .all(|(index, tensor)| index == logit_index || tensor.is_none()),
            "external KV decoder returned an unbound auxiliary output; bind only a logits and KV decoder"
        );
        let logits = tensors.into_iter().nth(logit_index).flatten();
        let (result, conditioning) = self.prepare_cpu_logits_and_hidden(
            logits,
            Default::default(),
            false,
            NativeCpuForwardPurpose::Generation,
        )?;
        self.last_conditioning = conditioning;
        match result {
            NativeCpuDecodeResult::Logits(logits) => Ok((logits, stats)),
            NativeCpuDecodeResult::Token(_) => unreachable!("full logits were requested"),
        }
    }

    /// Single centralized release point for all per-step `StepTransient`
    /// pooled UMA outputs retained on `NativeDecodeSession`. Must be invoked
    /// before entering `run_with_shared_state` so the 1-slot-per-port pool
    /// never misses and reallocates multi-hundred-MiB UMA buffers.
    pub(super) fn release_step_transient_buffers(&mut self) {
        self.last_verify_traces = None;
    }

    #[allow(clippy::too_many_arguments)]
    fn run_with_shared_state(
        session: &mut InferenceSession,
        bindings: &[(&str, &Tensor)],
        allocator: &Arc<nxrt_ep_api::abi::shared_tensor::PluginSharedTensorAllocator>,
        scope: &crate::ProcessorAllocationScope,
        present_to_past: &HashMap<String, String>,
        state_bindings: &state_bindings::NativeStateBindings,
        logits_name: &str,
        fixed_hidden: Option<&str>,
        logits_rows: usize,
        sequence_rows: usize,
        total_len: usize,
        pool: Option<&shared_state_pool::Pool>,
        states: &mut [(&str, &str, &mut Tensor)],
        bound_slots: &[usize],
        pipeline: Option<&mut crate::engine::fixed_stage::OnlinePipeline>,
    ) -> anyhow::Result<nxrt_session::DeviceBindingOutputs> {
        // Enforce that every previous forward's `StepTransient` pooled outputs
        // (such as `last_verify_traces`) have been dropped back into the pool
        // before acquiring buffers for this forward.
        shared_state_pool::verify_transient_buffers_released(pool)?;
        let mut scratch = Vec::new();
        for (slot, output) in session.outputs().iter().enumerate() {
            if bound_slots
                .get(slot)
                .is_some_and(|&index| index < states.len())
            {
                continue;
            }
            let (dtype, shape, fixed, lifetime, role) = if let Some(state) = present_to_past
                .get(&output.name)
                .and_then(|past| state_bindings.get(past))
            {
                let Some((dtype, shape)) = state.shared_output_shape(total_len, allocator) else {
                    continue;
                };
                let fixed = matches!(state.update, nxrt_metadata::StateUpdate::Replace);
                (
                    dtype,
                    shape,
                    fixed,
                    shared_state_pool::SlotLifetime::PersistentState,
                    crate::ProcessorAllocationRole::SemanticState,
                )
            } else if output.name == logits_name
                && logits_rows == 1
                && allocator.supports_dtype(output.dtype)
            {
                let Some(shape) = single_row_logits_shape(&output.shape) else {
                    continue;
                };
                (
                    output.dtype,
                    shape,
                    true,
                    shared_state_pool::SlotLifetime::CallerOwned,
                    crate::ProcessorAllocationRole::Output,
                )
            } else if fixed_hidden == Some(output.name.as_str())
                && allocator.supports_dtype(output.dtype)
                && let Some(shape) = fixed_hidden_shape(&output.shape, sequence_rows)
            {
                // The fixed decoder exports one post-norm activation per input
                // row even when only the final vocabulary row was requested.
                (
                    output.dtype,
                    shape,
                    true,
                    shared_state_pool::SlotLifetime::CallerOwned,
                    crate::ProcessorAllocationRole::Output,
                )
            } else if (2..=12).contains(&sequence_rows)
                && allocator.supports_dtype(output.dtype)
                && let Some(layer_idx) = super::verify_traces::parse_verify_layer(
                    &output.name,
                    super::verify_traces::VERIFY_GDN_TRAJECTORY_PREFIX,
                )
                && let Some(rec_state) =
                    state_bindings.get(&format!("past_state.{layer_idx}.gdn_recurrent"))
                && let &[1, h, k, v] = rec_state.seed_shape()
            {
                (
                    output.dtype,
                    vec![1, sequence_rows, h, k, v],
                    true,
                    shared_state_pool::SlotLifetime::StepTransient,
                    crate::ProcessorAllocationRole::SemanticState,
                )
            } else {
                continue;
            };
            let Some(bytes) =
                nxrt_ir::checked_expected_bytes(dtype, &shape).filter(|&bytes| bytes > 0)
            else {
                continue;
            };
            let buffer = shared_state_pool::Buffer::acquire(
                pool.filter(|_| fixed),
                slot,
                &output.name,
                lifetime,
                bytes,
                || {
                    use nxrt_ep_api::ExternalDeviceAllocation;
                    let funding = scope.reserve_external(u64::try_from(bytes)?, role)?;
                    let allocation = allocator.allocate(dtype, &shape)?;
                    // Pre-fault pages once on initial allocation so Apple
                    // Paravirtual Metal avoids per-submit page-fault stalls.
                    // SAFETY: fresh allocation is uniquely owned and `bytes` wide.
                    unsafe {
                        std::ptr::write_bytes(allocation.address().as_ptr().cast::<u8>(), 0, bytes);
                    }
                    Ok((allocation, funding))
                },
            )?;
            scratch.push((slot, output.name.clone(), dtype, shape, buffer));
        }
        if scratch.is_empty() && states.is_empty() {
            return Ok(session.run(bindings)?.into_iter().map(Some).collect());
        }
        // The split path borrows the same caller-owned logits buffer as a
        // whole-graph invocation. Publication and recycling stay in one place.
        let mut outputs = if let Some(pipeline) = pipeline {
            pipeline.run(
                sequence_rows,
                bindings,
                states,
                session.outputs(),
                &mut scratch,
            )?
        } else {
            let mut external: Vec<_> = scratch
                .iter_mut()
                .map(|(_, name, dtype, shape, buffer)| {
                    nxrt_session::ExternalTensorBinding::output(name, *dtype, shape, buffer)
                })
                .collect();
            external.extend(states.iter_mut().map(|(past, present, tensor)| {
                nxrt_session::ExternalTensorBinding::alias_host(past, present, tensor)
            }));
            // SAFETY: the allocator supplies Host-accessible memory to synchronous
            // CPU kernels or the owning plugin. Scratch is exclusively writable
            // until the session returns and the allocator retains the plugin.
            let (outputs, _) =
                unsafe { session.run_with_external_tensor_bindings(bindings, &mut external) }?;
            drop(external);
            outputs
        };
        let host = session.host_tensor_allocator()?;
        for (slot, name, dtype, shape, buffer) in scratch {
            let output = outputs
                .get_mut(slot)
                .with_context(|| format!("missing bound state slot '{name}'"))?;
            anyhow::ensure!(
                output.is_none(),
                "bound state '{name}' returned an owned output"
            );
            // SAFETY: successful execution initialized the whole scratch tensor.
            *output = Some(unsafe { host.adopt_plugin_output(dtype, shape, buffer, ()) }?);
        }
        Ok(outputs)
    }

    pub(super) fn decode_cpu(
        &mut self,
        token_ids: &[TokenId],
        past_len: usize,
        greedy: bool,
        supplied_inputs: &[(String, Tensor)],
        purpose: NativeCpuForwardPurpose<'_>,
    ) -> anyhow::Result<NativeCpuDecodeResult> {
        let selection = if greedy {
            NativeCpuSelection::Greedy
        } else {
            NativeCpuSelection::Logits
        };
        self.decode_cpu_with_selection(token_ids, past_len, selection, supplied_inputs, purpose)
    }

    pub(super) fn decode_cpu_with_selection(
        &mut self,
        token_ids: &[TokenId],
        past_len: usize,
        selection: NativeCpuSelection<'_>,
        supplied_inputs: &[(String, Tensor)],
        purpose: NativeCpuForwardPurpose<'_>,
    ) -> anyhow::Result<NativeCpuDecodeResult> {
        self.with_host_past(|decoder, previous, undo| {
            decoder.decode_cpu_step(
                token_ids,
                past_len,
                selection,
                supplied_inputs,
                purpose,
                previous,
                undo,
            )
        })
    }

    fn with_host_past<T>(
        &mut self,
        execute: impl FnOnce(&mut Self, &mut NativePastMap, &mut Vec<FixedKvUndo>) -> anyhow::Result<T>,
    ) -> anyhow::Result<T> {
        self.past.require_host_completion()?;
        let mut previous = std::mem::replace(&mut self.past, NativePastMap::empty());
        let mut undo = Vec::new();
        let result = execute(self, &mut previous, &mut undo);
        if result.is_err() {
            if let Some(entries) = previous.exclusive_entries() {
                for entry in undo {
                    let tensor = entries
                        .get_mut(entry.name.as_ref())
                        .and_then(Arc::get_mut)
                        .and_then(past_state::NativePastTensor::ready_mut)
                        .expect("fixed-slot undo retains exclusive ownership");
                    if tensor.require_host_cache_completion().is_ok() {
                        entry.restore(tensor);
                    }
                }
            }
            self.past = previous;
        }
        result
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_cpu_step(
        &mut self,
        token_ids: &[TokenId],
        past_len: usize,
        selection: NativeCpuSelection<'_>,
        supplied_inputs: &[(String, Tensor)],
        purpose: NativeCpuForwardPurpose<'_>,
        previous: &mut NativePastMap,
        undo: &mut Vec<FixedKvUndo>,
    ) -> anyhow::Result<NativeCpuDecodeResult> {
        let valid_rows = self.invocation_sequence_rows(token_ids, supplied_inputs)?;
        let last_logits = !matches!(selection, NativeCpuSelection::Logits)
            || matches!(purpose, NativeCpuForwardPurpose::NextToken);
        let padded_tokens = if valid_rows > 1
            && last_logits
            && self.supports_padded_prefill_buckets()
            && self.has_plugin_fused
            && self.prefill_chunk_size.is_none()
            && supplied_inputs.is_empty()
            && !self.has_request_static_inputs()
            && !matches!(purpose, NativeCpuForwardPurpose::HistoricalReplay(_))
            && super::plugin_prefill_ladder_enabled()
        {
            let scratch_cap = super::plugin_prefill_scratch_cap(
                self.has_sparse_indexed_attention,
                self.fixed_attention_context,
            );
            let cap = match (
                scratch_cap,
                self.interactive_prefill_chunk_cap.map(NonZeroUsize::get),
            ) {
                (Some(a), Some(b)) => a.min(b),
                (Some(a), None) => a,
                (None, Some(b)) => b,
                (None, None) => super::DEFAULT_PLUGIN_PREFILL_CHUNK_THRESHOLD,
            };
            super::padded_prefill_bucket(valid_rows, past_len, self.fixed_attention_context, cap)
                .filter(|&bucket| bucket > valid_rows)
                .map(|bucket| {
                    let pad_token = *token_ids.last().expect("nonempty prefill slice");
                    let mut padded = Vec::with_capacity(bucket);
                    padded.extend_from_slice(token_ids);
                    padded.resize(bucket, pad_token);
                    padded
                })
        } else {
            None
        };
        let effective_tokens = padded_tokens.as_deref().unwrap_or(token_ids);
        let sequence_rows = padded_tokens.as_ref().map_or(valid_rows, Vec::len);
        if !self.compact_gqa.is_empty() || self.prefix_window.is_some() {
            anyhow::ensure!(
                sequence_rows > 0 && past_len == self.current_len,
                "compact Native CPU GQA requires nonempty forward rows at the current cursor {}; restore the exact checkpoint before continuing",
                self.current_len
            );
            for compact in &self.compact_gqa {
                compact.validate_cut(previous, past_len)?;
            }
            if let Some(prefix) = &self.prefix_window {
                prefix.validate_cut(previous, past_len)?;
            }
        }
        let committed_len = past_len
            .checked_add(valid_rows)
            .context("native decode context length overflow")?;
        let total_len = past_len
            .checked_add(sequence_rows)
            .context("native decode context length overflow")?;
        let prepare_span = nxrt_ort::prof_span!("native.prepare_inputs");
        let logits_rows = if last_logits
            && self
                .step_input_name(NativeStepInputSource::LogitsIndices)
                .is_some()
        {
            1
        } else {
            sequence_rows
        };
        let use_step_cache = !matches!(purpose, NativeCpuForwardPurpose::HistoricalReplay(_));
        let mut owned = self.prepare_cpu_step_inputs_with_cache(
            effective_tokens,
            valid_rows,
            past_len,
            total_len,
            supplied_inputs,
            last_logits,
            use_step_cache,
        )?;
        owned.reserve(self.kv_inputs.len());
        for name in &self.kv_inputs {
            if !previous.contains_key(name) {
                owned.push((name.clone(), self.make_empty_past(name)?));
            }
        }
        let pending_token = self.pending_historical_token(&mut owned, purpose);
        // Release any previous step's `StepTransient` pooled UMA buffers back
        // into `shared_state_pool` before borrowing `self` for step bindings
        // and acquiring output buffers in `run_with_shared_state`, preventing
        // silent 420 MiB pool-miss reallocations after full-accept steps.
        self.release_step_transient_buffers();
        let mut bindings = owned
            .iter()
            .map(|(name, tensor)| (name.as_str(), tensor))
            .chain(
                pending_token
                    .iter()
                    .map(|(name, tensor)| (name.as_str(), tensor.tensor())),
            )
            .collect::<Vec<_>>();
        if let Some(prefix) = &self.prefix_window {
            let positions = bindings
                .iter()
                .find(|(name, _)| *name == prefix.positions)
                .context("prefix-window forward requires its declared absolute position input")?
                .1;
            prefix.validate_positions(positions, sequence_rows, |row| past_len + row)?;
        }
        if let Some(frame) = &self.request_bindings {
            bindings.extend(
                frame
                    .inputs
                    .iter()
                    .map(|(name, tensor)| (name.as_str(), tensor.as_ref())),
            );
        }
        bindings.reserve(previous.len());
        let position_port_name = self.step_input_name(NativeStepInputSource::PositionIds);
        let supplied_touches_state = supplied_inputs
            .iter()
            .any(|(name, _)| self.state_bindings.get(name).is_some());
        let append = (self.has_plugin_fused
            && !self.has_request_static_inputs()
            && !supplied_touches_state
            && past_len == self.current_len
            && !matches!(purpose, NativeCpuForwardPurpose::HistoricalReplay(_)))
        .then_some(position_port_name)
        .flatten()
        .and_then(|name| bindings.iter().find(|(input, _)| *input == name))
        .and_then(|(_, positions)| FixedKvAppend::admit(positions, self.current_len, total_len));
        let contiguous_append = append.is_some();
        let mut bound = Vec::new();
        // Map output slots to this invocation's exclusive loans. The optimizer
        // fixes port order at load time, but ownership can change each step.
        let prior_count = previous.len();
        let mut bound_slots = Vec::new();
        if let Some(append) = append
            && previous.has_exclusive_entries()
        {
            let entries = previous
                .exclusive_entries()
                .expect("exclusivity was checked");
            let session_graph = self.session.graph();
            undo.reserve(entries.len());
            bound.reserve(entries.len());
            for (name, owner) in entries {
                let state = self.state_bindings.get(name).filter(|state| {
                    if append.row_count == 1 {
                        return state.single_slot_alias;
                    }
                    let (Some(producer), Some(positions), Ok(rows)) = (
                        state.multi_slot_alias_producer,
                        position_port_name,
                        u32::try_from(append.row_count),
                    ) else {
                        return false;
                    };
                    nxrt_session::plugin_interop::plugin_supports_host_alias(
                        session_graph.node(producer),
                        name,
                        &state.output,
                        positions,
                        2,
                        rows,
                    )
                });
                if let Some(state) = state
                    && let Some(tensor) =
                        Arc::get_mut(owner).and_then(past_state::NativePastTensor::ready_mut)
                    && tensor.device() == self.session.device_id()
                    && tensor.layout.is_contiguous(&tensor.shape)
                    && let Some(entry) = FixedKvUndo::capture(
                        state.input.clone(),
                        append,
                        tensor,
                        self.kv_dirty_rows,
                        state.has_zero_tail(tensor),
                    )
                {
                    undo.push(entry);
                    if bound_slots.is_empty() {
                        bound_slots.resize(self.session.outputs().len(), usize::MAX);
                    }
                    bound_slots[state.output_slot] = bound.len();
                    bound.push((name.as_str(), state.output.as_str(), owner));
                    continue;
                }
                bindings.push((name.as_str(), &***owner));
            }
        } else {
            for name in &self.kv_inputs {
                if let Some(tensor) = previous.get(name) {
                    bindings.push((name.as_str(), &***tensor));
                }
            }
        }
        // A complete set of exclusive aliases preserves every owner and
        // key. No snapshot or weak version can observe the old backing.
        // Defer the move until after all fallible output validation.
        let reuse_past = !bound.is_empty()
            && bound.len() == prior_count
            && bound.len() == self.present_to_past.len();
        let mut next_past = if reuse_past {
            None
        } else {
            let inventory = self.present_to_past.values().map(|name| {
                let rank = match self.state_bindings.get(name) {
                    Some(binding) => binding.input_rank(),
                    None => self.session.inputs().iter()
                        .find(|input| &input.name == name)
                        .with_context(|| format!(
                            "Native present mapping refers to missing input '{name}'; export matching state ports"
                        ))?.shape.len(),
                };
                Ok((name.as_str(), rank, true))
            });
            Some(PendingPastMap::new(
                self.semantic_payload_scope.as_ref(),
                inventory,
            )?)
        };
        if !undo.is_empty() {
            tracing::trace!(
                tensors = undo.len(),
                reuse_past,
                saved_bytes = undo
                    .iter()
                    .filter_map(|u| u.saved.as_ref())
                    .map(Vec::len)
                    .sum::<usize>(),
                "fixed KV append journal"
            );
        }
        drop(prepare_span);

        let execution = crate::execution_metrics::ForwardObservation::new(
            crate::execution_metrics::ExecutedTokens(sequence_rows),
            crate::execution_metrics::SequenceLength(total_len),
            crate::execution_metrics::ForwardRows(1),
        );
        let scoped_inputs = (self.has_request_static_inputs()
            || matches!(purpose, NativeCpuForwardPurpose::HistoricalReplay(_)))
        .then(|| scoped_native_host_inputs(&bindings))
        .transpose()?;
        // A fixed Host prefill can explicitly borrow the next decoder's
        // shared allocator without also opting into plugin aliasing.
        let shared_outputs = self.uses_shared_outputs();
        let shared_pool =
            (scoped_inputs.is_none() && shared_outputs && self.semantic_payload_scope.is_some())
                .then(|| &*self.shared_state_pool.get_or_insert_with(Default::default));
        let mut invocation = self.fixed_pipeline.as_mut().map(|pipeline| {
            pipeline.begin(
                sequence_rows,
                last_logits,
                shared_pool.is_some()
                    && scoped_inputs.is_none()
                    && supplied_inputs.is_empty()
                    && !bound.is_empty()
                    && bound.len() == self.kv_inputs.len(),
            )
        });
        let run_result: anyhow::Result<_> = {
            // A guarded pipeline reuses the whole decoder for unmatched prompts,
            // continuations and idle service. Keep the slot until both stages exit.
            let mut _prefix_slot = None;
            if let Some(call) = &mut invocation
                && call.split
                && let Some(peer) = self.prefill_load.as_deref()
                && !peer.decode_guard_rows.is_empty()
            {
                if past_len == 0 {
                    _prefix_slot = peer.guard_slot(sequence_rows);
                }
                call.split = _prefix_slot.is_some();
                tracing::debug!(model=%peer.model, sequence_rows, past_len, split=call.split, "guarded pipeline prefill");
            }
            let _run_span = nxrt_ort::prof_span!("native.session_run");
            let _active = self.prefill_load.as_deref().map(|group| {
                group
                    .load
                    .enter(sequence_rows, self.placement_run.is_some())
            });
            let mut states = bound
                .iter_mut()
                .map(|(past, present, owner)| {
                    let tensor = Arc::get_mut(owner)
                        .and_then(past_state::NativePastTensor::ready_mut)
                        .expect("selected fixed-slot state is exclusive");
                    (*past, *present, tensor)
                })
                .collect::<Vec<_>>();
            let mut run = || -> anyhow::Result<nxrt_session::DeviceBindingOutputs> {
                let outputs = match (purpose, &scoped_inputs) {
                    (NativeCpuForwardPurpose::HistoricalReplay(ticket), Some(inputs)) => {
                        self.session.run_in_temporary_host_arena(ticket, inputs)?
                    }
                    (NativeCpuForwardPurpose::HistoricalReplay(_), None) => anyhow::bail!(
                        "historical Native target input has no complete Host loan set; abort its owning arena"
                    ),
                    (_, Some(inputs)) => self.session.run_host_inputs(inputs)?,
                    (_, None) => {
                        if let (Some(allocator), Some(scope)) =
                            (&self.shared_state_allocator, &self.semantic_payload_scope)
                            && shared_outputs
                        {
                            return Self::run_with_shared_state(
                                &mut self.session,
                                &bindings,
                                allocator,
                                scope,
                                &self.present_to_past,
                                &self.state_bindings,
                                &self.logits,
                                self.fixed_prefix_identity
                                    .as_ref()
                                    .and(self.hidden_output.as_deref()),
                                logits_rows,
                                sequence_rows,
                                total_len,
                                shared_pool,
                                &mut states,
                                &bound_slots,
                                self.fixed_pipeline
                                    .as_deref_mut()
                                    .filter(|_| invocation.as_ref().is_some_and(|call| call.split)),
                            );
                        }
                        if !states.is_empty() {
                            let mut external: Vec<_> = states
                                .iter_mut()
                                .map(|(past, present, tensor)| {
                                    nxrt_session::ExternalTensorBinding::alias_host(
                                        past, present, tensor,
                                    )
                                })
                                .collect();
                            // SAFETY: all aliased state loans are exclusive and the
                            // plugin executes synchronously on these Host allocations.
                            let (outputs, _) = unsafe {
                                self.session
                                    .run_with_external_tensor_bindings(&bindings, &mut external)
                            }?;
                            return Ok(outputs);
                        }
                        self.session.run(&bindings)?
                    }
                };
                Ok(outputs.into_iter().map(Some).collect())
            };
            if sequence_rows == 1 && !self.has_plugin_fused {
                let uses_decode_pool = self.uses_decode_pool;
                nxrt_ep_cpu::with_decode_pool_scope(uses_decode_pool, &mut run)
            } else {
                run()
            }
        };
        let outputs = match run_result {
            Ok(outputs) => outputs,
            Err(error) => {
                let diagnosis = diagnose_native_failure(&self.session, &error.to_string());
                bail!("native decoder forward pass failed{diagnosis}: {error}");
            }
        };
        if let (Some(pipeline), Some(call)) = (&mut self.fixed_pipeline, invocation) {
            pipeline.observe(call);
        }
        execution.completed();
        let fetch_span = nxrt_ort::prof_span!("native.logits_fetch");
        if outputs.len() != self.session.outputs().len() {
            bail!(
                "native decoder returned {} outputs, but the graph declares {}",
                outputs.len(),
                self.session.outputs().len()
            );
        }
        let mut logits = None;
        let mut hidden = std::collections::BTreeMap::new();
        let capture_verify_traces =
            (2..=12).contains(&sequence_rows) && !last_logits && padded_tokens.is_none();
        let mut verify_gdn_trajectories = HashMap::new();
        let mut verify_gdn_conv_ins = HashMap::new();
        let mut verify_ple_conv_ins = HashMap::new();
        let mut verify_qsa_tail_ins = HashMap::new();
        let mut mtp_hidden_tensor: Option<Tensor> = None;
        let mut tap_features_tensor: Option<Tensor> = None;
        let compressed_state_enabled = !self.compressed_state.is_empty();
        for (slot, (metadata, tensor)) in self.session.outputs().iter().zip(outputs).enumerate() {
            let Some(tensor) = tensor else {
                let (past, _, owner) = bound_slots
                    .get(slot)
                    .and_then(|&index| bound.get(index))
                    .filter(|(_, present, _)| *present == metadata.name)
                    .with_context(|| {
                        format!("native decoder omitted unbound output '{}'", metadata.name)
                    })?;
                if let Some(next) = &mut next_past {
                    next.insert_shared(past, Arc::clone(owner));
                }
                continue;
            };
            if metadata.name == self.logits {
                logits = Some(tensor);
            } else if metadata.name == super::verify_traces::MTP_HIDDEN_OUTPUT {
                if self.conditioning_outputs.contains(&metadata.name) {
                    hidden.insert(metadata.name.clone(), tensor.try_clone()?);
                }
                mtp_hidden_tensor = Some(tensor);
            } else if metadata.name == super::verify_traces::HIDDEN_TAP_FEATURES_OUTPUT {
                if self.conditioning_outputs.contains(&metadata.name) {
                    hidden.insert(metadata.name.clone(), tensor.try_clone()?);
                }
                tap_features_tensor = Some(tensor);
            } else if let Some(layer_idx) = super::verify_traces::parse_verify_layer(
                &metadata.name,
                super::verify_traces::VERIFY_GDN_TRAJECTORY_PREFIX,
            ) {
                if capture_verify_traces && tensor.shape.get(1) == Some(&sequence_rows) {
                    verify_gdn_trajectories.insert(layer_idx, tensor);
                }
            } else if let Some(layer_idx) = super::verify_traces::parse_verify_layer(
                &metadata.name,
                super::verify_traces::VERIFY_GDN_CONV_IN_PREFIX,
            ) {
                if capture_verify_traces && tensor.shape.get(1) == Some(&sequence_rows) {
                    verify_gdn_conv_ins.insert(layer_idx, tensor);
                }
            } else if let Some(layer_idx) = super::verify_traces::parse_verify_layer(
                &metadata.name,
                super::verify_traces::VERIFY_PLE_CONV_IN_PREFIX,
            ) {
                if capture_verify_traces && tensor.shape.get(1) == Some(&sequence_rows) {
                    verify_ple_conv_ins.insert(layer_idx, tensor);
                }
            } else if let Some(layer_idx) = super::verify_traces::parse_verify_layer(
                &metadata.name,
                super::verify_traces::VERIFY_QSA_TAIL_IN_PREFIX,
            ) {
                if capture_verify_traces && tensor.shape.get(1) == Some(&sequence_rows) {
                    verify_qsa_tail_ins.insert(layer_idx, tensor);
                }
            } else if self.conditioning_outputs.contains(&metadata.name) {
                hidden.insert(metadata.name.clone(), tensor);
            } else if let Some(past) = self.present_to_past.get(&metadata.name) {
                let next_past = next_past.as_mut().with_context(|| format!(
                    "exclusive KV output '{}' returned replacement storage. Check the plugin alias contract before retrying",metadata.name
                ))?;
                if let Some(prefix) = self
                    .prefix_window
                    .as_ref()
                    .filter(|binding| binding.contains(past))
                {
                    let allocator = tensor::host_tensors_for_session(&self.session)?;
                    let retained = prefix.stage(&allocator, past, &tensor, past_len, total_len)?;
                    let rank = retained.shape.len();
                    next_past.insert_owned(past, retained, rank)?;
                    continue;
                }
                if let Some(compact) = self
                    .compact_gqa
                    .iter()
                    .find(|compact| compact.past.contains(past))
                {
                    anyhow::ensure!(
                        tensor.shape.get(2) == Some(&sequence_rows),
                        "compact GQA candidate '{}' does not cover every forward row; check the private output shape",
                        metadata.name
                    );
                    let prior = bindings
                        .iter()
                        .find(|(name, _)| *name == past)
                        .map(|(_, tensor)| *tensor)
                        .with_context(|| {
                            format!("compact GQA lost retained input '{past}' before publication")
                        })?;
                    let allocator = tensor::host_tensors_for_session(&self.session)?;
                    let retained = paged_gqa::stage_compact_host_rows(
                        &allocator,
                        prior,
                        &tensor,
                        compact.max_rows,
                    )?;
                    next_past.insert_owned(past, retained, 4)?;
                    continue;
                }
                // Canonical resolved bindings distinguish whole replacement
                // from append, including low-rank and dynamically bounded state.
                // Typed compressed records retain their separate transition rule.
                let compressed_transition = compressed_state_enabled
                    .then(|| self.compressed_state.transition_for_present(&metadata.name))
                    .flatten();
                match compressed_transition {
                    Some(csa::CompressedStateTransitionSpec::Record(spec)) => {
                        let prior = bindings
                            .iter()
                            .find(|(name, _)| *name == spec.input)
                            .map(|(_, tensor)| *tensor)
                            .with_context(|| {
                                format!(
                                    "compressed-attention transition '{}' => '{}' has no bound \
                                     past tensor",
                                    spec.input, spec.output
                                )
                            })?;
                        csa::validate_record_transition(
                            spec,
                            prior.into(),
                            (&tensor).into(),
                            past_len,
                            total_len,
                            1,
                        )?;
                        self.compressed_state_stats.transitions_validated = self
                            .compressed_state_stats
                            .transitions_validated
                            .saturating_add(1);
                        self.compressed_state_stats.host_output_allocations = self
                            .compressed_state_stats
                            .host_output_allocations
                            .saturating_add(1);
                        self.compressed_state_stats.host_output_bytes = self
                            .compressed_state_stats
                            .host_output_bytes
                            .saturating_add(
                                u64::try_from(tensor.as_bytes().len()).unwrap_or(u64::MAX),
                            );
                        self.compressed_state_stats.telemetry_updates = self
                            .compressed_state_stats
                            .telemetry_updates
                            .saturating_add(1);
                    }
                    Some(csa::CompressedStateTransitionSpec::Carry(spec)) => {
                        let prior = bindings
                            .iter()
                            .find(|(name, _)| *name == spec.input)
                            .map(|(_, tensor)| *tensor)
                            .with_context(|| {
                                format!(
                                    "compressed-attention transition '{}' => '{}' has no bound \
                                     past tensor",
                                    spec.input, spec.output
                                )
                            })?;
                        csa::validate_carry_transition(spec, prior.into(), (&tensor).into(), 1)?;
                        self.compressed_state_stats.transitions_validated = self
                            .compressed_state_stats
                            .transitions_validated
                            .saturating_add(1);
                        self.compressed_state_stats.host_output_allocations = self
                            .compressed_state_stats
                            .host_output_allocations
                            .saturating_add(1);
                        self.compressed_state_stats.host_output_bytes = self
                            .compressed_state_stats
                            .host_output_bytes
                            .saturating_add(
                                u64::try_from(tensor.as_bytes().len()).unwrap_or(u64::MAX),
                            );
                        self.compressed_state_stats.telemetry_updates = self
                            .compressed_state_stats
                            .telemetry_updates
                            .saturating_add(1);
                    }
                    None if self.state_bindings.get(past).is_some() => {
                        self.state_bindings.get(past).unwrap().validate_shape(
                            past,
                            tensor.dtype,
                            &tensor.shape,
                            total_len,
                        )?;
                        if let Some(prior) = bindings
                            .iter()
                            .find(|(name, _)| *name == past)
                            .map(|(_, tensor)| *tensor)
                        {
                            self.state_bindings.get(past).unwrap().validate_transition(
                                past,
                                &prior.shape,
                                &tensor.shape,
                            )?;
                        }
                    }
                    None => {
                        let seq_axis = tensor.shape.len().checked_sub(2).with_context(|| {
                            format!("native present tensor '{}' rank is below 2", metadata.name)
                        })?;
                        if tensor.shape[seq_axis] != total_len {
                            bail!(
                                "native present tensor '{}' sequence length {} does not match \
                                 {total_len}",
                                metadata.name,
                                tensor.shape[seq_axis]
                            );
                        }
                    }
                }
                let rank = self
                    .session
                    .inputs()
                    .iter()
                    .find(|input| &input.name == past)
                    .with_context(|| {
                        format!("Native state input '{past}' disappeared after preflight")
                    })?
                    .shape
                    .len();
                #[cfg(target_os = "macos")]
                let tensor = if let Some(allocator) = &self.retained_host_kv_allocator
                    && self.state_bindings.get(past).is_some_and(|state| {
                        state.wants_retained_host_cache(self.target_verification)
                    }) {
                    allocator.prepare_retained_host_cache(tensor, retained_cache_alignment()?)?
                } else {
                    tensor
                };
                next_past.insert_owned(past, tensor, rank)?;
            }
        }
        if let Some(next) = &next_past {
            for (present, past) in &self.present_to_past {
                if !next.contains_key(past) {
                    bail!("native decoder omitted present output '{present}'");
                }
            }
        }
        let conditioning_row = padded_tokens.is_some().then_some(valid_rows - 1);
        let (result, conditioning) = self.prepare_cpu_logits_and_hidden_with_selection_at_row(
            logits,
            hidden,
            selection,
            purpose,
            conditioning_row,
        )?;
        drop(fetch_span);

        let _kv_span = nxrt_ort::prof_span!("native.kv_update");
        drop(bindings);
        if use_step_cache {
            self.reclaim_cpu_step_inputs(owned);
        } else {
            drop(owned);
        }
        let next_mtp_hidden_rows = mtp_hidden_tensor
            .as_ref()
            .map(|t| super::verify_traces::extract_prefix_rows_f32(t, valid_rows))
            .transpose()?;
        let next_mtp_hidden = if let Some((rows, ref data)) = next_mtp_hidden_rows
            && rows > 0
            && data.len() % rows == 0
        {
            let width = data.len() / rows;
            let row_start = (rows - 1) * width;
            Some(data[row_start..row_start + width].to_vec())
        } else {
            mtp_hidden_tensor
                .as_ref()
                .map(|t| super::verify_traces::extract_row_f32(t, valid_rows - 1))
                .transpose()?
        };
        let next_tap_features = tap_features_tensor
            .as_ref()
            .map(|t| super::verify_traces::extract_prefix_rows_f32(t, valid_rows))
            .transpose()?;
        let next_verify_traces = if capture_verify_traces
            && (!verify_gdn_trajectories.is_empty()
                || !verify_gdn_conv_ins.is_empty()
                || !verify_ple_conv_ins.is_empty()
                || !verify_qsa_tail_ins.is_empty())
        {
            Some(super::verify_traces::VerifyStepTraces {
                base_len: past_len,
                rows: sequence_rows,
                gdn_trajectories: verify_gdn_trajectories,
                gdn_conv_ins: verify_gdn_conv_ins,
                ple_conv_ins: verify_ple_conv_ins,
                qsa_tail_ins: verify_qsa_tail_ins,
                mtp_hidden: mtp_hidden_tensor,
                tap_features: tap_features_tensor,
            })
        } else {
            None
        };
        self.past = match next_past {
            Some(next) => next.finish()?,
            None => std::mem::replace(previous, NativePastMap::empty()),
        };
        self.last_conditioning = conditioning;
        self.last_verify_traces = next_verify_traces;
        if let Some(h) = next_mtp_hidden {
            self.last_mtp_hidden = Some(h);
        }
        if let Some(rows) = next_mtp_hidden_rows {
            self.last_mtp_hidden_rows = Some(rows);
        }
        if let Some(t) = next_tap_features {
            self.last_tap_features = Some(t);
        }
        self.current_len = committed_len;
        if contiguous_append {
            self.kv_dirty_rows = self.kv_dirty_rows.max(total_len);
        } else {
            self.kv_dirty_rows = usize::MAX;
        }
        Ok(result)
    }

    /// Decode one or more tokens using the persistent in-place CPU KV cache.
    ///
    /// Mirrors [`Self::decode_cpu`] but replaces the growing past-KV host inputs
    /// and the full present-KV host round-trip with present==past device
    /// bindings: `input_ids`, `attention_mask` and `position_ids` are still fed
    /// as fresh host inputs, but the KV caches persist in host buffers that the
    /// GroupQueryAttention kernel appends to in place. Only bound (present) KV
    /// outputs are suppressed; `logits`/`hidden` materialize as usual.
    pub(super) fn decode_cpu_inplace(
        &mut self,
        token_ids: &[TokenId],
        past_len: usize,
        greedy: bool,
        supplied_inputs: &[(String, Tensor)],
        purpose: NativeCpuForwardPurpose<'_>,
    ) -> anyhow::Result<NativeCpuDecodeResult> {
        let selection = if greedy {
            NativeCpuSelection::Greedy
        } else {
            NativeCpuSelection::Logits
        };
        self.decode_cpu_inplace_with_selection(
            token_ids,
            past_len,
            selection,
            supplied_inputs,
            purpose,
        )
    }

    pub(super) fn decode_cpu_inplace_with_selection(
        &mut self,
        token_ids: &[TokenId],
        past_len: usize,
        selection: NativeCpuSelection<'_>,
        supplied_inputs: &[(String, Tensor)],
        purpose: NativeCpuForwardPurpose<'_>,
    ) -> anyhow::Result<NativeCpuDecodeResult> {
        let sequence_rows = self.invocation_sequence_rows(token_ids, supplied_inputs)?;
        let total_len = past_len
            .checked_add(sequence_rows)
            .context("native decode context length overflow")?;
        // Outgrowing the current capacity re-binds a larger cache rather than
        // failing the decode: capacity is a buffer-sizing decision, not a model
        // limit, and the old behaviour turned a 4097-token context into a hard
        // error.
        {
            let state = self
                .cpu_kv
                .as_mut()
                .ok_or_else(|| anyhow::anyhow!("decode_cpu_inplace requires CPU KV state"))?;
            if total_len > state.max_len {
                state
                    .grow_to(&self.session, total_len, past_len)
                    .with_context(|| {
                        format!("growing the CPU KV cache to hold {total_len} positions")
                    })?;
            }
        }

        let prepare_span = nxrt_ort::prof_span!("native.prepare_inputs");
        // The KV ports bound in `cpu_kv` are device-bound (present==past), so
        // only generated/routed step inputs plus any non-bound replacement
        // states (hybrid ShortConv / bounded SWA caches) are fed as host inputs.
        let use_step_cache = !matches!(purpose, NativeCpuForwardPurpose::HistoricalReplay(_));
        let mut owned = self.prepare_cpu_step_inputs_with_cache(
            token_ids,
            token_ids.len(),
            past_len,
            total_len,
            supplied_inputs,
            !matches!(selection, NativeCpuSelection::Logits)
                || matches!(purpose, NativeCpuForwardPurpose::NextToken),
            use_step_cache,
        )?;
        let unbound_kv_inputs: Vec<String> = {
            let state = self.cpu_kv.as_ref().unwrap();
            self.kv_inputs
                .iter()
                .filter(|name| !state.contains_past(name))
                .cloned()
                .collect()
        };
        for name in &unbound_kv_inputs {
            if !self.past.contains_key(name) {
                owned.push((name.clone(), self.make_empty_past(name)?));
            }
        }
        let pending_token = self.pending_historical_token(&mut owned, purpose);
        self.release_step_transient_buffers();
        let mut bindings = owned
            .iter()
            .map(|(name, tensor)| (name.as_str(), tensor))
            .chain(
                pending_token
                    .iter()
                    .map(|(name, tensor)| (name.as_str(), tensor.tensor())),
            )
            .collect::<Vec<_>>();
        for name in &unbound_kv_inputs {
            if let Some(tensor) = self.past.get(name) {
                bindings.push((name.as_str(), &***tensor));
            }
        }
        if let Some(frame) = &self.request_bindings {
            bindings.extend(
                frame
                    .inputs
                    .iter()
                    .map(|(name, tensor)| (name.as_str(), tensor.as_ref())),
            );
        }
        drop(prepare_span);

        let uses_decode_pool = self.uses_decode_pool;
        // Inc-1b PR-2: decide decode-inline routing before borrowing `cpu_kv`
        // mutably (the decision reads `self.session`/`self.decode_inline`).
        let route_inline = self.route_decode_inline(token_ids);
        let scoped_inputs = (self.has_request_static_inputs()
            || matches!(purpose, NativeCpuForwardPurpose::HistoricalReplay(_)))
        .then(|| scoped_native_host_inputs(&bindings))
        .transpose()?;
        let state = self
            .cpu_kv
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("decode_cpu_inplace requires CPU KV state"))?;
        let execution = crate::execution_metrics::ForwardObservation::new(
            crate::execution_metrics::ExecutedTokens(sequence_rows),
            crate::execution_metrics::SequenceLength(total_len),
            crate::execution_metrics::ForwardRows(1),
        );
        let run_result: anyhow::Result<_> = {
            let _run_span = nxrt_ort::prof_span!("native.session_run");
            if let NativeCpuForwardPurpose::HistoricalReplay(ticket) = purpose {
                let inputs = scoped_inputs.as_ref().context(
                    "historical in-place Native decode needs its complete borrowed Host inputs",
                )?;
                anyhow::ensure!(
                    !route_inline,
                    "private historical arena does not yet cover the decode-inline sibling family; preserve the original target rather than execute another storage owner"
                );
                self.session
                    .run_in_temporary_host_arena_with_device_bindings(
                        ticket,
                        inputs,
                        &mut state.bindings,
                    )
                    .map_err(anyhow::Error::from)
            } else if route_inline {
                // Route this single-token decode step to the decode-specialized
                // inlined-body sibling exec (eager), binding the identical
                // persistent KV/state buffers so recurrent-state continuity is
                // preserved across the prefill→decode boundary (design §3).
                nxrt_ep_cpu::with_decode_pool_scope(uses_decode_pool, || {
                    match &scoped_inputs {
                        Some(inputs) => self
                            .session
                            .run_decode_inline_host_inputs_with_device_bindings(
                                inputs,
                                &mut state.bindings,
                            ),
                        None => self
                            .session
                            .run_decode_inline_with_device_bindings(&bindings, &mut state.bindings),
                    }
                    .map_err(anyhow::Error::from)
                })
            } else if sequence_rows == 1 && !self.has_plugin_fused {
                nxrt_ep_cpu::with_decode_pool_scope(uses_decode_pool, || {
                    match &scoped_inputs {
                        Some(inputs) => self
                            .session
                            .run_host_inputs_with_device_bindings(inputs, &mut state.bindings),
                        None => self
                            .session
                            .run_with_device_bindings(&bindings, &mut state.bindings),
                    }
                    .map_err(anyhow::Error::from)
                })
            } else {
                match &scoped_inputs {
                    Some(inputs) => self
                        .session
                        .run_host_inputs_with_device_bindings(inputs, &mut state.bindings),
                    None => self
                        .session
                        .run_with_device_bindings(&bindings, &mut state.bindings),
                }
                .map_err(anyhow::Error::from)
            }
        };
        let outputs = match run_result {
            Ok(outputs) => outputs,
            Err(error) => {
                let diagnosis = diagnose_native_failure(&self.session, &error.to_string());
                bail!("native in-place decoder forward pass failed{diagnosis}: {error}");
            }
        };
        execution.completed();
        // Validate the new logical length before committing, but wait to publish
        // it until output validation, hybrid state admission, and logits prep
        // all succeed so a failed step never leaves `cpu_kv` ahead of `self.past`.
        state.validate_logical_len(total_len)?;

        let fetch_span = nxrt_ort::prof_span!("native.logits_fetch");
        if outputs.len() != self.session.outputs().len() {
            bail!(
                "native in-place decoder returned {} outputs, but the graph declares {}",
                outputs.len(),
                self.session.outputs().len()
            );
        }
        let mut logits = None;
        let mut hidden = std::collections::BTreeMap::new();
        let has_unbound_past = !unbound_kv_inputs.is_empty();
        let mut next_past = if has_unbound_past {
            Some(PendingPastMap::new(
                self.semantic_payload_scope.as_ref(),
                unbound_kv_inputs.iter().map(|name| {
                    let input = self
                        .session
                        .inputs()
                        .iter()
                        .find(|input| &input.name == name)
                        .with_context(|| {
                            format!("Native present mapping refers to missing input '{name}'")
                        })?;
                    Ok((name.as_str(), input.shape.len(), true))
                }),
            )?)
        } else {
            None
        };
        for (metadata, tensor) in self.session.outputs().iter().zip(outputs) {
            let Some(tensor) = tensor else {
                // A `None` output is a suppressed present==past KV binding, which
                // is exactly what the in-place cache expects.
                if self
                    .cpu_kv
                    .as_ref()
                    .is_some_and(|state| state.contains_present(&metadata.name))
                {
                    continue;
                }
                bail!(
                    "native in-place decoder suppressed non-KV output '{}'",
                    metadata.name
                );
            };
            if metadata.name == self.logits {
                logits = Some(tensor);
            } else if self.conditioning_outputs.contains(&metadata.name) {
                hidden.insert(metadata.name.clone(), tensor);
            } else if let Some(past) = self.present_to_past.get(&metadata.name) {
                if self
                    .cpu_kv
                    .as_ref()
                    .is_some_and(|state| state.contains_present(&metadata.name))
                {
                    bail!(
                        "native in-place decoder unexpectedly materialized bound present output '{}'",
                        metadata.name
                    );
                }
                if let Some(binding) = self.state_bindings.get(past) {
                    binding.validate_shape(past, tensor.dtype, &tensor.shape, total_len)?;
                    if let Some(prior) = bindings
                        .iter()
                        .find(|(name, _)| *name == past)
                        .map(|(_, tensor)| *tensor)
                    {
                        binding.validate_transition(past, &prior.shape, &tensor.shape)?;
                    }
                }
                let rank = tensor.shape.len();
                if let Some(ref mut map) = next_past {
                    map.insert_owned(past, tensor, rank)?;
                }
            }
        }
        if let Some(ref map) = next_past {
            for past in &unbound_kv_inputs {
                if !map.contains_key(past) {
                    bail!("native in-place decoder omitted hybrid state output for '{past}'");
                }
            }
        }
        let (result, conditioning) =
            self.prepare_cpu_logits_and_hidden_with_selection(logits, hidden, selection, purpose)?;
        drop(fetch_span);
        drop(scoped_inputs);
        drop(bindings);
        if use_step_cache {
            self.reclaim_cpu_step_inputs(owned);
        } else {
            drop(owned);
        }

        let finished_past = match next_past {
            Some(map) => Some(map.finish()?),
            None => None,
        };
        // Commit `cpu_kv`, `self.past`, `last_conditioning`, and `current_len`
        // together after every fallible operation has succeeded.
        self.cpu_kv
            .as_mut()
            .expect("cpu_kv must remain present after decode_cpu_inplace")
            .set_logical_len(total_len)?;
        if let Some(past) = finished_past {
            self.past = past;
        }
        self.last_conditioning = conditioning;
        self.current_len = total_len;
        Ok(result)
    }
}

fn fixed_hidden_shape(declared: &[nxrt_ir::Dim], rows: usize) -> Option<Vec<usize>> {
    use nxrt_ir::Dim;
    let [Dim::Static(1), tokens, Dim::Static(width)] = declared else {
        return None;
    };
    (rows > 0 && *width > 0 && tokens.as_static().is_none_or(|n| n == rows))
        .then(|| vec![1, rows, *width])
}

fn single_row_logits_shape(declared: &[nxrt_ir::Dim]) -> Option<Vec<usize>> {
    use nxrt_ir::Dim;
    match declared {
        [
            Dim::Static(1),
            Dim::Symbolic(_) | Dim::Static(1),
            Dim::Static(vocab),
        ] if *vocab > 0 => Some(vec![1, 1, *vocab]),
        [Dim::Symbolic(_) | Dim::Static(1), Dim::Static(vocab)] if *vocab > 0 => {
            Some(vec![1, *vocab])
        }
        [Dim::Static(vocab)] if *vocab > 0 => Some(vec![*vocab]),
        _ => None,
    }
}

fn has_non_finite_logits(logits: &LogitsBatch) -> bool {
    const EXP_MASK: u32 = 0x7f80_0000;
    for row in logits.iter() {
        let mut chunks = row.chunks_exact(8);
        for chunk in &mut chunks {
            let mut non_finite = 0u32;
            for &v in chunk {
                non_finite |= u32::from((v.to_bits() & EXP_MASK) == EXP_MASK);
            }
            if non_finite != 0 {
                return true;
            }
        }
        if chunks.remainder().iter().any(|v| !v.is_finite()) {
            return true;
        }
    }
    false
}

#[cfg(test)]
mod fixed_kv_append_tests {
    use super::*;
    use std::collections::BTreeMap;

    #[test]
    fn scoped_host_inputs_refuse_out_of_bounds_backing_without_panicking() -> anyhow::Result<()> {
        let mut input = Tensor::from_f32(&[1], &[42.])?;
        let bindings = scoped_native_host_inputs(&[("past_key", &input)])?;
        assert_eq!(bindings[0].1.as_bytes().as_ptr(), input.as_bytes().as_ptr());

        input.shape[0] = 2;
        let error = scoped_native_host_inputs(&[("past_key", &input)]).unwrap_err();
        let message = format!("{error:#}");
        assert!(
            message.contains("borrow Native input 'past_key'"),
            "{message}"
        );
        assert!(message.contains("requires 8 logical bytes"), "{message}");
        Ok(())
    }

    #[test]
    fn host_step_preparation_does_not_publish_conditioning() -> anyhow::Result<()> {
        let session = super::super::tests::tiny_decoder(false);
        let io = super::super::tests::tiny_decoder_io();
        let mut decoder = NativeDecodeSession::from_session_with_io(session, &io)?;
        decoder.conditioning_outputs = Arc::from(["features".to_owned()]);
        let prepare = |decoder: &NativeDecodeSession, value| {
            decoder.prepare_cpu_logits_and_hidden(
                Some(Tensor::from_f32(&[1, 1, 2], &[0., 1.])?),
                BTreeMap::from([("features".into(), Tensor::from_f32(&[1, 1, 1], &[value])?)]),
                true,
                NativeCpuForwardPurpose::Generation,
            )
        };
        let (_, prior) = prepare(&decoder, 3.)?;
        decoder.last_conditioning = prior;
        let (_, discarded) = prepare(&decoder, 7.)?;
        assert_eq!(discarded.as_ref().unwrap().get("features"), Some(&[7.][..]));
        drop(discarded);
        assert_eq!(decoder.conditioning_output("features"), Some(&[3.][..]));
        assert_eq!(decoder.current_len(), 0);
        Ok(())
    }

    #[test]
    fn fixed_hidden_output_tracks_input_rows_independently_of_logits() {
        use nxrt_ir::Dim::*;
        let shape = [Static(1), Symbolic(nxrt_ir::SymbolId(0)), Static(64)];
        assert_eq!(fixed_hidden_shape(&shape, 8), Some(vec![1, 8, 64]));
        assert_eq!(
            fixed_hidden_shape(&[Static(1), Static(1), Static(64)], 8),
            None
        );
        assert_eq!(fixed_hidden_shape(&shape[..2], 8), None);
        assert_eq!(fixed_hidden_shape(&shape, 0), None);
    }

    #[test]
    fn fixed_kv_append_uses_the_actual_position_and_checks_capacity() -> anyhow::Result<()> {
        let allocator = nxrt_session::HostTensorAllocator::standalone();
        let position = |value| tensor::i64_tensor_with(&allocator, vec![1, 1], |_| value);
        let step = position(3)?;
        let append = FixedKvAppend::admit(&step, 3, 4).context("one contiguous position")?;
        let ranges = append
            .byte_ranges(&[1, 2, 4, 5], 2, 80)
            .context("two complete physical heads")?
            .collect::<Vec<_>>();
        assert_eq!(ranges, [30..40, 70..80]);
        assert!(append.byte_ranges(&[1, 2, 3, 5], 2, 60).is_none());
        assert!(append.byte_ranges(&[1, 2, 4, 5], 2, 79).is_none());
        assert!(append.byte_ranges(&[1, 2, usize::MAX, 5], 2, 80).is_none());
        assert!(FixedKvAppend::admit(&step, 3, 5).is_none());
        assert!(FixedKvAppend::admit(&position(2)?, 3, 4).is_none());
        assert!(FixedKvAppend::admit(&position(4)?, 3, 4).is_none());
        assert!(FixedKvAppend::admit(&position(-1)?, 3, 4).is_none());
        let repeated = tensor::i64_tensor_with(&allocator, vec![1, 2], |_| 3)?;
        assert!(FixedKvAppend::admit(&repeated, 3, 4).is_none());
        assert!(FixedKvAppend::admit(&repeated, 3, 5).is_none());
        let contiguous = tensor::i64_tensor_with(&allocator, vec![1, 3], |i| 3 + i as i64)?;
        let multi = FixedKvAppend::admit(&contiguous, 3, 6).context("three contiguous rows")?;
        let multi_ranges = multi
            .byte_ranges(&[1, 2, 8, 5], 2, 160)
            .context("two heads x 3 contiguous rows")?
            .collect::<Vec<_>>();
        assert_eq!(multi_ranges, [30..60, 110..140]);
        assert!(multi.byte_ranges(&[1, 2, 5, 5], 2, 100).is_none());
        let gapped =
            tensor::i64_tensor_with(&allocator, vec![1, 2], |i| if i == 0 { 3 } else { 5 })?;
        assert!(FixedKvAppend::admit(&gapped, 3, 5).is_none());
        Ok(())
    }
    #[test]
    fn fixed_kv_undo_omits_only_proven_zero_rows_and_preserves_other_heads() -> anyhow::Result<()> {
        for (seed_zero, dirty, saved) in [
            (true, 2, false),
            (true, 3, true),
            (true, usize::MAX, true),
            (false, 0, true),
        ] {
            let tail = if saved { 17. } else { 0. };
            let initial = [1., 2., tail, tail, 0., 3., 4., tail, tail, 0.];
            let mut tensor = Tensor::from_f32(&[1, 2, 5, 1], &initial)?;
            let append = FixedKvAppend {
                start_row: 2,
                row_count: 2,
            };
            let entry = FixedKvUndo::capture("cache".into(), append, &mut tensor, dirty, seed_zero)
                .unwrap();
            assert_eq!(entry.saved.as_ref().map(Vec::len), saved.then_some(16));
            let bytes = tensor.unique_host_bytes_mut()?;
            bytes[8..16].fill(0xab);
            bytes[28..36].fill(0xcd);
            entry.restore(&mut tensor);
            assert_eq!(tensor.to_vec_f32(), initial);
        }
        Ok(())
    }

    #[test]
    fn failed_host_alias_write_restores_new_row_and_keeps_committed_cursor() -> anyhow::Result<()> {
        let session = super::super::tests::tiny_decoder(false);
        let io = super::super::tests::tiny_decoder_io();
        let mut decoder = NativeDecodeSession::from_session_with_io(session, &io)?;
        let name = "cache";
        let mut map = PendingPastMap::new(None, [Ok((name, 4, true))])?;
        let initial = [1., 2., 3., 4.];
        map.insert_owned(name, Tensor::from_f32(&[1, 1, 4, 1], &initial)?, 4)?;
        decoder.past = map.finish()?;
        decoder.current_len = 2;

        let result: anyhow::Result<()> = decoder.with_host_past(|_, prior, undo| {
            let tensor = prior.exclusive_entries().unwrap().get_mut(name).unwrap();
            let tensor = Arc::get_mut(tensor).unwrap().ready_mut().unwrap();
            let append = FixedKvAppend {
                start_row: 2,
                row_count: 1,
            };
            undo.push(FixedKvUndo::capture(name.into(), append, tensor, usize::MAX, true).unwrap());
            tensor.unique_host_bytes_mut()?[8..12].copy_from_slice(&99f32.to_le_bytes());
            anyhow::bail!("fixture returns a failure after writing a permitted row")
        });
        assert!(result.is_err());
        assert_eq!(decoder.current_len(), 2);
        assert_eq!(decoder.past[name].to_vec_f32(), initial);
        assert!(
            decoder.past.exclusive_entries().is_some(),
            "retry can borrow the restored cache"
        );
        Ok(())
    }

    #[test]
    fn storage_attention_kv_regrow_preserves_fixed_physical_strides_and_live_data()
    -> anyhow::Result<()> {
        let session = super::super::tests::tiny_decoder(false);
        let (heads, init_cap, dim) = (2usize, 4usize, 3usize);
        let dtype = DataType::Float16;
        let row_bytes = dim * dtype.byte_size();
        let mut binding = session.allocate_device_binding_fixed_strides(
            "past_k",
            "present_k",
            dtype,
            vec![1, heads, init_cap, dim],
            vec![1, heads, 2, dim],
        )?;
        assert!(binding.fixed_physical_strides());
        // Write distinct bytes into live rows (0..2) of head 0 and head 1.
        let h0_live: Vec<u8> = (0..2 * row_bytes).map(|i| (i + 1) as u8).collect();
        let h1_live: Vec<u8> = (0..2 * row_bytes).map(|i| (i + 51) as u8).collect();
        binding.write_bytes(0, &h0_live)?;
        binding.write_bytes(init_cap * row_bytes, &h1_live)?;

        let mut kv = DecodeCpuKvState::from_parts_for_test(
            vec![binding],
            vec![("present_k".into(), "past_k".into())],
            init_cap,
            2,
        );
        // Grow past initial capacity (4 -> 8): live rows must migrate to new head
        // strides while preserving `fixed_physical_strides() == true`.
        kv.grow_to(&session, 6, 2)?;
        assert_eq!(kv.max_len, 8);
        assert_eq!(kv.logical_len, 2);
        let grown = kv.binding_for_test(0);
        assert!(grown.fixed_physical_strides());
        assert_eq!(grown.physical_shape(), &[1, heads, 8, dim]);
        let mut got_h0 = vec![0u8; 2 * row_bytes];
        let mut got_h1 = vec![0u8; 2 * row_bytes];
        grown.read_bytes_range_into(0, &mut got_h0)?;
        grown.read_bytes_range_into(8 * row_bytes, &mut got_h1)?;
        assert_eq!(got_h0, h0_live);
        assert_eq!(got_h1, h1_live);

        // Snapshot + mutate + restore must round-trip cleanly on fixed-stride KV.
        let alloc = session.host_tensor_allocator()?;
        let snap = kv.snapshot(&alloc, super::super::NativeSnapshotPurpose::Independent)?;
        kv.set_logical_len(0)?;
        kv.restore_snapshot(&snap)?;
        assert_eq!(kv.logical_len, 2);
        let restored = kv.binding_for_test(0);
        restored.read_bytes_range_into(0, &mut got_h0)?;
        restored.read_bytes_range_into(8 * row_bytes, &mut got_h1)?;
        assert_eq!(got_h0, h0_live);
        assert_eq!(got_h1, h1_live);
        Ok(())
    }
}
