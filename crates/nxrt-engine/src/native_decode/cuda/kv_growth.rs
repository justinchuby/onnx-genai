//! VMM and realloc KV-cache capacity growth, prefix copy, and suffix zeroing.

use super::*;

impl DecodeCudaState {
    pub(super) fn capacity_exceeded_error(&self, requested: usize) -> String {
        cuda_kv_capacity_exceeded_message(requested, &self.capacity)
    }

    pub(super) fn growth_failed_error(
        &self,
        old_capacity: usize,
        new_capacity: usize,
        error: anyhow::Error,
        memory_at_failure: Result<CudaDeviceMemorySnapshot, String>,
    ) -> anyhow::Error {
        let memory = memory_at_failure
            .map(|memory| {
                format!(
                    "CUDA free={} bytes, total={} bytes",
                    memory.free_bytes, memory.total_bytes
                )
            })
            .unwrap_or_else(|err| format!("CUDA free-memory query failed: {err}"));
        let new_bytes = new_capacity.saturating_mul(self.capacity.bytes_per_token);
        let transient_bytes = old_capacity
            .saturating_add(new_capacity)
            .saturating_mul(self.capacity.bytes_per_token);
        anyhow::anyhow!(
            "CUDA KV capacity growth failed while growing from {old_capacity} to {new_capacity} tokens: {error}. \
             The attempted new KV allocation is approximately {new_bytes} bytes and the transient peak is approximately {transient_bytes} bytes because growth keeps the old bucket live until the new bucket and valid-prefix copy are complete. \
             {memory}; KV bytes/token: {}. The session state was left unchanged; reset or retry with a shorter prompt/max_new_tokens, set ONNX_GENAI_CUDA_KV_MAX_LEN/load_with_cuda_kv_max_len to an explicit smaller cap, or free VRAM used by other processes.",
            self.capacity.bytes_per_token
        )
    }

    /// True when this session uses the seq-major fixed full-context stride path:
    /// VMM commit-on-demand backing *and* a seq-major (BSNH) KV layout. On this
    /// path the KV bindings report a physical shape pinned at the hard-max
    /// context length while only the reached token stripes are committed, so
    /// bucket growth changes no captured-graph dependency and the decode graph is
    /// kept across growth. Head-major and the legacy realloc path return false.
    pub(super) fn seq_major_fixed_stride(&self) -> bool {
        self.kv_commits_on_demand && self.kv_layout.is_seq_major()
    }

    /// Whether this decoder is on the VMM (commit-on-demand) KV path. Exposed so
    /// a regression test can assert it is *actually* exercising the VMM path
    /// rather than silently falling back to the eager path (which would make a
    /// "VMM reservation" assertion prove nothing).
    ///
    /// `cfg(test)` as well as the feature: its only caller is the assertion in
    /// `native_decode::tests`, so in the plain `lib` target it is genuinely
    /// dead and `-D dead-code` rejects it. It is `pub(crate)`, so no integration
    /// test outside this crate could reach it anyway.
    #[cfg(all(feature = "native-cuda", test))]
    pub(crate) fn kv_commits_on_demand(&self) -> bool {
        self.kv_commits_on_demand
    }

    /// A conservative signature of every binding's captured-graph dependencies
    /// that KV growth could plausibly disturb: the device pointer (baked into
    /// recorded graph nodes) and the reported physical shape (baked into kernel
    /// argument extents / strides). If any entry differs across a growth commit,
    /// the captured graph's assumptions changed and we must invalidate — this is
    /// the defense-in-depth check behind the "provably unchanged -> keep" rule.
    pub(super) fn binding_growth_signature(&self) -> Vec<(usize, Vec<usize>)> {
        self.bindings
            .iter()
            .map(|binding| {
                (
                    binding.device_ptr() as usize,
                    binding.physical_shape().to_vec(),
                )
            })
            .collect()
    }

    /// Per-binding [`KvBindingGeometry`] for a rank-4 BNSH KV binding
    /// `[batch, kv_heads, capacity, head_dim]`, so the shared
    /// [`kv_commit`] geometry (not a duplicated inline formula) decides the
    /// committed byte ranges. Returns the geometry and the full-context
    /// `capacity` (grow-axis stride) the layout is committed against.
    pub(super) fn kv_binding_geometry(
        &self,
        binding: &DeviceIoBinding,
    ) -> anyhow::Result<(KvBindingGeometry, usize)> {
        let shape = binding.physical_shape();
        if shape.len() != 4 {
            bail!(
                "VMM-backed CUDA KV binding '{}' must be rank 4, got {:?}",
                binding.input_name(),
                shape
            );
        }
        let elem_bytes = binding.dtype.checked_storage_bytes(1).with_context(|| {
            format!(
                "VMM-backed CUDA KV '{}' has unsized dtype {:?}",
                binding.input_name(),
                binding.dtype
            )
        })?;
        let geometry = KvBindingGeometry {
            kv_heads: shape[1],
            head_dim: shape[3],
            elem_bytes,
        };
        Ok((geometry, shape[2]))
    }

    /// KV-only commit requests for the seq-major fixed path: commit the dense
    /// live-prefix ranges [`kv_commit::live_prefix_ranges`] computes for
    /// [`KvCommitLayout::SeqMajor`] — one contiguous run
    /// `0..(committed_len × kv_heads × head_dim × elem)` **per sequence** (batch
    /// axis 0), each `capacity × kv_heads × head_dim × elem` apart, because
    /// seq-major bytes are token-contiguous within a sequence and the per-
    /// sequence stride is the fixed full-context `capacity`. At `batch == 1`
    /// (the only value any current caller constructs, stage 2b-impl-2, #750) this
    /// is exactly one run and byte-identical to the previous single-sequence
    /// form; the batch axis is outermost, so committing `batch` sequences never
    /// relocates any sequence's bytes. This is the *same* geometry unit the
    /// driver-level residency measurement (`vmm_kv_layout_residency_gpu`) and the
    /// `kv_commit.rs` unit tests exercise, so the live commit path and the
    /// measured floor cannot drift apart. The mask is fully committed at
    /// construction and never grows here, so — unlike [`Self::vmm_growth_requests`]
    /// — no mask range is appended. Re-committing the already-mapped prefix is
    /// idempotent; the governor only bills the newly mapped granules.
    pub(super) fn seq_major_kv_commit_requests(
        &self,
        committed_len: usize,
    ) -> anyhow::Result<Vec<(usize, usize, usize)>> {
        let mut requested = Vec::<(usize, usize, usize)>::new();
        for index in self.kv_binding_range.clone() {
            let binding = &self.bindings[index];
            let (geometry, capacity) = self.kv_binding_geometry(binding)?;
            let ranges = kv_commit::live_prefix_ranges(
                KvCommitLayout::SeqMajor,
                geometry,
                self.batch,
                capacity,
                committed_len,
            )
            .with_context(|| {
                format!(
                    "seq-major VMM-backed CUDA KV '{}' dense-prefix commit ranges overflow \
                     (capacity {capacity}, batch {}, committed_len {committed_len})",
                    binding.input_name(),
                    self.batch,
                )
            })?;
            for range in ranges {
                requested.push((index, range.start, range.end - range.start));
            }
        }
        Ok(requested)
    }

    pub(super) fn seq_major_commit_mapped_bytes(
        &self,
        committed_len: usize,
    ) -> anyhow::Result<u64> {
        let requested = self.seq_major_kv_commit_requests(committed_len)?;
        let ranges = requested
            .iter()
            .map(|&(index, offset, bytes)| (&self.bindings[index], offset, bytes))
            .collect::<Vec<_>>();
        self.bindings
            .first()
            .context("CUDA decode state has no bindings for seq-major KV commit sizing")?
            .mapped_bytes_for_binding_ranges(&ranges)
            .context("size seq-major native CUDA KV commit transaction")
    }

    pub(super) fn commit_seq_major_kv(
        &mut self,
        committed_len: usize,
        grant: Option<&mut nxrt_memory_governor::MappedGrowthGrant>,
    ) -> anyhow::Result<u64> {
        let requested = self.seq_major_kv_commit_requests(committed_len)?;
        let ranges = requested
            .iter()
            .map(|&(index, offset, bytes)| (&self.bindings[index], offset, bytes))
            .collect::<Vec<_>>();
        let anchor = self
            .bindings
            .first()
            .context("CUDA decode state has no bindings for seq-major KV commit")?;
        match grant {
            Some(grant) => anchor.commit_binding_ranges_with_mapped_growth(&ranges, grant),
            None => {
                anchor.commit_binding_ranges(&ranges)?;
                Ok(0)
            }
        }
        .context("commit seq-major native CUDA KV binding ranges atomically")
    }

    /// Zero the newly committed dense token stripe `[old_committed, new_committed)`
    /// for **every sequence** on every KV binding. Not strictly required for
    /// correctness (the kernel reads only `[0, total_lengths)`), but it keeps the
    /// padding suffix zeroed exactly as the growing-bucket path does, guarding
    /// against any future over-read touching uninitialized physical pages.
    ///
    /// Seq-major stores a sequence's tokens token-contiguously, so a sequence's
    /// committed tail is one contiguous run; the `batch` sequences are a fixed
    /// full-context `capacity × bytes_per_token` apart (batch axis outermost),
    /// so this zeroes one run per sequence with no relocation (stage 2b-impl-2,
    /// #750). At `batch == 1` this is a single memset byte-identical to the
    /// previous contiguous-tail form.
    pub(super) fn zero_seq_major_committed_tail(
        &self,
        old_committed: usize,
        new_committed: usize,
    ) -> anyhow::Result<()> {
        if new_committed <= old_committed {
            return Ok(());
        }
        for index in self.kv_binding_range.clone() {
            let binding = &self.bindings[index];
            let (geometry, capacity) = self.kv_binding_geometry(binding)?;
            let bytes_per_token = geometry
                .bytes_per_token()
                .context("seq-major committed-tail bytes-per-token overflow")?;
            let per_sequence_stride = capacity
                .checked_mul(bytes_per_token)
                .context("seq-major committed-tail per-sequence stride overflow")?;
            let tail_offset = old_committed
                .checked_mul(bytes_per_token)
                .context("seq-major committed-tail offset overflow")?;
            let tail_bytes = (new_committed - old_committed)
                .checked_mul(bytes_per_token)
                .context("seq-major committed-tail byte count overflow")?;
            let ptr = binding.device_ptr() as usize;
            for sequence in 0..self.batch {
                let base = sequence
                    .checked_mul(per_sequence_stride)
                    .context("seq-major committed-tail sequence base overflow")?;
                native_cuda_memset_zero(ptr + base + tail_offset, tail_bytes)?;
            }
        }
        Ok(())
    }

    /// Record and surface a KV-growth capture decision (kept vs invalidated) with
    /// the named rationale, so an operator can attribute why a captured graph
    /// survived or was discarded across a growth. A silent "kept" is as dangerous
    /// as a silent capture decline, so every keep is both counted and logged.
    pub(super) fn record_growth_decision(&mut self, kept: bool, reason: &str) {
        if kept {
            self.graph_growth_keeps = self.graph_growth_keeps.saturating_add(1);
        }
        let verb = if kept { "kept" } else { "invalidated" };
        tracing::info!(
            kept,
            reason,
            growth_keeps = self.graph_growth_keeps,
            invalidations = self.graph_invalidations,
            "native CUDA decode graph {verb} across KV growth"
        );
        self.graph_growth_decision = Some(format!("{verb}: {reason}"));
    }

    /// Grow the seq-major fixed full-context stride KV cache by committing more
    /// token stripes on demand, keeping the captured decode graph alive.
    ///
    /// The reported physical shape stays pinned at the hard maximum and every
    /// device pointer stays fixed, so none of the captured graph's baked
    /// dependencies change; we verify that invariant (device pointers + physical
    /// shapes) before deciding to keep, and invalidate if anything moved. This is
    /// the "provably unchanged -> keep" branch: seq-major addressing at batch
    /// index 0 is capacity-independent (proven byte-identical with 0 bytes moved
    /// by #805), so the graph replays correctly into the newly committed pages.
    pub(super) fn ensure_capacity_seq_major_fixed(
        &mut self,
        session: &mut InferenceSession,
        required: usize,
    ) -> anyhow::Result<bool> {
        if required > self.capacity.max_len {
            bail!("{}", self.capacity_exceeded_error(required));
        }
        if required <= self.kv_committed_len {
            return Ok(false);
        }
        let old_committed = self.kv_committed_len;
        let new_committed = nxrt_kv::kv_capacity_bucket(required, self.capacity.max_len);

        // Defense in depth: snapshot the dependency signature before mutating any
        // mapping so we can prove nothing the captured graph baked in moved.
        let before = self.binding_growth_signature();

        let mapped_growth_bytes = self.seq_major_commit_mapped_bytes(new_committed)?;
        let mut grant = session
            .prepare_mapped_growth(mapped_growth_bytes, nxrt_memory_api::MemoryRole::KvCache)
            .context("prepare transactional seq-major native CUDA KV commit")?;
        tracing::info!(
            mapped_growth_bytes,
            grant_prepared = grant.is_some(),
            "prepared seq-major native CUDA KV commit transaction"
        );
        let actual_mapped_bytes = self
            .commit_seq_major_kv(new_committed, grant.as_mut())
            .map_err(|error| {
                let memory = cuda_device_memory_snapshot(session.device_id().index as i32)
                    .map_err(|error| error.to_string());
                self.growth_failed_error(old_committed, new_committed, error, memory)
            })?;
        if let Some(grant) = grant {
            grant
                .commit_bytes(actual_mapped_bytes)
                .context("commit seq-major native CUDA KV mapped-growth attribution")?;
        }
        with_native_cuda_growth(session.device_id().index as i32, || {
            self.zero_seq_major_committed_tail(old_committed, new_committed)
        })?;

        // The reported physical shape and device pointers are unchanged by an
        // on-demand commit; verify that before we keep the graph. If anything did
        // move, default to invalidating — a wrong keep would corrupt output.
        let after = self.binding_growth_signature();
        if before == after {
            self.record_growth_decision(
                true,
                "seq-major fixed full-context stride: device pointers and physical shapes unchanged, \
                 batch-0 addressing capacity-independent, mask fully committed",
            );
        } else {
            self.invalidate_graph(session)?;
            self.record_growth_decision(
                false,
                "seq-major commit unexpectedly changed a binding device pointer or physical shape",
            );
        }

        self.kv_committed_len = new_committed;
        self.kv_growth_events += 1;
        // Seq-major growth moves no KV bytes — the valid prefix keeps its offsets.
        tracing::info!(
            old_committed_len = old_committed,
            new_committed_len = new_committed,
            hard_max_len = self.capacity.max_len,
            "committed seq-major native CUDA KV stripe on demand (fixed stride)"
        );
        Ok(true)
    }

    pub(crate) fn ensure_capacity(
        &mut self,
        session: &mut InferenceSession,
        required: usize,
    ) -> anyhow::Result<bool> {
        if self.seq_major_fixed_stride() {
            return self.ensure_capacity_seq_major_fixed(session, required);
        }
        if self.kv_commits_on_demand {
            if required > self.capacity.max_len {
                bail!("{}", self.capacity_exceeded_error(required));
            }
            if required <= self.max_len {
                return Ok(false);
            }
            let old_capacity = self.max_len;
            let new_capacity = nxrt_kv::kv_capacity_bucket(required, self.capacity.max_len);
            let valid_len = self.logical_len;
            let mapped_growth_bytes = self.vmm_growth_mapped_bytes(new_capacity)?;
            let mut grant = session
                .prepare_mapped_growth(mapped_growth_bytes, nxrt_memory_api::MemoryRole::KvCache)
                .context("prepare transactional native CUDA KV growth")?;
            tracing::info!(
                mapped_growth_bytes,
                grant_prepared = grant.is_some(),
                "prepared native CUDA KV mapped-growth transaction"
            );
            let actual_mapped_bytes = self
                .commit_vmm_growth(new_capacity, grant.as_mut())
                .map_err(|error| {
                    let memory = cuda_device_memory_snapshot(session.device_id().index as i32)
                        .map_err(|error| error.to_string());
                    self.growth_failed_error(old_capacity, new_capacity, error, memory)
                })?;
            if let Some(grant) = grant {
                grant
                    .commit_bytes(actual_mapped_bytes)
                    .context("commit native CUDA KV mapped-growth attribution")?;
            }
            with_native_cuda_growth(session.device_id().index as i32, || {
                self.apply_vmm_growth(new_capacity, valid_len)
            })?;
            self.invalidate_graph(session)?;
            self.max_len = new_capacity;
            self.kv_growth_events += 1;
            // Seq-major grows in place on a fixed per-token stride, so the valid
            // prefix keeps its byte offsets and no KV data is copied; head-major
            // re-strides every head stripe, moving `valid_len × bytes_per_token`.
            let moved_bytes_per_token = if self.kv_layout.is_seq_major() {
                0
            } else {
                self.capacity.bytes_per_token as u64
            };
            self.kv_growth_d2d_copy_bytes = self
                .kv_growth_d2d_copy_bytes
                .saturating_add((valid_len as u64).saturating_mul(moved_bytes_per_token));
            tracing::info!(
                old_len = old_capacity,
                new_len = new_capacity,
                valid_len,
                hard_max_len = self.capacity.max_len,
                "grew VMM-backed native CUDA KV capacity bucket in place"
            );
            return Ok(true);
        }
        let mut backend = NativeCudaCapacityBackend {
            state: self,
            session,
        };
        match nxrt_kv::ensure_kv_capacity(&mut backend, required)? {
            nxrt_kv::KvCapacityGrowth::Unchanged => Ok(false),
            nxrt_kv::KvCapacityGrowth::Grew {
                old_capacity,
                new_capacity,
                valid_len,
            } => {
                backend.state.kv_growth_events += 1;
                backend.state.kv_growth_d2d_copy_bytes =
                    backend.state.kv_growth_d2d_copy_bytes.saturating_add(
                        (valid_len as u64)
                            .saturating_mul(backend.state.capacity.bytes_per_token as u64),
                    );
                tracing::info!(
                    old_len = old_capacity,
                    new_len = new_capacity,
                    valid_len,
                    hard_max_len = backend.state.capacity.max_len,
                    "grew native CUDA KV capacity bucket"
                );
                Ok(true)
            }
        }
    }

    /// Commit every byte the next VMM-backed bucket can touch before mutating
    /// any live KV.
    ///
    /// This keeps growth transactional with respect to model state: a tight
    /// card may refuse the new granule, but then all layer bindings still expose
    /// the old shapes and hold the old layout. Extra committed granules are
    /// only installed after their lease succeeds, so the governor remains the
    /// single source of memory truth.
    pub(super) fn commit_vmm_growth(
        &mut self,
        new_capacity: usize,
        grant: Option<&mut nxrt_memory_governor::MappedGrowthGrant>,
    ) -> anyhow::Result<u64> {
        let requested = self.vmm_growth_requests(new_capacity)?;
        let ranges = requested
            .iter()
            .map(|&(index, offset, bytes)| (&self.bindings[index], offset, bytes))
            .collect::<Vec<_>>();
        let anchor = self
            .bindings
            .first()
            .context("CUDA decode state has no bindings for VMM growth commit")?;
        match grant {
            Some(grant) => anchor.commit_binding_ranges_with_mapped_growth(&ranges, grant),
            None => {
                anchor.commit_binding_ranges(&ranges)?;
                Ok(0)
            }
        }
        .context("commit native CUDA KV binding ranges atomically")
    }

    pub(super) fn vmm_growth_mapped_bytes(&self, new_capacity: usize) -> anyhow::Result<u64> {
        let requested = self.vmm_growth_requests(new_capacity)?;
        let ranges = requested
            .iter()
            .map(|&(index, offset, bytes)| (&self.bindings[index], offset, bytes))
            .collect::<Vec<_>>();
        self.bindings
            .first()
            .context("CUDA decode state has no bindings for VMM growth sizing")?
            .mapped_bytes_for_binding_ranges(&ranges)
            .context("size native CUDA KV mapped-growth transaction")
    }

    /// Growth commit requests for the **head-major** (and non-fixed-stride)
    /// VMM path: a single flat range `0..(new_capacity × kv_heads × head_dim ×
    /// elem)` per KV binding, plus the mask island.
    ///
    /// This is deliberately left as the flat **bucket** range rather than routed
    /// through [`kv_commit::live_prefix_ranges`], and it is byte-identical to the
    /// dense head-major geometry here: head-major grows a *packed* bucket whose
    /// per-head stride is `new_capacity` (the bucket, not a fixed full context),
    /// so each head's stripe is contiguous with the next and the `kv_heads`
    /// live-prefix fragments `live_prefix_ranges` would return tile the same
    /// `[0, bucket_bytes)` run — they touch exactly the same physical granules.
    /// The `kv_heads×` scatter that separates head-major from seq-major only
    /// appears on a *fixed full-context* stride (where a head stripe is
    /// `max_len × head_dim × elem` apart, crossing a granule once
    /// `capacity × head_dim × elem ≥ granule`, i.e. ≈8192 tokens at head_dim
    /// 128/fp16, #776); the growing bucket keeps head-major dense, so its dense
    /// ranges equal its bucket ranges and it stays byte-identical (see
    /// `docs/memory/MEMORY_ARCHITECTURE.md`, "KV layout and residency"). Seq-major
    /// instead reports a fixed full-context stride and commits its dense prefix
    /// through [`Self::seq_major_kv_commit_requests`].
    ///
    /// **Batch generality (stage 2b-impl-2, #750).** The per-binding KV range is
    /// `checked_shape_bytes` of the physical shape whose axis 0 is `batch`, so
    /// the flat range already spans `batch × kv_heads × new_capacity × head_dim`
    /// bytes: a head-major packed bucket is dense from offset 0 across all `batch`
    /// sequences, so one flat `0..bucket_bytes` run is correct at any batch (this
    /// path only ever runs head-major — seq-major takes the fixed-stride commit).
    /// The mask island spans `batch` rows. At `batch == 1` this is byte-identical.
    pub(super) fn vmm_growth_requests(
        &self,
        new_capacity: usize,
    ) -> anyhow::Result<Vec<(usize, usize, usize)>> {
        let mut requested = Vec::<(usize, usize, usize)>::new();
        for index in self.kv_binding_range.clone() {
            let binding = &self.bindings[index];
            let mut new_shape = binding.physical_shape().to_vec();
            if new_shape.len() != 4 {
                bail!(
                    "VMM-backed CUDA KV binding '{}' must be rank 4, got {:?}",
                    binding.input_name(),
                    new_shape
                );
            }
            new_shape[2] = new_capacity;
            let bytes = checked_shape_bytes(&new_shape, binding.dtype).with_context(|| {
                format!(
                    "VMM-backed CUDA KV '{}' growth size overflows for shape {:?}",
                    binding.input_name(),
                    new_shape
                )
            })?;
            requested.push((index, 0, bytes));
        }
        if let Some(mask_index) = self.mask_binding {
            let mask_bytes = new_capacity
                .checked_mul(std::mem::size_of::<i64>())
                .and_then(|row_bytes| row_bytes.checked_mul(self.batch))
                .with_context(|| {
                    format!("VMM-backed CUDA mask growth overflows for capacity {new_capacity}")
                })?;
            requested.push((mask_index, 0, mask_bytes));
        }
        Ok(requested)
    }

    /// Grow VMM-backed KV in place, keeping the reserved address range stable.
    ///
    /// The allocation is sized for full context at construction, but kernels see
    /// only the current bucket as the physical shape. On growth we commit the
    /// larger bucket, move each head's valid prefix from the old stride to the
    /// new stride, and zero the newly visible suffix. This prevents the failure
    /// where a "reserved" KV cache secretly commits the full context at load,
    /// while preserving the fixed-stride padded shape CUDA graph capture expects
    /// inside one bucket.
    pub(super) fn apply_vmm_growth(
        &mut self,
        new_capacity: usize,
        valid_len: usize,
    ) -> anyhow::Result<()> {
        // All fallible commits have already succeeded, so the expected
        // tight-card failure path is transactional. A later CUDA copy/memset
        // failure can still leave mixed old/new strides; #699 tracks adding a
        // poison/reset path rather than hiding that rarer device failure here.
        let layout = self.kv_layout;
        for binding in &mut self.bindings[self.kv_binding_range.clone()] {
            let old_shape = binding.physical_shape().to_vec();
            if old_shape.len() != 4 {
                bail!(
                    "VMM-backed CUDA KV binding '{}' must be rank 4, got {:?}",
                    binding.input_name(),
                    old_shape
                );
            }
            let mut new_shape = old_shape.clone();
            new_shape[2] = new_capacity;
            let elem = binding.dtype.checked_storage_bytes(1).with_context(|| {
                format!(
                    "VMM-backed CUDA KV '{}' has unsized dtype {:?}",
                    binding.input_name(),
                    binding.dtype
                )
            })?;
            let ptr = binding.device_ptr() as usize;
            // Move/zero over the *physical* byte layout. Head-major re-strides
            // each head stripe on axis 2 (unchanged); seq-major grows on axis 1
            // with a capacity-independent per-token stride, so the in-place copy
            // is a no-op and only the newly grown tail is zeroed — no KV moves.
            let (old_bytes, grow_axis) = kv_growth_byte_layout(&old_shape, layout)?;
            let (new_bytes, _) = kv_growth_byte_layout(&new_shape, layout)?;
            copy_kv_prefix_device_to_device_in_place(
                ptr, &old_bytes, &new_bytes, grow_axis, valid_len, elem,
            )?;
            zero_kv_suffix_device(ptr, &new_bytes, grow_axis, valid_len, elem)?;
            let mut logical_shape = new_shape.clone();
            logical_shape[2] = valid_len;
            binding.set_physical_and_logical_shapes(new_shape, logical_shape)?;
        }
        self.grow_vmm_mask_in_place(new_capacity, valid_len)?;
        Ok(())
    }

    pub(super) fn initial_vmm_kv_committed_range(
        physical_shape: &[usize],
        dtype: DataType,
    ) -> anyhow::Result<std::ops::Range<usize>> {
        let bytes = checked_shape_bytes(physical_shape, dtype)
            .context("initial VMM-backed CUDA KV bucket size overflow")?;
        Ok(0..bytes)
    }

    /// Resolve the `usize::MAX` "unbounded" capacity sentinel to a concrete
    /// upper bound for the **VMM** path's up-front virtual reservation.
    ///
    /// The non-VMM path grows KV buckets until the device OOMs, so it never
    /// needs a concrete `max_len` and `resolve_cuda_kv_capacity` deliberately
    /// leaves it at `usize::MAX` for a model with no `max_sequence_length`
    /// metadata (the sentinel from #367). The VMM path, in contrast, reserves
    /// the full context's *address range* up front, which structurally requires
    /// a real bound — `usize::MAX` cannot be reserved and today overflows the
    /// reservation arithmetic (issue #1266).
    ///
    /// The largest sequence length the device could *ever* hold is
    /// `device_free / bytes_per_token`, so reserve exactly that. On the VMM
    /// path the reservation is **virtual-only** — physical pages are committed
    /// on demand out of the provider's VMM arena. That arena requests
    /// `max(16 * total_vram, 1 TiB)` and halves failed reservations down to a
    /// 64 GiB minimum; it is not a fixed 64 GiB allocation. An over-large but
    /// finite KV bound therefore consumes address space, not VRAM, and a decode
    /// that outgrows physical memory still fails at the physical ceiling the
    /// sentinel implied. This resolves the bound *only here, only for the VMM
    /// reservation*; `capacity.max_len` and the non-VMM path that relies on the
    /// sentinel are left untouched.
    ///
    /// Requires a device free-memory reading. Without one the VMM path has no
    /// bound to reserve, so this errors with actionable guidance rather than
    /// overflowing or silently guessing a bound.
    pub(super) fn vmm_unbounded_reservation_len(
        capacity: &CudaKvCapacity,
    ) -> anyhow::Result<usize> {
        // For a metadata-less model on the VMM path we reserve up-front virtual
        // address space for `free_bytes / bytes_per_token` tokens. Adding the
        // per-token mask (8 B/token on top of bytes_per_token) makes the carved
        // span ~1.2x device_free. Decoder weights, KV, and scratch share the
        // provider arena, whose accepted reservation comes from the descending
        // 16x-VRAM/1-TiB policy. Only mapped granules consume physical memory.
        // We deliberately do not clamp to a guessed fixed arena size here: if a
        // platform accepts only a smaller rung and the carve does not fit, the
        // VMM allocator reports the actual virtual-space exhaustion.
        let device_memory = capacity.device_memory.as_ref().with_context(|| {
            format!(
                "cannot size the VMM-backed CUDA KV reservation for a model with no \
                 max_sequence_length metadata ({}): the device free-memory query is \
                 unavailable, so there is no bound to reserve up front. Set \
                 ONNX_GENAI_CUDA_KV_MAX_LEN or load_with_cuda_kv_max_len to a concrete \
                 length. VMM is the CUDA provider's sole built-in allocator, so there is \
                 no allocator-selection flag to disable.",
                capacity.source
            )
        })?;
        // `bytes_per_token` is validated > 0 in `resolve_cuda_kv_capacity`.
        let bound = device_memory.free_bytes / capacity.bytes_per_token.max(1);
        if bound == 0 {
            bail!(
                "device has too little free memory ({} bytes) to reserve a VMM-backed \
                 CUDA KV cache at {} bytes/token",
                device_memory.free_bytes,
                capacity.bytes_per_token
            );
        }
        Ok(bound)
    }

    pub(super) fn full_vmm_kv_allocation_bytes(
        physical_shape: &[usize],
        dtype: DataType,
        max_len: usize,
    ) -> anyhow::Result<usize> {
        let mut full_shape = physical_shape.to_vec();
        full_shape[2] = max_len;
        checked_shape_bytes(&full_shape, dtype)
            .context("full VMM-backed CUDA KV reservation size overflow")
    }

    pub(super) fn grow_vmm_mask_in_place(
        &mut self,
        new_capacity: usize,
        valid_len: usize,
    ) -> anyhow::Result<()> {
        let Some(mask_index) = self.mask_binding else {
            return Ok(());
        };
        let old_shape = self.bindings[mask_index].physical_shape().to_vec();
        if old_shape != [self.batch, self.max_len] {
            bail!(
                "VMM-backed CUDA mask binding must be [{}, {}] before growth, got {:?}",
                self.batch,
                self.max_len,
                old_shape
            );
        }
        let new_shape = vec![self.batch, new_capacity];
        let ptr = self.bindings[mask_index].device_ptr() as usize;
        let elem = std::mem::size_of::<i64>();
        // The mask carries one row per sequence. Growing its capacity changes
        // every batch>0 row stride just like head-major KV, so preserve the
        // valid prefix before clearing only the newly exposed suffix. Clearing
        // the whole allocation here used to erase all prior `1` entries; GQA
        // then derived a zero past length at the first bucket boundary.
        copy_kv_prefix_device_to_device_in_place(ptr, &old_shape, &new_shape, 1, valid_len, elem)?;
        zero_kv_suffix_device(ptr, &new_shape, 1, valid_len, elem)?;
        self.bindings[mask_index]
            .set_physical_and_logical_shapes(new_shape, vec![self.batch, valid_len])?;
        Ok(())
    }
}

pub(super) struct NativeCudaGrownBuffers {
    pub(super) replacements: Vec<(usize, DeviceIoBinding)>,
}

pub(super) struct NativeCudaCapacityBackend<'a> {
    pub(super) state: &'a mut DecodeCudaState,
    pub(super) session: &'a mut InferenceSession,
}

impl nxrt_kv::KvCapacityGrowthBackend for NativeCudaCapacityBackend<'_> {
    type Error = anyhow::Error;
    type GrownBuffers = NativeCudaGrownBuffers;
    type GrownMask = DeviceIoBinding;

    fn current_capacity(&self) -> usize {
        self.state.max_len
    }

    fn hard_max_capacity(&self) -> usize {
        self.state.capacity.max_len
    }

    fn valid_len(&self) -> usize {
        self.state.logical_len
    }

    fn capacity_exceeded(&self, required: usize) -> Self::Error {
        anyhow::anyhow!(self.state.capacity_exceeded_error(required))
    }

    fn build_grown_buffers(
        &mut self,
        new_capacity: usize,
        valid_len: usize,
    ) -> anyhow::Result<Self::GrownBuffers> {
        let old_capacity = self.state.max_len;
        let layout = self.state.kv_layout;
        (|| {
            let mut replacements = Vec::with_capacity(self.state.kv_binding_range.len());
            for index in self.state.kv_binding_range.clone() {
                let old = &self.state.bindings[index];
                let mut physical_shape = old.physical_shape().to_vec();
                physical_shape[2] = new_capacity;
                let mut logical_shape = physical_shape.clone();
                logical_shape[2] = valid_len;
                let new_binding = self.session.allocate_device_binding(
                    old.input_name().to_owned(),
                    old.output_name().map(str::to_owned),
                    old.dtype,
                    physical_shape.clone(),
                    logical_shape,
                )?;
                replacements.push((index, new_binding));
            }
            with_native_cuda_growth(self.session.device_id().index as i32, || {
                for (index, new_binding) in &replacements {
                    let old = &self.state.bindings[*index];
                    let shape = new_binding.physical_shape();
                    let total_bytes = checked_shape_bytes(shape, old.dtype).with_context(|| {
                        format!(
                            "CUDA KV grow allocation size overflow for '{}' shape {shape:?}",
                            old.input_name()
                        )
                    })?;
                    let elem = old.dtype.checked_storage_bytes(1).with_context(|| {
                        format!(
                            "CUDA KV grow copy element size overflow for '{}'",
                            old.input_name()
                        )
                    })?;
                    let (old_bytes, grow_axis) =
                        kv_growth_byte_layout(old.physical_shape(), layout)?;
                    let (new_bytes, _) = kv_growth_byte_layout(shape, layout)?;
                    let dst = new_binding.device_ptr() as usize;
                    let src = old.device_ptr() as usize;
                    native_cuda_memset_zero(dst, total_bytes)?;
                    copy_kv_prefix_device_to_device(
                        dst, src, &old_bytes, &new_bytes, grow_axis, valid_len, elem,
                    )?;
                }
                Ok(())
            })?;
            Ok(NativeCudaGrownBuffers { replacements })
        })()
        .map_err(|error| {
            let memory = cuda_device_memory_snapshot(self.session.device_id().index as i32)
                .map_err(|error| error.to_string());
            self.state
                .growth_failed_error(old_capacity, new_capacity, error, memory)
        })
    }

    fn build_grown_mask(
        &mut self,
        new_capacity: usize,
        valid_len: usize,
    ) -> anyhow::Result<Option<Self::GrownMask>> {
        let Some(mask_index) = self.state.mask_binding else {
            return Ok(None);
        };
        let old_capacity = self.state.max_len;
        (|| {
            let mut new_mask = self.session.allocate_device_binding(
                self.state.bindings[mask_index].input_name().to_owned(),
                self.state.bindings[mask_index]
                    .output_name()
                    .map(str::to_owned),
                DataType::Int64,
                vec![self.state.batch, new_capacity],
                vec![self.state.batch, valid_len],
            )?;
            let bytes = self
                .state
                .batch
                .checked_mul(new_capacity)
                .and_then(|elements| elements.checked_mul(std::mem::size_of::<i64>()))
                .with_context(|| {
                    format!("legacy realloc CUDA mask growth overflows for capacity {new_capacity}")
                })?;
            with_native_cuda_growth(self.session.device_id().index as i32, || {
                native_cuda_memset_zero(new_mask.device_ptr() as usize, bytes)
            })?;
            new_mask.set_logical_shape(vec![self.state.batch, valid_len])?;
            Ok(Some(new_mask))
        })()
        .map_err(|error| {
            let memory = cuda_device_memory_snapshot(self.session.device_id().index as i32)
                .map_err(|error| error.to_string());
            self.state
                .growth_failed_error(old_capacity, new_capacity, error, memory)
        })
    }

    fn invalidate_capture(&mut self) -> anyhow::Result<()> {
        native_cuda_device_barrier(self.session)?;
        self.state.invalidate_graph(self.session)
    }

    fn commit_grown_capacity(
        &mut self,
        new_capacity: usize,
        grown_buffers: Self::GrownBuffers,
        grown_mask: Option<Self::GrownMask>,
    ) -> anyhow::Result<()> {
        if let (Some(mask_index), Some(mask)) = (self.state.mask_binding, grown_mask) {
            self.state.bindings[mask_index] = mask;
        }
        for (index, binding) in grown_buffers.replacements {
            self.state.bindings[index] = binding;
        }
        self.state.max_len = new_capacity;
        Ok(())
    }
}

/// Read the last row of a declared hidden-state auxiliary output from its
/// persistent CUDA device binding (the captured single-token decode step leaves
/// this output device-resident). Used to seed the MTP proposer with the target's
/// hidden state after a captured decode step; the eager multi-row path reads the
/// same value from the host-materialized output instead. Locating the binding by
/// its declared output name keeps this free of hardcoded layer/dim assumptions.
pub(super) fn read_aux_hidden_last_row(
    state: &mut DecodeCudaState,
    hidden_output: &str,
) -> anyhow::Result<Vec<f32>> {
    let index = state
        .auxiliary_binding_range
        .clone()
        .find(|&index| state.bindings[index].output_name() == Some(hidden_output))
        .with_context(|| {
            format!(
                "declared hidden output '{hidden_output}' has no persistent CUDA auxiliary binding; the MTP hidden seed must be a bound graph output"
            )
        })?;
    let binding = &mut state.bindings[index];
    let dtype = binding.dtype;
    let shape = binding.physical_shape().to_vec();
    let bytes = binding.read_bytes()?;
    let tensor = Tensor::from_raw(dtype, shape, &bytes)?;
    extract_last_row(&tensor)
        .with_context(|| format!("read native decoder hidden output '{hidden_output}'"))
}

#[cfg(feature = "native-cuda")]
pub(super) fn native_cuda_device_barrier(session: &InferenceSession) -> anyhow::Result<()> {
    let _guard = nxrt_cuda_memory::cudart::DeviceGuard::set(session.device_id().index as i32)?;
    nxrt_cuda_memory::cudart::device_synchronize()?;
    Ok(())
}

#[cfg(not(feature = "native-cuda"))]
pub(super) fn native_cuda_device_barrier(_session: &InferenceSession) -> anyhow::Result<()> {
    bail!("native CUDA KV growth requires the nxrt-engine `cuda` feature")
}

fn with_native_cuda_growth<T>(
    device_id: i32,
    write: impl FnOnce() -> anyhow::Result<T>,
) -> anyhow::Result<T> {
    #[cfg(feature = "native-cuda")]
    {
        let _guard = nxrt_cuda_memory::cudart::DeviceGuard::set(device_id)?;
        nxrt_cuda_memory::cudart::device_synchronize()?;
        let result = write();
        let completion = nxrt_cuda_memory::cudart::device_synchronize();
        match (result, completion) {
            (Ok(value), Ok(())) => Ok(value),
            (Ok(_), Err(error)) => Err(error.into()),
            (Err(error), Ok(())) => Err(error),
            (Err(error), Err(fence_error)) => Err(error.context(format!(
                "pinning CUDA KV growth to device {device_id} did not complete: {fence_error}"
            ))),
        }
    }
    #[cfg(not(feature = "native-cuda"))]
    {
        let _ = (device_id, write);
        bail!("native CUDA KV growth requires the nxrt-engine `native-cuda` feature")
    }
}

#[cfg(feature = "native-cuda")]
pub(super) fn native_cuda_memset_zero(dst: usize, bytes: usize) -> anyhow::Result<()> {
    // SAFETY: native decode passes byte ranges within its retained CUDA
    // bindings, on the selected device and before replay or state publication.
    unsafe { nxrt_cuda_memory::cudart::memset_zero(dst, bytes)? };
    Ok(())
}

#[cfg(not(feature = "native-cuda"))]
pub(super) fn native_cuda_memset_zero(_dst: usize, _bytes: usize) -> anyhow::Result<()> {
    bail!("native CUDA KV growth requires the nxrt-engine `cuda` feature")
}

/// Map a BNSH-declared KV binding shape `[batch, kv_heads, capacity, head_dim]`
/// to the physical byte-layout shape and grow-axis index the resolved
/// [`KvCommitLayout`] actually stores it in.
///
/// The binding *metadata* shape reported to the CUDA EP is always BNSH — the
/// GQA node validates `past_key`/`past_value` as `[batch, kv_heads, seq,
/// head_dim]` and reads `present_capacity` from axis 2 *regardless of the
/// `kv_layout` attribute* (only the kernel's stride arithmetic changes). So this
/// permutation never leaves the growth machinery; it drives the copy/zero
/// geometry over raw device bytes so that growth is faithful to how the bytes
/// are really laid out:
///
/// * **Head-major BNSH**: the byte layout equals the declared shape and the grow
///   axis is 2. Each head owns its own `capacity × head_dim` stripe, so growth
///   re-strides every head — byte-identical to the historical behavior.
/// * **Seq-major BSNH**: the bytes are `[batch, capacity, kv_heads, head_dim]`
///   and the grow axis is 1. A token's whole KV (all heads) is contiguous with a
///   fixed `kv_heads × head_dim` stride that is **independent of capacity**, so
///   the live prefix keeps its byte offsets across growth and no KV data moves.
///   This is the fixed-stride property #797 measured at the driver level, here
///   realized on the engine growth path.
///
/// **Batch-N refusal (stage 2b-impl-2, #750).** This helper feeds the two
/// *growing-bucket* copy paths ([`DecodeCudaState::apply_vmm_growth`] and the
/// legacy realloc `build_grown_buffers`), whose per-block stride *is* the
/// mutable bucket capacity. Head-major keeps the batch axis outermost, so each
/// `(batch, head)` block re-strides independently and batch-N growth is exact.
/// Seq-major is different: with `batch > 1` the per-sequence stride is the
/// growing bucket capacity, so growing the bucket relocates every sequence
/// `b > 0`'s KV bytes. That relocation would defeat the whole point of the
/// seq-major fixed-stride design (the "no KV moves / keep the captured graph"
/// contract) and the `moved_bytes_per_token == 0` growth accounting. Rather than
/// silently compute a wrong (capacity-dependent) stride, this refuses seq-major
/// growing-bucket growth at `batch > 1` with a named error. The relocation-free
/// batch-N seq-major path is the *fixed full-context stride* commit
/// ([`DecodeCudaState::seq_major_kv_commit_requests`]), which never calls this
/// helper. Turning batch-N on end-to-end is 2b-impl-4.
pub(crate) fn kv_growth_byte_layout(
    bnsh_shape: &[usize],
    layout: KvCommitLayout,
) -> anyhow::Result<(Vec<usize>, usize)> {
    if bnsh_shape.len() != 4 {
        bail!("CUDA KV binding must be rank-4 BNSH, got shape {bnsh_shape:?}");
    }
    Ok(match layout {
        KvCommitLayout::HeadMajor => (bnsh_shape.to_vec(), 2),
        KvCommitLayout::SeqMajor => {
            let (batch, kv_heads, capacity, head_dim) =
                (bnsh_shape[0], bnsh_shape[1], bnsh_shape[2], bnsh_shape[3]);
            if batch > 1 {
                bail!(
                    "native CUDA seq-major (BSNH) KV *growing-bucket* growth cannot be made \
                     batch-general for batch {batch} > 1 without relocating KV: a sequence's \
                     per-sequence stride is the mutable bucket capacity ({capacity}), so growing \
                     the bucket moves every sequence b>0's already-written KV bytes. Head-major \
                     (BNSH) does not have this problem because its batch axis is outermost and \
                     re-strides per (batch, head) block without moving batch 0. The relocation-free \
                     batch-N seq-major path is the fixed full-context stride commit-on-demand path, \
                     not this growing bucket. Refusing rather than computing a capacity-dependent \
                     stride (stage 2b-impl-2, #750; batch-N is turned on in 2b-impl-4)."
                );
            }
            (vec![batch, capacity, kv_heads, head_dim], 1)
        }
    })
}

#[cfg(feature = "native-cuda")]
pub(super) fn copy_kv_prefix_device_to_device(
    dst: usize,
    src: usize,
    old_shape: &[usize],
    new_shape: &[usize],
    seq_axis: usize,
    valid_len: usize,
    elem_size: usize,
) -> anyhow::Result<()> {
    if valid_len == 0 {
        return Ok(());
    }
    if old_shape.len() != new_shape.len() || seq_axis >= old_shape.len() {
        bail!("invalid CUDA KV grow copy shapes {old_shape:?} -> {new_shape:?} on axis {seq_axis}");
    }
    let old_cap = old_shape[seq_axis];
    let new_cap = new_shape[seq_axis];
    if valid_len > old_cap || valid_len > new_cap {
        bail!(
            "invalid CUDA KV grow copy valid prefix {valid_len} for shapes {old_shape:?} -> {new_shape:?}"
        );
    }
    let blocks = old_shape[..seq_axis]
        .iter()
        .try_fold(1usize, |product, &dim| product.checked_mul(dim))
        .context("CUDA KV grow copy block count overflow")?;
    let inner = old_shape[seq_axis + 1..]
        .iter()
        .try_fold(1usize, |product, &dim| product.checked_mul(dim))
        .context("CUDA KV grow copy inner size overflow")?;
    let segment_bytes = valid_len
        .checked_mul(inner)
        .and_then(|elements| elements.checked_mul(elem_size))
        .context("CUDA KV grow copy segment size overflow")?;
    let old_stride = old_cap
        .checked_mul(inner)
        .and_then(|elements| elements.checked_mul(elem_size))
        .context("CUDA KV grow copy old stride overflow")?;
    let new_stride = new_cap
        .checked_mul(inner)
        .and_then(|elements| elements.checked_mul(elem_size))
        .context("CUDA KV grow copy new stride overflow")?;
    for block in 0..blocks {
        let src_offset = block
            .checked_mul(old_stride)
            .context("CUDA KV grow copy source offset overflow")?;
        let dst_offset = block
            .checked_mul(new_stride)
            .context("CUDA KV grow copy destination offset overflow")?;
        // SAFETY: growth retains separate allocations for both checked
        // strides and brackets relocation with the device barriers.
        unsafe {
            nxrt_cuda_memory::cudart::memcpy_device_to_device(
                dst + dst_offset,
                src + src_offset,
                segment_bytes,
            )?;
        }
    }
    Ok(())
}

#[cfg(feature = "native-cuda")]
pub(super) fn copy_kv_prefix_device_to_device_in_place(
    ptr: usize,
    old_shape: &[usize],
    new_shape: &[usize],
    seq_axis: usize,
    valid_len: usize,
    elem_size: usize,
) -> anyhow::Result<()> {
    if valid_len == 0 {
        return Ok(());
    }
    if old_shape.len() != new_shape.len() || seq_axis >= old_shape.len() {
        bail!(
            "invalid CUDA KV in-place grow copy shapes {old_shape:?} -> {new_shape:?} on axis {seq_axis}"
        );
    }
    let old_cap = old_shape[seq_axis];
    let new_cap = new_shape[seq_axis];
    let blocks = old_shape[..seq_axis]
        .iter()
        .try_fold(1usize, |product, &dim| product.checked_mul(dim))
        .context("CUDA KV in-place grow copy block count overflow")?;
    let inner = old_shape[seq_axis + 1..]
        .iter()
        .try_fold(1usize, |product, &dim| product.checked_mul(dim))
        .context("CUDA KV in-place grow copy inner size overflow")?;
    let segment_bytes = valid_len
        .checked_mul(inner)
        .and_then(|elements| elements.checked_mul(elem_size))
        .context("CUDA KV in-place grow copy segment size overflow")?;
    let old_stride = old_cap
        .checked_mul(inner)
        .and_then(|elements| elements.checked_mul(elem_size))
        .context("CUDA KV in-place grow copy old stride overflow")?;
    let new_stride = new_cap
        .checked_mul(inner)
        .and_then(|elements| elements.checked_mul(elem_size))
        .context("CUDA KV in-place grow copy new stride overflow")?;
    for block in (0..blocks).rev() {
        let src_offset = block
            .checked_mul(old_stride)
            .context("CUDA KV in-place grow copy source offset overflow")?;
        let dst_offset = block
            .checked_mul(new_stride)
            .context("CUDA KV in-place grow copy destination offset overflow")?;
        match in_place_copy_route(src_offset, dst_offset, segment_bytes) {
            InPlaceCopyRoute::Noop => {}
            InPlaceCopyRoute::Scratch => {
                let src_start = ptr + src_offset;
                let mut scratch = vec![0u8; segment_bytes];
                // SAFETY: both ranges belong to the live binding. The scratch
                // copy isolates overlapping regions within that allocation.
                unsafe {
                    nxrt_cuda_memory::cudart::memcpy_device_to_host(&mut scratch, src_start)?;
                    nxrt_cuda_memory::cudart::memcpy_host_to_device(ptr + dst_offset, &scratch)?;
                }
            }
            InPlaceCopyRoute::DeviceToDevice => {
                // SAFETY: the route classifier proved these two ranges in the
                // retained binding do not overlap.
                unsafe {
                    nxrt_cuda_memory::cudart::memcpy_device_to_device(
                        ptr + dst_offset,
                        ptr + src_offset,
                        segment_bytes,
                    )?;
                }
            }
        }
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[cfg(feature = "native-cuda")]
pub(crate) enum InPlaceCopyRoute {
    Noop,
    DeviceToDevice,
    Scratch,
}

#[cfg(feature = "native-cuda")]
pub(crate) fn in_place_copy_route(
    src_offset: usize,
    dst_offset: usize,
    segment_bytes: usize,
) -> InPlaceCopyRoute {
    if src_offset == dst_offset || segment_bytes == 0 {
        return InPlaceCopyRoute::Noop;
    }
    let src_end = src_offset + segment_bytes;
    let dst_end = dst_offset + segment_bytes;
    if dst_offset < src_end && src_offset < dst_end {
        InPlaceCopyRoute::Scratch
    } else {
        InPlaceCopyRoute::DeviceToDevice
    }
}

#[cfg(not(feature = "native-cuda"))]
pub(super) fn copy_kv_prefix_device_to_device_in_place(
    _ptr: usize,
    _old_shape: &[usize],
    _new_shape: &[usize],
    _seq_axis: usize,
    _valid_len: usize,
    _elem_size: usize,
) -> anyhow::Result<()> {
    bail!("native CUDA KV growth requires the nxrt-engine `cuda` feature")
}

#[cfg(feature = "native-cuda")]
pub(super) fn zero_kv_suffix_device(
    ptr: usize,
    shape: &[usize],
    seq_axis: usize,
    valid_len: usize,
    elem_size: usize,
) -> anyhow::Result<()> {
    if shape.is_empty() || seq_axis >= shape.len() || valid_len >= shape[seq_axis] {
        return Ok(());
    }
    let cap = shape[seq_axis];
    let blocks = shape[..seq_axis]
        .iter()
        .try_fold(1usize, |product, &dim| product.checked_mul(dim))
        .context("CUDA KV suffix zero block count overflow")?;
    let inner = shape[seq_axis + 1..]
        .iter()
        .try_fold(1usize, |product, &dim| product.checked_mul(dim))
        .context("CUDA KV suffix zero inner size overflow")?;
    let stride = cap
        .checked_mul(inner)
        .and_then(|elements| elements.checked_mul(elem_size))
        .context("CUDA KV suffix zero stride overflow")?;
    let suffix_offset = valid_len
        .checked_mul(inner)
        .and_then(|elements| elements.checked_mul(elem_size))
        .context("CUDA KV suffix zero offset overflow")?;
    let suffix_bytes = (cap - valid_len)
        .checked_mul(inner)
        .and_then(|elements| elements.checked_mul(elem_size))
        .context("CUDA KV suffix zero byte count overflow")?;
    for block in 0..blocks {
        native_cuda_memset_zero(ptr + block * stride + suffix_offset, suffix_bytes)?;
    }
    Ok(())
}

#[cfg(not(feature = "native-cuda"))]
pub(super) fn zero_kv_suffix_device(
    _ptr: usize,
    _shape: &[usize],
    _seq_axis: usize,
    _valid_len: usize,
    _elem_size: usize,
) -> anyhow::Result<()> {
    bail!("native CUDA KV growth requires the nxrt-engine `cuda` feature")
}

#[cfg(not(feature = "native-cuda"))]
pub(super) fn copy_kv_prefix_device_to_device(
    _dst: usize,
    _src: usize,
    _old_shape: &[usize],
    _new_shape: &[usize],
    _seq_axis: usize,
    _valid_len: usize,
    _elem_size: usize,
) -> anyhow::Result<()> {
    bail!("native CUDA KV growth requires the nxrt-engine `cuda` feature")
}

#[cfg(feature = "native-cuda")]
pub(crate) fn cuda_device_memory_snapshot(
    device_id: i32,
) -> anyhow::Result<CudaDeviceMemorySnapshot> {
    let memory = nxrt_cuda_memory::cudart::device_memory_info(device_id)
        .context("query CUDA free device memory for native KV capacity")?;
    Ok(CudaDeviceMemorySnapshot {
        free_bytes: memory.free_bytes,
        total_bytes: memory.total_bytes,
    })
}

#[cfg(not(feature = "native-cuda"))]
pub(crate) fn cuda_device_memory_snapshot(
    _device_id: i32,
) -> anyhow::Result<CudaDeviceMemorySnapshot> {
    bail!("CUDA free-memory query requires the nxrt-engine `cuda` feature")
}

/// Pair a capacity-padded device KV read-out with the shape whose row-major
/// strides address it. Returns the **physical/capacity** shape
/// (`[1, H, max_len, head_dim]`), NOT the logical valid shape
/// (`[1, H, valid_len, head_dim]`).
///
/// The device buffer is allocated at `max_len` in the sequence axis and never
/// re-packed, so the head-axis stride is `max_len * head_dim`. Feeding the
/// logical valid shape to [`extract_present_token`] would instead compute a head
/// stride of `valid_len * head_dim` and, whenever `max_len > valid_len` and
/// `H > 1`, silently read the wrong head rows (the sequence and head-dim strides
/// coincide at `H == 1`, so the bug is invisible for single-head caches). This is
/// the one device-specific geometry decision Inc-D adds on top of the Inc-C host
/// mirror; [`device_kv_view_uses_physical_stride`] pins it at `H == 2`.
pub(super) fn device_present_kv_view(
    buffer: Vec<f32>,
    physical_shape: &[usize],
    _logical_shape: &[usize],
) -> (Vec<f32>, Vec<usize>) {
    (buffer, physical_shape.to_vec())
}
