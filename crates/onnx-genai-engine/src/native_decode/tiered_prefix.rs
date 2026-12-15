//! Compact active-trimmed KV + exact-boundary recurrent sidecar codec for
//! `NativeDecodeSession` tiered RAM+SSD prefix caching.
//!
//! Fixed-capacity attention KV tensors (e.g., `[1, H, 32768, D]`) are trimmed
//! along axis 2 to `[0..current_len]` on export and zero-padded back to
//! `[0..capacity]` on import, shrinking 32K-context prefix checkpoints on SSD
//! by ~10x while keeping recurrent GDN/Conv/PLE states in an exact-boundary
//! paired sidecar (`_recurrent_sidecars/<sig>/<hash>.nxrec`).

use std::collections::{HashMap, HashSet};

use anyhow::{Context, bail};
use onnx_genai_kv::{TieredPrefixBlock, compute_prefix_block_chain};
use onnx_runtime_ir::DataType;
use onnx_runtime_session::Tensor;
use sha2::{Digest, Sha256};

use super::NativeDecodeSession;

const KV_CODEC_MAGIC: &[u8; 4] = b"NKV1";
const REC_CODEC_MAGIC: &[u8; 4] = b"NRC1";
const MAX_CODEC_TENSORS: usize = 8_192;
const MAX_CODEC_RANK: usize = 16;
const MAX_CODEC_NAME_BYTES: usize = 4_096;
/// Minimum serialized bytes per tensor entry: name_len(4) + dtype(1) + rank(1) + trimmed(8) + payload_len(8) = 22.
const MIN_TENSOR_ENTRY_BYTES: usize = 22;

struct Cursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn read_exact(&mut self, len: usize) -> anyhow::Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(len)
            .context("tiered prefix codec offset overflow")?;
        anyhow::ensure!(
            end <= self.bytes.len(),
            "truncated tiered prefix payload: needed {len} bytes at {}, only {} total",
            self.pos,
            self.bytes.len()
        );
        let slice = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> anyhow::Result<u8> {
        Ok(self.read_exact(1)?[0])
    }

    fn read_u32(&mut self) -> anyhow::Result<u32> {
        Ok(u32::from_le_bytes(self.read_exact(4)?.try_into().unwrap()))
    }

    fn read_u64(&mut self) -> anyhow::Result<u64> {
        Ok(u64::from_le_bytes(self.read_exact(8)?.try_into().unwrap()))
    }

    fn read_string(&mut self) -> anyhow::Result<String> {
        let len =
            usize::try_from(self.read_u32()?).context("tensor name length overflows usize")?;
        anyhow::ensure!(
            len <= MAX_CODEC_NAME_BYTES,
            "tiered prefix tensor name length {len} exceeds ceiling {MAX_CODEC_NAME_BYTES}"
        );
        let raw = self.read_exact(len)?;
        std::str::from_utf8(raw)
            .map(ToOwned::to_owned)
            .context("invalid UTF-8 tensor name in tiered prefix payload")
    }

    fn finish(self) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.pos == self.bytes.len(),
            "trailing {} bytes in tiered prefix payload",
            self.bytes.len() - self.pos
        );
        Ok(())
    }
}

fn write_tensor_entry(
    out: &mut Vec<u8>,
    name: &str,
    dtype: DataType,
    full_shape: &[usize],
    active_axis2: Option<usize>,
    raw_bytes: &[u8],
) -> anyhow::Result<()> {
    out.extend_from_slice(&(name.len() as u32).to_le_bytes());
    out.extend_from_slice(name.as_bytes());
    out.push(dtype as u8);
    out.push(full_shape.len() as u8);
    for &d in full_shape {
        out.extend_from_slice(&(d as u64).to_le_bytes());
    }
    let trimmed_len = active_axis2.unwrap_or(0) as u64;
    out.extend_from_slice(&trimmed_len.to_le_bytes());
    if let Some(active) = active_axis2 {
        // Rank-4 [B, H, cap, D] trimmed to [B, H, active, D].
        let &[b, h, cap, d] = full_shape else {
            bail!("trimmed KV tensor '{name}' must be rank-4, got {full_shape:?}");
        };
        let elem = dtype.byte_size();
        let row_stride = cap
            .checked_mul(d)
            .and_then(|n| n.checked_mul(elem))
            .context("trimmed KV capacity stride overflow")?;
        let active_stride = active
            .checked_mul(d)
            .and_then(|n| n.checked_mul(elem))
            .context("trimmed KV active stride overflow")?;
        let slabs = b.checked_mul(h).context("trimmed KV slab count overflow")?;
        let payload_bytes = slabs
            .checked_mul(active_stride)
            .context("trimmed KV payload size overflow")?;
        out.extend_from_slice(&(payload_bytes as u64).to_le_bytes());
        out.reserve(payload_bytes);
        for slab in 0..slabs {
            let src_start = slab * row_stride;
            let src_end = src_start + active_stride;
            anyhow::ensure!(
                src_end <= raw_bytes.len(),
                "trimmed KV tensor '{name}' buffer shorter than declared shape"
            );
            out.extend_from_slice(&raw_bytes[src_start..src_end]);
        }
    } else {
        out.extend_from_slice(&(raw_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(raw_bytes);
    }
    Ok(())
}

struct DecodedTensorEntry<'a> {
    name: String,
    dtype: DataType,
    full_shape: Vec<usize>,
    active_axis2: Option<usize>,
    payload: &'a [u8],
}

fn read_tensor_entries<'a>(
    bytes: &'a [u8],
    expected_magic: &[u8; 4],
) -> anyhow::Result<Vec<DecodedTensorEntry<'a>>> {
    let mut cur = Cursor::new(bytes);
    let magic = cur.read_exact(4)?;
    anyhow::ensure!(
        magic == expected_magic,
        "tiered prefix codec magic mismatch"
    );
    let count =
        usize::try_from(cur.read_u32()?).context("tiered prefix tensor count overflows usize")?;
    anyhow::ensure!(
        count <= MAX_CODEC_TENSORS,
        "tiered prefix tensor count {count} exceeds ceiling {MAX_CODEC_TENSORS}"
    );
    let max_plausible = bytes.len() / MIN_TENSOR_ENTRY_BYTES;
    anyhow::ensure!(
        count <= max_plausible,
        "tiered prefix tensor count {count} impossible for {}-byte payload",
        bytes.len()
    );
    let mut entries = Vec::with_capacity(count);
    for _ in 0..count {
        let name = cur.read_string()?;
        let raw_dtype = cur.read_u8()?;
        let dtype = DataType::from_onnx(i32::from(raw_dtype))
            .filter(|d| d.bit_size() > 0)
            .with_context(|| format!("invalid dtype {raw_dtype} for '{name}'"))?;
        let rank = cur.read_u8()? as usize;
        anyhow::ensure!(
            rank <= MAX_CODEC_RANK,
            "tiered prefix tensor '{name}' rank {rank} exceeds ceiling {MAX_CODEC_RANK}"
        );
        let mut full_shape = Vec::with_capacity(rank);
        for _ in 0..rank {
            full_shape.push(usize::try_from(cur.read_u64()?)?);
        }
        let trimmed = usize::try_from(cur.read_u64()?)?;
        let active_axis2 = (trimmed > 0).then_some(trimmed);
        let payload_len = usize::try_from(cur.read_u64()?)?;
        let payload = cur.read_exact(payload_len)?;
        entries.push(DecodedTensorEntry {
            name,
            dtype,
            full_shape,
            active_axis2,
            payload,
        });
    }
    cur.finish()?;
    Ok(entries)
}

impl NativeDecodeSession {
    /// Whether this decoder can safely export and import tiered RAM+SSD prefix
    /// blocks (host-accessible past map, no unencoded CPU-KV side tables, and
    /// no opaque node states). Hybrid recurrent (GDN/Conv/PLE) and compressed
    /// attention (QSA pooled indexer records + carries) live in `self.past`
    /// and are stored verbatim in the exact-boundary recurrent sidecar.
    pub(crate) fn supports_tiered_prefix_blocks(&mut self) -> bool {
        let ok = self.supports_past_snapshots()
            && self.cpu_kv.is_none()
            && self.has_semantic_node_state().is_ok_and(|has| !has)
            && self.conditioning_identity.is_none();
        if !ok {
            tracing::debug!(
                supports_past_snapshots = self.supports_past_snapshots(),
                has_cpu_kv = self.cpu_kv.is_some(),
                has_conditioning_identity = self.conditioning_identity.is_some(),
                "tiered prefix block cache declined by decoder capability check"
            );
        }
        ok
    }

    /// Whether `name` is structurally proven to be a fixed-capacity attention
    /// KV tensor whose axis 2 is the token sequence axis (`[B, H, cap, D]`),
    /// safe to active-row trim to `[0..current_len]` on export and zero-pad
    /// back to `[0..cap]` on import. Recurrent matrices (even if named
    /// `past_key_values.*.recurrent_state`) and compressed QSA records fail
    /// this check and are preserved verbatim in the paired `.nxrec` sidecar.
    fn is_trimmable_fixed_kv(&self, name: &str, shape: &[usize]) -> bool {
        let Some(fixed_ctx) = self.fixed_attention_context else {
            return false;
        };
        if shape.len() != 4 || shape[2] != fixed_ctx || self.compressed_state.contains_past(name) {
            return false;
        }
        self.state_bindings.get(name).is_some_and(|b| {
            b.single_slot_alias
                || b.multi_slot_alias_producer.is_some()
                || (matches!(b.update, onnx_genai_metadata::StateUpdate::Append)
                    && b.sequence_axis == Some(2))
        })
    }

    fn sidecar_state_names(&self) -> HashSet<String> {
        // Put every non-KV replacement state (GDN recurrent, GDN conv, PLE,
        // `past_key_values.*.recurrent_state`) and every compressed-attention
        // record/carry verbatim into the paired `.nxrec` sidecar. Only proven
        // attention KV tensors (Append or fixed-slot ScatterElements KV) live
        // in the primary `.nxkv` block.
        self.state_bindings
            .replacements()
            .filter(|name| {
                self.state_bindings
                    .get(name)
                    .is_none_or(|b| !(b.single_slot_alias || b.multi_slot_alias_producer.is_some()))
            })
            .chain(self.compressed_state.state_past_names())
            .cloned()
            .collect()
    }

    /// Compute the deterministic model+schema namespace and optional recurrent
    /// sidecar signature (`Some(<16-hex>)` for hybrid GDN/Conv/PLE models,
    /// `None` for pure KV models).
    pub(crate) fn tiered_prefix_identity(&self, model_hint: &[u8]) -> (Vec<u8>, Option<String>) {
        let mut ns = Sha256::new();
        ns.update(b"nxrt-native-tiered-prefix-ns-v1");
        if let Some(id) = self.state_identity {
            ns.update([1u8]);
            ns.update(id);
        } else {
            ns.update([0u8]);
            ns.update((model_hint.len() as u64).to_le_bytes());
            ns.update(model_hint);
        }
        ns.update((self.fixed_attention_context.unwrap_or(0) as u64).to_le_bytes());
        let mut sorted_inputs: Vec<&str> = self.kv_inputs.iter().map(String::as_str).collect();
        sorted_inputs.sort_unstable();
        let recurrent = self.sidecar_state_names();
        let mut rec_hasher = Sha256::new();
        rec_hasher.update(b"nxrt-recurrent-sidecar-sig-v1");
        let mut has_recurrent_entry = false;
        for name in sorted_inputs {
            ns.update((name.len() as u32).to_le_bytes());
            ns.update(name.as_bytes());
            if let Some(info) = self.session.inputs().iter().find(|i| i.name == name) {
                ns.update([info.dtype as u8]);
                if recurrent.contains(name) {
                    has_recurrent_entry = true;
                    rec_hasher.update((name.len() as u32).to_le_bytes());
                    rec_hasher.update(name.as_bytes());
                    rec_hasher.update([info.dtype as u8]);
                    if let Some(binding) = self.state_bindings.get(name) {
                        for &d in binding.seed_shape() {
                            rec_hasher.update((d as u64).to_le_bytes());
                        }
                    }
                }
            }
        }
        let namespace = ns.finalize().to_vec();
        let sidecar_sig = has_recurrent_entry.then(|| {
            let digest: [u8; 32] = rec_hasher.finalize().into();
            let mut hex = String::with_capacity(16);
            for b in &digest[..8] {
                use std::fmt::Write as _;
                let _ = write!(&mut hex, "{b:02x}");
            }
            hex
        });
        (namespace, sidecar_sig)
    }

    /// Compute the SHA-256 block chain for `tokens` scoped to this decoder.
    pub(crate) fn tiered_prefix_block_chain(
        &self,
        model_hint: &[u8],
        tokens: &[u32],
        block_tokens: usize,
    ) -> (Vec<(usize, onnx_genai_kv::PrefixBlockHash)>, Option<String>) {
        let (ns, sig) = self.tiered_prefix_identity(model_hint);
        (compute_prefix_block_chain(&ns, tokens, block_tokens), sig)
    }

    /// Export the live decoder state at `self.current_len` as a compact
    /// active-trimmed KV block + optional exact-boundary recurrent sidecar.
    pub(crate) fn export_tiered_prefix_block(
        &mut self,
        sidecar_sig: Option<&str>,
    ) -> anyhow::Result<TieredPrefixBlock> {
        anyhow::ensure!(
            self.supports_tiered_prefix_blocks(),
            "decoder does not support tiered prefix block export"
        );
        anyhow::ensure!(
            self.current_len > 0,
            "cannot export an empty tiered prefix block (current_len == 0)"
        );
        self.past.require_host_completion()?;
        let recurrent = self.sidecar_state_names();
        let mut names: Vec<String> = self.past.keys().cloned().collect();
        names.sort_unstable();

        let mut kv_names = Vec::new();
        let mut rec_names = Vec::new();
        for name in names {
            if recurrent.contains(&name) {
                rec_names.push(name);
            } else {
                kv_names.push(name);
            }
        }

        let mut kv_bytes = Vec::new();
        kv_bytes.extend_from_slice(KV_CODEC_MAGIC);
        kv_bytes.extend_from_slice(&(kv_names.len() as u32).to_le_bytes());
        for name in &kv_names {
            let tensor = &self.past[name];
            anyhow::ensure!(
                tensor.layout.is_contiguous(&tensor.shape),
                "KV tensor '{name}' is not contiguous"
            );
            // Trim ONLY structurally proven fixed-capacity axis-2 attention KV
            // `[B, H, fixed_ctx, D]` to active rows `[0..current_len]`.
            let active_axis2 = if self.is_trimmable_fixed_kv(name, &tensor.shape)
                && tensor.shape[2] > self.current_len
            {
                Some(self.current_len)
            } else {
                None
            };
            write_tensor_entry(
                &mut kv_bytes,
                name,
                tensor.dtype,
                &tensor.shape,
                active_axis2,
                tensor.as_bytes(),
            )?;
        }

        let recurrent_sidecar = if !rec_names.is_empty() {
            let mut rec_bytes = Vec::new();
            rec_bytes.extend_from_slice(REC_CODEC_MAGIC);
            rec_bytes.extend_from_slice(&(rec_names.len() as u32).to_le_bytes());
            for name in &rec_names {
                let tensor = &self.past[name];
                anyhow::ensure!(
                    tensor.layout.is_contiguous(&tensor.shape),
                    "recurrent state tensor '{name}' is not contiguous"
                );
                write_tensor_entry(
                    &mut rec_bytes,
                    name,
                    tensor.dtype,
                    &tensor.shape,
                    None,
                    tensor.as_bytes(),
                )?;
            }
            Some(rec_bytes)
        } else {
            None
        };

        Ok(TieredPrefixBlock {
            token_len: self.current_len,
            kv_bytes,
            recurrent_sidecar,
            sidecar_sig: sidecar_sig.unwrap_or_default().to_owned(),
        })
    }

    /// Validate and atomically install a cached [`TieredPrefixBlock`] into
    /// live decoder state. Reuses existing uniquely-owned UMA shared buffers in
    /// place when shapes match so restored Metal states stay zero-copy.
    pub(crate) fn import_tiered_prefix_block(
        &mut self,
        block: &TieredPrefixBlock,
    ) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.supports_tiered_prefix_blocks(),
            "decoder does not support tiered prefix block import"
        );
        if let Some(ctx) = self.fixed_attention_context {
            anyhow::ensure!(
                block.token_len <= ctx,
                "tiered prefix block len {} exceeds fixed context ceiling {ctx}",
                block.token_len
            );
        }
        let kv_entries = read_tensor_entries(&block.kv_bytes, KV_CODEC_MAGIC)?;
        let rec_entries = match &block.recurrent_sidecar {
            Some(bytes) => read_tensor_entries(bytes, REC_CODEC_MAGIC)?,
            None => Vec::new(),
        };

        // Strict pre-validation of complete port inventory, dtypes, ranks,
        // fixed extents, and trimming bounds BEFORE allocating or mutating any
        // live decoder state.
        let expected_names: HashSet<&str> = self.kv_inputs.iter().map(String::as_str).collect();
        let recurrent = self.sidecar_state_names();
        let mut seen = HashSet::with_capacity(kv_entries.len() + rec_entries.len());
        for entry in kv_entries.iter().chain(rec_entries.iter()) {
            anyhow::ensure!(
                expected_names.contains(entry.name.as_str()),
                "tiered prefix block contains unexpected state tensor '{}'",
                entry.name
            );
            anyhow::ensure!(
                seen.insert(entry.name.as_str()),
                "tiered prefix block contains duplicate state tensor '{}'",
                entry.name
            );
            if let Some(info) = self.session.inputs().iter().find(|i| i.name == entry.name) {
                anyhow::ensure!(
                    info.dtype == entry.dtype,
                    "tiered prefix tensor '{}' dtype {:?} != session dtype {:?}",
                    entry.name,
                    entry.dtype,
                    info.dtype
                );
                anyhow::ensure!(
                    info.shape.len() == entry.full_shape.len(),
                    "tiered prefix tensor '{}' rank {} != session rank {}",
                    entry.name,
                    entry.full_shape.len(),
                    info.shape.len()
                );
                for (axis, (dim, &actual)) in
                    info.shape.iter().zip(entry.full_shape.iter()).enumerate()
                {
                    if let onnx_runtime_ir::Dim::Static(expected_dim) = dim {
                        anyhow::ensure!(
                            actual == *expected_dim,
                            "tiered prefix tensor '{}' axis {axis} extent {actual} != fixed {expected_dim}",
                            entry.name
                        );
                    }
                }
            }
            if let Some(binding) = self.state_bindings.get(&entry.name) {
                let seed = binding.seed_shape();
                anyhow::ensure!(
                    seed.len() == entry.full_shape.len(),
                    "tiered prefix tensor '{}' rank {} != binding rank {}",
                    entry.name,
                    entry.full_shape.len(),
                    seed.len()
                );
                for (axis, (&seed_dim, &actual)) in
                    seed.iter().zip(entry.full_shape.iter()).enumerate()
                {
                    if binding.sequence_axis == Some(axis) {
                        if matches!(binding.update, onnx_genai_metadata::StateUpdate::Append) {
                            anyhow::ensure!(
                                actual == block.token_len,
                                "append state '{}' seq axis {actual} != block len {}",
                                entry.name,
                                block.token_len
                            );
                        }
                    } else if seed_dim > 0 {
                        anyhow::ensure!(
                            actual == seed_dim,
                            "tiered prefix tensor '{}' axis {axis} extent {actual} != binding {seed_dim}",
                            entry.name
                        );
                    }
                }
            }
            let expected_full =
                onnx_runtime_ir::checked_expected_bytes(entry.dtype, &entry.full_shape)
                    .with_context(|| format!("shape overflow for '{}'", entry.name))?;
            if let Some(active) = entry.active_axis2 {
                anyhow::ensure!(
                    self.is_trimmable_fixed_kv(&entry.name, &entry.full_shape),
                    "tiered prefix tensor '{}' is active-row trimmed but is not a fixed-capacity attention KV port",
                    entry.name
                );
                let &[b, h, cap, d] = entry.full_shape.as_slice() else {
                    bail!("trimmed KV tensor '{}' must be rank-4", entry.name);
                };
                anyhow::ensure!(
                    active == block.token_len && active <= cap,
                    "trimmed KV tensor '{}' active len {active} inconsistent with block len {} / cap {cap}",
                    entry.name,
                    block.token_len
                );
                let expected_trimmed = b
                    .checked_mul(h)
                    .and_then(|n| n.checked_mul(active))
                    .and_then(|n| n.checked_mul(d))
                    .and_then(|n| n.checked_mul(entry.dtype.byte_size()))
                    .context("trimmed KV expected byte size overflow")?;
                anyhow::ensure!(
                    entry.payload.len() == expected_trimmed,
                    "trimmed KV tensor '{}' payload len {} != expected {expected_trimmed}",
                    entry.name,
                    entry.payload.len()
                );
            } else {
                anyhow::ensure!(
                    entry.payload.len() == expected_full,
                    "state tensor '{}' payload len {} != expected {expected_full}",
                    entry.name,
                    entry.payload.len()
                );
            }
        }
        anyhow::ensure!(
            seen.len() == expected_names.len(),
            "tiered prefix block has {} state tensors, expected complete inventory of {}",
            seen.len(),
            expected_names.len()
        );
        for rec_name in &recurrent {
            anyhow::ensure!(
                seen.contains(rec_name.as_str()),
                "tiered prefix block is missing required recurrent state '{rec_name}'"
            );
        }

        // Preflight in-place writability across ALL existing tensors before
        // touching a single byte so a failure can never leave mixed state.
        let mut can_overwrite_in_place = self.past.has_exclusive_entries()
            && self.past.len() == kv_entries.len() + rec_entries.len()
            && kv_entries.iter().chain(rec_entries.iter()).all(|entry| {
                self.past.get(&entry.name).is_some_and(|t| {
                    t.dtype == entry.dtype
                        && t.shape == entry.full_shape
                        && t.layout.is_contiguous(&t.shape)
                        && std::sync::Arc::strong_count(t) == 1
                })
            });
        if can_overwrite_in_place && let Some(entries_mut) = self.past.exclusive_entries() {
            can_overwrite_in_place = kv_entries.iter().chain(rec_entries.iter()).all(|entry| {
                entries_mut
                    .get_mut(&entry.name)
                    .and_then(|slot| std::sync::Arc::get_mut(slot))
                    .and_then(|t| t.ready_mut())
                    .is_some_and(|tensor| tensor.unique_host_bytes_mut().is_ok())
            });
        }

        let write_entry_into = |entry: &DecodedTensorEntry<'_>, dst: &mut [u8]| {
            if let Some(active) = entry.active_axis2 {
                let &[b, h, cap, d] = entry.full_shape.as_slice() else {
                    unreachable!("validated rank-4 above");
                };
                let elem = entry.dtype.byte_size();
                let row_stride = cap * d * elem;
                let active_stride = active * d * elem;
                let slabs = b * h;
                dst.fill(0);
                for slab in 0..slabs {
                    let dst_off = slab * row_stride;
                    let src_off = slab * active_stride;
                    dst[dst_off..dst_off + active_stride]
                        .copy_from_slice(&entry.payload[src_off..src_off + active_stride]);
                }
            } else {
                dst.copy_from_slice(entry.payload);
            }
        };

        if can_overwrite_in_place {
            self.release_step_transient_buffers();
            let entries_mut = self
                .past
                .exclusive_entries()
                .expect("verified exclusive past map");
            for entry in kv_entries.iter().chain(rec_entries.iter()) {
                let slot = entries_mut
                    .get_mut(&entry.name)
                    .expect("verified tensor presence");
                let tensor = std::sync::Arc::get_mut(slot)
                    .and_then(|t| t.ready_mut())
                    .expect("preflight verified ready_mut");
                let dst = tensor
                    .unique_host_bytes_mut()
                    .expect("preflight verified unique_host_bytes_mut");
                write_entry_into(entry, dst);
            }
            self.current_len = block.token_len;
            self.kv_dirty_rows = usize::MAX;
            self.last_conditioning = None;
            return Ok(());
        }

        let mut restored: HashMap<String, Tensor> =
            HashMap::with_capacity(kv_entries.len() + rec_entries.len());
        for entry in kv_entries.into_iter().chain(rec_entries) {
            let mut tensor = Tensor::zeros(entry.dtype, entry.full_shape.clone())
                .context("allocate tensor for tiered prefix restore")?;
            let dst = tensor
                .unique_host_bytes_mut()
                .context("restored tiered prefix tensor must be uniquely writable")?;
            write_entry_into(&entry, dst);
            restored.insert(entry.name, tensor);
        }

        // Build a memory-governed `NativePastMap` and publish atomically.
        let mut pending = super::past_state::PendingPastMap::new(
            self.semantic_payload_scope.as_ref(),
            restored
                .iter()
                .map(|(name, tensor)| Ok((name.as_str(), tensor.shape.len(), true))),
        )?;
        for (name, tensor) in restored {
            let rank = tensor.shape.len();
            pending.insert_owned(&name, tensor, rank)?;
        }
        let next_past = pending.finish()?;
        self.release_step_transient_buffers();
        self.past = next_past;
        self.current_len = block.token_len;
        self.kv_dirty_rows = usize::MAX;
        self.last_conditioning = None;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_crafted_huge_tensor_count_and_name_len_without_oom() {
        let mut crafted = Vec::new();
        crafted.extend_from_slice(KV_CODEC_MAGIC);
        crafted.extend_from_slice(&u32::MAX.to_le_bytes());
        let err = read_tensor_entries(&crafted, KV_CODEC_MAGIC)
            .err()
            .expect("crafted u32::MAX count must be rejected before allocation");
        assert!(
            err.to_string().contains("exceeds ceiling"),
            "unexpected error: {err:#}"
        );

        let mut huge_name = Vec::new();
        huge_name.extend_from_slice(KV_CODEC_MAGIC);
        huge_name.extend_from_slice(&1u32.to_le_bytes());
        huge_name.extend_from_slice(&u32::MAX.to_le_bytes());
        huge_name.resize(64, 0u8);
        let err = read_tensor_entries(&huge_name, KV_CODEC_MAGIC)
            .err()
            .expect("crafted u32::MAX tensor name length must be rejected");
        assert!(
            err.to_string().contains("exceeds ceiling"),
            "unexpected error: {err:#}"
        );
    }
}
