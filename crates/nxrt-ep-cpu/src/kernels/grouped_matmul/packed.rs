//! One admitted operation lane for packed grouped output, X rows and routes.
use super::RouteSource;
use crate::kernels::{block_quantized_matmul::BlockFormat, packed_projection::IntegerRowDot};
use crate::kernels::{
    host_rows::{Rows, TileRows, validate_float_host_storage},
    typed_workspace::ValueIndexWorkspace,
};
use nxrt_ep_api::{
    DevicePtr, EpError, Kernel, OutputMetadata, Result, TensorMetadata, TensorMut, TensorView,
    WorkspaceExecutionPreparation, WorkspacePreparation, WorkspaceRequirement, WorkspaceView,
    packed_routed::{GroupLayout, packed_group_slot_layout, packed_group_slot_metadata_layout},
};
use nxrt_ir::{
    dequantize_packed::Metadata, packed_arithmetic::ActivationArithmetic, packed_routed::Op,
    quantized_grouped::PACKED_OP,
};
mod tiles;

const INTEGER_COLUMN_GRAIN: usize = 64;
const MIN_EXPERT_ORDER_TOKENS: usize = 128;
const INTEGER_EXPERT_ORDER: bool = cfg!(all(
    target_os = "windows",
    target_arch = "aarch64",
    not(miri)
));

pub(super) struct Packed {
    pub(super) skip_minus_one: bool,
    pub(super) metadata: Metadata,
    /// Explicit integer activation arithmetic for selected-bank rows; `None`
    /// is the canonical float32 decode-and-dot path.
    pub(super) integer: Option<IntegerRowDot>,
}
fn error(detail: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("{PACKED_OP}: {detail}"))
}
impl Packed {
    /// Admit `activation_arithmetic`/`block_layout_version` exactly as
    /// BlockQuantizedMatMul does: absent means float32 (layout 1); integer
    /// arithmetic must implement the bank's weight format.
    pub(super) fn from_node(node: &nxrt_ir::Node) -> Result<Self> {
        let metadata = Metadata::from_node(node).map_err(error)?;
        let arithmetic = ActivationArithmetic::from_node(node).map_err(error)?;
        let integer = IntegerRowDot::new(arithmetic, BlockFormat::Onnx(metadata.format()))
            .map_err(|e| error(e.to_string()))?;
        Ok(Self {
            metadata,
            integer,
            skip_minus_one: nxrt_ir::quantized_grouped::skips_negative_one(node),
        })
    }
    /// Quantize each token once before dispatching all selected banks together.
    fn integer_words(&self, l: GroupLayout, slots: usize) -> Result<usize> {
        self.integer.map_or(Ok(0), |integer| {
            integer
                .activation_bytes(l.k)
                .and_then(|bytes| bytes.checked_mul(l.routes / l.selections))
                .and_then(|bytes| bytes.checked_mul(slots))
                .map(|bytes| bytes.div_ceil(4))
                .ok_or_else(|| {
                    error(format!(
                        "{} quantized activations for {} rows of K={} overflow; reduce the token count or K",
                        integer.arithmetic().name(), l.routes / l.selections, l.k
                    ))
                })
        })
    }
    fn row_elements(&self, snapshot: usize, l: GroupLayout, slots: usize) -> Result<usize> {
        snapshot
            .checked_add(self.integer_words(l, slots)?)
            .ok_or_else(|| error("activation workspace overflows; reduce the token count or K"))
    }
    fn plan(
        l: GroupLayout,
        row_elements: usize,
        per_route: bool,
    ) -> Result<ValueIndexWorkspace<f32, 2>> {
        // The snapshot minimum uses scalar traversal, so only borrowable rows
        // need an unconditional permutation. Optional tiles extend this layout.
        let indices = if !per_route && l.k != 0 && l.routes > 1 && row_elements == 0 {
            l.routes.checked_mul(2).ok_or_else(|| {
                error("routing order workspace length overflows; reduce group_indices dimensions")
            })?
        } else {
            l.routes
        };
        ValueIndexWorkspace::new(
            PACKED_OP,
            [("Y staging", l.lanes), ("activation row", row_elements)],
            ("routing indices and order", indices),
        )
    }
    fn run(
        &self,
        x: &[TensorView],
        y: &mut [TensorMut],
        workspace: Option<WorkspaceView>,
    ) -> Result<()> {
        let l = packed_group_slot_layout(&self.metadata, x, y)?;
        // Preserve Packed's read-free early return, including invalid route
        // values and device pointers that will never be accessed.
        if l.lanes == 0 {
            return Ok(());
        }
        let bank = crate::kernels::packed_bank::Prepared::new(
            PACKED_OP,
            "packed weights",
            &x[1],
            &self.metadata,
        )?;
        let route_source = RouteSource::new(Op::GroupedMatMul { transposed: true }, &x[2])
            .map_err(|e| error(format!("group_indices input 2: {e}")))?;
        let out = &y[0];
        let view = TensorView::new(
            DevicePtr(out.data.0.cast_const()),
            out.dtype,
            out.shape,
            out.strides,
            out.device,
        )
        .with_byte_offset(out.byte_offset);
        validate_float_host_storage(PACKED_OP, "Y", &view)?;
        let rows = if l.k == 0 {
            validate_float_host_storage(PACKED_OP, "X", &x[0])?;
            None
        } else {
            Some(Rows::new(PACKED_OP, "X", &x[0])?)
        };
        let row_elements = rows.as_ref().map_or(0, Rows::scratch_len);
        let slots = match x[0].shape {
            [_, slots, _] => Some(*slots),
            _ => None,
        };
        let snapshot_elements = row_elements;
        let row_elements = if rows.is_some() {
            self.row_elements(row_elements, l, slots.unwrap_or(1))?
        } else {
            row_elements
        };
        let baseline = Self::plan(l, row_elements, slots.is_some())?;
        let tiled = if slots.is_some() || self.integer.is_some() {
            None
        } else {
            tiles::Plan::fit(
                l,
                row_elements,
                baseline.requirement().capacity.minimum() as usize,
                workspace.map_or(0, WorkspaceView::bytes),
            )?
        };
        let plan = tiled.as_ref().map_or(&baseline, |plan| &plan.workspace);
        let direct_eligible = rows.is_some()
            && row_elements == 0
            && self.integer.is_none()
            && !self.skip_minus_one
            && tiled.is_none()
            && crate::dtype::output_direct_write_eligible(&y[0], l.lanes, &[])
            && !x[..3]
                .iter()
                .any(|v| crate::kernels::view_may_overlap_output(v, &y[0]));
        if direct_eligible {
            let rows = rows.expect("checked rows.is_some()");
            // SAFETY: `plan.with_indices_only` validates the complete workspace
            // binding before touching `indices`, and `output_direct_write_eligible`
            // plus `view_may_overlap_output` proved `y[0]` is a live aligned
            // contiguous Host f32 buffer disjoint from all strided spans of
            // `x[0..3]`. `routes` is validated before writing a byte to `y[0]`.
            return unsafe {
                plan.with_indices_only(workspace, |indices| {
                    let (routes, order) = indices.split_at_mut(l.routes);
                    route_source
                        .copy_with_skip(l.groups, routes, false)
                        .map_err(|e| error(format!("group_indices input 2: {e}")))?;
                    let bank = bank.read();
                    let output = if l.lanes == 0 {
                        &mut []
                    } else {
                        let ptr = y[0].data_ptr_mut::<f32>();
                        // Zero-initialize after all fallible checks so
                        // uninitialized `HostAllocator` outputs stay sound.
                        std::ptr::write_bytes(ptr, 0, l.lanes);
                        std::slice::from_raw_parts_mut(ptr, l.lanes)
                    };
                    let mut values = [0f32; 256];
                    if let Some(slots) = slots {
                        let work = routes.len().saturating_mul(l.n).saturating_mul(l.k);
                        if !cfg!(miri) && work >= 64 * 1024 && rayon::current_num_threads() > 1 {
                            let tokens = routes.len() / l.selections;
                            let unique_count = tokens * slots;
                            let mut unique_acts: smallvec::SmallVec<[&[f32]; 8]> =
                                smallvec::SmallVec::with_capacity(unique_count);
                            for idx in 0..unique_count {
                                unique_acts.push(rows.get(idx, &mut [])?);
                            }
                            #[cfg(target_arch = "aarch64")]
                            let mut q4k_sdot21_storage =
                                crate::kernels::packed_bank::Split21Q4kBatch::new();
                            #[cfg(target_arch = "aarch64")]
                            let q4k_sdot21 = (bank.is_q4_k()
                                && l.n >= 16
                                && q4k_sdot21_storage.prepare_into(&unique_acts))
                            .then_some(&q4k_sdot21_storage);
                            #[cfg(target_arch = "aarch64")]
                            let q4k_factored = if q4k_sdot21.is_none()
                                && bank.is_q4_k()
                                && l.n >= 16
                            {
                                crate::kernels::packed_bank::FactoredQ4kBatch::prepare(&unique_acts)
                            } else {
                                None
                            };
                            if let Some(spmd) = crate::decode_spmd::pools() {
                                spmd.dispatch_output_rows_indexed(
                                    output,
                                    8,
                                    &|_worker, start, mut dst| {
                                        let mut pos = start;
                                        while !dst.is_empty() {
                                            let route = pos / l.n;
                                            let col_off = pos % l.n;
                                            let take = (l.n - col_off).min(dst.len());
                                            let (head, tail) = dst.split_at_mut(take);
                                            let expert = routes[route];
                                            let act_idx = (route / l.selections) * slots
                                                + (route % l.selections) % slots;
                                            #[cfg(target_arch = "aarch64")]
                                            if let Some(batch) = q4k_sdot21.as_ref() {
                                                bank.project_q4_k_sdot21_serial(
                                                    expert * l.n + col_off,
                                                    batch,
                                                    act_idx,
                                                    unique_acts[act_idx],
                                                    head,
                                                );
                                                pos += take;
                                                dst = tail;
                                                continue;
                                            }
                                            #[cfg(target_arch = "aarch64")]
                                            if let Some(batch) = q4k_factored.as_ref() {
                                                bank.project_q4_k_factored_serial(
                                                    expert * l.n + col_off,
                                                    batch,
                                                    act_idx,
                                                    unique_acts[act_idx],
                                                    head,
                                                );
                                                pos += take;
                                                dst = tail;
                                                continue;
                                            }
                                            bank.project_serial(
                                                expert * l.n + col_off,
                                                unique_acts[act_idx],
                                                head,
                                            );
                                            pos += take;
                                            dst = tail;
                                        }
                                    },
                                );
                            } else {
                                use rayon::prelude::*;
                                let threads = rayon::current_num_threads().max(1);
                                let target_chunk = (routes.len() * l.n)
                                    .div_ceil(threads * 4)
                                    .next_multiple_of(4)
                                    .clamp(16, 256);
                                let flat_chunk = if l.n.is_multiple_of(target_chunk) {
                                    target_chunk
                                } else if l.n.is_multiple_of(64) {
                                    64
                                } else if l.n.is_multiple_of(32) {
                                    32
                                } else {
                                    l.n
                                };
                                let chunks_per_route = l.n / flat_chunk;
                                output.par_chunks_mut(flat_chunk).enumerate().for_each(
                                    |(task, dst)| {
                                        let route = task / chunks_per_route;
                                        let col_off = (task % chunks_per_route) * flat_chunk;
                                        let expert = routes[route];
                                        let act_idx = (route / l.selections) * slots
                                            + (route % l.selections) % slots;
                                        #[cfg(target_arch = "aarch64")]
                                        if let Some(batch) = q4k_sdot21.as_ref() {
                                            bank.project_q4_k_sdot21_serial(
                                                expert * l.n + col_off,
                                                batch,
                                                act_idx,
                                                unique_acts[act_idx],
                                                dst,
                                            );
                                            return;
                                        }
                                        #[cfg(target_arch = "aarch64")]
                                        if let Some(batch) = q4k_factored.as_ref() {
                                            bank.project_q4_k_factored_serial(
                                                expert * l.n + col_off,
                                                batch,
                                                act_idx,
                                                unique_acts[act_idx],
                                                dst,
                                            );
                                            return;
                                        }
                                        bank.project_serial(
                                            expert * l.n + col_off,
                                            unique_acts[act_idx],
                                            dst,
                                        );
                                    },
                                );
                            }
                        } else {
                            for (route, (&expert, out)) in
                                routes.iter().zip(output.chunks_exact_mut(l.n)).enumerate()
                            {
                                let token = route / l.selections;
                                let slot = (route % l.selections) % slots;
                                let activation = rows.get(token * slots + slot, &mut [])?;
                                bank.project(expert * l.n, activation, out);
                            }
                        }
                    } else if !order.is_empty() {
                        Self::compute_groups(
                            l,
                            &bank,
                            &TileRows::Borrowed {
                                rows: &rows,
                                start: 0,
                                width: l.k,
                            },
                            routes,
                            order,
                            output,
                            &mut values,
                        )?;
                    } else {
                        for (token, outputs) in
                            output.chunks_exact_mut(l.selections * l.n).enumerate()
                        {
                            let activation = rows.get(token, &mut [])?;
                            for (selection, row) in outputs.chunks_exact_mut(l.n).enumerate() {
                                let expert = routes[token * l.selections + selection];
                                bank.project(expert * l.n, activation, row);
                            }
                        }
                    }
                    Ok(())
                })
            };
        }
        // SAFETY: the execution owner lends exclusive Host backing disjoint
        // from tensors. Complete binding/initialization precedes value reads.
        unsafe {
            plan.with_buffers(workspace, |[output, row_scratch], indices| {
                let (routes, order) = indices.split_at_mut(l.routes);
                route_source
                    .copy_with_skip(l.groups, routes, self.skip_minus_one)
                    .map_err(|e| error(format!("group_indices input 2: {e}")))?;
                if let (Some(rows), Some(integer)) = (rows.as_ref(), self.integer) {
                    let bank = bank.read();
                    let (snapshot, words) = row_scratch.split_at_mut(snapshot_elements);
                    // SAFETY: `words` is initialized exclusive f32 storage of
                    // the declared quantized rows (plus word padding); every
                    // u8 write leaves valid f32 bits and stays within this loan.
                    let quantized = std::slice::from_raw_parts_mut(
                        words.as_mut_ptr().cast::<u8>(),
                        std::mem::size_of_val(words),
                    );
                    Self::compute_integer::<INTEGER_EXPERT_ORDER>(
                        l,
                        integer,
                        &bank,
                        rows,
                        snapshot,
                        quantized,
                        routes,
                        slots.unwrap_or(1),
                        output,
                    )?;
                } else if let Some(rows) = rows {
                    let bank = bank.read();
                    let mut values = [0f32; 256];
                    if self.skip_minus_one && routes.contains(&usize::MAX) {
                        let slots = slots.unwrap_or(1);
                        for (route, (&expert, out)) in
                            routes.iter().zip(output.chunks_exact_mut(l.n)).enumerate()
                        {
                            if expert == usize::MAX {
                                continue;
                            }
                            let token = route / l.selections;
                            let slot = (route % l.selections) % slots;
                            let activation = rows.get(token * slots + slot, row_scratch)?;
                            bank.project(expert * l.n, activation, out);
                        }
                    } else if let Some(slots) = slots {
                        let work = routes.len().saturating_mul(l.n).saturating_mul(l.k);
                        if rows.scratch_len() == 0
                            && work >= 64 * 1024
                            && rayon::current_num_threads() > 1
                        {
                            let tokens = routes.len() / l.selections;
                            let unique_count = tokens * slots;
                            let mut unique_acts: smallvec::SmallVec<[&[f32]; 8]> =
                                smallvec::SmallVec::with_capacity(unique_count);
                            for idx in 0..unique_count {
                                unique_acts.push(rows.get(idx, &mut [])?);
                            }
                            #[cfg(target_arch = "aarch64")]
                            let mut q4k_sdot21_storage =
                                crate::kernels::packed_bank::Split21Q4kBatch::new();
                            #[cfg(target_arch = "aarch64")]
                            let q4k_sdot21 = (bank.is_q4_k()
                                && l.n >= 16
                                && q4k_sdot21_storage.prepare_into(&unique_acts))
                            .then_some(&q4k_sdot21_storage);
                            #[cfg(target_arch = "aarch64")]
                            let q4k_factored = if q4k_sdot21.is_none()
                                && bank.is_q4_k()
                                && l.n >= 16
                            {
                                crate::kernels::packed_bank::FactoredQ4kBatch::prepare(&unique_acts)
                            } else {
                                None
                            };
                            if let Some(spmd) = crate::decode_spmd::pools() {
                                spmd.dispatch_output_rows_indexed(
                                    output,
                                    8,
                                    &|_worker, start, mut dst| {
                                        let mut pos = start;
                                        while !dst.is_empty() {
                                            let route = pos / l.n;
                                            let col_off = pos % l.n;
                                            let take = (l.n - col_off).min(dst.len());
                                            let (head, tail) = dst.split_at_mut(take);
                                            let expert = routes[route];
                                            let act_idx = (route / l.selections) * slots
                                                + (route % l.selections) % slots;
                                            #[cfg(target_arch = "aarch64")]
                                            if let Some(batch) = q4k_sdot21.as_ref() {
                                                bank.project_q4_k_sdot21_serial(
                                                    expert * l.n + col_off,
                                                    batch,
                                                    act_idx,
                                                    unique_acts[act_idx],
                                                    head,
                                                );
                                                pos += take;
                                                dst = tail;
                                                continue;
                                            }
                                            #[cfg(target_arch = "aarch64")]
                                            if let Some(batch) = q4k_factored.as_ref() {
                                                bank.project_q4_k_factored_serial(
                                                    expert * l.n + col_off,
                                                    batch,
                                                    act_idx,
                                                    unique_acts[act_idx],
                                                    head,
                                                );
                                                pos += take;
                                                dst = tail;
                                                continue;
                                            }
                                            bank.project_serial(
                                                expert * l.n + col_off,
                                                unique_acts[act_idx],
                                                head,
                                            );
                                            pos += take;
                                            dst = tail;
                                        }
                                    },
                                );
                            } else {
                                use rayon::prelude::*;
                                let threads = rayon::current_num_threads().max(1);
                                let target_chunk = (routes.len() * l.n)
                                    .div_ceil(threads * 4)
                                    .next_multiple_of(4)
                                    .clamp(16, 256);
                                let flat_chunk = if l.n.is_multiple_of(target_chunk) {
                                    target_chunk
                                } else if l.n.is_multiple_of(64) {
                                    64
                                } else if l.n.is_multiple_of(32) {
                                    32
                                } else {
                                    l.n
                                };
                                let chunks_per_route = l.n / flat_chunk;
                                output.par_chunks_mut(flat_chunk).enumerate().for_each(
                                    |(task, dst)| {
                                        let route = task / chunks_per_route;
                                        let col_off = (task % chunks_per_route) * flat_chunk;
                                        let expert = routes[route];
                                        let act_idx = (route / l.selections) * slots
                                            + (route % l.selections) % slots;
                                        #[cfg(target_arch = "aarch64")]
                                        if let Some(batch) = q4k_sdot21.as_ref() {
                                            bank.project_q4_k_sdot21_serial(
                                                expert * l.n + col_off,
                                                batch,
                                                act_idx,
                                                unique_acts[act_idx],
                                                dst,
                                            );
                                            return;
                                        }
                                        #[cfg(target_arch = "aarch64")]
                                        if let Some(batch) = q4k_factored.as_ref() {
                                            bank.project_q4_k_factored_serial(
                                                expert * l.n + col_off,
                                                batch,
                                                act_idx,
                                                unique_acts[act_idx],
                                                dst,
                                            );
                                            return;
                                        }
                                        bank.project_serial(
                                            expert * l.n + col_off,
                                            unique_acts[act_idx],
                                            dst,
                                        );
                                    },
                                );
                            }
                        } else {
                            for (route, (&expert, out)) in
                                routes.iter().zip(output.chunks_exact_mut(l.n)).enumerate()
                            {
                                let token = route / l.selections;
                                let slot = (route % l.selections) % slots;
                                let activation = rows.get(token * slots + slot, row_scratch)?;
                                bank.project(expert * l.n, activation, out);
                            }
                        }
                    } else if let Some(tile) = &tiled {
                        for start in (0..l.routes / l.selections).step_by(tile.rows) {
                            let count = tile.rows.min(l.routes / l.selections - start);
                            let snapshots = &mut row_scratch[..count * l.k];
                            for (local, snapshot) in snapshots.chunks_exact_mut(l.k).enumerate() {
                                rows.get(start + local, snapshot)?;
                            }
                            let begin = start * l.selections;
                            let end = (start + count) * l.selections;
                            Self::compute_groups(
                                l,
                                &bank,
                                &TileRows::Dense {
                                    values: snapshots,
                                    width: l.k,
                                },
                                &routes[begin..end],
                                &mut order[..end - begin],
                                &mut output[begin * l.n..end * l.n],
                                &mut values,
                            )?;
                        }
                    } else if rows.scratch_len() == 0 && !order.is_empty() {
                        Self::compute_groups(
                            l,
                            &bank,
                            &TileRows::Borrowed {
                                rows: &rows,
                                start: 0,
                                width: l.k,
                            },
                            routes,
                            order,
                            output,
                            &mut values,
                        )?;
                    } else {
                        // Minimum-only snapshot loans and single occurrences
                        // retain the original one-snapshot-per-token traversal.
                        for (token, outputs) in
                            output.chunks_exact_mut(l.selections * l.n).enumerate()
                        {
                            let activation = rows.get(token, row_scratch)?;
                            for (selection, row) in outputs.chunks_exact_mut(l.n).enumerate() {
                                let expert = routes[token * l.selections + selection];
                                bank.project(expert * l.n, activation, row);
                            }
                        }
                    }
                }
                // K==0 reduces to initialized +0 after route validation. No X or
                // bank values are read, and expert*N is never computed needlessly.
                crate::dtype::write_dense_f32_narrow(PACKED_OP, &mut y[0], output)
                    .map_err(|e| error(format!("Y publication: {e}")))
            })
        }
    }
}
impl Packed {
    /// Quantize each token row once, then integer-dot every selected bank row.
    /// Each value equals the BlockQuantizedMatMul integer result for the same
    /// encoded row and activation. Returns whether expert ordering ran.
    #[allow(clippy::too_many_arguments)]
    fn compute_integer<const EXPERT_ORDER: bool>(
        l: GroupLayout,
        integer: IntegerRowDot,
        bank: &crate::kernels::packed_bank::Bank<'_>,
        rows: &Rows<'_>,
        snapshot: &mut [f32],
        quantized: &mut [u8],
        routes: &[usize],
        slots: usize,
        output: &mut [f32],
    ) -> Result<bool> {
        let tokens = l.routes / l.selections;
        let stride = integer
            .activation_bytes(l.k)
            .expect("workspace sizing validated the quantized rows");
        for (row, target) in quantized
            .chunks_exact_mut(stride)
            .take(tokens * slots)
            .enumerate()
        {
            let token = row / slots;
            let slot = row % slots;
            if !routes[token * l.selections..(token + 1) * l.selections]
                .iter()
                .enumerate()
                .any(|(selection, &expert)| selection % slots == slot && expert != usize::MAX)
            {
                continue;
            }
            let activation = rows.get(row, &mut *snapshot)?;
            integer.quantize(row, activation, target)?;
        }
        let quantized = &*quantized;
        let project = |slot: usize, column: usize, dst: &mut [f32]| {
            let token = slot / l.selections;
            let row = token * slots + (slot % l.selections) % slots;
            let activation = &quantized[row * stride..(row + 1) * stride];
            let first = routes[slot] * l.n + column;
            integer.strip(
                bank.bytes(),
                bank.row_stride(),
                activation,
                stride,
                1,
                first..first + dst.len(),
                |_, feature, val| {
                    dst[feature - first] = val;
                },
            )
        };
        let pool_width = if l.lanes.saturating_mul(l.k) >= 64 * 1024 {
            crate::kernels::decoded_projection::active_projection_pool_width()
        } else {
            1
        };
        let parallel = pool_width > 1;
        // Only long prefill on Windows Arm64 has locality evidence. Narrow
        // rows or too few live routes retain the finer-grained column fan-out.
        let expert_ordered = EXPERT_ORDER
            && parallel
            && tokens >= MIN_EXPERT_ORDER_TOKENS
            && l.n >= INTEGER_COLUMN_GRAIN
            && Self::try_project_expert_ordered(routes, l.n, output, pool_width, project)?;
        if !expert_ordered {
            // Flatten across token/selection boundaries so all banks share one
            // fan-out, including when a 64-value chunk crosses an output row.
            let compute = |start: usize, values: &mut [f32]| -> Result<()> {
                let mut offset = 0;
                while offset < values.len() {
                    let position = start + offset;
                    let slot = position / l.n;
                    let column = position % l.n;
                    let count = (l.n - column).min(values.len() - offset);
                    if routes[slot] != usize::MAX {
                        project(slot, column, &mut values[offset..offset + count])?;
                    }
                    offset += count;
                }
                Ok(())
            };
            if parallel {
                Self::dispatch_integer_chunks(output, INTEGER_COLUMN_GRAIN, |chunk, values| {
                    compute(chunk * INTEGER_COLUMN_GRAIN, values)
                })?;
            } else {
                compute(0, output)?;
            }
        }
        let variant = match integer.arithmetic() {
            ActivationArithmetic::Q8K => "packed_grouped.q8_k",
            _ => "packed_grouped.q8_0",
        };
        nxrt_ep_api::record_kernel_variant!(
            variant,
            "{} activation integer selected-bank dots, {}: rows={tokens}, K={}, N={}, selections={}, parallel={parallel}",
            integer.arithmetic().name(),
            if expert_ordered {
                "expert-ordered rows"
            } else {
                "flattened columns"
            },
            l.k,
            l.n,
            l.selections
        );
        Ok(expert_ordered)
    }

    fn try_project_expert_ordered(
        routes: &[usize],
        n: usize,
        output: &mut [f32],
        pool_width: usize,
        project: impl Fn(usize, usize, &mut [f32]) -> Result<()> + Sync,
    ) -> Result<bool> {
        let active = routes
            .iter()
            .filter(|&&expert| expert != usize::MAX)
            .count();
        if active < pool_width.saturating_mul(2) {
            return Ok(false);
        }
        let mut rows = Vec::new();
        if let Err(cause) = rows.try_reserve_exact(active) {
            nxrt_ep_api::record_kernel_variant_stage!(
                "integer_schedule",
                "flattened_columns",
                "could not allocate {active} expert-order row descriptors: {cause}"
            );
            return Ok(false);
        }
        // Sort the exclusive row loans, not the output. The original slot
        // still identifies both its activation and its final destination.
        rows.extend(
            routes
                .iter()
                .zip(output.chunks_exact_mut(n))
                .enumerate()
                .filter_map(|(slot, (&expert, dst))| (expert != usize::MAX).then_some((slot, dst))),
        );
        rows.sort_unstable_by_key(|&(slot, _)| (routes[slot], slot));
        if !rows.windows(2).any(|p| routes[p[0].0] == routes[p[1].0]) {
            return Ok(false);
        }
        // Keep the row grain used by the matched prefill comparison.
        let grain = active.div_ceil(pool_width.saturating_mul(4)).max(1);
        Self::dispatch_integer_chunks(&mut rows, grain, |_, chunk| {
            for (slot, dst) in chunk {
                project(*slot, 0, dst)?;
            }
            Ok(())
        })?;
        Ok(true)
    }

    fn dispatch_integer_chunks<T: Send>(
        data: &mut [T],
        chunk: usize,
        compute: impl Fn(usize, &mut [T]) -> Result<()> + Sync,
    ) -> Result<()> {
        if crate::kernels::decoded_projection::in_explicit_rayon_pool() {
            use rayon::prelude::*;
            return data
                .par_chunks_mut(chunk)
                .enumerate()
                .try_for_each(|(index, values)| compute(index, values));
        }
        let failure = std::sync::Mutex::new(None);
        crate::task_runtime::chunks_mut(data, chunk, 1, |index, values| {
            if let Err(error) = compute(index, values) {
                failure.lock().unwrap().get_or_insert(error);
            }
        });
        failure.into_inner().unwrap().map_or(Ok(()), Err)
    }
    fn compute_groups(
        l: GroupLayout,
        bank: &crate::kernels::packed_bank::Bank<'_>,
        rows: &TileRows<'_, '_>,
        routes: &[usize],
        order: &mut [usize],
        output: &mut [f32],
        values: &mut [f32; 256],
    ) -> Result<()> {
        #[cfg(test)]
        let witness = tests::unique_witness();
        for (index, slot) in order.iter_mut().enumerate() {
            *slot = index;
        }
        order.sort_unstable_by_key(|&index| routes[index]);
        let has_duplicates = order
            .windows(2)
            .any(|pair| routes[pair[0]] == routes[pair[1]]);
        let total_slots = order.len();
        let work = total_slots.saturating_mul(l.n).saturating_mul(l.k);
        let pool_width = if !cfg!(miri) && total_slots > 1 && l.n > 0 && work >= 64 * 1024 {
            crate::kernels::decoded_projection::active_projection_pool_width()
        } else {
            1
        };
        if total_slots > 1 && l.n > 0 && pool_width > 1 && work >= 64 * 1024 {
            let num_tokens = total_slots / l.selections;
            let mut stack_rows: [&[f32]; 32] = [&[]; 32];
            let mut heap_rows: Vec<&[f32]> = Vec::new();
            let token_rows: &[&[f32]] = if num_tokens <= stack_rows.len() {
                for (t, slot) in stack_rows[..num_tokens].iter_mut().enumerate() {
                    *slot = rows.get(t)?;
                }
                &stack_rows[..num_tokens]
            } else {
                heap_rows.reserve_exact(num_tokens);
                for t in 0..num_tokens {
                    heap_rows.push(rows.get(t)?);
                }
                &heap_rows
            };
            #[cfg(target_arch = "aarch64")]
            let mut q4k_sdot21_storage = crate::kernels::packed_bank::Split21Q4kBatch::new();
            #[cfg(target_arch = "aarch64")]
            let q4k_sdot21 =
                (bank.is_q4_k() && l.n >= 16 && q4k_sdot21_storage.prepare_into(token_rows))
                    .then_some(&q4k_sdot21_storage);
            #[cfg(target_arch = "aarch64")]
            let q4k_factored = if q4k_sdot21.is_none() && bank.is_q4_k() && l.n >= 16 {
                crate::kernels::packed_bank::FactoredQ4kBatch::prepare(token_rows)
            } else {
                None
            };
            let explicit_rayon = crate::kernels::decoded_projection::in_explicit_rayon_pool();
            let spmd = if explicit_rayon {
                None
            } else {
                crate::decode_spmd::pools()
            };
            if !has_duplicates {
                if let Some(spmd) = spmd {
                    spmd.dispatch_output_rows_indexed(output, 8, &|_worker, start, mut dst| {
                        let mut pos = start;
                        while !dst.is_empty() {
                            let route = pos / l.n;
                            let col_off = pos % l.n;
                            let take = (l.n - col_off).min(dst.len());
                            let (head, tail) = dst.split_at_mut(take);
                            let token = route / l.selections;
                            let expert = routes[route];
                            #[cfg(test)]
                            tests::record_unique_fragment(
                                &witness,
                                tests::UniqueDispatch::Spmd,
                                pos,
                                take,
                            );
                            #[cfg(target_arch = "aarch64")]
                            if let Some(batch) = q4k_sdot21.as_ref() {
                                bank.project_q4_k_sdot21_serial(
                                    expert * l.n + col_off,
                                    batch,
                                    token,
                                    token_rows[token],
                                    head,
                                );
                                pos += take;
                                dst = tail;
                                continue;
                            }
                            #[cfg(target_arch = "aarch64")]
                            if let Some(batch) = q4k_factored.as_ref() {
                                bank.project_q4_k_factored_serial(
                                    expert * l.n + col_off,
                                    batch,
                                    token,
                                    token_rows[token],
                                    head,
                                );
                                pos += take;
                                dst = tail;
                                continue;
                            }
                            bank.project_serial(expert * l.n + col_off, token_rows[token], head);
                            pos += take;
                            dst = tail;
                        }
                    });
                    return Ok(());
                }
                let chunks_per_slot = l.n.div_ceil(64);
                let total_chunks = total_slots * chunks_per_slot;

                #[derive(Clone, Copy)]
                struct SendOutPtr(*mut f32);
                impl SendOutPtr {
                    #[inline]
                    fn ptr(self) -> *mut f32 {
                        self.0
                    }
                }
                // SAFETY: Every `flat_chunk` in `0..total_chunks` maps to a unique
                // `(slot, chunk_idx)` pair owning disjoint slice
                // `output[slot * l.n + col_start .. slot * l.n + col_end]`.
                unsafe impl Send for SendOutPtr {}
                unsafe impl Sync for SendOutPtr {}

                let out_ptr = SendOutPtr(output.as_mut_ptr());
                let run_chunk = |flat_chunk: usize| {
                    let slot = flat_chunk / chunks_per_slot;
                    let chunk_idx = flat_chunk % chunks_per_slot;
                    let col_start = chunk_idx * 64;
                    let col_len = (l.n - col_start).min(64);
                    let expert = routes[slot];
                    let activation = token_rows[slot / l.selections];
                    // SAFETY: Disjoint `[slot * l.n + col_start .. + col_len]` within `output`.
                    let out_slice = unsafe {
                        std::slice::from_raw_parts_mut(
                            out_ptr.ptr().add(slot * l.n + col_start),
                            col_len,
                        )
                    };
                    #[cfg(test)]
                    tests::record_unique_fragment(
                        &witness,
                        tests::UniqueDispatch::Native,
                        slot * l.n + col_start,
                        col_len,
                    );
                    #[cfg(target_arch = "aarch64")]
                    if let Some(batch) = q4k_sdot21.as_ref() {
                        bank.project_q4_k_sdot21_serial(
                            expert * l.n + col_start,
                            batch,
                            slot / l.selections,
                            activation,
                            out_slice,
                        );
                        return;
                    }
                    #[cfg(target_arch = "aarch64")]
                    if let Some(batch) = q4k_factored.as_ref() {
                        bank.project_q4_k_factored_serial(
                            expert * l.n + col_start,
                            batch,
                            slot / l.selections,
                            activation,
                            out_slice,
                        );
                        return;
                    }
                    bank.project_serial(expert * l.n + col_start, activation, out_slice);
                };

                if crate::kernels::decoded_projection::in_explicit_rayon_pool() {
                    use rayon::prelude::*;
                    let target_chunk = (routes.len() * l.n)
                        .div_ceil(pool_width * 4)
                        .next_multiple_of(4)
                        .clamp(16, 256);
                    let flat_chunk = if l.n.is_multiple_of(target_chunk) {
                        target_chunk
                    } else if l.n.is_multiple_of(64) {
                        64
                    } else if l.n.is_multiple_of(32) {
                        32
                    } else {
                        l.n
                    };
                    let chunks_per_route = l.n / flat_chunk;
                    output
                        .par_chunks_mut(flat_chunk)
                        .enumerate()
                        .for_each(|(task, dst)| {
                            let route = task / chunks_per_route;
                            let col_off = (task % chunks_per_route) * flat_chunk;
                            let token = route / l.selections;
                            let expert = routes[route];
                            #[cfg(test)]
                            tests::record_unique_fragment(
                                &witness,
                                tests::UniqueDispatch::Rayon,
                                route * l.n + col_off,
                                dst.len(),
                            );
                            #[cfg(target_arch = "aarch64")]
                            if let Some(batch) = q4k_sdot21.as_ref() {
                                bank.project_q4_k_sdot21_serial(
                                    expert * l.n + col_off,
                                    batch,
                                    token,
                                    token_rows[token],
                                    dst,
                                );
                                return;
                            }
                            #[cfg(target_arch = "aarch64")]
                            if let Some(batch) = q4k_factored.as_ref() {
                                bank.project_q4_k_factored_serial(
                                    expert * l.n + col_off,
                                    batch,
                                    token,
                                    token_rows[token],
                                    dst,
                                );
                                return;
                            }
                            bank.project_serial(expert * l.n + col_off, token_rows[token], dst);
                        });
                } else {
                    crate::task_runtime::for_each_range(total_chunks, 1, |start, end| {
                        for flat_chunk in start..end {
                            run_chunk(flat_chunk);
                        }
                    });
                }
            } else {
                // Multi-token prefill with repeated experts: partition into
                // `(expert, occurrence_range, col_chunk)` tasks so each expert's
                // weight tile stays resident in L1/L2 across all tokens routed
                // to it while running parallel SIMD projections.
                use rayon::prelude::*;
                #[derive(Clone, Copy)]
                struct SendMutPtr(*mut f32);
                impl SendMutPtr {
                    #[inline]
                    fn ptr(self) -> *mut f32 {
                        self.0
                    }
                }
                // SAFETY: each task writes strictly disjoint `(occ, col_off..col_off+take)`
                // slices because `order` is a permutation of `0..routes.len()` and
                // column tiles partition `0..l.n`.
                unsafe impl Send for SendMutPtr {}
                unsafe impl Sync for SendMutPtr {}

                #[derive(Clone, Copy)]
                struct ExpertRun {
                    expert: usize,
                    start: usize,
                    end: usize,
                }

                let col_chunk = if l.n >= 64 { 64 } else { l.n };
                let col_tiles = l.n.div_ceil(col_chunk);
                let mut runs: smallvec::SmallVec<[ExpertRun; 64]> = smallvec::SmallVec::new();
                let mut start = 0;
                while start < order.len() {
                    let expert = routes[order[start]];
                    let mut end = start + 1;
                    while end < order.len() && routes[order[end]] == expert {
                        end += 1;
                    }
                    runs.push(ExpertRun { expert, start, end });
                    start = end;
                }
                let total_tasks = runs.len() * col_tiles;
                let out_ptr = SendMutPtr(output.as_mut_ptr());
                let order_ref: &[usize] = &*order;
                let run_task = |task_idx: usize| {
                    let ExpertRun { expert, start, end } = runs[task_idx / col_tiles];
                    let col_off = (task_idx % col_tiles) * col_chunk;
                    let take = (l.n - col_off).min(col_chunk);
                    let first_row = expert * l.n + col_off;
                    for &occ in &order_ref[start..end] {
                        let token = occ / l.selections;
                        // SAFETY: every `(occ, col_off..col_off+take)` pair is unique
                        // across all tasks and within `0..routes.len() * l.n == output.len()`.
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut(
                                out_ptr.ptr().add(occ * l.n + col_off),
                                take,
                            )
                        };
                        #[cfg(target_arch = "aarch64")]
                        if let Some(batch) = q4k_sdot21.as_ref() {
                            bank.project_q4_k_sdot21_serial(
                                first_row,
                                batch,
                                token,
                                token_rows[token],
                                dst,
                            );
                            continue;
                        }
                        #[cfg(target_arch = "aarch64")]
                        if let Some(batch) = q4k_factored.as_ref() {
                            bank.project_q4_k_factored_serial(
                                first_row,
                                batch,
                                token,
                                token_rows[token],
                                dst,
                            );
                            continue;
                        }
                        bank.project_serial(first_row, token_rows[token], dst);
                    }
                };
                if let Some(spmd) = spmd {
                    let next = std::sync::atomic::AtomicUsize::new(0);
                    spmd.dispatch_workers(total_tasks, &|_| {
                        loop {
                            let idx = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            if idx >= total_tasks {
                                break;
                            }
                            run_task(idx);
                        }
                    });
                } else if explicit_rayon {
                    (0..total_tasks).into_par_iter().for_each(run_task);
                } else {
                    crate::task_runtime::for_each_range(total_tasks, 1, |start, end| {
                        for idx in start..end {
                            run_task(idx);
                        }
                    });
                }
            }
            return Ok(());
        }
        if !has_duplicates {
            for (token, outputs) in output.chunks_exact_mut(l.selections * l.n).enumerate() {
                let activation = rows.get(token)?;
                for (selection, row) in outputs.chunks_exact_mut(l.n).enumerate() {
                    let expert = routes[token * l.selections + selection];
                    #[cfg(test)]
                    tests::record_unique_fragment(
                        &witness,
                        tests::UniqueDispatch::Serial,
                        (token * l.selections + selection) * l.n,
                        row.len(),
                    );
                    bank.project(expert * l.n, activation, row);
                }
            }
            return Ok(());
        }
        let mut start = 0;
        while start < order.len() {
            let expert = routes[order[start]];
            let mut end = start + 1;
            while end < order.len() && routes[order[end]] == expert {
                end += 1;
            }
            let occurrences = &order[start..end];
            if let [occurrence] = *occurrences {
                let activation = rows.get(occurrence / l.selections)?;
                bank.project(
                    expert * l.n,
                    activation,
                    &mut output[occurrence * l.n..(occurrence + 1) * l.n],
                );
            } else {
                let width = bank.block_width();
                for column in 0..l.n {
                    for &occurrence in occurrences {
                        output[occurrence * l.n + column] = 0.0;
                    }
                    for block in 0..l.k / width {
                        let weights = bank.decode_block(expert * l.n + column, block, values);
                        let offset = block * width;
                        for &occurrence in occurrences {
                            let activation = rows.get(occurrence / l.selections)?;
                            let out = &mut output[occurrence * l.n + column];
                            let mut sum = *out;
                            for (&a, &weight) in
                                activation[offset..offset + width].iter().zip(weights)
                            {
                                sum += a * weight;
                            }
                            *out = sum;
                        }
                    }
                }
            }
            start = end;
        }
        Ok(())
    }
}

impl Kernel for Packed {
    fn supports_strided_input(&self, index: usize) -> bool {
        matches!(index, 0 | 2)
    }
    fn workspace_requirement(
        &self,
        inputs: &[TensorMetadata<'_>],
        outputs: &[OutputMetadata<'_>],
    ) -> Result<WorkspacePreparation> {
        let l = packed_group_slot_metadata_layout(&self.metadata, inputs, outputs)?;
        if l.lanes == 0 {
            Ok(WorkspacePreparation::Ready(WorkspaceRequirement::NONE))
        } else if l.k == 0 {
            Ok(WorkspacePreparation::Ready(
                Self::plan(l, 0, inputs[0].shape.len() == 3)?.requirement(),
            ))
        } else {
            // Shape/dtype cannot prove final-origin alignment or row strides.
            let slots = if inputs[0].shape.len() == 3 {
                inputs[0].shape[1]
            } else {
                1
            };
            Self::plan(
                l,
                self.row_elements(l.k, l, slots)?,
                inputs[0].shape.len() == 3,
            )?;
            Ok(WorkspacePreparation::Deferred)
        }
    }
    fn workspace_requirement_for_execution(
        &self,
        inputs: &[TensorView],
        outputs: &[TensorMut],
        metadata: &[TensorMetadata<'_>],
        facts: &[OutputMetadata<'_>],
        _: Option<WorkspacePreparation>,
    ) -> Result<WorkspaceExecutionPreparation> {
        let l = packed_group_slot_metadata_layout(&self.metadata, metadata, facts)?;
        if inputs.len() != metadata.len()
            || inputs.iter().zip(metadata).any(|(view, meta)| {
                view.dtype != meta.dtype
                    || view.shape != meta.shape
                    || (!view.is_absent() != meta.present && !view.shape.contains(&0))
            })
        {
            return Err(error(
                "input views differ from workspace metadata; refresh metadata for the actual bindings",
            ));
        }
        if !outputs.is_empty() {
            packed_group_slot_layout(&self.metadata, inputs, outputs)?;
        }
        if l.lanes == 0 {
            return Ok(WorkspaceExecutionPreparation::Ready(
                WorkspaceRequirement::NONE,
            ));
        }
        let row_elements = if l.k == 0 {
            validate_float_host_storage(PACKED_OP, "X", &inputs[0])?;
            0
        } else {
            let snapshot = Rows::new(PACKED_OP, "X", &inputs[0])?.scratch_len();
            let slots = if inputs[0].shape.len() == 3 {
                inputs[0].shape[1]
            } else {
                1
            };
            self.row_elements(snapshot, l, slots)?
        };
        let per_route = inputs[0].shape.len() == 3;
        let mut requirement = Self::plan(l, row_elements, per_route)?.requirement();
        if !per_route
            && self.integer.is_none()
            && let Some(tile) = tiles::Plan::fit(
                l,
                row_elements,
                requirement.capacity.minimum() as usize,
                usize::MAX,
            )?
        {
            requirement.capacity = nxrt_ep_api::CapacityRange::new(
                requirement.capacity.minimum(),
                tile.workspace.requirement().capacity.minimum(),
            )
            .expect("snapshot tiles extend the original minimum");
        }
        Ok(WorkspaceExecutionPreparation::Ready(requirement))
    }
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        self.run(inputs, outputs, None)
    }
    fn execute_in_context(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        kernel_execution_context: nxrt_ep_api::resources::KernelExecutionContext<'_>,
    ) -> Result<()> {
        let workspace = kernel_execution_context.workspace();

        self.run(inputs, outputs, workspace)
    }
}

#[cfg(test)]
mod tests;
