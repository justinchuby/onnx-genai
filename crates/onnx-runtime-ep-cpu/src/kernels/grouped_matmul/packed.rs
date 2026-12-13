//! One admitted operation lane for packed grouped output, X rows and routes.
use super::RouteSource;
use crate::{
    kernels::{
        host_rows::{Rows, TileRows},
        packed_projection::{DotFormat, quantize_activation_block},
        typed_workspace::ValueIndexWorkspace,
    },
    strided::validate_host_storage,
};
use onnx_runtime_ep_api::{
    DevicePtr, EpError, Kernel, OutputMetadata, Result, TensorMetadata, TensorMut, TensorView,
    WorkspaceExecutionPreparation, WorkspacePreparation, WorkspaceRequirement, WorkspaceView,
    packed_routed::{GroupLayout, packed_group_slot_layout, packed_group_slot_metadata_layout},
};
use onnx_runtime_ir::{
    dequantize_packed::Metadata, packed_routed::Op, quantized_grouped::PACKED_OP,
};
mod tiles;

pub(super) struct Packed {
    pub(super) skip_minus_one: bool,
    pub(super) q8: Option<DotFormat>,
    pub(super) metadata: Metadata,
}
fn error(detail: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("{PACKED_OP}: {detail}"))
}
impl Packed {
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
        validate_host_storage::<f32>(PACKED_OP, "Y", &view)?;
        let rows = if l.k == 0 {
            validate_host_storage::<f32>(PACKED_OP, "X", &x[0])?;
            None
        } else {
            Some(Rows::new(PACKED_OP, "X", &x[0])?)
        };
        let row_elements = rows.as_ref().map_or(0, Rows::scratch_len);
        let slots = match x[0].shape {
            [_, slots, _] => Some(*slots),
            _ => None,
        };
        let baseline = Self::plan(l, row_elements, slots.is_some())?;
        let tiled = if slots.is_some() || self.q8.is_some() {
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
            && self.q8.is_none()
            && !self.skip_minus_one
            && tiled.is_none()
            && {
                let r = |v: &TensorView<'_>| {
                    let s = v.data_ptr::<u8>() as usize;
                    s..s.saturating_add(v.byte_size())
                };
                crate::dtype::output_direct_write_eligible(
                    &y[0],
                    l.lanes,
                    &[r(&x[0]), r(&x[1]), r(&x[2])],
                )
            };
        if direct_eligible {
            let rows = rows.expect("checked rows.is_some()");
            // SAFETY: `plan.with_indices_only` validates the complete workspace
            // binding before touching `indices`, and `output_direct_write_eligible`
            // proved `y[0]` is a live contiguous Host f32 buffer disjoint from
            // `x[0..3]`. `routes` is validated before writing a byte to `y[0]`.
            return unsafe {
                plan.with_indices_only(workspace, |indices| {
                    let (routes, order) = indices.split_at_mut(l.routes);
                    route_source
                        .copy_with_skip(l.groups, routes, false)
                        .map_err(|e| error(format!("group_indices input 2: {e}")))?;
                    let bank = bank.read();
                    let output =
                        std::slice::from_raw_parts_mut(y[0].data_ptr_mut::<f32>(), l.lanes);
                    let mut values = [0f32; 256];
                    if let Some(slots) = slots {
                        let work = routes.len().saturating_mul(l.n).saturating_mul(l.k);
                        if work >= 64 * 1024 && rayon::current_num_threads() > 1 {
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
                if let Some(rows) = rows {
                    let bank = bank.read();
                    if let Some(format) = self.q8 {
                        Self::compute_q8(
                            l,
                            &bank,
                            &rows,
                            row_scratch,
                            routes,
                            slots.unwrap_or(1),
                            format,
                            output,
                        )?;
                        return crate::dtype::write_dense(&mut y[0], output)
                            .map_err(|e| error(format!("Y publication: {e}")));
                    }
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
                crate::dtype::write_dense(&mut y[0], output)
                    .map_err(|e| error(format!("Y publication: {e}")))
            })
        }
    }
}
impl Packed {
    #[allow(clippy::too_many_arguments)]
    fn compute_q8(
        layout: GroupLayout,
        bank: &crate::kernels::packed_bank::Bank<'_>,
        rows: &Rows<'_>,
        row_scratch: &mut [f32],
        routes: &[usize],
        slots: usize,
        format: DotFormat,
        output: &mut [f32],
    ) -> Result<()> {
        let mut packed = [0; 34];
        for (route, (&expert, out)) in routes
            .iter()
            .zip(output.chunks_exact_mut(layout.n))
            .enumerate()
        {
            if expert == usize::MAX {
                continue;
            }
            let token = route / layout.selections;
            let slot = (route % layout.selections) % slots;
            let row = token * slots + slot;
            let activation = rows.get(row, row_scratch)?;
            for (block, values) in activation.chunks_exact(32).enumerate() {
                quantize_activation_block(values, &mut packed, row, block)?;
                for (column, sum) in out.iter_mut().enumerate() {
                    let feature = expert * layout.n + column;
                    *sum += format.scaled_dot(
                        bank.encoded_block(feature, block),
                        &packed,
                        feature,
                        block,
                    )?;
                }
            }
        }
        Ok(())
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
        for (index, slot) in order.iter_mut().enumerate() {
            *slot = index;
        }
        order.sort_unstable_by_key(|&index| routes[index]);
        let has_duplicates = order
            .windows(2)
            .any(|pair| routes[pair[0]] == routes[pair[1]]);
        let work = routes.len().saturating_mul(l.n).saturating_mul(l.k);
        if work >= 64 * 1024 && rayon::current_num_threads() > 1 {
            let tokens = routes.len() / l.selections;
            let mut activations = Vec::with_capacity(tokens);
            for token in 0..tokens {
                activations.push(rows.get(token)?);
            }
            #[cfg(target_arch = "aarch64")]
            let mut q4k_sdot21_storage = crate::kernels::packed_bank::Split21Q4kBatch::new();
            #[cfg(target_arch = "aarch64")]
            let q4k_sdot21 =
                (bank.is_q4_k() && l.n >= 16 && q4k_sdot21_storage.prepare_into(&activations))
                    .then_some(&q4k_sdot21_storage);
            #[cfg(target_arch = "aarch64")]
            let q4k_factored = if q4k_sdot21.is_none() && bank.is_q4_k() && l.n >= 16 {
                crate::kernels::packed_bank::FactoredQ4kBatch::prepare(&activations)
            } else {
                None
            };
            if !has_duplicates {
                if let Some(spmd) = crate::decode_spmd::pools() {
                    spmd.dispatch_output_rows_indexed(output, 8, &|_worker, start, mut dst| {
                        let mut pos = start;
                        while !dst.is_empty() {
                            let route = pos / l.n;
                            let col_off = pos % l.n;
                            let take = (l.n - col_off).min(dst.len());
                            let (head, tail) = dst.split_at_mut(take);
                            let token = route / l.selections;
                            let expert = routes[route];
                            #[cfg(target_arch = "aarch64")]
                            if let Some(batch) = q4k_sdot21.as_ref() {
                                bank.project_q4_k_sdot21_serial(
                                    expert * l.n + col_off,
                                    batch,
                                    token,
                                    activations[token],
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
                                    activations[token],
                                    head,
                                );
                                pos += take;
                                dst = tail;
                                continue;
                            }
                            bank.project_serial(expert * l.n + col_off, activations[token], head);
                            pos += take;
                            dst = tail;
                        }
                    });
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
                    output
                        .par_chunks_mut(flat_chunk)
                        .enumerate()
                        .for_each(|(task, dst)| {
                            let route = task / chunks_per_route;
                            let col_off = (task % chunks_per_route) * flat_chunk;
                            let token = route / l.selections;
                            let expert = routes[route];
                            #[cfg(target_arch = "aarch64")]
                            if let Some(batch) = q4k_sdot21.as_ref() {
                                bank.project_q4_k_sdot21_serial(
                                    expert * l.n + col_off,
                                    batch,
                                    token,
                                    activations[token],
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
                                    activations[token],
                                    dst,
                                );
                                return;
                            }
                            bank.project_serial(expert * l.n + col_off, activations[token], dst);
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

                let col_chunk = if l.n >= 64 { 64 } else { l.n };
                let col_tiles = l.n.div_ceil(col_chunk);
                let mut tasks: Vec<(usize, usize, usize, usize, usize)> = Vec::new();
                let mut start = 0;
                while start < order.len() {
                    let expert = routes[order[start]];
                    let mut end = start + 1;
                    while end < order.len() && routes[order[end]] == expert {
                        end += 1;
                    }
                    for tile in 0..col_tiles {
                        let col_off = tile * col_chunk;
                        let take = (l.n - col_off).min(col_chunk);
                        tasks.push((expert, start, end, col_off, take));
                    }
                    start = end;
                }
                let out_ptr = SendMutPtr(output.as_mut_ptr());
                let order_ref: &[usize] = &*order;
                let run_task = |task_idx: usize| {
                    let (expert, start, end, col_off, take) = tasks[task_idx];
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
                                activations[token],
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
                                activations[token],
                                dst,
                            );
                            continue;
                        }
                        bank.project_serial(first_row, activations[token], dst);
                    }
                };
                if let Some(spmd) = crate::decode_spmd::pools() {
                    let next = std::sync::atomic::AtomicUsize::new(0);
                    let total = tasks.len();
                    let workers = spmd.total_workers().min(total);
                    spmd.dispatch_index_tasks(workers, &|_| {
                        loop {
                            let idx = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            if idx >= total {
                                break;
                            }
                            run_task(idx);
                        }
                    });
                } else {
                    (0..tasks.len()).into_par_iter().for_each(run_task);
                }
            }
            return Ok(());
        }
        if !has_duplicates {
            for (token, outputs) in output.chunks_exact_mut(l.selections * l.n).enumerate() {
                let activation = rows.get(token)?;
                for (selection, row) in outputs.chunks_exact_mut(l.n).enumerate() {
                    let expert = routes[token * l.selections + selection];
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
            Self::plan(l, l.k, inputs[0].shape.len() == 3)?;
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
            validate_host_storage::<f32>(PACKED_OP, "X", &inputs[0])?;
            0
        } else {
            Rows::new(PACKED_OP, "X", &inputs[0])?.scratch_len()
        };
        let per_route = inputs[0].shape.len() == 3;
        let mut requirement = Self::plan(l, row_elements, per_route)?.requirement();
        if !per_route
            && self.q8.is_none()
            && let Some(tile) = tiles::Plan::fit(
                l,
                row_elements,
                requirement.capacity.minimum() as usize,
                usize::MAX,
            )?
        {
            requirement.capacity = onnx_runtime_ep_api::CapacityRange::new(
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
        kernel_execution_context: onnx_runtime_ep_api::resources::KernelExecutionContext<'_>,
    ) -> Result<()> {
        let workspace = kernel_execution_context.workspace();

        self.run(inputs, outputs, workspace)
    }
}

#[cfg(test)]
mod tests;
