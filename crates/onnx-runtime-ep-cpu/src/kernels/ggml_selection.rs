use std::borrow::Cow;
use std::cmp::Ordering;
use std::mem::MaybeUninit;

use onnx_runtime_ep_api::{EpError, Kernel, KernelFactory, Result, TensorMut, TensorView};
use onnx_runtime_ir::{DataType, Node, ai_ggml::selection::Selection};

use crate::dtype::{
    output_direct_write_eligible_typed, slice_byte_range, to_dense_f32_widen, validate_host_output,
    write_dense,
};

const MIN_PARALLEL_SELECT_ELEMS: usize = if cfg!(miri) { 64 } else { 16 * 1024 };
const SELECT_TASK_WORK_ELEMS: usize = if cfg!(miri) { 16 } else { 8 * 1024 };
const MAX_PARALLEL_SELECT_SCRATCH_BYTES: usize = 4 * 1024 * 1024;

pub(super) struct Factory;

fn invalid(detail: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("ggml row selection: {detail}"))
}

impl KernelFactory for Factory {
    fn create(&self, node: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(SelectionKernel(
            Selection::from_node(node).map_err(invalid)?,
        )))
    }
}

struct SelectionKernel(Selection);

#[inline]
fn select_row_into(
    row: &[f32],
    k: usize,
    descending: bool,
    candidates: &mut [usize],
    dst: &mut [MaybeUninit<i32>],
) {
    let width = row.len();
    for (i, slot) in candidates.iter_mut().enumerate() {
        *slot = i;
    }
    let compare = |&a: &usize, &b: &usize| {
        let (x, y) = (row[a], row[b]);
        let order = match (x.is_nan(), y.is_nan()) {
            (true, true) => Ordering::Equal,
            (true, false) => Ordering::Greater,
            (false, true) => Ordering::Less,
            (false, false) if descending => y.partial_cmp(&x).unwrap_or(Ordering::Equal),
            (false, false) => x.partial_cmp(&y).unwrap_or(Ordering::Equal),
        };
        order.then_with(|| a.cmp(&b))
    };
    if k < width {
        candidates.select_nth_unstable_by(k, compare);
    }
    candidates[..k].sort_unstable_by(compare);
    for (slot, &idx) in dst.iter_mut().zip(&candidates[..k]) {
        slot.write(idx as i32);
    }
}

impl Kernel for SelectionKernel {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let ([x], [out]) = (inputs, outputs) else {
            return Err(invalid("bind one FLOAT input and one INT32 index output"));
        };
        x.validate()?;
        if !x.device.is_host_accessible() {
            return Err(EpError::InvalidTensorView {
                reason: format!(
                    "ggml row selection: input 0 is on non-host device {:?}; transfer it to CPU first",
                    x.device
                ),
            });
        }
        validate_host_output("ggml row selection", out)?;
        let shape = self.0.output_shape(x.dtype, x.shape).map_err(invalid)?;
        if out.dtype != DataType::Int32 || out.shape != shape {
            return Err(invalid(format!("bind INT32 indices with shape {shape:?}")));
        }
        let width = x.shape[shape.len() - 1];
        let k = shape[shape.len() - 1];
        if k == 0 || shape.contains(&0) {
            return Ok(());
        }
        if width == 0 {
            return Err(invalid("cannot select from zero-width rows"));
        }
        if i32::try_from(width - 1).is_err() {
            return Err(invalid(format!(
                "row width {width} exceeds INT32 index range"
            )));
        }
        let row_count = onnx_runtime_ir::checked_numel(&x.shape[..x.shape.len() - 1])
            .ok_or_else(|| invalid("input row count overflows usize"))?;
        let total_out = row_count
            .checked_mul(k)
            .ok_or_else(|| invalid("selected index count overflows usize"))?;
        let total_in = row_count
            .checked_mul(width)
            .ok_or_else(|| invalid("input element count overflows usize"))?;
        let descending = self.0.descending;

        let mut staged: Vec<i32> = Vec::new();
        let direct_out;
        {
            let values = to_dense_f32_widen("ggml row selection", x)?;
            let slice: &[f32] = &values;
            let mut read_ranges = Vec::with_capacity(1);
            if let Cow::Borrowed(s) = &values {
                read_ranges.push(slice_byte_range(s));
            }
            #[cfg(target_endian = "little")]
            {
                direct_out =
                    output_direct_write_eligible_typed::<i32>(out, total_out, &read_ranges);
            }
            #[cfg(not(target_endian = "little"))]
            {
                let _ = &read_ranges;
                direct_out = false;
            }
            let fill = |dst: &mut [MaybeUninit<i32>]| -> Result<()> {
                let can_parallel = row_count >= 2
                    && total_in >= MIN_PARALLEL_SELECT_ELEMS
                    && crate::task_runtime::caller_has_standard_fp_mode();
                if can_parallel {
                    let min_rows = (SELECT_TASK_WORK_ELEMS / width.max(1)).clamp(1, row_count);
                    let max_tasks = (row_count / min_rows).min(crate::task_runtime::width().max(1));
                    let row_scratch_bytes = width.checked_mul(std::mem::size_of::<usize>());
                    let task_cap = row_scratch_bytes
                        .filter(|&b| b > 0)
                        .map(|b| MAX_PARALLEL_SELECT_SCRATCH_BYTES / b)
                        .unwrap_or(0);
                    let tasks = max_tasks.min(task_cap);
                    if tasks >= 2
                        && let Some(total_scratch) = tasks.checked_mul(width)
                    {
                        #[expect(
                            clippy::slow_vector_initialization,
                            reason = "fallible try_reserve_exact avoids aborting on OOM"
                        )]
                        let mut scratch = Vec::<usize>::new();
                        if scratch.try_reserve_exact(total_scratch).is_ok() {
                            scratch.resize(total_scratch, 0);
                            let rows_per_task = row_count.div_ceil(tasks);
                            let dst_sync = crate::strided::SyncMutPtr(dst.as_mut_ptr());
                            crate::task_runtime::chunk_runs_mut(
                                &mut scratch,
                                width,
                                1,
                                |first_slot, buf| {
                                    let _fp = crate::task_runtime::StandardFpModeGuard::enter();
                                    let slot_count = buf.len() / width;
                                    let scratch_row = &mut buf[..width];
                                    let start_row = (first_slot * rows_per_task).min(row_count);
                                    let end_row =
                                        ((first_slot + slot_count) * rows_per_task).min(row_count);
                                    for r in start_row..end_row {
                                        // SAFETY: `start_row..end_row` partitions `0..row_count`
                                        // strictly disjointly across tasks.
                                        let out_row = unsafe {
                                            std::slice::from_raw_parts_mut(
                                                dst_sync.as_ptr().add(r * k),
                                                k,
                                            )
                                        };
                                        select_row_into(
                                            &slice[r * width..(r + 1) * width],
                                            k,
                                            descending,
                                            scratch_row,
                                            out_row,
                                        );
                                    }
                                },
                            );
                            return Ok(());
                        }
                    }
                }
                let mut candidates = Vec::new();
                candidates
                    .try_reserve_exact(width)
                    .map_err(|_| invalid("cannot allocate row indices; reduce the row width"))?;
                candidates.resize(width, 0);
                for (row, out_row) in slice.chunks_exact(width).zip(dst.chunks_exact_mut(k)) {
                    select_row_into(row, k, descending, &mut candidates, out_row);
                }
                Ok(())
            };

            if direct_out {
                // SAFETY: disjoint aligned contiguous host INT32 output of `total_out` slots.
                let dst = unsafe {
                    std::slice::from_raw_parts_mut(
                        out.data_ptr_mut::<MaybeUninit<i32>>(),
                        total_out,
                    )
                };
                fill(dst)?;
            } else {
                staged.try_reserve_exact(total_out).map_err(|_| {
                    invalid("cannot allocate selected indices; reduce the output shape")
                })?;
                fill(&mut staged.spare_capacity_mut()[..total_out])?;
                // SAFETY: `fill` initialized all `total_out` slots.
                unsafe { staged.set_len(total_out) };
            }
        }
        if direct_out {
            Ok(())
        } else {
            write_dense(out, &staged)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use onnx_runtime_ep_api::{DevicePtr, DevicePtrMut};
    use onnx_runtime_ir::DeviceId;

    #[test]
    fn ggml_selection_direct_uninit_parallel_and_host_miri() {
        let rows = if cfg!(miri) { 8usize } else { 512usize };
        let width = if cfg!(miri) { 12usize } else { 64usize };
        let k = 4usize;
        let data: Vec<f32> = (0..rows * width)
            .map(|i| match i {
                3 => f32::NAN,
                5 => -0.0,
                6 => 0.0,
                _ => ((i * 17) % 23) as f32 - 11.0,
            })
            .collect();
        let shape = [rows, width];
        let strides = [width as i64, 1];
        let out_shape = [rows, k];
        let out_strides = [k as i64, 1];
        let mut uninit = vec![MaybeUninit::<i32>::uninit(); rows * k];
        let iv = TensorView::new(
            DevicePtr(data.as_ptr().cast()),
            DataType::Float32,
            &shape,
            &strides,
            DeviceId::cpu(),
        );
        let ov = TensorMut::new(
            DevicePtrMut(uninit.as_mut_ptr().cast()),
            DataType::Int32,
            &out_shape,
            &out_strides,
            DeviceId::cpu(),
        );
        let mut node = Node::new(
            onnx_runtime_ir::NodeId(0),
            "TopK",
            vec![Some(onnx_runtime_ir::ValueId(0))],
            vec![onnx_runtime_ir::ValueId(1)],
        );
        node.attributes
            .insert("k".into(), onnx_runtime_ir::Attribute::Int(k as i64));
        let kernel = SelectionKernel(Selection::from_node(&node).unwrap());
        assert!(!kernel.uses_workspace());
        kernel.execute(&[iv], &mut [ov]).unwrap();
        let got: Vec<i32> = uninit
            .into_iter()
            .map(|s| unsafe { s.assume_init() })
            .collect();
        // Verify row 0 order: descending, NaN sorts last, ties by lower index.
        let mut ref_idx: Vec<usize> = (0..width).collect();
        ref_idx.sort_by(|&a, &b| {
            let (x, y) = (data[a], data[b]);
            let ord = match (x.is_nan(), y.is_nan()) {
                (true, true) => Ordering::Equal,
                (true, false) => Ordering::Greater,
                (false, true) => Ordering::Less,
                (false, false) => y.partial_cmp(&x).unwrap_or(Ordering::Equal),
            };
            ord.then_with(|| a.cmp(&b))
        });
        let want0: Vec<i32> = ref_idx[..k].iter().map(|&i| i as i32).collect();
        assert_eq!(&got[..k], want0.as_slice());

        // Non-host input rejected even when k == 0.
        let gpu_in = TensorView::new(
            DevicePtr(std::ptr::NonNull::<f32>::dangling().as_ptr().cast()),
            DataType::Float32,
            &[2, 4],
            &[4, 1],
            DeviceId::cuda(0),
        );
        let mut host_out = [0i32; 0];
        let ov0 = TensorMut::new(
            DevicePtrMut(host_out.as_mut_ptr().cast()),
            DataType::Int32,
            &[2, 0],
            &[0, 1],
            DeviceId::cpu(),
        );
        let mut node0 = Node::new(
            onnx_runtime_ir::NodeId(1),
            "TopK",
            vec![Some(onnx_runtime_ir::ValueId(0))],
            vec![onnx_runtime_ir::ValueId(1)],
        );
        node0
            .attributes
            .insert("k".into(), onnx_runtime_ir::Attribute::Int(0));
        assert!(
            SelectionKernel(Selection::from_node(&node0).unwrap())
                .execute(&[gpu_in], &mut [ov0])
                .is_err()
        );
    }
}
