use std::borrow::Cow;
use std::mem::MaybeUninit;

use onnx_runtime_ep_api::{EpError, Kernel, KernelFactory, Result, TensorMut, TensorView};
use onnx_runtime_ir::{DataType, Node, ai_ggml::reduction::Reduction};

use crate::dtype::{
    output_direct_write_eligible_typed, slice_byte_range, to_dense_f32_widen, validate_host_output,
    write_dense, write_dense_f32_narrow,
};

const MIN_PARALLEL_GGML_REDUCE_ELEMS: usize = if cfg!(miri) { 64 } else { 16 * 1024 };
const GGML_REDUCE_TASK_WORK_ELEMS: usize = if cfg!(miri) { 16 } else { 8 * 1024 };

pub(super) struct Factory;
struct Reduce(Reduction);

impl KernelFactory for Factory {
    fn create(&self, node: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        let op = Reduction::parse(&node.op_type).ok_or_else(|| {
            EpError::KernelFailed(format!(
                "unknown ggml reduction {}; use a registered reduction",
                node.op_type
            ))
        })?;
        Ok(Box::new(Reduce(op)))
    }
}

#[inline]
fn sum_row_f64(row: &[f32]) -> f64 {
    row.iter().fold(0.0_f64, |sum, &x| sum + f64::from(x))
}

#[inline]
fn argmax_row_ggml(row: &[f32]) -> i32 {
    // ggml's ordered MAX picks the right operand on equality
    // or NaN. An index is written only when it equals MAX.
    let mut max = f32::NEG_INFINITY;
    let mut idx = 0;
    for (i, &value) in row.iter().enumerate() {
        max = if max > value { max } else { value };
        if max == value {
            idx = i as i32;
        }
    }
    idx
}

impl Kernel for Reduce {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let op = self.0;
        let invalid = |detail: String| EpError::KernelFailed(format!("{}: {detail}", op.name()));
        let ([x, rest @ ..], [out]) = (inputs, outputs) else {
            return Err(invalid("bind the reduction inputs and one output".into()));
        };
        validate_host_output(op.name(), out)?;
        let (dtype, shape) = op.signature(x.dtype, x.shape).map_err(invalid)?;
        if out.dtype != dtype || out.shape != shape {
            return Err(invalid(format!(
                "bind output as {dtype:?} with shape {shape:?}"
            )));
        }
        if op == Reduction::CountEqual {
            let [y] = rest else {
                return Err(invalid("bind both INT32 inputs A and B".into()));
            };
            if y.dtype != x.dtype || y.shape != x.shape {
                return Err(invalid("bind B with the same INT32 shape as A".into()));
            }
            crate::strided::validate_host_storage::<i32>(op.name(), "A", x)?;
            crate::strided::validate_host_storage::<i32>(op.name(), "B", y)?;
            let count: i64 = {
                let a = crate::dtype::to_dense_borrowed::<i32>(op.name(), x)?;
                let b = crate::dtype::to_dense_borrowed::<i32>(op.name(), y)?;
                a.iter().zip(b.iter()).filter(|(a, b)| a == b).count() as i64
            };
            if output_direct_write_eligible_typed::<i64>(out, 1, &[]) {
                // SAFETY: aligned contiguous host INT64 output of 1 element, borrows dropped.
                unsafe {
                    out.data_ptr_mut::<MaybeUninit<i64>>()
                        .write(MaybeUninit::new(count));
                }
                return Ok(());
            }
            return write_dense(out, &[count]);
        }
        if !rest.is_empty() {
            return Err(invalid("bind one input X".into()));
        }
        let width = x.shape[x.shape.len() - 1];
        if width == 0 {
            return Err(invalid("cannot reduce zero-width rows".into()));
        }
        if op == Reduction::ArgMax && i32::try_from(width - 1).is_err() {
            return Err(invalid(format!(
                "row width {width} exceeds INT32 index range"
            )));
        }

        let row_count = onnx_runtime_ir::checked_numel(&x.shape[..x.shape.len() - 1])
            .ok_or_else(|| invalid("input row count overflows usize".into()))?;
        let total_in = row_count
            .checked_mul(width)
            .ok_or_else(|| invalid("input element count overflows usize".into()))?;
        if row_count == 0 && op != Reduction::Sum {
            x.validate()?;
            if !x.device.is_host_accessible() {
                return Err(EpError::InvalidTensorView {
                    reason: format!(
                        "{}: input 0 is on non-host device {:?}; transfer it to CPU first",
                        op.name(),
                        x.device
                    ),
                });
            }
            return Ok(());
        }

        match op {
            Reduction::Sum => {
                let sum = {
                    let values = to_dense_f32_widen(op.name(), x)?;
                    let rows = values.chunks_exact(width);
                    if x.dtype == DataType::Float32 {
                        rows.fold(0.0_f64, |sum, row| sum + sum_row_f64(row)) as f32
                    } else {
                        rows.fold(0.0_f32, |sum, row| {
                            sum + row.iter().fold(0.0_f32, |sum, &x| sum + x)
                        })
                    }
                };
                write_dense_f32_narrow(op.name(), out, &[sum])
            }
            Reduction::SumRows | Reduction::Mean => {
                let mut staged: Vec<f32> = Vec::new();
                let direct_out;
                {
                    let values = to_dense_f32_widen(op.name(), x)?;
                    let slice: &[f32] = &values;
                    let mut read_ranges = Vec::with_capacity(1);
                    if let Cow::Borrowed(s) = &values {
                        read_ranges.push(slice_byte_range(s));
                    }
                    #[cfg(target_endian = "little")]
                    {
                        direct_out =
                            output_direct_write_eligible_typed::<f32>(out, row_count, &read_ranges);
                    }
                    #[cfg(not(target_endian = "little"))]
                    {
                        let _ = &read_ranges;
                        direct_out = false;
                    }
                    let inv_width = width as f32;
                    let is_mean = op == Reduction::Mean;
                    let fill = |dst: &mut [MaybeUninit<f32>]| {
                        if row_count >= 2
                            && total_in >= MIN_PARALLEL_GGML_REDUCE_ELEMS
                            && crate::task_runtime::caller_has_standard_fp_mode()
                        {
                            let min_rows =
                                (GGML_REDUCE_TASK_WORK_ELEMS / width.max(1)).clamp(1, row_count);
                            if row_count / min_rows >= 2 {
                                crate::task_runtime::chunk_runs_mut(
                                    dst,
                                    1,
                                    min_rows,
                                    |start_row, run| {
                                        let _fp = crate::task_runtime::StandardFpModeGuard::enter();
                                        for (rel, slot) in run.iter_mut().enumerate() {
                                            let r = start_row + rel;
                                            let s = sum_row_f64(&slice[r * width..(r + 1) * width])
                                                as f32;
                                            slot.write(if is_mean { s / inv_width } else { s });
                                        }
                                    },
                                );
                                return;
                            }
                        }
                        for (row, slot) in slice.chunks_exact(width).zip(dst.iter_mut()) {
                            let s = sum_row_f64(row) as f32;
                            slot.write(if is_mean { s / inv_width } else { s });
                        }
                    };
                    if direct_out {
                        // SAFETY: disjoint aligned contiguous host FLOAT output of `row_count` slots.
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut(
                                out.data_ptr_mut::<MaybeUninit<f32>>(),
                                row_count,
                            )
                        };
                        fill(dst);
                    } else {
                        staged.try_reserve_exact(row_count).map_err(|_| {
                            invalid("cannot allocate row results; reduce the input shape".into())
                        })?;
                        fill(&mut staged.spare_capacity_mut()[..row_count]);
                        // SAFETY: `fill` initialized all `row_count` slots.
                        unsafe { staged.set_len(row_count) };
                    }
                }
                if direct_out {
                    Ok(())
                } else {
                    write_dense(out, &staged)
                }
            }
            Reduction::CumSum => {
                let mut staged: Vec<f32> = Vec::new();
                let direct_out;
                {
                    let values = to_dense_f32_widen(op.name(), x)?;
                    let slice: &[f32] = &values;
                    let mut read_ranges = Vec::with_capacity(1);
                    if let Cow::Borrowed(s) = &values {
                        read_ranges.push(slice_byte_range(s));
                    }
                    #[cfg(target_endian = "little")]
                    {
                        direct_out =
                            output_direct_write_eligible_typed::<f32>(out, total_in, &read_ranges);
                    }
                    #[cfg(not(target_endian = "little"))]
                    {
                        let _ = &read_ranges;
                        direct_out = false;
                    }
                    let fill = |dst: &mut [MaybeUninit<f32>]| {
                        if row_count >= 2
                            && total_in >= MIN_PARALLEL_GGML_REDUCE_ELEMS
                            && crate::task_runtime::caller_has_standard_fp_mode()
                        {
                            let min_rows =
                                (GGML_REDUCE_TASK_WORK_ELEMS / width.max(1)).clamp(1, row_count);
                            if row_count / min_rows >= 2 {
                                crate::task_runtime::chunk_runs_mut(
                                    dst,
                                    width,
                                    min_rows,
                                    |start_row, run| {
                                        let _fp = crate::task_runtime::StandardFpModeGuard::enter();
                                        for (rel, out_row) in
                                            run.chunks_exact_mut(width).enumerate()
                                        {
                                            let r = start_row + rel;
                                            let row = &slice[r * width..(r + 1) * width];
                                            let mut sum = row[0];
                                            out_row[0].write(sum);
                                            for (&v, slot) in row[1..].iter().zip(&mut out_row[1..])
                                            {
                                                sum += v;
                                                slot.write(sum);
                                            }
                                        }
                                    },
                                );
                                return;
                            }
                        }
                        for (row, out_row) in
                            slice.chunks_exact(width).zip(dst.chunks_exact_mut(width))
                        {
                            let mut sum = row[0];
                            out_row[0].write(sum);
                            for (&v, slot) in row[1..].iter().zip(&mut out_row[1..]) {
                                sum += v;
                                slot.write(sum);
                            }
                        }
                    };
                    if direct_out {
                        // SAFETY: disjoint aligned contiguous host FLOAT output of `total_in` slots.
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut(
                                out.data_ptr_mut::<MaybeUninit<f32>>(),
                                total_in,
                            )
                        };
                        fill(dst);
                    } else {
                        staged.try_reserve_exact(total_in).map_err(|_| {
                            invalid(
                                "cannot allocate cumulative results; reduce the input shape".into(),
                            )
                        })?;
                        fill(&mut staged.spare_capacity_mut()[..total_in]);
                        // SAFETY: `fill` initialized all `total_in` slots.
                        unsafe { staged.set_len(total_in) };
                    }
                }
                if direct_out {
                    Ok(())
                } else {
                    write_dense(out, &staged)
                }
            }
            Reduction::ArgMax => {
                let mut staged: Vec<i32> = Vec::new();
                let direct_out;
                {
                    let values = to_dense_f32_widen(op.name(), x)?;
                    let slice: &[f32] = &values;
                    let mut read_ranges = Vec::with_capacity(1);
                    if let Cow::Borrowed(s) = &values {
                        read_ranges.push(slice_byte_range(s));
                    }
                    #[cfg(target_endian = "little")]
                    {
                        direct_out =
                            output_direct_write_eligible_typed::<i32>(out, row_count, &read_ranges);
                    }
                    #[cfg(not(target_endian = "little"))]
                    {
                        let _ = &read_ranges;
                        direct_out = false;
                    }
                    let fill = |dst: &mut [MaybeUninit<i32>]| {
                        if row_count >= 2
                            && total_in >= MIN_PARALLEL_GGML_REDUCE_ELEMS
                            && crate::task_runtime::caller_has_standard_fp_mode()
                        {
                            let min_rows =
                                (GGML_REDUCE_TASK_WORK_ELEMS / width.max(1)).clamp(1, row_count);
                            if row_count / min_rows >= 2 {
                                crate::task_runtime::chunk_runs_mut(
                                    dst,
                                    1,
                                    min_rows,
                                    |start_row, run| {
                                        let _fp = crate::task_runtime::StandardFpModeGuard::enter();
                                        for (rel, slot) in run.iter_mut().enumerate() {
                                            let r = start_row + rel;
                                            slot.write(argmax_row_ggml(
                                                &slice[r * width..(r + 1) * width],
                                            ));
                                        }
                                    },
                                );
                                return;
                            }
                        }
                        for (row, slot) in slice.chunks_exact(width).zip(dst.iter_mut()) {
                            slot.write(argmax_row_ggml(row));
                        }
                    };
                    if direct_out {
                        // SAFETY: disjoint aligned contiguous host INT32 output of `row_count` slots.
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut(
                                out.data_ptr_mut::<MaybeUninit<i32>>(),
                                row_count,
                            )
                        };
                        fill(dst);
                    } else {
                        staged.try_reserve_exact(row_count).map_err(|_| {
                            invalid("cannot allocate row indices; reduce the input shape".into())
                        })?;
                        fill(&mut staged.spare_capacity_mut()[..row_count]);
                        // SAFETY: `fill` initialized all `row_count` slots.
                        unsafe { staged.set_len(row_count) };
                    }
                }
                if direct_out {
                    Ok(())
                } else {
                    write_dense(out, &staged)
                }
            }
            Reduction::CountEqual => unreachable!("validated binary path above"),
        }
    }
}

pub(super) struct RepeatBackFactory;
struct RepeatBack {
    source: Vec<usize>,
    target: Vec<usize>,
}

impl KernelFactory for RepeatBackFactory {
    fn create(&self, node: &Node, input_shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        let [source] = input_shapes else {
            return Err(repeat_back_error("bind one input X"));
        };
        let target =
            onnx_runtime_ir::ai_ggml::reduction::repeat_back_shape(node, DataType::Float32, source)
                .map_err(repeat_back_error)?;
        Ok(Box::new(RepeatBack {
            source: source.clone(),
            target,
        }))
    }
}

fn repeat_back_error(detail: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("RepeatBack: {detail}"))
}

impl Kernel for RepeatBack {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let ([x], [out]) = (inputs, outputs) else {
            return Err(repeat_back_error(
                "bind one FLOAT input X and one FLOAT output",
            ));
        };
        validate_host_output("RepeatBack", out)?;
        if x.dtype != DataType::Float32
            || out.dtype != DataType::Float32
            || x.shape != self.source
            || out.shape != self.target
        {
            return Err(repeat_back_error(format!(
                "bind FLOAT X with shape {:?} and FLOAT output with shape {:?}",
                self.source, self.target,
            )));
        }
        let elements = onnx_runtime_ir::checked_numel(&self.target)
            .ok_or_else(|| repeat_back_error("target shape overflows element count"))?;
        let values = to_dense_f32_widen("RepeatBack", x)?;
        if elements == 0 {
            return Ok(());
        }
        let source_width = self.source[self.source.len() - 1];
        let target_width = self.target[self.target.len() - 1];
        let mut result = Vec::new();
        result
            .try_reserve_exact(elements)
            .map_err(|_| repeat_back_error("cannot allocate output; reduce the target shape"))?;
        result.resize(elements, 0_f32);

        // For each output lane, source row-major order visits its repeat
        // factors in the same order as ggml's outer-to-inner repeat loops.
        for (row, values) in values.chunks_exact(source_width).enumerate() {
            let mut index = row;
            let mut offset = 0;
            let mut stride = target_width;
            for (&source, &target) in self
                .source
                .iter()
                .rev()
                .skip(1)
                .zip(self.target.iter().rev().skip(1))
            {
                offset += (index % source % target) * stride;
                stride *= target;
                index /= source;
            }
            let output = &mut result[offset..offset + target_width];
            for tile in values.chunks_exact(target_width) {
                for (acc, &x) in output.iter_mut().zip(tile) {
                    *acc += x;
                }
            }
        }
        write_dense(out, &result)
    }
}

pub(super) struct GetRowsBackFactory;
struct GetRowsBack {
    count: usize,
    shape: [usize; 2],
}

impl KernelFactory for GetRowsBackFactory {
    fn create(&self, node: &Node, input_shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        let [updates, ids] = input_shapes else {
            return Err(get_rows_back_error("bind updates DY and IDs"));
        };
        let shape = onnx_runtime_ir::ai_ggml::reduction::get_rows_back_shape(node, updates, ids)
            .map_err(get_rows_back_error)?;
        Ok(Box::new(GetRowsBack {
            count: ids[0],
            shape,
        }))
    }
}

fn get_rows_back_error(detail: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("GetRowsBack: {detail}"))
}

impl Kernel for GetRowsBack {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let ([dy, ids], [out]) = (inputs, outputs) else {
            return Err(get_rows_back_error("bind DY, IDs and DX"));
        };
        validate_host_output("GetRowsBack", out)?;
        let [rows, width] = self.shape;
        if !matches!(dy.dtype, DataType::Float32 | DataType::Float16)
            || dy.shape != [self.count, width]
            || ids.dtype != DataType::Int32
            || ids.shape != [self.count]
            || out.dtype != DataType::Float32
            || out.shape != self.shape
        {
            return Err(get_rows_back_error(format!(
                "bind FLOAT or FLOAT16 DY [{}, {width}], INT32 IDs [{}], and FLOAT DX [{rows}, {width}]",
                self.count, self.count,
            )));
        }
        crate::strided::validate_host_storage::<i32>("GetRowsBack", "IDs", ids)?;
        let ids = crate::dtype::to_dense_borrowed::<i32>("GetRowsBack", ids)?;
        if let Some((i, &id)) = ids
            .iter()
            .enumerate()
            .find(|&(_, &id)| !usize::try_from(id).is_ok_and(|row| row < rows))
        {
            return Err(get_rows_back_error(format!(
                "IDs[{i}] is {id}, expected a row in [0, {rows})"
            )));
        }
        let total = rows
            .checked_mul(width)
            .ok_or_else(|| get_rows_back_error("DX element count overflows usize"))?;
        let dy = to_dense_f32_widen("GetRowsBack", dy)?;
        if total == 0 {
            return Ok(());
        }
        let mut dx = Vec::new();
        dx.try_reserve_exact(total)
            .map_err(|_| get_rows_back_error("cannot allocate DX; reduce rows or update width"))?;
        dx.resize(total, 0.0_f32);
        for (&id, update) in ids.iter().zip(dy.chunks_exact(width)) {
            let start = id as usize * width;
            for (acc, &value) in dx[start..start + width].iter_mut().zip(update) {
                *acc += value;
            }
        }
        write_dense(out, &dx)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use onnx_runtime_ep_api::{DevicePtr, DevicePtrMut};
    use onnx_runtime_ir::DeviceId;

    #[test]
    fn ggml_reduction_direct_uninit_parallel_and_host_miri() {
        let rows = if cfg!(miri) { 8usize } else { 512usize };
        let width = if cfg!(miri) { 10usize } else { 64usize };
        let data: Vec<f32> = (0..rows * width)
            .map(|i| ((i * 11) % 19) as f32 - 9.0)
            .collect();
        let shape = [rows, width];
        let strides = [width as i64, 1];
        let iv = TensorView::new(
            DevicePtr(data.as_ptr().cast()),
            DataType::Float32,
            &shape,
            &strides,
            DeviceId::cpu(),
        );

        // 1. SumRows & Mean direct MaybeUninit<f32> + parallel.
        let rows1_shape = [rows, 1];
        let rows_shape = [rows];
        for op in [Reduction::SumRows, Reduction::Mean] {
            let kernel = Reduce(op);
            assert!(!kernel.uses_workspace());
            let mut uninit = vec![MaybeUninit::<f32>::uninit(); rows];
            let ov = TensorMut::new(
                DevicePtrMut(uninit.as_mut_ptr().cast()),
                DataType::Float32,
                &rows1_shape,
                &[1, 1],
                DeviceId::cpu(),
            );
            kernel.execute(&[iv], &mut [ov]).unwrap();
            let got: Vec<f32> = uninit
                .into_iter()
                .map(|s| unsafe { s.assume_init() })
                .collect();
            for (r, &g) in got.iter().enumerate() {
                let s = sum_row_f64(&data[r * width..(r + 1) * width]) as f32;
                let w = if op == Reduction::Mean {
                    s / width as f32
                } else {
                    s
                };
                assert_eq!(g.to_bits(), w.to_bits());
            }
        }

        // 2. CumSum direct MaybeUninit<f32> + parallel.
        let mut cs_uninit = vec![MaybeUninit::<f32>::uninit(); rows * width];
        let cs_ov = TensorMut::new(
            DevicePtrMut(cs_uninit.as_mut_ptr().cast()),
            DataType::Float32,
            &shape,
            &strides,
            DeviceId::cpu(),
        );
        Reduce(Reduction::CumSum)
            .execute(&[iv], &mut [cs_ov])
            .unwrap();
        let cs_got: Vec<f32> = cs_uninit
            .into_iter()
            .map(|s| unsafe { s.assume_init() })
            .collect();
        let mut acc = 0.0f32;
        for c in 0..width {
            acc += data[c];
            assert_eq!(cs_got[c].to_bits(), acc.to_bits());
        }

        // 3. ArgMax direct MaybeUninit<i32> + parallel.
        let mut am_uninit = vec![MaybeUninit::<i32>::uninit(); rows];
        let am_ov = TensorMut::new(
            DevicePtrMut(am_uninit.as_mut_ptr().cast()),
            DataType::Int32,
            &rows_shape,
            &[1],
            DeviceId::cpu(),
        );
        Reduce(Reduction::ArgMax)
            .execute(&[iv], &mut [am_ov])
            .unwrap();
        let am_got: Vec<i32> = am_uninit
            .into_iter()
            .map(|s| unsafe { s.assume_init() })
            .collect();
        assert_eq!(am_got[0], argmax_row_ggml(&data[..width]));

        // 4. CountEqual zero-copy borrow + direct MaybeUninit<i64>.
        let a = [1i32, 2, 3, 4];
        let b = [1i32, 9, 3, 4];
        let av = TensorView::new(
            DevicePtr(a.as_ptr().cast()),
            DataType::Int32,
            &[4],
            &[1],
            DeviceId::cpu(),
        );
        let bv = TensorView::new(
            DevicePtr(b.as_ptr().cast()),
            DataType::Int32,
            &[4],
            &[1],
            DeviceId::cpu(),
        );
        let mut ce_uninit = [MaybeUninit::<i64>::uninit(); 1];
        let ce_ov = TensorMut::new(
            DevicePtrMut(ce_uninit.as_mut_ptr().cast()),
            DataType::Int64,
            &[1],
            &[1],
            DeviceId::cpu(),
        );
        Reduce(Reduction::CountEqual)
            .execute(&[av, bv], &mut [ce_ov])
            .unwrap();
        assert_eq!(unsafe { ce_uninit[0].assume_init() }, 3);

        // 5. RepeatBack & GetRowsBack uses_workspace() == false and host output guard.
        let rb = RepeatBack {
            source: vec![2, 4],
            target: vec![1, 2],
        };
        assert!(!rb.uses_workspace());
        let grb = GetRowsBack {
            count: 2,
            shape: [3, 2],
        };
        assert!(!grb.uses_workspace());
        let mut gpu_out = TensorMut::new(
            DevicePtrMut(std::ptr::NonNull::<f32>::dangling().as_ptr().cast()),
            DataType::Float32,
            &rows1_shape,
            &[1, 1],
            DeviceId::cuda(0),
        );
        assert!(
            Reduce(Reduction::SumRows)
                .execute(&[iv], std::slice::from_mut(&mut gpu_out))
                .is_err()
        );
    }
}
