use std::borrow::Cow;
use std::mem::MaybeUninit;
#[cfg(test)]
use std::sync::atomic::{AtomicUsize, Ordering};

use onnx_runtime_ep_api::{EpError, Kernel, KernelFactory, Result, TensorMut, TensorView, det};
use onnx_runtime_ir::Node;

use crate::dtype::{
    NumericElem, output_direct_write_eligible_typed, slice_byte_range, to_dense_borrowed,
    validate_host_output, write_dense,
};

#[cfg(not(miri))]
const MIN_PARALLEL_DET_WORK: usize = 8 * 1024;
#[cfg(miri)]
const MIN_PARALLEL_DET_WORK: usize = 16;

#[cfg(not(miri))]
const DET_TASK_WORK: usize = 4 * 1024;
#[cfg(miri)]
const DET_TASK_WORK: usize = 8;

/// Upper bound on total fallibly pre-allocated parallel f64 scratch across chunks (16 MiB).
const MAX_PARALLEL_DET_SCRATCH_ELEMS: usize = 2 * 1024 * 1024;

#[cfg(test)]
static PARALLEL_DET_NATIVE_DISPATCHES: AtomicUsize = AtomicUsize::new(0);

#[inline]
fn record_parallel_det_dispatch(backend: crate::task_runtime::Backend) {
    #[cfg(test)]
    if backend == crate::task_runtime::Backend::Native {
        PARALLEL_DET_NATIVE_DISPATCHES.fetch_add(1, Ordering::Relaxed);
    }
    #[cfg(not(test))]
    let _ = backend;
}

pub struct Factory;

impl KernelFactory for Factory {
    fn create(&self, node: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(Det(node.version.unwrap_or(11))))
    }
}

struct Det(i64);

trait DetElem: NumericElem + Copy + Send + Sync {
    fn widen(self) -> f64;
    fn narrow(value: f64) -> Self;
}

macro_rules! det_elem {
    ($ty:ty, $widen:expr, $narrow:expr) => {
        impl DetElem for $ty {
            fn widen(self) -> f64 {
                ($widen)(self)
            }
            fn narrow(value: f64) -> Self {
                ($narrow)(value)
            }
        }
    };
}
det_elem!(f64, |v| v, |v| v);
det_elem!(f32, f64::from, |v| v as f32);
det_elem!(half::f16, half::f16::to_f64, half::f16::from_f64);
det_elem!(half::bf16, half::bf16::to_f64, half::bf16::from_f64);

impl Kernel for Det {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let geometry = det::validate(inputs, outputs, self.0)?;
        let input = &inputs[0];
        let output = &mut outputs[0];
        input.validate()?;
        if !input.device.is_host_accessible() || !output.device.is_host_accessible() {
            return Err(EpError::KernelFailed(format!(
                "CPU Det: expected host-accessible input and output, got {:?} and {:?}; explicitly transfer to CPU",
                input.device, output.device
            )));
        }
        validate_host_output("Det", output)?;
        crate::dispatch_float!(input.dtype, "Det", T => run::<T>(input, output, geometry))
    }

    fn supports_strided_input(&self, _: usize) -> bool {
        true
    }
}

fn run<T: DetElem>(
    input: &TensorView,
    output: &mut TensorMut,
    geometry: det::Geometry,
) -> Result<()> {
    match (geometry.batch, geometry.order) {
        (0, _) => Ok(()),
        (batch, 0) => {
            let one = T::narrow(1.0);
            if output_direct_write_eligible_typed::<T>(output, batch, &[]) {
                // SAFETY: `output_direct_write_eligible_typed` proved aligned,
                // contiguous host storage of `batch` writable `T`s.
                let dst = unsafe {
                    std::slice::from_raw_parts_mut(output.data_ptr_mut::<MaybeUninit<T>>(), batch)
                };
                for slot in dst.iter_mut() {
                    slot.write(one);
                }
                return Ok(());
            }
            let mut staged = Vec::new();
            staged.try_reserve_exact(batch).map_err(|_| {
                EpError::KernelFailed(format!(
                    "Det: failed to allocate {batch} output elements; reduce batch size"
                ))
            })?;
            staged.resize(batch, one);
            write_dense(output, &staged)
        }
        (batch, 1) => {
            let mut staged: Vec<T> = Vec::new();
            let direct;
            {
                let dense = to_dense_borrowed::<T>("Det", input)?;
                let mut read_ranges = Vec::with_capacity(1);
                if let Cow::Borrowed(s) = &dense {
                    read_ranges.push(slice_byte_range(s));
                }
                direct = output_direct_write_eligible_typed::<T>(output, batch, &read_ranges);
                if direct {
                    // SAFETY: disjoint aligned contiguous host storage of `batch` `T`s.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            dense.as_ptr(),
                            output.data_ptr_mut::<T>(),
                            batch,
                        );
                    }
                } else {
                    staged = dense.into_owned();
                }
            }
            if direct {
                Ok(())
            } else {
                write_dense(output, &staged)
            }
        }
        (batch, n) => {
            let mat_elems = geometry.matrix_elements;
            let mut staged: Vec<T> = Vec::new();
            let direct;
            {
                let dense_cow = to_dense_borrowed::<T>("Det", input)?;
                let mut read_ranges = Vec::with_capacity(1);
                if let Cow::Borrowed(s) = &dense_cow {
                    read_ranges.push(slice_byte_range(s));
                }
                direct = output_direct_write_eligible_typed::<T>(output, batch, &read_ranges);
                let dense: &[T] = &dense_cow;
                let per_mat_work = mat_elems.saturating_mul(n).max(1);
                let total_work = batch.saturating_mul(per_mat_work);

                let compute_into = |dst: &mut [MaybeUninit<T>]| -> Result<()> {
                    if batch >= 2
                        && total_work >= MIN_PARALLEL_DET_WORK
                        && crate::task_runtime::caller_has_standard_fp_mode()
                    {
                        let chunk_batches = (DET_TASK_WORK / per_mat_work).clamp(1, batch);
                        let num_chunks = batch.div_ceil(chunk_batches);
                        if num_chunks >= 2
                            && let Some(total_scratch) = num_chunks.checked_mul(mat_elems)
                            && total_scratch <= MAX_PARALLEL_DET_SCRATCH_ELEMS
                        {
                            // Fallibly pre-allocate per-chunk f64 scratch up front so
                            // worker threads never allocate or abort on OOM; if
                            // reservation fails, fall through to the single-buffer serial path.
                            let mut scratch = Vec::new();
                            if scratch.try_reserve_exact(total_scratch).is_ok() {
                                scratch.resize(total_scratch, 0.0_f64);
                                struct DetChunk<'a, T> {
                                    start_batch: usize,
                                    dst: &'a mut [MaybeUninit<T>],
                                    work: &'a mut [f64],
                                }
                                let mut jobs: Vec<DetChunk<'_, T>> = Vec::new();
                                if jobs.try_reserve_exact(num_chunks).is_ok() {
                                    for (chunk_idx, (dst_chunk, work_chunk)) in dst
                                        .chunks_mut(chunk_batches)
                                        .zip(scratch.chunks_exact_mut(mat_elems))
                                        .enumerate()
                                    {
                                        jobs.push(DetChunk {
                                            start_batch: chunk_idx * chunk_batches,
                                            dst: dst_chunk,
                                            work: work_chunk,
                                        });
                                    }
                                    let backend = crate::task_runtime::chunk_runs_mut(
                                        &mut jobs,
                                        1,
                                        1,
                                        |_, job_run| {
                                            let _fp =
                                                crate::task_runtime::StandardFpModeGuard::enter();
                                            for job in job_run.iter_mut() {
                                                for (i, slot) in job.dst.iter_mut().enumerate() {
                                                    let b = job.start_batch + i;
                                                    let matrix =
                                                        &dense[b * mat_elems..(b + 1) * mat_elems];
                                                    for (w, &src) in job.work.iter_mut().zip(matrix)
                                                    {
                                                        *w = src.widen();
                                                    }
                                                    slot.write(T::narrow(determinant(job.work, n)));
                                                }
                                            }
                                        },
                                    );
                                    record_parallel_det_dispatch(backend);
                                    return Ok(());
                                }
                            }
                        }
                    }
                    let mut work = Vec::new();
                    work.try_reserve_exact(mat_elems).map_err(|_| {
                        EpError::KernelFailed(format!(
                            "Det: failed to allocate {mat_elems}-element f64 workspace; reduce matrix order {n}"
                        ))
                    })?;
                    work.resize(mat_elems, 0.0_f64);
                    for (matrix, slot) in dense.chunks_exact(mat_elems).zip(dst.iter_mut()) {
                        for (w, &src) in work.iter_mut().zip(matrix) {
                            *w = src.widen();
                        }
                        slot.write(T::narrow(determinant(&mut work, n)));
                    }
                    Ok(())
                };

                if direct {
                    // SAFETY: disjoint aligned contiguous host storage of `batch` `T`s.
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut(
                            output.data_ptr_mut::<MaybeUninit<T>>(),
                            batch,
                        )
                    };
                    compute_into(dst)?;
                } else {
                    staged.try_reserve_exact(batch).map_err(|_| {
                        EpError::KernelFailed(format!(
                            "Det: failed to allocate {batch} output elements; reduce batch size"
                        ))
                    })?;
                    compute_into(&mut staged.spare_capacity_mut()[..batch])?;
                    // SAFETY: `compute_into` initialized all `batch` slots.
                    unsafe { staged.set_len(batch) };
                }
            }
            if direct {
                Ok(())
            } else {
                write_dense(output, &staged)
            }
        }
    }
}

fn determinant(a: &mut [f64], n: usize) -> f64 {
    if a.iter().any(|v| v.is_nan()) {
        return f64::NAN;
    }
    // Keep an independent exponent so intermediate pivot products cannot
    // overflow or underflow when the final result is representable.
    let (mut mantissa, mut exponent) = (1.0_f64, 0_i64);
    for k in 0..n {
        let mut pivot = k;
        let mut max = a[k * n + k].abs();
        for r in k + 1..n {
            let candidate = a[r * n + k].abs();
            if candidate.is_nan() {
                return f64::NAN;
            }
            if candidate > max {
                pivot = r;
                max = candidate;
            }
        }
        if max.is_nan() {
            return f64::NAN;
        }
        if max == 0.0 {
            return if mantissa.is_infinite() {
                f64::NAN
            } else {
                0.0
            };
        }
        if pivot != k {
            for c in k..n {
                a.swap(k * n + c, pivot * n + c);
            }
            mantissa = -mantissa;
        }
        let diagonal = a[k * n + k];
        if diagonal.is_infinite() {
            mantissa *= diagonal;
        } else {
            let (fraction, power) = libm::frexp(diagonal);
            let (normalized, correction) = libm::frexp(mantissa * fraction);
            mantissa = normalized;
            exponent += i64::from(power) + i64::from(correction);
        }
        for r in k + 1..n {
            let factor = a[r * n + k] / diagonal;
            if factor == 0.0 {
                continue;
            }
            for c in k + 1..n {
                a[r * n + c] -= factor * a[k * n + c];
            }
        }
    }
    libm::scalbn(mantissa, exponent.clamp(-4096, 4096) as i32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CpuExecutionProvider, kernels::testutil::Owned};
    use onnx_runtime_ep_api::ExecutionProvider;
    use onnx_runtime_ir::{DataType, NodeId, ValueId, static_shape};

    fn node() -> Node {
        Node::new(NodeId(0), "Det", vec![Some(ValueId(0))], vec![ValueId(1)])
    }

    fn execute(input: &Owned, dtype: DataType, shape: &[usize], opset: u64) -> Owned {
        let ep = CpuExecutionProvider::new().unwrap();
        let view = input.view();
        let claim = ep.supports_op(
            &node(),
            opset,
            &[static_shape(view.shape.iter().copied())],
            &[dtype],
            &[],
        );
        assert!(claim.is_supported(), "{:?}", claim.reason());
        let kernel = ep
            .get_kernel(&node(), &[view.shape.to_vec()], opset)
            .unwrap();
        let mut output = Owned::zeros(dtype, shape);
        kernel.execute(&[view], &mut [output.view_mut()]).unwrap();
        output
    }

    #[test]
    fn native_det_cpu() {
        use DataType::*;
        // Pinned ONNX test_det_2d and test_det_nd.
        let x = Owned::f32(&[2, 2], &[0., 1., 2., 3.]);
        assert_eq!(execute(&x, Float32, &[], 11).to_f32(), [-2.]);
        let x = Owned::f32(
            &[3, 2, 2],
            &[1., 2., 3., 4., 1., 2., 2., 1., 1., 3., 3., 1.],
        );
        let y = execute(&x, Float32, &[3], 22);
        for (got, want) in y.to_f32().into_iter().zip([-2., -3., -8.]) {
            assert!((got - want).abs() <= 1e-6);
        }

        let values = [0., 2., 3., 0., 1., 2., 1., 2.];
        let x = Owned::f16(&[1, 2, 2, 2], &values);
        assert_eq!(execute(&x, Float16, &[1, 2], 21).to_f16_as_f32(), [-6., 0.]);
        let x = Owned::bf16(&[1, 2, 2, 2], &values);
        assert_eq!(
            execute(&x, BFloat16, &[1, 2], 22).to_bf16_as_f32(),
            [-6., 0.]
        );

        let mut diag = [0.; 16];
        for (i, v) in [1e200, 1e200, 1e-200, 1e-200].into_iter().enumerate() {
            diag[i * 5] = v;
        }
        let x = Owned::f64(&[4, 4], &diag);
        let result = execute(&x, Float64, &[], 11).to_f64()[0];
        assert!((result - 1.0).abs() < 1e-14);
        let x = Owned::f32(&[2, 0, 0], &[]);
        assert_eq!(execute(&x, Float32, &[2], 22).to_f32(), [1., 1.]);
        let x = Owned::f32(&[0, 3, 3], &[]);
        assert!(execute(&x, Float32, &[0], 22).to_f32().is_empty());
    }

    #[test]
    fn native_det_cpu_rejects_bad_schema_and_views() {
        use DataType::*;
        let ep = CpuExecutionProvider::new().unwrap();
        for (opset, dtype, shape, reason) in [
            (10, Float32, vec![2, 2], "since opset 11"),
            (21, BFloat16, vec![2, 2], "requires opset 22"),
            (22, Int32, vec![2, 2], "Int32"),
            (22, Float32, vec![2], "rank"),
            (22, Float32, vec![2, 3], "square"),
        ] {
            let claim = ep.supports_op(&node(), opset, &[static_shape(shape)], &[dtype], &[]);
            assert!(
                claim.reason().is_some_and(|s| s.contains(reason)),
                "{claim:?}"
            );
        }
        let kernel = ep.get_kernel(&node(), &[vec![2, 2]], 21).unwrap();
        let x = Owned::bf16(&[2, 2], &[0., 1., 2., 3.]);
        let mut y = Owned::zeros(BFloat16, &[]);
        let err = kernel
            .execute(&[x.view()], &mut [y.view_mut()])
            .unwrap_err();
        assert!(err.to_string().contains("requires opset 22"), "{err}");

        let x = Owned::f32(&[2, 2], &[0., 1., 2., 3.]);
        let mut y = Owned::zeros(Float32, &[1]);
        let err = kernel
            .execute(&[x.view()], &mut [y.view_mut()])
            .unwrap_err();
        assert!(err.to_string().contains("batch shape"), "{err}");
    }

    #[test]
    fn det_parallel_uninit_aliased_and_host_miri() {
        use onnx_runtime_ep_api::{DeviceId, DevicePtr, DevicePtrMut};

        let pool_width = crate::task_runtime::testing::pool_width();
        if cfg!(miri) {
            assert!(
                pool_width >= 2,
                "parallel Det Miri test requires at least 2 task workers (got {pool_width})"
            );
        }
        let expect_native = pool_width >= 2;

        let (batch, n) = if cfg!(miri) {
            (8usize, 3usize)
        } else {
            (512usize, 4usize)
        };
        let mut data = vec![0.0f32; batch * n * n];
        for b in 0..batch {
            let scale = (b % 5 + 1) as f32;
            for i in 0..n {
                data[b * n * n + i * n + i] = if i == 0 { scale } else { 1.0 };
            }
        }
        let in_shape = [batch, n, n];
        let in_strides = [(n * n) as i64, n as i64, 1];
        let out_shape = [batch];
        let mut uninit = vec![MaybeUninit::<f32>::uninit(); batch];
        let iv = TensorView::new(
            DevicePtr(data.as_ptr().cast()),
            DataType::Float32,
            &in_shape,
            &in_strides,
            DeviceId::cpu(),
        );
        let mut ov = TensorMut::new(
            DevicePtrMut(uninit.as_mut_ptr().cast()),
            DataType::Float32,
            &out_shape,
            &[1],
            DeviceId::cpu(),
        );
        let before = PARALLEL_DET_NATIVE_DISPATCHES.load(Ordering::Relaxed);
        Det(22)
            .execute(&[iv], std::slice::from_mut(&mut ov))
            .unwrap();
        let after = PARALLEL_DET_NATIVE_DISPATCHES.load(Ordering::Relaxed);
        if expect_native {
            assert!(after > before, "Det expected Backend::Native dispatch");
        }
        for (b, slot) in uninit.iter().enumerate() {
            let got = unsafe { slot.assume_init() };
            let want = (b % 5 + 1) as f32;
            assert!((got - want).abs() <= 1e-5, "batch {b}: {got} != {want}");
        }

        // Aliased input/output must stage safely under Stacked Borrows.
        let mut alias = [0.0f32, 1.0, 2.0, 3.0];
        let ptr = alias.as_mut_ptr();
        let av = TensorView::new(
            DevicePtr(ptr.cast()),
            DataType::Float32,
            &[2, 2],
            &[2, 1],
            DeviceId::cpu(),
        );
        let mut aout = TensorMut::new(
            DevicePtrMut(ptr.cast()),
            DataType::Float32,
            &[],
            &[],
            DeviceId::cpu(),
        );
        Det(22)
            .execute(&[av], std::slice::from_mut(&mut aout))
            .unwrap();
        assert_eq!(alias[0], -2.0);

        // Reject non-host device and misaligned byte_offset on empty/direct outputs.
        let gpu_in = TensorView::new(
            DevicePtr(std::ptr::NonNull::<f32>::dangling().as_ptr().cast()),
            DataType::Float32,
            &[2, 2],
            &[2, 1],
            DeviceId::cuda(0),
        );
        assert!(
            Det(22)
                .execute(&[gpu_in], std::slice::from_mut(&mut aout))
                .is_err()
        );
        let empty_in = Owned::f32(&[0, 2, 2], &[]);
        let mut bad_empty_out = TensorMut::new(
            DevicePtrMut(std::ptr::NonNull::<u8>::dangling().as_ptr().cast()),
            DataType::Float32,
            &[0],
            &[1],
            DeviceId::cpu(),
        )
        .with_byte_offset(1);
        assert!(
            Det(22)
                .execute(&[empty_in.view()], std::slice::from_mut(&mut bad_empty_out))
                .is_err()
        );
    }
}
