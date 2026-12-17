//! ONNX `IsNaN`: identify NaN elements in floating tensors.

use std::borrow::Cow;
use std::mem::MaybeUninit;
#[cfg(test)]
use std::sync::atomic::{AtomicUsize, Ordering};

use onnx_runtime_ep_api::{EpError, Kernel, KernelFactory, Result, TensorMut, TensorView};
use onnx_runtime_ir::{DataType, Node};

use super::{check_arity, write_dense_bytes};
use crate::dtype::{NumericElem, slice_byte_range, to_dense_borrowed, validate_host_output};

#[cfg(not(miri))]
const MIN_PARALLEL_ISNAN_ELEMS: usize = 32 * 1024;
#[cfg(miri)]
const MIN_PARALLEL_ISNAN_ELEMS: usize = 32;

#[cfg(not(miri))]
const ISNAN_TASK_WORK_ELEMS: usize = 16 * 1024;
#[cfg(miri)]
const ISNAN_TASK_WORK_ELEMS: usize = 16;

#[cfg(test)]
static PARALLEL_ISNAN_NATIVE_DISPATCHES: AtomicUsize = AtomicUsize::new(0);

#[inline]
fn record_parallel_isnan_dispatch(backend: crate::task_runtime::Backend) {
    #[cfg(test)]
    if backend == crate::task_runtime::Backend::Native {
        PARALLEL_ISNAN_NATIVE_DISPATCHES.fetch_add(1, Ordering::Relaxed);
    }
    #[cfg(not(test))]
    let _ = backend;
}

pub struct IsNaNKernel;

pub struct IsNaNFactory;

impl KernelFactory for IsNaNFactory {
    fn create(&self, _node: &Node, _shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(IsNaNKernel))
    }
}

trait NanElem: NumericElem + Copy + Send + Sync {
    fn is_nan_elem(self) -> bool;
}

macro_rules! impl_nan_elem {
    ($($t:ty),* $(,)?) => {$(
        impl NanElem for $t {
            #[inline]
            fn is_nan_elem(self) -> bool { self.is_nan() }
        }
    )*};
}
impl_nan_elem!(f32, f64, half::f16, half::bf16);

impl Kernel for IsNaNKernel {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        check_arity("IsNaN", inputs, outputs, 1, 1, 1)?;
        inputs[0].validate()?;
        if !inputs[0].device.is_host_accessible() {
            return Err(EpError::InvalidTensorView {
                reason: format!(
                    "IsNaN: input 0 is on non-host device {:?}; transfer it to CPU first",
                    inputs[0].device
                ),
            });
        }
        validate_host_output("IsNaN", &outputs[0])?;
        if outputs[0].dtype != DataType::Bool {
            return Err(EpError::KernelFailed(
                "IsNaN: output must have Bool dtype".into(),
            ));
        }
        if outputs[0].shape != inputs[0].shape {
            return Err(EpError::KernelFailed(format!(
                "IsNaN: output shape {:?} must match input shape {:?}",
                outputs[0].shape, inputs[0].shape
            )));
        }
        crate::dispatch_float!(inputs[0].dtype, "IsNaN", T => {
            is_nan_typed::<T>(inputs, outputs)
        })
    }

    fn supports_strided_input(&self, _input_idx: usize) -> bool {
        true
    }
}

fn bool_output_direct_write_eligible(
    output: &TensorMut,
    len: usize,
    read_ranges: &[core::ops::Range<usize>],
) -> bool {
    if output.dtype != DataType::Bool
        || !output.is_contiguous()
        || !output.device.is_host_accessible()
        || output.numel() != len
        || len > isize::MAX as usize
    {
        return false;
    }
    let ptr = output.data.0.cast::<u8>().wrapping_add(output.byte_offset);
    if ptr.is_null() {
        return false;
    }
    let start = ptr as usize;
    let Some(end) = start.checked_add(len) else {
        return false;
    };
    !read_ranges.iter().any(|r| start < r.end && r.start < end)
}

fn is_nan_typed<T: NanElem>(inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
    if inputs[0].shape.contains(&0) {
        return Ok(());
    }
    let len = onnx_runtime_ir::checked_numel(inputs[0].shape).ok_or_else(|| {
        EpError::KernelFailed(format!(
            "IsNaN: input shape {:?} overflows element count",
            inputs[0].shape
        ))
    })?;

    let mut staged: Vec<u8> = Vec::new();
    let direct;
    {
        let input_cow = to_dense_borrowed::<T>("IsNaN", &inputs[0])?;
        let mut read_ranges = Vec::with_capacity(1);
        if let Cow::Borrowed(s) = &input_cow {
            read_ranges.push(slice_byte_range(s));
        }
        direct = bool_output_direct_write_eligible(&outputs[0], len, &read_ranges);
        let src: &[T] = &input_cow;

        let fill = |dst: &mut [MaybeUninit<u8>]| {
            if len >= MIN_PARALLEL_ISNAN_ELEMS {
                let min_elems = ISNAN_TASK_WORK_ELEMS.clamp(1, len);
                if len / min_elems >= 2 {
                    let backend =
                        crate::task_runtime::chunk_runs_mut(dst, 1, min_elems, |start, run| {
                            for (i, slot) in run.iter_mut().enumerate() {
                                slot.write(u8::from(src[start + i].is_nan_elem()));
                            }
                        });
                    record_parallel_isnan_dispatch(backend);
                    return;
                }
            }
            for (&v, slot) in src.iter().zip(dst.iter_mut()) {
                slot.write(u8::from(v.is_nan_elem()));
            }
        };

        if direct {
            // SAFETY: `bool_output_direct_write_eligible` proved contiguous host
            // storage of `len` writable bytes disjoint from borrowed reads.
            let dst = unsafe {
                std::slice::from_raw_parts_mut(outputs[0].data_ptr_mut::<MaybeUninit<u8>>(), len)
            };
            fill(dst);
        } else {
            staged.try_reserve_exact(len).map_err(|_| {
                EpError::KernelFailed(format!(
                    "IsNaN: failed to allocate {len} output bytes; reduce tensor shape"
                ))
            })?;
            fill(&mut staged.spare_capacity_mut()[..len]);
            // SAFETY: `fill` initialized all `len` bytes.
            unsafe { staged.set_len(len) };
        }
    }
    if direct {
        return Ok(());
    }
    write_dense_bytes(&mut outputs[0], &staged)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::testutil::Owned;
    use onnx_runtime_ir::NodeId;

    fn run(input: Owned) -> Vec<bool> {
        let node = Node::new(NodeId(0), "IsNaN", vec![], vec![]);
        let mut output = Owned::zeros(DataType::Bool, &input.shape);
        IsNaNFactory
            .create(&node, &[])
            .unwrap()
            .execute(&[input.view()], &mut [output.view_mut()])
            .unwrap();
        output.to_bool()
    }

    #[test]
    fn detects_nan_in_f32() {
        let input = Owned::f32(
            &[5],
            &[f32::NAN, -1.0, f32::INFINITY, f32::NEG_INFINITY, 0.0],
        );
        assert_eq!(run(input), vec![true, false, false, false, false]);
    }

    #[test]
    fn detects_nan_in_bf16() {
        let input = Owned::bf16(&[4], &[f32::NAN, 1.0, f32::INFINITY, -2.0]);
        assert_eq!(run(input), vec![true, false, false, false]);
    }

    #[test]
    fn detects_nan_in_f16_and_f64() {
        let half = Owned::f16(&[3], &[f32::NAN, 0.0, f32::INFINITY]);
        assert_eq!(run(half), vec![true, false, false]);

        let double = Owned::f64(&[3], &[f64::NAN, 1.0, f64::NEG_INFINITY]);
        assert_eq!(run(double), vec![true, false, false]);
    }

    #[test]
    fn is_nan_parallel_uninit_aliased_shape_and_host_miri() {
        use onnx_runtime_ep_api::{DeviceId, DevicePtr, DevicePtrMut};

        let pool_width = crate::task_runtime::testing::pool_width();
        if cfg!(miri) {
            assert!(
                pool_width >= 2,
                "parallel IsNaN Miri test requires at least 2 task workers (got {pool_width})"
            );
        }
        let expect_native = pool_width >= 2;

        let n = if cfg!(miri) { 96usize } else { 65_536usize };
        let vals: Vec<f32> = (0..n)
            .map(|i| if i % 4 == 0 { f32::NAN } else { i as f32 })
            .collect();
        let shape = [n];
        let mut uninit = vec![MaybeUninit::<u8>::uninit(); n];
        let iv = TensorView::new(
            DevicePtr(vals.as_ptr().cast()),
            DataType::Float32,
            &shape,
            &[1],
            DeviceId::cpu(),
        );
        let mut ov = TensorMut::new(
            DevicePtrMut(uninit.as_mut_ptr().cast()),
            DataType::Bool,
            &shape,
            &[1],
            DeviceId::cpu(),
        );
        let before = PARALLEL_ISNAN_NATIVE_DISPATCHES.load(Ordering::Relaxed);
        IsNaNKernel
            .execute(&[iv], std::slice::from_mut(&mut ov))
            .unwrap();
        let after = PARALLEL_ISNAN_NATIVE_DISPATCHES.load(Ordering::Relaxed);
        if expect_native {
            assert!(after > before, "IsNaN expected Backend::Native dispatch");
        }
        for (i, slot) in uninit.iter().enumerate() {
            assert_eq!(unsafe { slot.assume_init() }, u8::from(i % 4 == 0));
        }

        // Aliased input/output byte range must stage safely under Stacked Borrows.
        let mut buf = [f32::NAN, 1.0f32, f32::INFINITY, f32::NAN];
        let ptr = buf.as_mut_ptr();
        let av = TensorView::new(
            DevicePtr(ptr.cast()),
            DataType::Float32,
            &[4],
            &[1],
            DeviceId::cpu(),
        );
        let mut aout = TensorMut::new(
            DevicePtrMut(ptr.cast()),
            DataType::Bool,
            &[4],
            &[1],
            DeviceId::cpu(),
        );
        IsNaNKernel
            .execute(&[av], std::slice::from_mut(&mut aout))
            .unwrap();
        let out_bytes = unsafe { std::slice::from_raw_parts(ptr.cast::<u8>(), 4) };
        assert_eq!(out_bytes, &[1, 0, 0, 1]);

        // Shape mismatch and non-host device rejected.
        let x = Owned::f32(&[2, 3], &[0.0; 6]);
        let mut bad_shape = Owned::zeros(DataType::Bool, &[6]);
        assert!(
            IsNaNKernel
                .execute(&[x.view()], &mut [bad_shape.view_mut()])
                .is_err()
        );
        let gpu_in = TensorView::new(
            DevicePtr(std::ptr::NonNull::<f32>::dangling().as_ptr().cast()),
            DataType::Float32,
            &[6],
            &[1],
            DeviceId::cuda(0),
        );
        assert!(
            IsNaNKernel
                .execute(&[gpu_in], &mut [bad_shape.view_mut()])
                .is_err()
        );
    }
}
