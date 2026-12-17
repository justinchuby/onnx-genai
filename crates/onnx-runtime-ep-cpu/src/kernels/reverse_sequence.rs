//! Native CPU ReverseSequence, copying whole trailing slices without conversion.

use std::borrow::Cow;

use onnx_runtime_ep_api::reverse_sequence::{Axes, Permutation};
use onnx_runtime_ep_api::{EpError, Kernel, KernelFactory, Result, TensorMut, TensorView};
use onnx_runtime_ir::Node;

use super::{
    check_arity, to_dense_bytes, to_dense_i64, view_may_overlap_output, write_dense_bytes,
};

const MIN_PARALLEL_REVERSE_BYTES: usize = if cfg!(miri) { 256 } else { 64 * 1024 };
const REVERSE_TASK_WORK_BYTES: usize = if cfg!(miri) { 64 } else { 16 * 1024 };

#[cfg(test)]
static PARALLEL_REVERSE_NATIVE_DISPATCHES: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

#[inline]
fn record_parallel_reverse_dispatch(backend: crate::task_runtime::Backend) {
    #[cfg(test)]
    if matches!(backend, crate::task_runtime::Backend::Native) {
        PARALLEL_REVERSE_NATIVE_DISPATCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    #[cfg(not(test))]
    let _ = backend;
}

pub struct ReverseSequenceFactory(pub u64);

impl KernelFactory for ReverseSequenceFactory {
    fn create(&self, node: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(ReverseSequence {
            axes: Axes::from_node(node)?,
            version: self.0,
        }))
    }
}

struct ReverseSequence {
    axes: Axes,
    version: u64,
}

#[inline]
fn block_byte_offset(plan: &Permutation, batch: usize, time: usize) -> usize {
    let block = if plan.batch_first {
        batch * plan.time + time
    } else {
        time * plan.batch + batch
    };
    block * plan.block_bytes
}

/// # Safety
/// `dst` must cover `plan.bytes` writable initialized bytes; each `batch` in
/// `start..end` owns strictly disjoint `(batch, time)` blocks in both layouts.
unsafe fn reverse_in_place_batches(
    dst: *mut u8,
    plan: &Permutation,
    lengths: &[i64],
    start: usize,
    end: usize,
) {
    for (batch, &raw_len) in lengths.iter().enumerate().take(end).skip(start) {
        let len = raw_len as usize;
        for t in 0..len / 2 {
            let a = block_byte_offset(plan, batch, t);
            let b = block_byte_offset(plan, batch, len - 1 - t);
            // SAFETY: `t < len - 1 - t`, so `[a..a+block_bytes]` and `[b..b+block_bytes]`
            // are strictly disjoint within `dst`.
            unsafe {
                std::ptr::swap_nonoverlapping(dst.add(a), dst.add(b), plan.block_bytes);
            }
        }
    }
}

/// # Safety
/// `src` and `dst` must be disjoint `plan.bytes` regions; each `batch` in
/// `start..end` owns strictly disjoint destination blocks in both layouts.
unsafe fn reverse_copy_batches(
    src: *const u8,
    dst: *mut u8,
    plan: &Permutation,
    lengths: &[i64],
    start: usize,
    end: usize,
) {
    for (batch, &raw_len) in lengths.iter().enumerate().take(end).skip(start) {
        let len = raw_len as usize;
        for time in 0..plan.time {
            let src_time = if time < len { len - 1 - time } else { time };
            let src_off = block_byte_offset(plan, batch, src_time);
            let dst_off = block_byte_offset(plan, batch, time);
            // SAFETY: disjoint source and destination buffers of `plan.bytes`.
            unsafe {
                std::ptr::copy_nonoverlapping(src.add(src_off), dst.add(dst_off), plan.block_bytes);
            }
        }
    }
}

impl Kernel for ReverseSequence {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        check_arity("ReverseSequence", inputs, outputs, 2, 2, 1)?;
        for (slot, input) in inputs.iter().enumerate() {
            input.validate()?;
            if !input.device.is_host_accessible() {
                return Err(EpError::InvalidTensorView {
                    reason: format!(
                        "ReverseSequence: input {slot} is on non-host device {:?}; transfer it to CPU first",
                        input.device
                    ),
                });
            }
        }
        outputs[0].validate()?;
        if !outputs[0].device.is_host_accessible() {
            return Err(EpError::InvalidTensorView {
                reason: format!(
                    "ReverseSequence: output 0 is on non-host device {:?}; allocate the output on CPU",
                    outputs[0].device
                ),
            });
        }
        let plan = self
            .axes
            .plan(self.version, &inputs[0], &inputs[1], &outputs[0])?;
        let lengths = to_dense_i64(&inputs[1])?;
        plan.validate_lengths(lengths.iter().copied())?;
        if plan.bytes == 0 {
            return Ok(());
        }

        let input = &inputs[0];
        let output = &mut outputs[0];
        let in_start = (input.data.0 as usize).checked_add(input.byte_offset);
        let out_start = (output.data.0 as usize).checked_add(output.byte_offset);
        let contiguous_pair = input.is_contiguous()
            && output.is_contiguous()
            && plan.bytes <= isize::MAX as usize
            && in_start.and_then(|s| s.checked_add(plan.bytes)).is_some()
            && out_start.and_then(|s| s.checked_add(plan.bytes)).is_some();

        // Exact same-origin in-place path: swap symmetric prefix pairs directly
        // with zero allocation and zero writes to unreversed tails.
        if contiguous_pair && in_start == out_start {
            let dst = output.data_ptr_mut::<u8>();
            let batch_bytes = plan.time.saturating_mul(plan.block_bytes).max(1);
            if plan.batch >= 2 && plan.bytes >= MIN_PARALLEL_REVERSE_BYTES {
                let min_batches = (REVERSE_TASK_WORK_BYTES / batch_bytes).clamp(1, plan.batch);
                if plan.batch / min_batches >= 2 {
                    let dst_sync = crate::strided::SyncMutPtr(dst);
                    let len_ref = lengths.as_slice();
                    let backend = crate::task_runtime::for_each_range(
                        plan.batch,
                        min_batches,
                        |start, end| {
                            // SAFETY: disjoint batch blocks across workers.
                            unsafe {
                                reverse_in_place_batches(
                                    dst_sync.as_ptr(),
                                    &plan,
                                    len_ref,
                                    start,
                                    end,
                                );
                            }
                        },
                    );
                    record_parallel_reverse_dispatch(backend);
                    return Ok(());
                }
            }
            // SAFETY: single-threaded exact-in-place swap across all batches.
            unsafe {
                reverse_in_place_batches(dst, &plan, &lengths, 0, plan.batch);
            }
            return Ok(());
        }

        let mut staged: Vec<u8> = Vec::new();
        let direct_out;
        {
            let disjoint = !view_may_overlap_output(input, output);
            let src_cow: Cow<'_, [u8]> = if input.is_contiguous()
                && plan.bytes <= isize::MAX as usize
                && in_start.and_then(|s| s.checked_add(plan.bytes)).is_some()
                && disjoint
            {
                // SAFETY: validated contiguous host buffer disjoint from `output`.
                Cow::Borrowed(unsafe {
                    std::slice::from_raw_parts(input.data_ptr::<u8>(), plan.bytes)
                })
            } else {
                Cow::Owned(to_dense_bytes(input)?)
            };

            direct_out = output.is_contiguous()
                && plan.bytes <= isize::MAX as usize
                && out_start.and_then(|s| s.checked_add(plan.bytes)).is_some()
                && (disjoint || matches!(src_cow, Cow::Owned(_)));

            let dst_ptr = if direct_out {
                output.data_ptr_mut::<u8>()
            } else {
                staged.try_reserve_exact(plan.bytes).map_err(|_| {
                    EpError::KernelFailed(format!(
                        "ReverseSequence: failed to allocate {} staging bytes; reduce tensor shape",
                        plan.bytes
                    ))
                })?;
                staged.as_mut_ptr()
            };

            let batch_bytes = plan.time.saturating_mul(plan.block_bytes).max(1);
            if plan.batch >= 2 && plan.bytes >= MIN_PARALLEL_REVERSE_BYTES {
                let min_batches = (REVERSE_TASK_WORK_BYTES / batch_bytes).clamp(1, plan.batch);
                if plan.batch / min_batches >= 2 {
                    let src_sync = crate::strided::SyncConstPtr(src_cow.as_ptr());
                    let dst_sync = crate::strided::SyncMutPtr(dst_ptr);
                    let len_ref = lengths.as_slice();
                    let backend = crate::task_runtime::for_each_range(
                        plan.batch,
                        min_batches,
                        |start, end| {
                            // SAFETY: disjoint batch blocks across workers and disjoint src/dst.
                            unsafe {
                                reverse_copy_batches(
                                    src_sync.as_ptr(),
                                    dst_sync.as_ptr(),
                                    &plan,
                                    len_ref,
                                    start,
                                    end,
                                );
                            }
                        },
                    );
                    record_parallel_reverse_dispatch(backend);
                } else {
                    unsafe {
                        reverse_copy_batches(
                            src_cow.as_ptr(),
                            dst_ptr,
                            &plan,
                            &lengths,
                            0,
                            plan.batch,
                        );
                    }
                }
            } else {
                unsafe {
                    reverse_copy_batches(src_cow.as_ptr(), dst_ptr, &plan, &lengths, 0, plan.batch);
                }
            }
            if !direct_out {
                // SAFETY: `reverse_copy_batches` initialized all `plan.bytes` bytes.
                unsafe { staged.set_len(plan.bytes) };
            }
        }
        if direct_out {
            return Ok(());
        }
        write_dense_bytes(output, &staged)
    }

    fn supports_strided_input(&self, _input_idx: usize) -> bool {
        true
    }

    fn can_run_in_place(&self, input_index: usize) -> bool {
        input_index == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CpuExecutionProvider;
    use crate::kernels::testutil::Owned;
    use onnx_runtime_ep_api::ExecutionProvider;
    use onnx_runtime_ir::{Attribute, DataType, NodeId, ValueId, static_shape};

    fn node() -> Node {
        Node::new(
            NodeId(0),
            "ReverseSequence",
            vec![Some(ValueId(0)), Some(ValueId(1))],
            vec![ValueId(2)],
        )
    }

    #[test]
    fn reverse_sequence_cpu_exact_bytes_both_layouts() {
        let ep = CpuExecutionProvider::new().unwrap();
        let mut node = node();
        // Distinct NaN payloads, signed zero, infinities and subnormals.
        let bits = [
            0x7f81, 0x7fc3, 0x8000, 0x0000, 0xff80, 0x7f80, 0x0001, 0x8001, 0x3f80, 0xbf80, 0x4040,
            0xc040, 0x3f00, 0xbf00, 0x3fc0, 0xbfc0, 0x4000, 0xc000,
        ];
        let shape = [3, 3, 2];
        let shapes = [shape.to_vec(), vec![3]];
        let dtypes = [DataType::BFloat16, DataType::Int64];
        let lengths = Owned::i64(&[3], &[3, 0, 2]);
        let input = Owned::bf16_bits(&shape, &bits);
        for (batch_first, expected) in [
            (
                false,
                [
                    0x3f00, 0xbf00, 0x8000, 0x0000, 0x4040, 0xc040, 0x0001, 0x8001, 0x3f80, 0xbf80,
                    0xff80, 0x7f80, 0x7f81, 0x7fc3, 0x3fc0, 0xbfc0, 0x4000, 0xc000,
                ],
            ),
            (
                true,
                [
                    0xff80, 0x7f80, 0x8000, 0x0000, 0x7f81, 0x7fc3, 0x0001, 0x8001, 0x3f80, 0xbf80,
                    0x4040, 0xc040, 0x3fc0, 0xbfc0, 0x3f00, 0xbf00, 0x4000, 0xc000,
                ],
            ),
        ] {
            if batch_first {
                node.attributes
                    .insert("batch_axis".into(), Attribute::Int(0));
                node.attributes
                    .insert("time_axis".into(), Attribute::Int(1));
            }
            let claim_shapes = [static_shape(shape), static_shape([3])];
            for opset in [10, 28] {
                let claim = ep.supports_op(&node, opset, &claim_shapes, &dtypes, &[]);
                assert!(claim.is_supported(), "opset {opset}: {claim:?}");
                let kernel = ep.get_kernel(&node, &shapes, opset).unwrap();
                let mut output = Owned::zeros(DataType::BFloat16, &shape);
                kernel
                    .execute(&[input.view(), lengths.view()], &mut [output.view_mut()])
                    .unwrap();
                assert_eq!(
                    output.to_u16_bits(),
                    expected,
                    "opset {opset}, batch_first={batch_first}"
                );
            }
        }
    }

    #[test]
    fn reverse_sequence_cpu_admission_and_empty_lengths() {
        let ep = CpuExecutionProvider::new().unwrap();
        let mut node = node();
        let shapes = [static_shape([0, 2]), static_shape([2])];
        for (opset, dtypes, reason) in [
            (9, [DataType::Uint8, DataType::Int64], "since opset 10"),
            (
                27,
                [DataType::Float8E5M2, DataType::Int64],
                "not supported by native execution (opset 27)",
            ),
            (28, [DataType::Uint8, DataType::Int32], "must be Int64"),
            (28, [DataType::String, DataType::Int64], "managed-string"),
        ] {
            let claim = ep.supports_op(&node, opset, &shapes, &dtypes, &[]);
            assert!(claim.reason().unwrap().contains(reason), "{claim:?}");
        }
        let dtypes = [DataType::Uint8, DataType::Int64];
        assert!(
            ep.supports_op(&node, 10, &shapes, &dtypes, &[])
                .is_supported()
        );
        let kernel = ep.get_kernel(&node, &[vec![0, 2], vec![2]], 10).unwrap();
        let input = Owned::u8(&[0, 2], &[]);
        let mut output = Owned::zeros(DataType::Uint8, &[0, 2]);
        for raw in [i64::MIN, 1, i64::MAX] {
            let lengths = Owned::i64(&[2], &[0, raw]);
            let error = kernel
                .execute(&[input.view(), lengths.view()], &mut [output.view_mut()])
                .unwrap_err();
            assert!(
                error
                    .to_string()
                    .contains(&format!("[1] = {raw} is outside 0..=0"))
            );
        }
        let lengths = Owned::i64(&[2], &[0, 0]);
        kernel
            .execute(&[input.view(), lengths.view()], &mut [output.view_mut()])
            .unwrap();
        assert!(output.to_u8().is_empty());

        let shapes = [static_shape([4, 2]), static_shape([1])];
        let claim = ep.supports_op(&node, 28, &shapes, &dtypes, &[]);
        assert!(claim.reason().unwrap().contains("one length per batch"));
        node.attributes
            .insert("time_axis".into(), Attribute::Int(1));
        let claim = ep.supports_op(&node, 28, &shapes, &dtypes, &[]);
        assert!(claim.reason().unwrap().contains("must be distinct"));
    }

    #[test]
    fn reverse_sequence_parallel_inplace_and_disjoint_miri() {
        use onnx_runtime_ep_api::{DeviceId, DevicePtr, DevicePtrMut};
        use std::sync::atomic::Ordering;

        let pool_width = crate::task_runtime::testing::pool_width();
        if cfg!(miri) {
            assert!(
                pool_width >= 2,
                "parallel ReverseSequence Miri test requires at least 2 task workers (got {pool_width})"
            );
        }
        let expect_native = pool_width >= 2;

        let (batch, time, dim) = if cfg!(miri) {
            (4usize, 4usize, 4usize)
        } else {
            (32usize, 32usize, 32usize)
        };
        let lens: Vec<i64> = (0..batch).map(|b| (b % (time + 1)) as i64).collect();
        let lens_t = Owned::i64(&[batch], &lens);

        for batch_first in [false, true] {
            let mut n = node();
            if batch_first {
                n.attributes.insert("batch_axis".into(), Attribute::Int(0));
                n.attributes.insert("time_axis".into(), Attribute::Int(1));
            }
            let k = ReverseSequenceFactory(28).create(&n, &[]).unwrap();
            let shape = if batch_first {
                [batch, time, dim]
            } else {
                [time, batch, dim]
            };
            let strides = [(shape[1] * dim) as i64, dim as i64, 1];
            let data: Vec<f32> = (0..batch * time * dim).map(|i| i as f32).collect();
            let x = Owned::f32(&shape, &data);

            // Disjoint parallel copy.
            let mut y = Owned::zeros_f32(&shape);
            let before = PARALLEL_REVERSE_NATIVE_DISPATCHES.load(Ordering::Relaxed);
            k.execute(&[x.view(), lens_t.view()], &mut [y.view_mut()])
                .unwrap();
            let after = PARALLEL_REVERSE_NATIVE_DISPATCHES.load(Ordering::Relaxed);
            if expect_native {
                assert!(
                    after > before,
                    "ReverseSequence out-of-place batch_first={batch_first} expected Backend::Native"
                );
            }

            // Exact in-place parallel swap.
            let mut inplace = data.clone();
            let base = inplace.as_mut_ptr();
            let iv = TensorView::new(
                DevicePtr(base.cast_const().cast()),
                DataType::Float32,
                &shape,
                &strides,
                DeviceId::cpu(),
            );
            let mut ov = TensorMut::new(
                DevicePtrMut(base.cast()),
                DataType::Float32,
                &shape,
                &strides,
                DeviceId::cpu(),
            );
            let before = PARALLEL_REVERSE_NATIVE_DISPATCHES.load(Ordering::Relaxed);
            k.execute(&[iv, lens_t.view()], std::slice::from_mut(&mut ov))
                .unwrap();
            let after = PARALLEL_REVERSE_NATIVE_DISPATCHES.load(Ordering::Relaxed);
            if expect_native {
                assert!(
                    after > before,
                    "ReverseSequence in-place batch_first={batch_first} expected Backend::Native"
                );
            }
            assert_eq!(inplace, y.to_f32());

            // Verify every reversed prefix and untouched tail element.
            for (b, &raw_len) in lens.iter().enumerate() {
                let len = raw_len as usize;
                for t in 0..time {
                    let src_t = if t < len { len - 1 - t } else { t };
                    let dst_off = if batch_first {
                        (b * time + t) * dim
                    } else {
                        (t * batch + b) * dim
                    };
                    let src_off = if batch_first {
                        (b * time + src_t) * dim
                    } else {
                        (src_t * batch + b) * dim
                    };
                    assert_eq!(
                        &inplace[dst_off..dst_off + dim],
                        &data[src_off..src_off + dim]
                    );
                }
            }
        }
    }
}
