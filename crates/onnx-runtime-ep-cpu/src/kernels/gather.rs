//! `Gather`: index fixed-width `data` along `axis` with an integer `indices` tensor
//! (`docs/architecture/ORT2.md` §4.4). Output shape is
//! `data.shape[:axis] ++ indices.shape ++ data.shape[axis+1:]`.

use std::borrow::Cow;
use std::mem::MaybeUninit;
#[cfg(test)]
use std::sync::atomic::{AtomicUsize, Ordering};

use onnx_runtime_ep_api::{EpError, Kernel, KernelFactory, Result, TensorMut, TensorView};
use onnx_runtime_ir::{DataType, Node, is_contiguous};

use super::{check_arity, elem_size, to_dense_bytes, to_dense_i64, write_dense_bytes};
use crate::dtype::{
    output_direct_write_eligible_typed, slice_byte_range, validate_host_output, write_dense,
};

#[cfg(not(miri))]
const MIN_PARALLEL_GATHER_BYTES: usize = 64 * 1024;
#[cfg(miri)]
const MIN_PARALLEL_GATHER_BYTES: usize = 64;

#[cfg(not(miri))]
const GATHER_TASK_WORK_BYTES: usize = 32 * 1024;
#[cfg(miri)]
const GATHER_TASK_WORK_BYTES: usize = 32;

#[cfg(not(miri))]
const MIN_PARALLEL_AFFINE_GATHER_ELEMS: usize = 16 * 1024;
#[cfg(miri)]
const MIN_PARALLEL_AFFINE_GATHER_ELEMS: usize = 32;

#[cfg(not(miri))]
const AFFINE_GATHER_TASK_WORK_ELEMS: usize = 8 * 1024;
#[cfg(miri)]
const AFFINE_GATHER_TASK_WORK_ELEMS: usize = 16;

#[cfg(test)]
static PARALLEL_GATHER_NATIVE_DISPATCHES: AtomicUsize = AtomicUsize::new(0);

#[inline]
fn record_parallel_gather_dispatch(backend: crate::task_runtime::Backend) {
    #[cfg(test)]
    if backend == crate::task_runtime::Backend::Native {
        PARALLEL_GATHER_NATIVE_DISPATCHES.fetch_add(1, Ordering::Relaxed);
    }
    #[cfg(not(test))]
    let _ = backend;
}

fn checked_product(shape: &[usize], what: &str) -> Result<usize> {
    shape.iter().try_fold(1usize, |count, &dim| {
        count.checked_mul(dim).ok_or_else(|| {
            EpError::KernelFailed(format!("Gather: {what} overflowed for shape {shape:?}"))
        })
    })
}

fn normalize_index(raw: i64, axis_dim: usize) -> Result<usize> {
    let normalized = if raw < 0 {
        raw as i128 + axis_dim as i128
    } else {
        raw as i128
    };
    if normalized < 0 || normalized >= axis_dim as i128 {
        return Err(EpError::KernelFailed(format!(
            "Gather: index {raw} out of range for axis dim {axis_dim}"
        )));
    }
    Ok(normalized as usize)
}

fn borrow_or_copy_u8_bytes<'a>(view: &'a TensorView<'_>) -> Result<Cow<'a, [u8]>> {
    view.validate()?;
    let len = view.numel();
    if len == 0 {
        return Ok(Cow::Borrowed(&[]));
    }
    if view.is_contiguous() && len <= isize::MAX as usize {
        let ptr = view.data_ptr::<u8>();
        if (ptr as usize).checked_add(len).is_some() {
            // SAFETY: validated host-accessible contiguous 1-byte element view.
            return Ok(Cow::Borrowed(unsafe {
                std::slice::from_raw_parts(ptr, len)
            }));
        }
    }
    Ok(Cow::Owned(to_dense_bytes(view)?))
}

/// Dtype-agnostic Gather kernel carrying the resolved `axis`.
pub struct GatherKernel {
    /// Raw axis attribute (may be negative); normalized against data rank at run.
    axis: i64,
}

/// Factory reading the `axis` attribute (default 0) from the node.
pub struct GatherFactory;

pub struct AffineGatherFactory;

impl KernelFactory for AffineGatherFactory {
    fn create(&self, node: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(AffineGather {
            axis: node.attr("axis").and_then(|a| a.as_int()).unwrap_or(0),
        }))
    }
}

struct AffineGather {
    axis: i64,
}

impl Kernel for AffineGather {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, x: &[TensorView], y: &mut [TensorMut]) -> Result<()> {
        let active_x = if x.len() == 4 && x[3].is_absent() {
            &x[..3]
        } else {
            x
        };
        let l = onnx_runtime_ep_api::affine_gather::layout(self.axis, active_x, y)?;
        for (slot, input) in active_x.iter().enumerate() {
            input.validate()?;
            if !input.device.is_host_accessible() {
                return Err(EpError::InvalidTensorView {
                    reason: format!(
                        "AffineQuantizedGather: input {slot} is on non-host device {:?}; transfer it to CPU first",
                        input.device
                    ),
                });
            }
        }
        validate_host_output("AffineQuantizedGather", &y[0])?;

        let scale = super::to_dense_f32(&active_x[2])?[0];
        if !scale.is_finite() || scale <= 0.0 {
            return Err(EpError::KernelFailed(
                "DequantizeLinear: scale values must be finite and positive".into(),
            ));
        }
        let signed = active_x[0].dtype == DataType::Int8;
        let code = |v: u8| {
            if signed {
                i32::from(v as i8)
            } else {
                i32::from(v)
            }
        };
        let zero = active_x
            .get(3)
            .map(to_dense_bytes)
            .transpose()?
            .map_or(0, |v| code(v[0]));
        // Standard CPU Gather does not consume any indices if the prefix
        // preceding the gather axis contains no elements.
        if l.outer == 0 {
            return Ok(());
        }
        let indices = to_dense_i64(&active_x[1])?
            .into_iter()
            .map(|raw| normalize_index(raw, l.axis))
            .collect::<Result<Vec<_>>>()?;
        if l.lanes == 0 {
            return Ok(());
        }

        let num_idx = indices.len();
        let total_rows = l.outer * num_idx;
        let inner = l.inner;
        let axis_dim = l.axis;

        let mut staged: Vec<f32> = Vec::new();
        let direct;
        {
            let data_cow = borrow_or_copy_u8_bytes(&x[0])?;
            let data: &[u8] = &data_cow;
            let mut read_ranges = Vec::with_capacity(1);
            if let Cow::Borrowed(s) = &data_cow {
                read_ranges.push(slice_byte_range(s));
            }
            direct = output_direct_write_eligible_typed::<f32>(&y[0], l.lanes, &read_ranges);

            let write_row = |row_idx: usize, row_dst: &mut [MaybeUninit<f32>]| {
                let outer = row_idx / num_idx;
                let idx = indices[row_idx % num_idx];
                let start = (outer * axis_dim + idx) * inner;
                for (&v, slot) in data[start..start + inner].iter().zip(row_dst.iter_mut()) {
                    slot.write((code(v) - zero) as f32 * scale);
                }
            };

            let fill = |dst: &mut [MaybeUninit<f32>]| {
                if l.lanes >= MIN_PARALLEL_AFFINE_GATHER_ELEMS
                    && total_rows >= 2
                    && crate::task_runtime::caller_has_standard_fp_mode()
                {
                    let min_rows =
                        (AFFINE_GATHER_TASK_WORK_ELEMS / inner.max(1)).clamp(1, total_rows);
                    if total_rows / min_rows >= 2 {
                        let backend = crate::task_runtime::chunk_runs_mut(
                            dst,
                            inner,
                            min_rows,
                            |start_row, run| {
                                let _fp = crate::task_runtime::StandardFpModeGuard::enter();
                                for (offset, row_dst) in run.chunks_exact_mut(inner).enumerate() {
                                    write_row(start_row + offset, row_dst);
                                }
                            },
                        );
                        record_parallel_gather_dispatch(backend);
                        return;
                    }
                }
                for (row_idx, row_dst) in dst.chunks_exact_mut(inner).enumerate() {
                    write_row(row_idx, row_dst);
                }
            };

            if direct {
                // SAFETY: `output_direct_write_eligible_typed` proved aligned,
                // contiguous host Float32 output of `l.lanes` slots disjoint from reads.
                let dst = unsafe {
                    std::slice::from_raw_parts_mut(y[0].data_ptr_mut::<MaybeUninit<f32>>(), l.lanes)
                };
                fill(dst);
            } else {
                staged.try_reserve_exact(l.lanes).map_err(|_| {
                    EpError::KernelFailed(format!(
                        "AffineQuantizedGather: failed to allocate {} output elements; reduce gather shape",
                        l.lanes
                    ))
                })?;
                fill(&mut staged.spare_capacity_mut()[..l.lanes]);
                // SAFETY: `fill` initialized all `l.lanes` slots.
                unsafe { staged.set_len(l.lanes) };
            }
        }
        if direct {
            Ok(())
        } else {
            write_dense::<f32>(&mut y[0], &staged)
        }
    }

    fn supports_strided_input(&self, _: usize) -> bool {
        true
    }
}

impl KernelFactory for GatherFactory {
    fn create(&self, node: &Node, _input_shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        let axis = node.attr("axis").and_then(|a| a.as_int()).unwrap_or(0);
        Ok(Box::new(GatherKernel { axis }))
    }
}

impl Kernel for GatherKernel {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        check_arity("Gather", inputs, outputs, 2, 2, 1)?;
        let data = &inputs[0];
        if !data.device.is_host_accessible() {
            return Err(EpError::KernelFailed(format!(
                "Gather: input 0 is on non-host-accessible device {:?}; transfer to host before running CPU Gather",
                data.device
            )));
        }
        if !inputs[1].device.is_host_accessible() {
            return Err(EpError::KernelFailed(format!(
                "Gather: indices input is on non-host-accessible device {:?}; transfer to host before running CPU Gather",
                inputs[1].device
            )));
        }
        if !outputs[0].device.is_host_accessible() {
            return Err(EpError::KernelFailed(format!(
                "Gather: output 0 is on non-host-accessible device {:?}; transfer to host before running CPU Gather",
                outputs[0].device
            )));
        }
        if outputs[0].dtype != data.dtype {
            return Err(EpError::KernelFailed(format!(
                "Gather: output dtype {:?} must match data dtype {:?}",
                outputs[0].dtype, data.dtype
            )));
        }
        let esize = elem_size(data.dtype)?;
        let indices = to_dense_i64(&inputs[1])?;
        let data_shape = inputs[0].shape;
        let idx_shape = inputs[1].shape;
        let rank = data_shape.len();
        if rank == 0 {
            return Err(EpError::KernelFailed(
                "Gather: data must have rank >= 1".into(),
            ));
        }

        // Normalize axis into [0, rank).
        let axis = super::resolve_axis("Gather", self.axis, rank)?;

        let axis_dim = data_shape[axis];
        let outer = checked_product(&data_shape[..axis], "outer element count")?;
        let inner = checked_product(&data_shape[axis + 1..], "inner element count")?;
        let num_idx = checked_product(idx_shape, "index element count")?;
        let expected_output_elements = outer
            .checked_mul(num_idx)
            .and_then(|count| count.checked_mul(inner))
            .ok_or_else(|| {
                EpError::KernelFailed("Gather: output element count overflowed".into())
            })?;
        let output_elements = checked_product(outputs[0].shape, "destination element count")?;
        if output_elements != expected_output_elements {
            return Err(EpError::KernelFailed(format!(
                "Gather: destination has {output_elements} elements, expected \
                 {expected_output_elements} for outer={outer}, {num_idx} indices, inner={inner}"
            )));
        }
        let expected_shape: Vec<usize> = data_shape[..axis]
            .iter()
            .chain(idx_shape.iter())
            .chain(&data_shape[axis + 1..])
            .copied()
            .collect();
        if outputs[0].shape != expected_shape.as_slice() {
            return Err(EpError::KernelFailed(format!(
                "Gather: output shape {:?} does not match expected {expected_shape:?}",
                outputs[0].shape
            )));
        }
        data.validate()?;
        outputs[0].validate()?;
        if outer == 0 {
            return Ok(());
        }

        // Validate and normalize every index once before any write so an invalid
        // later index cannot leave a partially populated output.
        let normalized_indices: Vec<usize> = indices
            .iter()
            .map(|&raw| normalize_index(raw, axis_dim))
            .collect::<Result<Vec<_>>>()?;

        if expected_output_elements == 0 {
            return Ok(());
        }

        let slice_bytes = inner.checked_mul(esize).ok_or_else(|| {
            EpError::KernelFailed("Gather: inner slice byte count overflowed".into())
        })?;
        let source_elements = checked_product(data_shape, "source element count")?;
        let source_bytes = source_elements
            .checked_mul(esize)
            .ok_or_else(|| EpError::KernelFailed("Gather: source byte count overflowed".into()))?;
        let expected_output_bytes = expected_output_elements
            .checked_mul(esize)
            .ok_or_else(|| EpError::KernelFailed("Gather: output byte count overflowed".into()))?;
        let outer_src_stride_bytes = axis_dim.checked_mul(slice_bytes).ok_or_else(|| {
            EpError::KernelFailed("Gather: outer source stride overflowed".into())
        })?;

        // Unified zero-copy fast path for contiguous data and output along ANY
        // axis (`axis == 0` is simply `outer == 1`). Guards against overlapping
        // buffers before issuing `copy_nonoverlapping` and parallelizes large
        // multi-row gathers via `task_runtime::chunk_runs_mut`.
        if is_contiguous(data.shape, data.strides)
            && is_contiguous(outputs[0].shape, outputs[0].strides)
            && source_bytes <= isize::MAX as usize
            && expected_output_bytes <= isize::MAX as usize
        {
            let src = data.data_ptr::<u8>();
            let dst = outputs[0].data_ptr_mut::<u8>();
            let src_start = src as usize;
            let dst_start = dst as usize;
            let ranges_disjoint = src_start
                .checked_add(source_bytes)
                .zip(dst_start.checked_add(expected_output_bytes))
                .is_some_and(|(src_end, dst_end)| src_end <= dst_start || dst_end <= src_start);

            if ranges_disjoint {
                // SAFETY: validated contiguous views, disjoint ranges, and
                // checked byte extents <= `isize::MAX`.
                let (src_bytes, dst_uninit) = unsafe {
                    (
                        std::slice::from_raw_parts(src, source_bytes),
                        std::slice::from_raw_parts_mut(
                            dst.cast::<MaybeUninit<u8>>(),
                            expected_output_bytes,
                        ),
                    )
                };
                let total_rows = outer * num_idx;
                let copy_rows = |start_row: usize, run: &mut [MaybeUninit<u8>]| {
                    let run_rows = run.len() / slice_bytes;
                    let dst_base = run.as_mut_ptr().cast::<u8>();
                    let src_base = src_bytes.as_ptr();
                    for local in 0..run_rows {
                        let global = start_row + local;
                        let o = global / num_idx;
                        let idx = normalized_indices[global % num_idx];
                        let src_offset = o * outer_src_stride_bytes + idx * slice_bytes;
                        // SAFETY: disjoint buffers, pre-validated `idx < axis_dim`,
                        // and checked `src_offset + slice_bytes <= source_bytes`.
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                src_base.add(src_offset),
                                dst_base.add(local * slice_bytes),
                                slice_bytes,
                            );
                        }
                    }
                };
                if expected_output_bytes >= MIN_PARALLEL_GATHER_BYTES && total_rows >= 2 {
                    let min_rows =
                        (GATHER_TASK_WORK_BYTES / slice_bytes.max(1)).clamp(1, total_rows);
                    if total_rows / min_rows >= 2 {
                        let backend = crate::task_runtime::chunk_runs_mut(
                            dst_uninit,
                            slice_bytes,
                            min_rows,
                            copy_rows,
                        );
                        record_parallel_gather_dispatch(backend);
                        return Ok(());
                    }
                }
                copy_rows(0, dst_uninit);
                return Ok(());
            }
        }

        let data = to_dense_bytes(data)?;
        let mut out = Vec::new();
        out.try_reserve_exact(expected_output_bytes).map_err(|_| {
            EpError::KernelFailed(format!(
                "Gather: failed to allocate {expected_output_bytes} output bytes; reduce gather shape"
            ))
        })?;
        let dst = &mut out.spare_capacity_mut()[..expected_output_bytes];
        let mut w = 0usize;
        for o in 0..outer {
            for &idx in &normalized_indices {
                let base = o * outer_src_stride_bytes + idx * slice_bytes;
                // SAFETY: `data` and `out` are distinct buffers covering `slice_bytes`.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        data.as_ptr().add(base),
                        dst.as_mut_ptr().add(w).cast::<u8>(),
                        slice_bytes,
                    );
                }
                w += slice_bytes;
            }
        }
        // SAFETY: all `expected_output_bytes` bytes were written.
        unsafe { out.set_len(expected_output_bytes) };
        write_dense_bytes(&mut outputs[0], &out)
    }

    fn supports_strided_input(&self, _input_idx: usize) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use crate::CpuExecutionProvider;
    use crate::kernels::testutil::Owned;
    use onnx_runtime_ep_api::ExecutionProvider;
    use onnx_runtime_ir::{
        Attribute, DataType, Graph, Node, NodeId, compute_contiguous_strides, static_shape,
    };
    use onnx_runtime_loader::Model;

    fn run_result(
        axis: i64,
        data: &Owned,
        idx: &Owned,
        out: &mut Owned,
    ) -> onnx_runtime_ep_api::Result<()> {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 13);
        let data_value =
            graph.create_named_value("data", data.dtype, static_shape(data.shape.iter().copied()));
        let indices_value = graph.create_named_value(
            "indices",
            idx.dtype,
            static_shape(idx.shape.iter().copied()),
        );
        let output =
            graph.create_named_value("output", out.dtype, static_shape(out.shape.iter().copied()));
        graph.add_input(data_value);
        graph.add_input(indices_value);
        let mut node = Node::new(
            NodeId(0),
            "Gather",
            vec![Some(data_value), Some(indices_value)],
            vec![output],
        );
        node.attributes.insert("axis".into(), Attribute::Int(axis));
        let node = graph.insert_node(node);
        graph.add_output(output);
        let model = Model::new(&graph);
        CpuExecutionProvider::new()
            .unwrap()
            .get_kernel(model.graph.node(node), &[], 13)
            .unwrap()
            .execute(&[data.view(), idx.view()], &mut [out.view_mut()])
    }

    fn run(axis: i64, data: &Owned, idx: &Owned, out: &mut Owned) {
        run_result(axis, data, idx, out).unwrap();
    }

    fn take_rows(data: &[f32], columns: usize, indices: &[i64]) -> Vec<f32> {
        let rows = data.len() / columns;
        let mut expected = Vec::with_capacity(indices.len() * columns);
        for &raw in indices {
            let row = if raw < 0 {
                (rows as i64 + raw) as usize
            } else {
                raw as usize
            };
            expected.extend_from_slice(&data[row * columns..(row + 1) * columns]);
        }
        expected
    }

    #[test]
    fn gather_axis0_decode_single_row() {
        let values = [1., 2., 3., 4., 5., 6.];
        let indices = [2];
        let data = Owned::f32(&[3, 2], &values);
        let idx = Owned::i64(&[1], &indices);
        let mut out = Owned::zeros_f32(&[1, 2]);
        run(0, &data, &idx, &mut out);
        assert_eq!(out.to_f32(), take_rows(&values, 2, &indices));
    }

    #[test]
    fn gather_axis0_multiple_rows() {
        let values = [1., 2., 3., 4., 5., 6.];
        let indices = [2, 0];
        let data = Owned::f32(&[3, 2], &values);
        let idx = Owned::i64(&[2], &indices);
        let mut out = Owned::zeros_f32(&[2, 2]);
        run(0, &data, &idx, &mut out);
        assert_eq!(out.to_f32(), take_rows(&values, 2, &indices));
    }

    #[test]
    fn gather_columns_axis1() {
        // data [2,3], indices [2] = [0,2], axis 1 -> [2,2]
        let data = Owned::f32(&[2, 3], &[1., 2., 3., 4., 5., 6.]);
        let idx = Owned::i64(&[2], &[0, 2]);
        let mut out = Owned::zeros_f32(&[2, 2]);
        run(1, &data, &idx, &mut out);
        // cols 0 and 2: [1,3] and [4,6]
        assert_eq!(out.to_f32(), vec![1., 3., 4., 6.]);
    }

    #[test]
    fn gather_negative_index() {
        let values = [1., 2., 3., 4., 5., 6.];
        let indices = [-1, -3];
        let data = Owned::f32(&[3, 2], &values);
        let idx = Owned::i64(&[2], &indices);
        let mut out = Owned::zeros_f32(&[2, 2]);
        run(0, &data, &idx, &mut out);
        assert_eq!(out.to_f32(), take_rows(&values, 2, &indices));
    }

    #[test]
    fn gather_axis0_rejects_out_of_range_before_writing() {
        let data = Owned::f32(&[3, 2], &[1., 2., 3., 4., 5., 6.]);
        let idx = Owned::i64(&[2], &[0, 3]);
        let mut out = Owned::f32(&[2, 2], &[9., 9., 9., 9.]);
        let err = run_result(0, &data, &idx, &mut out).unwrap_err();
        assert!(err.to_string().contains("index 3 out of range"));
        assert_eq!(out.to_f32(), vec![9., 9., 9., 9.]);
    }

    #[test]
    fn gather_axis0_rejects_mismatched_output_before_writing() {
        let data = Owned::f32(&[3, 2], &[1., 2., 3., 4., 5., 6.]);
        let idx = Owned::i64(&[2], &[2, 0]);
        let mut out = Owned::f32(&[4, 2], &[9.; 8]);
        out.shape = vec![1, 2];
        out.strides = compute_contiguous_strides(&out.shape)
            .expect("fixture shape has representable contiguous strides");

        let err = run_result(0, &data, &idx, &mut out).unwrap_err();
        assert!(
            err.to_string()
                .contains("destination has 2 elements, expected 4")
        );
        assert_eq!(out.to_f32(), vec![9.; 8]);
    }

    #[test]
    fn gather_noncontiguous_axis1_uses_general_path() {
        // Physical storage is column-major; strides expose logical rows
        // [[1, 2, 3], [4, 5, 6]].
        let mut data = Owned::f32(&[2, 3], &[1., 4., 2., 5., 3., 6.]);
        data.strides = vec![1, 2];
        let idx = Owned::i64(&[2], &[2, 0]);
        let mut out = Owned::zeros_f32(&[2, 2]);
        run(1, &data, &idx, &mut out);

        let logical = [[1., 2., 3.], [4., 5., 6.]];
        let expected: Vec<f32> = logical.iter().flat_map(|row| [row[2], row[0]]).collect();
        assert_eq!(out.to_f32(), expected);
    }

    #[test]
    fn gather_2d_indices_embedding() {
        // Embedding-style: data [4,2] (vocab x dim), indices [1,3] -> [1,3,2]
        let data = Owned::f32(&[4, 2], &[0., 1., 2., 3., 4., 5., 6., 7.]);
        let idx = Owned::i64(&[1, 3], &[0, 2, 3]);
        let mut out = Owned::zeros_f32(&[1, 3, 2]);
        run(0, &data, &idx, &mut out);
        assert_eq!(out.to_f32(), vec![0., 1., 4., 5., 6., 7.]);
    }

    #[test]
    fn gather_int64_shape_dimension_with_int32_indices() {
        let data = Owned::i64(&[4], &[8, 16, 32, 64]);
        let idx = Owned::i32(&[1], &[2]);
        let mut out = Owned::zeros(DataType::Int64, &[1]);
        run(0, &data, &idx, &mut out);
        assert_eq!(out.to_i64(), vec![32]);
    }

    #[test]
    fn gather_int64_multidim_indices_negative_axis() {
        // data [2,3], indices [2,2], axis -1 -> [2,2,2].
        let data = Owned::i64(&[2, 3], &[10, 20, 30, 40, 50, 60]);
        let idx = Owned::i64(&[2, 2], &[2, 0, 1, 2]);
        let mut out = Owned::zeros(DataType::Int64, &[2, 2, 2]);
        run(-1, &data, &idx, &mut out);
        assert_eq!(out.to_i64(), vec![30, 10, 20, 30, 60, 40, 50, 60]);
    }

    #[test]
    fn gather_int64_negative_index_wraps() {
        let data = Owned::i64(&[3], &[11, 22, 33]);
        let idx = Owned::i64(&[1], &[-1]);
        let mut out = Owned::zeros(DataType::Int64, &[1]);
        run(0, &data, &idx, &mut out);
        assert_eq!(out.to_i64(), vec![33]);
    }
    #[test]
    fn gather_bf16_preserves_element_bits() {
        let data = Owned::bf16(&[3], &[1., -2., 3.]);
        let indices = Owned::i64(&[2], &[2, 0]);
        let mut out = Owned::zeros(DataType::BFloat16, &[2]);
        run(0, &data, &indices, &mut out);
        assert_eq!(
            out.to_u16_bits(),
            vec![data.to_u16_bits()[2], data.to_u16_bits()[0]]
        );
    }

    #[test]
    fn gather_axis1_3d_contiguous_and_out_of_range_leaves_output_untouched() {
        // data [2, 3, 2], indices [2] = [-1, 0], axis 1 -> [2, 2, 2]
        let data = Owned::f32(
            &[2, 3, 2],
            &[1., 2., 3., 4., 5., 6., 7., 8., 9., 10., 11., 12.],
        );
        let idx = Owned::i64(&[2], &[-1, 0]);
        let mut out = Owned::zeros_f32(&[2, 2, 2]);
        run(1, &data, &idx, &mut out);
        assert_eq!(out.to_f32(), vec![5., 6., 1., 2., 11., 12., 7., 8.]);

        let bad_idx = Owned::i64(&[2], &[0, 3]);
        let mut untouched = Owned::f32(&[2, 2, 2], &[9.; 8]);
        let err = run_result(1, &data, &bad_idx, &mut untouched).unwrap_err();
        assert!(err.to_string().contains("index 3 out of range"));
        assert_eq!(untouched.to_f32(), vec![9.; 8]);

        // Empty gather results must still validate malformed destination views.
        let empty_idx = Owned::i64(&[0], &[]);
        let mut bad_dst = Owned::zeros_f32(&[0, 2]);
        bad_dst.strides = vec![1];
        assert!(run_result(0, &data, &empty_idx, &mut bad_dst).is_err());
    }

    #[test]
    fn gather_and_affine_gather_parallel_uninit_aliased_and_host_miri() {
        use super::{AffineGather, GatherKernel, PARALLEL_GATHER_NATIVE_DISPATCHES};
        use onnx_runtime_ep_api::{
            DeviceId, DevicePtr, DevicePtrMut, Kernel, TensorMut, TensorView,
        };
        use std::mem::MaybeUninit;
        use std::sync::atomic::Ordering;

        let pool_width = crate::task_runtime::testing::pool_width();
        if cfg!(miri) {
            assert!(
                pool_width >= 2,
                "parallel Gather Miri test requires at least 2 task workers (got {pool_width})"
            );
        }
        let expect_native = cfg!(miri) && pool_width >= 2;

        // 1. Parallel Gather into MaybeUninit<f32> + wrong-rank shape check (native-endian typed views).
        let (rows, cols, num_idx) = if cfg!(miri) {
            (8usize, 4usize, 8usize)
        } else {
            (64usize, 256usize, 128usize)
        };
        let table: Vec<f32> = (0..rows * cols).map(|i| i as f32).collect();
        let idx_vals: Vec<i64> = (0..num_idx).map(|i| (i % rows) as i64).collect();
        let table_shape = [rows, cols];
        let table_strides = [cols as i64, 1];
        let idx_shape = [num_idx];
        let table_view = TensorView::new(
            DevicePtr(table.as_ptr().cast()),
            DataType::Float32,
            &table_shape,
            &table_strides,
            DeviceId::cpu(),
        );
        let idx_view = TensorView::new(
            DevicePtr(idx_vals.as_ptr().cast()),
            DataType::Int64,
            &idx_shape,
            &[1],
            DeviceId::cpu(),
        );
        let mut uninit = vec![MaybeUninit::<f32>::uninit(); num_idx * cols];
        let out_shape = [num_idx, cols];
        let out_strides = [cols as i64, 1];
        let mut ov = TensorMut::new(
            DevicePtrMut(uninit.as_mut_ptr().cast()),
            DataType::Float32,
            &out_shape,
            &out_strides,
            DeviceId::cpu(),
        );
        let before = PARALLEL_GATHER_NATIVE_DISPATCHES.load(Ordering::Relaxed);
        GatherKernel { axis: 0 }
            .execute(&[table_view, idx_view], std::slice::from_mut(&mut ov))
            .unwrap();
        let after = PARALLEL_GATHER_NATIVE_DISPATCHES.load(Ordering::Relaxed);
        if expect_native {
            assert!(after > before, "Gather expected Backend::Native dispatch");
        }
        for i in 0..num_idx {
            let r = idx_vals[i] as usize;
            for c in 0..cols {
                assert_eq!(
                    unsafe { uninit[i * cols + c].assume_init() },
                    table[r * cols + c]
                );
            }
        }
        // Same element count but wrong rank ([num_idx * cols] vs [num_idx, cols]) must fail.
        let mut wrong_rank = Owned::zeros_f32(&[num_idx * cols]);
        assert!(
            GatherKernel { axis: 0 }
                .execute(&[table_view, idx_view], &mut [wrong_rank.view_mut()])
                .is_err()
        );

        // 2. Parallel AffineGather into MaybeUninit<f32> + aliased buffer + non-host rejection.
        let q_table: Vec<u8> = (0..rows * cols).map(|i| (i % 200) as u8).collect();
        let q_view = TensorView::new(
            DevicePtr(q_table.as_ptr().cast()),
            DataType::Uint8,
            &table_shape,
            &table_strides,
            DeviceId::cpu(),
        );
        let scale_val = [0.25f32];
        let scale_view = TensorView::new(
            DevicePtr(scale_val.as_ptr().cast()),
            DataType::Float32,
            &[],
            &[],
            DeviceId::cpu(),
        );
        let zp_val = [10u8];
        let zp_view = TensorView::new(
            DevicePtr(zp_val.as_ptr().cast()),
            DataType::Uint8,
            &[],
            &[],
            DeviceId::cpu(),
        );
        let mut aff_uninit = vec![MaybeUninit::<f32>::uninit(); num_idx * cols];
        let mut aff_ov = TensorMut::new(
            DevicePtrMut(aff_uninit.as_mut_ptr().cast()),
            DataType::Float32,
            &out_shape,
            &out_strides,
            DeviceId::cpu(),
        );
        let aff = AffineGather { axis: 0 };
        assert!(!aff.uses_workspace());
        let before = PARALLEL_GATHER_NATIVE_DISPATCHES.load(Ordering::Relaxed);
        aff.execute(
            &[q_view, idx_view, scale_view, zp_view],
            std::slice::from_mut(&mut aff_ov),
        )
        .unwrap();
        let after = PARALLEL_GATHER_NATIVE_DISPATCHES.load(Ordering::Relaxed);
        if expect_native {
            assert!(
                after > before,
                "AffineGather expected Backend::Native dispatch"
            );
        }
        for i in 0..num_idx {
            let r = idx_vals[i] as usize;
            for c in 0..cols {
                let want = (i32::from(q_table[r * cols + c]) - 10) as f32 * 0.25;
                assert_eq!(unsafe { aff_uninit[i * cols + c].assume_init() }, want);
            }
        }

        // Aliased AffineGather (data and output share the same backing) must stage safely.
        let mut shared = [0u8; 32];
        shared[0..4].copy_from_slice(&[12, 14, 16, 18]);
        let sptr = shared.as_mut_ptr();
        let idx2_vals = [1i64, 0];
        let idx2_view = TensorView::new(
            DevicePtr(idx2_vals.as_ptr().cast()),
            DataType::Int64,
            &[2],
            &[1],
            DeviceId::cpu(),
        );
        aff.execute(
            &[
                TensorView::new(
                    DevicePtr(sptr.cast()),
                    DataType::Uint8,
                    &[2, 2],
                    &[2, 1],
                    DeviceId::cpu(),
                ),
                idx2_view,
                scale_view,
                zp_view,
            ],
            &mut [TensorMut::new(
                DevicePtrMut(sptr.cast()),
                DataType::Float32,
                &[2, 2],
                &[2, 1],
                DeviceId::cpu(),
            )],
        )
        .unwrap();
        let got_alias: Vec<f32> = shared[..16]
            .chunks_exact(4)
            .map(|c| f32::from_ne_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(got_alias, [1.5, 2.0, 0.5, 1.0]);

        // Explicitly absent 4th zero_point slot (e.g. Float32 placeholder from executor)
        // must default to zero just like a 3-input call.
        let q_small = [2u8, 4, 6, 8];
        let mut out_absent_zp = [0.0f32; 4];
        aff.execute(
            &[
                TensorView::new(
                    DevicePtr(q_small.as_ptr().cast()),
                    DataType::Uint8,
                    &[2, 2],
                    &[2, 1],
                    DeviceId::cpu(),
                ),
                idx2_view,
                scale_view,
                TensorView::absent(DataType::Float32),
            ],
            &mut [TensorMut::new(
                DevicePtrMut(out_absent_zp.as_mut_ptr().cast()),
                DataType::Float32,
                &[2, 2],
                &[2, 1],
                DeviceId::cpu(),
            )],
        )
        .unwrap();
        assert_eq!(out_absent_zp, [1.5, 2.0, 0.5, 1.0]);

        // Non-host `x[0]` on AffineGather must be rejected before dereference.
        let gpu_q = TensorView::new(
            DevicePtr(std::ptr::NonNull::<u8>::dangling().as_ptr().cast()),
            DataType::Uint8,
            &[2, 2],
            &[2, 1],
            DeviceId::cuda(0),
        );
        let mut cpu_out = [0.0f32; 4];
        assert!(
            aff.execute(
                &[gpu_q, idx2_view, scale_view, zp_view],
                &mut [TensorMut::new(
                    DevicePtrMut(cpu_out.as_mut_ptr().cast()),
                    DataType::Float32,
                    &[2, 2],
                    &[2, 1],
                    DeviceId::cpu(),
                )],
            )
            .is_err()
        );
    }
}
