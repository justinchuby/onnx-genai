//! `com.microsoft::SkipSimplifiedLayerNormalization`: fused residual add and
//! last-axis RMS normalization.
//!
//! Floating-point inputs are widened to f32 for the calculation and narrowed
//! back to the requested output dtype.
//!
//! ```text
//! sum = input + skip + bias
//! y   = sum / sqrt(mean(sum²) + epsilon) * gamma
//! ```
//!
//! `bias` is optional and broadcasts over the last dimension. `skip` uses
//! right-aligned NumPy broadcasting, including the common `[seq, hidden]` to
//! `[batch, seq, hidden]` case.

use onnx_runtime_ep_api::{
    DevicePtr, EpError, Kernel, KernelFactory, Result, TensorMut, TensorView,
};
use onnx_runtime_ir::{DataType, Node};

use super::check_arity;
use crate::dtype::{
    narrow_bf16_slice_into_ptr, narrow_f16_slice_into_ptr, to_dense_f32_widen,
    widen_bf16_slice_quieting_into, widen_f16_slice_into, write_dense_f32_narrow,
};
use crate::strided::{HostStorageGeometry, validate_host_storage};

/// Validated contiguous Host input for the L1-resident row-staged fast path.
enum RowInput<'a> {
    F32(&'a [f32]),
    F16(&'a [u16]),
    Bf16(&'a [u16]),
}

impl<'a> RowInput<'a> {
    #[inline]
    fn row<'b>(&'a self, offset: usize, hidden: usize, scratch: &'b mut [f32]) -> &'b [f32]
    where
        'a: 'b,
    {
        match *self {
            Self::F32(s) => &s[offset..offset + hidden],
            Self::F16(s) => {
                widen_f16_slice_into(&s[offset..offset + hidden], scratch);
                scratch
            }
            Self::Bf16(s) => {
                widen_bf16_slice_quieting_into(&s[offset..offset + hidden], scratch);
                scratch
            }
        }
    }

    #[inline]
    fn needs_scratch(&self) -> bool {
        !matches!(self, Self::F32(_))
    }
}

/// Validated contiguous Host output pointer for raw uninit-safe row writes.
#[derive(Clone, Copy)]
enum RowOutput {
    F32(*mut f32),
    F16(*mut u16),
    Bf16(*mut u16),
}

impl RowOutput {
    /// Write one computed `f32` row at element `offset` through raw pointers,
    /// avoiding `&mut [f32]` / `&mut [u16]` over potentially uninitialized
    /// `HostAllocator` buffers.
    ///
    /// # Safety
    /// Caller guarantees `self` has at least `offset + src.len()` aligned,
    /// writable elements disjoint from `src`.
    #[inline]
    unsafe fn write_row(self, offset: usize, src: &[f32]) {
        match self {
            Self::F32(ptr) => unsafe {
                std::ptr::copy_nonoverlapping(src.as_ptr(), ptr.add(offset), src.len());
            },
            Self::F16(ptr) => unsafe { narrow_f16_slice_into_ptr(src, ptr.add(offset)) },
            Self::Bf16(ptr) => unsafe { narrow_bf16_slice_into_ptr(src, ptr.add(offset)) },
        }
    }
}

fn float_view_geometry(op: &str, name: &str, view: &TensorView) -> Result<HostStorageGeometry> {
    match view.dtype {
        DataType::Float32 => validate_host_storage::<f32>(op, name, view),
        DataType::Float16 => validate_host_storage::<half::f16>(op, name, view),
        DataType::BFloat16 => validate_host_storage::<half::bf16>(op, name, view),
        DataType::Float64 => validate_host_storage::<f64>(op, name, view),
        other => Err(EpError::KernelFailed(format!(
            "{op}: {name} dtype {other:?} must be floating-point"
        ))),
    }
}

fn output_as_view<'a>(out: &'a TensorMut<'a>) -> TensorView<'a> {
    TensorView::new(
        DevicePtr(out.data.0.cast_const()),
        out.dtype,
        out.shape,
        out.strides,
        out.device,
    )
    .with_byte_offset(out.byte_offset)
}

fn try_row_input<'a>(
    op: &str,
    name: &str,
    view: &'a TensorView<'a>,
    expected_len: usize,
) -> Option<(RowInput<'a>, HostStorageGeometry)> {
    if !view.is_contiguous() || view.numel() != expected_len {
        return None;
    }
    let geom = float_view_geometry(op, name, view).ok()?;
    let input = match view.dtype {
        DataType::Float32 => {
            if expected_len == 0 {
                RowInput::F32(&[])
            } else {
                let ptr = view.data_ptr::<f32>();
                if ptr.is_null() || !ptr.is_aligned() {
                    return None;
                }
                // SAFETY: `validate_host_storage::<f32>` + contiguity + alignment.
                RowInput::F32(unsafe { std::slice::from_raw_parts(ptr, expected_len) })
            }
        }
        DataType::Float16 => {
            if expected_len == 0 {
                RowInput::F16(&[])
            } else {
                let ptr = view.data_ptr::<u16>();
                if ptr.is_null() || !ptr.is_aligned() {
                    return None;
                }
                // SAFETY: `validate_host_storage::<half::f16>` + contiguity + alignment.
                RowInput::F16(unsafe { std::slice::from_raw_parts(ptr, expected_len) })
            }
        }
        DataType::BFloat16 => {
            if expected_len == 0 {
                RowInput::Bf16(&[])
            } else {
                let ptr = view.data_ptr::<u16>();
                if ptr.is_null() || !ptr.is_aligned() {
                    return None;
                }
                // SAFETY: `validate_host_storage::<half::bf16>` + contiguity + alignment.
                RowInput::Bf16(unsafe { std::slice::from_raw_parts(ptr, expected_len) })
            }
        }
        _ => return None,
    };
    Some((input, geom))
}

fn try_row_output(
    op: &str,
    name: &str,
    out: &mut TensorMut,
    expected_shape: &[usize],
    expected_len: usize,
    disjoint_from: &[HostStorageGeometry],
) -> Option<(RowOutput, HostStorageGeometry)> {
    if out.shape != expected_shape || !out.is_contiguous() || out.numel() != expected_len {
        return None;
    }
    let geom = float_view_geometry(op, name, &output_as_view(out)).ok()?;
    if disjoint_from.iter().any(|other| geom.overlaps(*other)) {
        return None;
    }
    let target = match out.dtype {
        DataType::Float32 => {
            if expected_len == 0 {
                RowOutput::F32(core::ptr::NonNull::<f32>::dangling().as_ptr())
            } else {
                let ptr = out.data_ptr_mut::<f32>();
                if ptr.is_null() || !ptr.is_aligned() {
                    return None;
                }
                RowOutput::F32(ptr)
            }
        }
        DataType::Float16 => {
            if expected_len == 0 {
                RowOutput::F16(core::ptr::NonNull::<u16>::dangling().as_ptr())
            } else {
                let ptr = out.data_ptr_mut::<u16>();
                if ptr.is_null() || !ptr.is_aligned() {
                    return None;
                }
                RowOutput::F16(ptr)
            }
        }
        DataType::BFloat16 => {
            if expected_len == 0 {
                RowOutput::Bf16(core::ptr::NonNull::<u16>::dangling().as_ptr())
            } else {
                let ptr = out.data_ptr_mut::<u16>();
                if ptr.is_null() || !ptr.is_aligned() {
                    return None;
                }
                RowOutput::Bf16(ptr)
            }
        }
        _ => return None,
    };
    Some((target, geom))
}

pub struct SkipSimplifiedLayerNormKernel {
    epsilon: f32,
}

pub struct SkipSimplifiedLayerNormFactory;

impl KernelFactory for SkipSimplifiedLayerNormFactory {
    fn create(&self, node: &Node, _input_shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(SkipSimplifiedLayerNormKernel {
            epsilon: node
                .attr("epsilon")
                .and_then(|a| a.as_float())
                .unwrap_or(1e-5),
        }))
    }
}

impl SkipSimplifiedLayerNormKernel {
    /// Unified L1-resident row-staged fast path for contiguous `Float32`,
    /// `Float16`, and `BFloat16` inputs and outputs.
    ///
    /// Eliminates whole-tensor staging allocations (up to four full `[B, S, H]`
    /// `Vec<f32>` buffers on FP16/BF16 models) and writes every output row
    /// through raw pointers so uninitialized `HostAllocator` outputs remain
    /// sound without forming `&mut [f32]` / `&mut [u16]`.
    fn try_row_staged(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<bool> {
        const OP: &str = "SkipSimplifiedLayerNormalization";
        let shape = inputs[0].shape;
        let Some(&hidden) = shape.last() else {
            return Ok(false);
        };
        if hidden == 0 || inputs[1].shape != shape {
            return Ok(false);
        }
        let Some(total_elems) = onnx_runtime_ir::checked_numel(shape) else {
            return Ok(false);
        };
        let Some((in_rows, in_geom)) = try_row_input(OP, "input", &inputs[0], total_elems) else {
            return Ok(false);
        };
        let Some((skip_rows, skip_geom)) = try_row_input(OP, "skip", &inputs[1], total_elems)
        else {
            return Ok(false);
        };
        let Ok(gamma_geom) = float_view_geometry(OP, "gamma", &inputs[2]) else {
            return Ok(false);
        };
        let has_bias = inputs.len() == 4 && !inputs[3].is_absent();
        let bias_geom = if has_bias {
            let Ok(geom) = float_view_geometry(OP, "bias", &inputs[3]) else {
                return Ok(false);
            };
            Some(geom)
        } else {
            None
        };
        let mut input_geoms = [in_geom, skip_geom, gamma_geom, gamma_geom];
        let input_geom_count = if let Some(b) = bias_geom {
            input_geoms[3] = b;
            4
        } else {
            3
        };
        let input_geoms = &input_geoms[..input_geom_count];

        let writes_mean = outputs
            .get(1)
            .is_some_and(|output| is_stats_shape(output.shape, shape));
        let writes_inv_std = outputs
            .get(2)
            .is_some_and(|output| is_stats_shape(output.shape, shape));
        let writes_sum = outputs.get(3).is_some_and(|output| output.shape == shape);

        let groups = total_elems / hidden;
        let mean_geom = if writes_mean {
            let Ok(geom) = float_view_geometry(OP, "mean", &output_as_view(&outputs[1])) else {
                return Ok(false);
            };
            if geom.elements() != groups {
                return Ok(false);
            }
            Some(geom)
        } else {
            None
        };
        let inv_std_geom = if writes_inv_std {
            let Ok(geom) = float_view_geometry(OP, "inv_std_var", &output_as_view(&outputs[2]))
            else {
                return Ok(false);
            };
            if geom.elements() != groups {
                return Ok(false);
            }
            Some(geom)
        } else {
            None
        };

        let Some((y_target, y_geom)) = try_row_output(
            OP,
            "output",
            &mut outputs[0],
            shape,
            total_elems,
            input_geoms,
        ) else {
            return Ok(false);
        };
        let sum_target = if writes_sum {
            let mut sum_disjoint = Vec::with_capacity(input_geoms.len() + 3);
            sum_disjoint.extend_from_slice(input_geoms);
            sum_disjoint.push(y_geom);
            if let Some(m) = mean_geom {
                sum_disjoint.push(m);
            }
            if let Some(inv) = inv_std_geom {
                sum_disjoint.push(inv);
            }
            let Some((target, _)) = try_row_output(
                OP,
                "input_skip_bias_sum",
                &mut outputs[3],
                shape,
                total_elems,
                &sum_disjoint,
            ) else {
                return Ok(false);
            };
            Some(target)
        } else {
            None
        };

        // Widen only the 1-row `gamma` and optional `bias` parameters (`O(hidden)`).
        let gamma = to_dense_f32_widen(OP, &inputs[2])?;
        let gamma_is_exact_identity = crate::kernels::simd_normalize::scale_shape_is_exact_identity(
            shape,
            shape.len() - 1,
            inputs[2].shape,
        );
        if gamma.len() != hidden || !gamma_is_exact_identity {
            return Err(EpError::KernelFailed(format!(
                "{OP}: gamma must have shape [{hidden}], got {:?}",
                inputs[2].shape
            )));
        }
        let bias = if has_bias {
            let b = to_dense_f32_widen(OP, &inputs[3])?;
            if b.len() != hidden || inputs[3].shape != [hidden] {
                return Err(EpError::KernelFailed(format!(
                    "{OP}: bias must have shape [{hidden}], got {:?}",
                    inputs[3].shape
                )));
            }
            Some(b)
        } else {
            None
        };

        if groups == 0 {
            return Ok(true);
        }

        // Single L1-resident row scratch allocation (`O(hidden)`).
        let in_slots = usize::from(in_rows.needs_scratch());
        let skip_slots = usize::from(skip_rows.needs_scratch());
        let out_slots = usize::from(sum_target.is_some());
        let mut scratch = vec![0.0f32; hidden * (in_slots + skip_slots + 1 + out_slots)];
        let (in_scratch, rest) = scratch.split_at_mut(hidden * in_slots);
        let (skip_scratch, rest) = rest.split_at_mut(hidden * skip_slots);
        let (work_row, out_row) = rest.split_at_mut(hidden);
        let mut inv_std_vars = writes_inv_std.then(|| vec![0.0f32; groups]);

        for group in 0..groups {
            let off = group * hidden;
            let in_row = in_rows.row(off, hidden, in_scratch);
            let skip_row = skip_rows.row(off, hidden, skip_scratch);
            let square_sum = crate::kernels::simd_sumsq::assemble_and_sum_of_squares(
                in_row,
                skip_row,
                bias.as_deref(),
                work_row,
            );
            let variance = square_sum / hidden as f32;
            let inv_std_var = 1.0 / (variance + self.epsilon).sqrt();
            if let Some(values) = inv_std_vars.as_mut() {
                values[group] = inv_std_var;
            }
            if let Some(sum_out) = sum_target {
                // SAFETY: `try_row_output` verified `sum_out` spans `total_elems`
                // aligned writable elements disjoint from all inputs, `y_target`,
                // and statistics outputs.
                unsafe { sum_out.write_row(off, work_row) };
                crate::kernels::simd_normalize::normalize_and_scale(
                    work_row,
                    out_row,
                    inv_std_var,
                    &gamma,
                );
                // SAFETY: `try_row_output` verified `y_target` spans `total_elems`
                // aligned writable elements disjoint from all inputs and `sum_out`.
                unsafe { y_target.write_row(off, out_row) };
            } else {
                crate::kernels::simd_normalize::normalize_and_scale_in_place(
                    work_row,
                    inv_std_var,
                    &gamma,
                );
                // SAFETY: `try_row_output` verified `y_target` spans `total_elems`
                // aligned writable elements disjoint from all inputs.
                unsafe { y_target.write_row(off, work_row) };
            }
        }

        if writes_mean {
            write_dense_f32_narrow(OP, &mut outputs[1], &vec![0.0f32; groups])?;
        }
        if let Some(inv_std_vars) = inv_std_vars {
            write_dense_f32_narrow(OP, &mut outputs[2], &inv_std_vars)?;
        }
        Ok(true)
    }
}

impl Kernel for SkipSimplifiedLayerNormKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        const OP: &str = "SkipSimplifiedLayerNormalization";
        check_arity(OP, inputs, outputs, 3, 4, 1)?;
        if outputs.len() > 4 {
            return Err(EpError::KernelFailed(format!(
                "{OP}: expected at most 4 outputs, got {}",
                outputs.len()
            )));
        }
        if self.try_row_staged(inputs, outputs)? {
            return Ok(());
        }
        let input = to_dense_f32_widen(OP, &inputs[0])?;
        let skip = to_dense_f32_widen(OP, &inputs[1])?;
        let gamma = to_dense_f32_widen(OP, &inputs[2])?;
        let bias = if inputs.len() == 4 && !inputs[3].is_absent() {
            Some(to_dense_f32_widen(OP, &inputs[3])?)
        } else {
            None
        };

        let shape = inputs[0].shape;
        let Some(&hidden) = shape.last() else {
            return Err(EpError::KernelFailed(format!(
                "{OP}: input must have rank at least 1"
            )));
        };
        if hidden == 0 {
            return Err(EpError::KernelFailed(format!(
                "{OP}: hidden (last) dimension must be non-empty"
            )));
        }
        let gamma_is_exact_identity = crate::kernels::simd_normalize::scale_shape_is_exact_identity(
            shape,
            shape.len() - 1,
            inputs[2].shape,
        );
        if gamma.len() != hidden || !gamma_is_exact_identity {
            return Err(EpError::KernelFailed(format!(
                "{OP}: gamma must have shape [{hidden}], got {:?}",
                inputs[2].shape
            )));
        }
        if let Some(bias) = bias.as_deref()
            && (bias.len() != hidden || inputs[3].shape != [hidden])
        {
            return Err(EpError::KernelFailed(format!(
                "{OP}: bias must have shape [{hidden}], got {:?}",
                inputs[3].shape
            )));
        }

        let groups = input.len() / hidden;
        let writes_mean = outputs
            .get(1)
            .is_some_and(|output| is_stats_shape(output.shape, shape));
        let writes_inv_std = outputs
            .get(2)
            .is_some_and(|output| is_stats_shape(output.shape, shape));
        let writes_sum = outputs.get(3).is_some_and(|output| output.shape == shape);

        // General path: broadcasting `skip`, strided/unaligned/aliased views,
        // or Float64 storage. `skip` is resolved one row at a time — the
        // previous implementation unravelled every *element* through `rank`
        // integer divisions, which cost more than the normalization itself.
        let skip_strides = broadcast_strides(inputs[1].shape, shape, OP)?;
        let rank = shape.len();
        let skip_last_stride = skip_strides[rank - 1];
        let group_shape = &shape[..rank - 1];
        let group_skip_strides = &skip_strides[..rank - 1];

        let mut output = vec![0.0f32; input.len()];
        let mut sum_scratch = if writes_sum {
            vec![0.0f32; input.len()]
        } else {
            Vec::new()
        };
        let mut inv_std_vars = writes_inv_std.then(|| vec![0.0f32; groups]);
        // Coordinates over the leading (group) axes, advanced odometer-style so
        // the per-row `skip` base is maintained without any division.
        let mut group_coords = vec![0usize; group_shape.len()];
        let mut skip_base = 0usize;
        // When `skip` broadcasts along the normalized axis there is one scalar
        // per row. Materializing it into a row lets every path in this kernel
        // share one reduction, so a broadcast `skip` and its expansion agree
        // bit-for-bit on every ISA.
        let mut broadcast_skip_row = if skip_last_stride == 0 {
            vec![0.0f32; hidden]
        } else {
            Vec::new()
        };
        for group in 0..groups {
            let input_row = &input[group * hidden..group * hidden + hidden];
            let skip_row = if skip_last_stride == 1 {
                &skip[skip_base..skip_base + hidden]
            } else {
                broadcast_skip_row.fill(skip[skip_base]);
                &broadcast_skip_row
            };
            let out_row = &mut output[group * hidden..group * hidden + hidden];
            if writes_sum {
                let sum_row = &mut sum_scratch[group * hidden..group * hidden + hidden];
                let square_sum = crate::kernels::simd_sumsq::assemble_and_sum_of_squares(
                    input_row,
                    skip_row,
                    bias.as_deref(),
                    sum_row,
                );
                let variance = square_sum / hidden as f32;
                let inv_std_var = 1.0 / (variance + self.epsilon).sqrt();
                if let Some(values) = inv_std_vars.as_mut() {
                    values[group] = inv_std_var;
                }
                crate::kernels::simd_normalize::normalize_and_scale(
                    sum_row,
                    out_row,
                    inv_std_var,
                    &gamma,
                );
            } else {
                let square_sum = crate::kernels::simd_sumsq::assemble_and_sum_of_squares(
                    input_row,
                    skip_row,
                    bias.as_deref(),
                    out_row,
                );
                let variance = square_sum / hidden as f32;
                let inv_std_var = 1.0 / (variance + self.epsilon).sqrt();
                if let Some(values) = inv_std_vars.as_mut() {
                    values[group] = inv_std_var;
                }
                crate::kernels::simd_normalize::normalize_and_scale_in_place(
                    out_row,
                    inv_std_var,
                    &gamma,
                );
            }
            // Advance the odometer to the next group's `skip` row.
            for axis in (0..group_shape.len()).rev() {
                group_coords[axis] += 1;
                skip_base += group_skip_strides[axis];
                if group_coords[axis] < group_shape[axis] {
                    break;
                }
                skip_base -= group_coords[axis] * group_skip_strides[axis];
                group_coords[axis] = 0;
            }
        }

        write_dense_f32_narrow(OP, &mut outputs[0], &output)?;
        if writes_mean {
            write_dense_f32_narrow(OP, &mut outputs[1], &vec![0.0f32; groups])?;
        }
        if let Some(inv_std_vars) = inv_std_vars {
            write_dense_f32_narrow(OP, &mut outputs[2], &inv_std_vars)?;
        }
        if writes_sum {
            write_dense_f32_narrow(OP, &mut outputs[3], &sum_scratch)?;
        }
        Ok(())
    }

    fn supports_strided_input(&self, _input_idx: usize) -> bool {
        true
    }
}

fn is_stats_shape(candidate: &[usize], input: &[usize]) -> bool {
    candidate.len() == input.len()
        && candidate.last() == Some(&1)
        && candidate[..candidate.len() - 1] == input[..input.len() - 1]
}

fn row_major_strides(shape: &[usize]) -> Vec<usize> {
    let mut strides = vec![1; shape.len()];
    for axis in (0..shape.len().saturating_sub(1)).rev() {
        strides[axis] = strides[axis + 1] * shape[axis + 1];
    }
    strides
}

fn broadcast_strides(source: &[usize], target: &[usize], op: &str) -> Result<Vec<usize>> {
    if source.len() > target.len() {
        return Err(EpError::KernelFailed(format!(
            "{op}: skip shape {source:?} is not broadcastable to input shape {target:?}"
        )));
    }
    let source_contiguous = row_major_strides(source);
    let offset = target.len() - source.len();
    let mut strides = vec![0; target.len()];
    for axis in 0..source.len() {
        let source_dim = source[axis];
        let target_dim = target[offset + axis];
        if source_dim != 1 && source_dim != target_dim {
            return Err(EpError::KernelFailed(format!(
                "{op}: skip shape {source:?} is not broadcastable to input shape {target:?}"
            )));
        }
        if source_dim != 1 {
            strides[offset + axis] = source_contiguous[axis];
        }
    }
    Ok(strides)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CpuExecutionProvider;
    use crate::kernels::testutil::Owned;
    use onnx_runtime_ep_api::ExecutionProvider;
    use onnx_runtime_ir::{Attribute, DataType, Graph, Node, NodeId, static_shape};
    use onnx_runtime_loader::{Model, encode_model_proto};

    fn kernel(epsilon: Option<f32>, with_bias: bool, with_sum: bool) -> Box<dyn Kernel> {
        let mut graph = Graph::new();
        graph.set_opset_import("com.microsoft", 1);
        let mut inputs = Vec::new();
        for (name, shape) in [
            ("input", vec![1, 2, 4]),
            ("skip", vec![1, 2, 4]),
            ("gamma", vec![4]),
        ] {
            let value = graph.create_named_value(name, DataType::Float32, static_shape(shape));
            graph.add_input(value);
            inputs.push(Some(value));
        }
        if with_bias {
            let value = graph.create_named_value("bias", DataType::Float32, static_shape([4]));
            graph.add_input(value);
            inputs.push(Some(value));
        }

        let output = graph.create_named_value("output", DataType::Float32, static_shape([1, 2, 4]));
        let outputs = if with_sum {
            let mean = graph.create_value(DataType::Float32, Vec::new());
            let inv_std = graph.create_value(DataType::Float32, Vec::new());
            let sum = graph.create_named_value(
                "input_skip_bias_sum",
                DataType::Float32,
                static_shape([1, 2, 4]),
            );
            graph.add_output(sum);
            vec![output, mean, inv_std, sum]
        } else {
            vec![output]
        };
        let mut node = Node::new(
            NodeId(0),
            "SkipSimplifiedLayerNormalization",
            inputs,
            outputs,
        );
        node.set_domain("com.microsoft");
        if let Some(epsilon) = epsilon {
            node.attributes
                .insert("epsilon".into(), Attribute::Float(epsilon));
        }
        let node_id = graph.insert_node(node);
        graph.add_output(output);

        let model = Model::new(&graph);
        let proto = encode_model_proto(&model).unwrap();
        assert_eq!(
            proto.graph.as_ref().unwrap().node[0].op_type,
            "SkipSimplifiedLayerNormalization"
        );
        CpuExecutionProvider::new()
            .unwrap()
            .get_kernel(model.graph.node(node_id), &[], 1)
            .unwrap()
    }

    fn reference(
        input: &[f32],
        skip: &[f32],
        gamma: &[f32],
        bias: Option<&[f32]>,
        epsilon: f32,
    ) -> (Vec<f32>, Vec<f32>) {
        let hidden = gamma.len();
        let sum = input
            .iter()
            .zip(skip)
            .enumerate()
            .map(|(index, (&input, &skip))| {
                input + skip + bias.map_or(0.0, |bias| bias[index % hidden])
            })
            .collect::<Vec<_>>();
        let mut output = Vec::with_capacity(sum.len());
        for row in sum.chunks_exact(hidden) {
            let variance = row.iter().map(|value| value * value).sum::<f32>() / hidden as f32;
            let inv = 1.0 / (variance + epsilon).sqrt();
            output.extend(
                row.iter()
                    .zip(gamma)
                    .map(|(&value, &scale)| value * inv * scale),
            );
        }
        (output, sum)
    }

    fn assert_close(got: &[f32], want: &[f32]) {
        assert_eq!(got.len(), want.len());
        for (index, (&got, &want)) in got.iter().zip(want).enumerate() {
            assert!((got - want).abs() < 1e-5, "{index}: {got} != {want}");
        }
    }

    #[test]
    fn skip_simplified_layer_norm_basic_writes_residual_sum() {
        let input_data = [1., 2., 3., 4., -1., 0., 1., 2.];
        let skip_data = [0.5, -1., 1., 0., 1., 2., -1., 0.5];
        let gamma_data = [1., 2., 0.5, 1.5];
        let (want, want_sum) = reference(&input_data, &skip_data, &gamma_data, None, 1e-4);
        let input = Owned::f32(&[1, 2, 4], &input_data);
        let skip = Owned::f32(&[1, 2, 4], &skip_data);
        let gamma = Owned::f32(&[4], &gamma_data);
        let mut output = Owned::zeros_f32(&[1, 2, 4]);
        let mut mean = Owned::zeros_f32(&[]);
        let mut inv_std = Owned::zeros_f32(&[]);
        let mut sum = Owned::zeros_f32(&[1, 2, 4]);
        kernel(Some(1e-4), false, true)
            .execute(
                &[input.view(), skip.view(), gamma.view()],
                &mut [
                    output.view_mut(),
                    mean.view_mut(),
                    inv_std.view_mut(),
                    sum.view_mut(),
                ],
            )
            .unwrap();
        assert_close(&output.to_f32(), &want);
        assert_close(&sum.to_f32(), &want_sum);
    }

    #[test]
    fn skip_simplified_layer_norm_bias_precedes_norm_and_sum_output() {
        let input_data = [1., 2., 3., 4., -1., 0., 1., 2.];
        let skip_data = [0.5, -1., 1., 0., 1., 2., -1., 0.5];
        let gamma_data = [1., 2., 0.5, 1.5];
        let bias_data = [0.25, -0.5, 1., 2.];
        let (want, want_sum) =
            reference(&input_data, &skip_data, &gamma_data, Some(&bias_data), 1e-4);
        let input = Owned::f32(&[1, 2, 4], &input_data);
        let skip = Owned::f32(&[1, 2, 4], &skip_data);
        let gamma = Owned::f32(&[4], &gamma_data);
        let bias = Owned::f32(&[4], &bias_data);
        let mut output = Owned::zeros_f32(&[1, 2, 4]);
        let mut mean = Owned::zeros_f32(&[]);
        let mut inv_std = Owned::zeros_f32(&[]);
        let mut sum = Owned::zeros_f32(&[1, 2, 4]);
        kernel(Some(1e-4), true, true)
            .execute(
                &[input.view(), skip.view(), gamma.view(), bias.view()],
                &mut [
                    output.view_mut(),
                    mean.view_mut(),
                    inv_std.view_mut(),
                    sum.view_mut(),
                ],
            )
            .unwrap();
        assert_close(&output.to_f32(), &want);
        assert_close(&sum.to_f32(), &want_sum);
    }

    #[test]
    fn skip_simplified_layer_norm_uses_default_epsilon() {
        let input_data = [1., 2., 3., 4., -1., 0., 1., 2.];
        let skip_data = [0.5, -1., 1., 0., 1., 2., -1., 0.5];
        let gamma_data = [1., 2., 0.5, 1.5];
        let (want, _) = reference(&input_data, &skip_data, &gamma_data, None, 1e-5);
        let input = Owned::f32(&[1, 2, 4], &input_data);
        let skip = Owned::f32(&[1, 2, 4], &skip_data);
        let gamma = Owned::f32(&[4], &gamma_data);
        let mut output = Owned::zeros_f32(&[1, 2, 4]);
        kernel(None, false, false)
            .execute(
                &[input.view(), skip.view(), gamma.view()],
                &mut [output.view_mut()],
            )
            .unwrap();
        assert_close(&output.to_f32(), &want);
    }

    #[test]
    fn skip_simplified_layer_norm_output_only_succeeds() {
        let input_data = [1., 2., 3., 4., -1., 0., 1., 2.];
        let skip_data = [0.5, -1., 1., 0., 1., 2., -1., 0.5];
        let gamma_data = [1., 2., 0.5, 1.5];
        let (want, _) = reference(&input_data, &skip_data, &gamma_data, None, 1e-4);
        let input = Owned::f32(&[1, 2, 4], &input_data);
        let skip = Owned::f32(&[1, 2, 4], &skip_data);
        let gamma = Owned::f32(&[4], &gamma_data);
        let mut output = Owned::zeros_f32(&[1, 2, 4]);
        kernel(Some(1e-4), false, false)
            .execute(
                &[input.view(), skip.view(), gamma.view()],
                &mut [output.view_mut()],
            )
            .unwrap();
        assert_close(&output.to_f32(), &want);
    }

    #[test]
    fn skip_simplified_layer_norm_broadcasts_seq_hidden_skip() {
        let input_data = (1..=16).map(|value| value as f32).collect::<Vec<_>>();
        let skip_data = [1., 0., -1., 2., 0.5, -0.5, 1.5, -1.5];
        let gamma_data = [1., 1., 1., 1.];
        let expanded_skip = skip_data.repeat(2);
        let (want, _) = reference(&input_data, &expanded_skip, &gamma_data, None, 1e-5);
        let input = Owned::f32(&[2, 2, 4], &input_data);
        let skip = Owned::f32(&[2, 4], &skip_data);
        let gamma = Owned::f32(&[4], &gamma_data);
        let mut output = Owned::zeros_f32(&[2, 2, 4]);
        SkipSimplifiedLayerNormKernel { epsilon: 1e-5 }
            .execute(
                &[input.view(), skip.view(), gamma.view()],
                &mut [output.view_mut()],
            )
            .unwrap();
        assert_close(&output.to_f32(), &want);
    }

    #[test]
    fn skip_simplified_layer_norm_vector_bulk_and_remainder_match_reference() {
        for hidden in [13, 4096] {
            let shape = [2, hidden];
            let input_data = (0..2 * hidden)
                .map(|index| (index % 31) as f32 * 0.03125 - 0.5)
                .collect::<Vec<_>>();
            let skip_data = (0..2 * hidden)
                .map(|index| (index % 17) as f32 * -0.015625 + 0.125)
                .collect::<Vec<_>>();
            let gamma_data = (0..hidden)
                .map(|index| 0.75 + (index % 11) as f32 * 0.03125)
                .collect::<Vec<_>>();
            let bias_data = (0..hidden)
                .map(|index| (index % 7) as f32 * 0.0078125 - 0.015625)
                .collect::<Vec<_>>();
            let (want, want_sum) =
                reference(&input_data, &skip_data, &gamma_data, Some(&bias_data), 1e-5);
            let input = Owned::f32(&shape, &input_data);
            let skip = Owned::f32(&shape, &skip_data);
            let gamma = Owned::f32(&[hidden], &gamma_data);
            let bias = Owned::f32(&[hidden], &bias_data);
            let mut output = Owned::zeros_f32(&shape);
            let mut mean = Owned::zeros_f32(&[2, 1]);
            let mut inv_std = Owned::zeros_f32(&[2, 1]);
            let mut sum = Owned::zeros_f32(&shape);

            SkipSimplifiedLayerNormKernel { epsilon: 1e-5 }
                .execute(
                    &[input.view(), skip.view(), gamma.view(), bias.view()],
                    &mut [
                        output.view_mut(),
                        mean.view_mut(),
                        inv_std.view_mut(),
                        sum.view_mut(),
                    ],
                )
                .unwrap();

            assert_close(&output.to_f32(), &want);
            assert_eq!(sum.to_f32(), want_sum);
            assert_eq!(mean.to_f32(), vec![0.0; 2]);
            let want_inv_std = want_sum
                .chunks_exact(hidden)
                .map(|row| {
                    1.0 / (row.iter().map(|value| value * value).sum::<f32>() / hidden as f32
                        + 1e-5)
                        .sqrt()
                })
                .collect::<Vec<_>>();
            assert_close(&inv_std.to_f32(), &want_inv_std);
        }
    }

    #[test]
    fn skip_simplified_layer_norm_simd_matches_scalar_across_dtypes() {
        // The f32 four-output form takes the SIMD sum-square reduction. Compare
        // it with the scalar reference for both its remainder and bulk paths.
        for (hidden, with_bias) in [(13, false), (257, true)] {
            let shape = [2, hidden];
            let input_data = (0..2 * hidden)
                .map(|i| (i % 37) as f32 * 0.046875 - 0.75)
                .collect::<Vec<_>>();
            let skip_data = (0..2 * hidden)
                .map(|i| (i % 23) as f32 * -0.03125 + 0.3125)
                .collect::<Vec<_>>();
            let gamma_data = (0..hidden)
                .map(|i| 0.625 + (i % 13) as f32 * 0.0390625)
                .collect::<Vec<_>>();
            let bias_data = (0..hidden)
                .map(|i| (i % 9) as f32 * 0.015625 - 0.0625)
                .collect::<Vec<_>>();
            let bias = with_bias.then_some(bias_data.as_slice());
            let (want, want_sum) = reference(&input_data, &skip_data, &gamma_data, bias, 1e-5);

            let input = Owned::f32(&shape, &input_data);
            let skip = Owned::f32(&shape, &skip_data);
            let gamma = Owned::f32(&[hidden], &gamma_data);
            let bias = Owned::f32(&[hidden], &bias_data);
            let mut output = Owned::zeros_f32(&shape);
            let mut mean = Owned::zeros_f32(&[2, 1]);
            let mut inv_std = Owned::zeros_f32(&[2, 1]);
            let mut sum = Owned::zeros_f32(&shape);
            let inputs = if with_bias {
                vec![input.view(), skip.view(), gamma.view(), bias.view()]
            } else {
                vec![input.view(), skip.view(), gamma.view()]
            };
            SkipSimplifiedLayerNormKernel { epsilon: 1e-5 }
                .execute(
                    &inputs,
                    &mut [
                        output.view_mut(),
                        mean.view_mut(),
                        inv_std.view_mut(),
                        sum.view_mut(),
                    ],
                )
                .unwrap();

            assert_eq!(sum.to_f32(), want_sum, "hidden={hidden}");
            assert_eq!(mean.to_f32(), vec![0.0; 2], "hidden={hidden}");
            assert_close(&output.to_f32(), &want);
            let want_inv_std = want_sum
                .chunks_exact(hidden)
                .map(|row| {
                    1.0 / (row.iter().map(|x| x * x).sum::<f32>() / hidden as f32 + 1e-5).sqrt()
                })
                .collect::<Vec<_>>();
            assert_close(&inv_std.to_f32(), &want_inv_std);
        }

        // Reduced-precision tensors use the scalar widened path. Verify that
        // its narrowing agrees with the same scalar oracle for both dtypes.
        for (dtype, hidden, with_bias) in [
            (DataType::Float16, 13, false),
            (DataType::BFloat16, 257, true),
        ] {
            let shape = [2, hidden];
            let values = (0..2 * hidden)
                .map(|i| (i % 29) as f32 * 0.0625 - 0.875)
                .collect::<Vec<_>>();
            let skip_values = (0..2 * hidden)
                .map(|i| (i % 19) as f32 * -0.03125 + 0.25)
                .collect::<Vec<_>>();
            let gamma_values = (0..hidden)
                .map(|i| 0.75 + (i % 7) as f32 * 0.0625)
                .collect::<Vec<_>>();
            let bias_values = (0..hidden)
                .map(|i| (i % 5) as f32 * 0.03125 - 0.0625)
                .collect::<Vec<_>>();
            let (input, skip, gamma, bias) = match dtype {
                DataType::Float16 => (
                    Owned::f16(&shape, &values),
                    Owned::f16(&shape, &skip_values),
                    Owned::f16(&[hidden], &gamma_values),
                    Owned::f16(&[hidden], &bias_values),
                ),
                DataType::BFloat16 => (
                    Owned::bf16(&shape, &values),
                    Owned::bf16(&shape, &skip_values),
                    Owned::bf16(&[hidden], &gamma_values),
                    Owned::bf16(&[hidden], &bias_values),
                ),
                _ => unreachable!(),
            };
            let widen = |tensor: &Owned| match dtype {
                DataType::Float16 => tensor.to_f16_as_f32(),
                DataType::BFloat16 => tensor.to_bf16_as_f32(),
                _ => unreachable!(),
            };
            let input_values = widen(&input);
            let skip_values = widen(&skip);
            let gamma_values = widen(&gamma);
            let bias_values = widen(&bias);
            let (want, want_sum) = reference(
                &input_values,
                &skip_values,
                &gamma_values,
                with_bias.then_some(bias_values.as_slice()),
                1e-5,
            );
            let mut output = Owned::zeros(dtype, &shape);
            let mut mean = Owned::zeros(dtype, &[2, 1]);
            let mut inv_std = Owned::zeros(dtype, &[2, 1]);
            let mut sum = Owned::zeros(dtype, &shape);
            let inputs = if with_bias {
                vec![input.view(), skip.view(), gamma.view(), bias.view()]
            } else {
                vec![input.view(), skip.view(), gamma.view()]
            };
            SkipSimplifiedLayerNormKernel { epsilon: 1e-5 }
                .execute(
                    &inputs,
                    &mut [
                        output.view_mut(),
                        mean.view_mut(),
                        inv_std.view_mut(),
                        sum.view_mut(),
                    ],
                )
                .unwrap();
            let got = widen(&output);
            let got_sum = widen(&sum);
            let got_inv_std = widen(&inv_std);
            let narrow = |values: &[f32]| match dtype {
                DataType::Float16 => Owned::f16(&[values.len()], values).to_f16_as_f32(),
                DataType::BFloat16 => Owned::bf16(&[values.len()], values).to_bf16_as_f32(),
                _ => unreachable!(),
            };
            assert_eq!(got_sum, narrow(&want_sum), "{dtype:?} sum");
            assert_eq!(widen(&mean), vec![0.0; 2], "{dtype:?} mean");
            let tolerance = if dtype == DataType::Float16 {
                1e-3
            } else {
                1e-2
            };
            for (got, want) in got.iter().zip(narrow(&want)) {
                assert!(
                    (got - want).abs() <= tolerance,
                    "{dtype:?}: {got} != {want}"
                );
            }
            let want_inv_std = want_sum
                .chunks_exact(hidden)
                .map(|row| {
                    1.0 / (row.iter().map(|x| x * x).sum::<f32>() / hidden as f32 + 1e-5).sqrt()
                })
                .collect::<Vec<_>>();
            for (got, want) in got_inv_std.iter().zip(narrow(&want_inv_std)) {
                assert!(
                    (got - want).abs() <= tolerance,
                    "{dtype:?}: {got} != {want}"
                );
            }
        }
    }

    #[test]
    fn skip_simplified_layer_norm_f16_widens_and_narrows() {
        let input = Owned::f16(&[1, 1, 4], &[1., 2., 3., 4.]);
        let skip = Owned::f16(&[1, 1, 4], &[0.5, -1., 1., 0.]);
        let gamma = Owned::f16(&[4], &[1., 2., 0.5, 1.5]);
        let mut output = Owned::zeros(DataType::Float16, &[1, 1, 4]);
        let mut mean = Owned::zeros(DataType::Float16, &[1, 1, 1]);
        let mut inv_std = Owned::zeros(DataType::Float16, &[1, 1, 1]);
        let mut sum = Owned::zeros(DataType::Float16, &[1, 1, 4]);
        SkipSimplifiedLayerNormKernel { epsilon: 1e-4 }
            .execute(
                &[input.view(), skip.view(), gamma.view()],
                &mut [
                    output.view_mut(),
                    mean.view_mut(),
                    inv_std.view_mut(),
                    sum.view_mut(),
                ],
            )
            .unwrap();
        let (want, want_sum) = reference(
            &[1., 2., 3., 4.],
            &[0.5, -1., 1., 0.],
            &[1., 2., 0.5, 1.5],
            None,
            1e-4,
        );
        for (got, expected) in output.to_f16_as_f32().iter().zip(&want) {
            assert!((got - expected).abs() < 1e-3);
        }
        for (got, expected) in sum.to_f16_as_f32().iter().zip(&want_sum) {
            assert!((got - expected).abs() < 1e-3);
        }
    }

    #[test]
    fn skip_simplified_layer_norm_bf16_widens_and_narrows() {
        let input = Owned::bf16(&[1, 1, 4], &[1., 2., 3., 4.]);
        let skip = Owned::bf16(&[1, 1, 4], &[0.5, -1., 1., 0.]);
        let gamma = Owned::bf16(&[4], &[1., 2., 0.5, 1.5]);
        let mut output = Owned::zeros(DataType::BFloat16, &[1, 1, 4]);
        SkipSimplifiedLayerNormKernel { epsilon: 1e-4 }
            .execute(
                &[input.view(), skip.view(), gamma.view()],
                &mut [output.view_mut()],
            )
            .unwrap();
        let (want, _) = reference(
            &[1., 2., 3., 4.],
            &[0.5, -1., 1., 0.],
            &[1., 2., 0.5, 1.5],
            None,
            1e-4,
        );
        for (got, expected) in output.to_bf16_as_f32().iter().zip(&want) {
            assert!((got - expected).abs() < 1e-2);
        }
    }

    /// Deterministic pseudo-random values covering positive/negative magnitudes.
    fn values(len: usize, seed: u64) -> Vec<f32> {
        let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
        (0..len)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                ((state >> 40) as i32 - (1 << 23)) as f32 * (1.0 / (1 << 20) as f32)
            })
            .collect()
    }

    fn bits(values: &[f32]) -> Vec<u32> {
        values.iter().map(|value| value.to_bits()).collect()
    }

    /// Binding `input_skip_bias_sum` selects a different internal buffer for the
    /// assembled row; it must not perturb the primary output by even one bit.
    #[test]
    fn skip_simplified_layer_norm_sum_binding_is_output_bit_identical() {
        for shape in [
            vec![1usize, 1, 896],
            vec![1, 1, 4096],
            vec![1, 7, 3],
            vec![2, 3, 1537],
            vec![5],
            vec![2, 2, 3, 17],
        ] {
            let hidden = *shape.last().unwrap();
            let len: usize = shape.iter().product();
            let groups = len / hidden;
            let mut stats_shape = shape.clone();
            *stats_shape.last_mut().unwrap() = 1;
            for with_bias in [false, true] {
                let input = Owned::f32(&shape, &values(len, 11));
                let skip = Owned::f32(&shape, &values(len, 29));
                let gamma = Owned::f32(&[hidden], &values(hidden, 43));
                let bias = Owned::f32(&[hidden], &values(hidden, 71));
                let mut inputs = vec![input.view(), skip.view(), gamma.view()];
                if with_bias {
                    inputs.push(bias.view());
                }

                let mut only_output = Owned::zeros_f32(&shape);
                SkipSimplifiedLayerNormKernel { epsilon: 1e-5 }
                    .execute(&inputs, &mut [only_output.view_mut()])
                    .unwrap();

                let mut full_output = Owned::zeros_f32(&shape);
                let mut mean = Owned::zeros_f32(&stats_shape);
                let mut inv_std = Owned::zeros_f32(&stats_shape);
                let mut sum = Owned::zeros_f32(&shape);
                SkipSimplifiedLayerNormKernel { epsilon: 1e-5 }
                    .execute(
                        &inputs,
                        &mut [
                            full_output.view_mut(),
                            mean.view_mut(),
                            inv_std.view_mut(),
                            sum.view_mut(),
                        ],
                    )
                    .unwrap();

                assert_eq!(
                    bits(&only_output.to_f32()),
                    bits(&full_output.to_f32()),
                    "shape {shape:?} bias={with_bias}: output differs when the \
                     residual-sum slot is bound"
                );
                assert_eq!(mean.to_f32(), vec![0.0f32; groups]);
                // The residual sum must equal input + skip (+ bias) exactly.
                let expected_sum: Vec<f32> = input
                    .to_f32()
                    .iter()
                    .zip(skip.to_f32().iter())
                    .enumerate()
                    .map(|(index, (&x, &s))| {
                        x + s
                            + if with_bias {
                                gamma_free_bias(&bias.to_f32(), index, hidden)
                            } else {
                                0.0
                            }
                    })
                    .collect();
                assert_eq!(bits(&sum.to_f32()), bits(&expected_sum), "shape {shape:?}");
            }
        }
    }

    fn gamma_free_bias(bias: &[f32], index: usize, hidden: usize) -> f32 {
        bias[index % hidden]
    }

    /// A broadcasting `skip` must produce exactly what the materially expanded
    /// `skip` produces — the row-resolution fast path replaced a per-element
    /// index unravel, so every broadcast form needs a bit-exact guard.
    #[test]
    fn skip_simplified_layer_norm_broadcast_matches_expanded_skip() {
        // `hidden` must cross the 8-lane accumulator width used by
        // `simd_sumsq`: below it the lane-parallel reduction degenerates to a
        // serial remainder loop and cannot distinguish accumulation orders.
        for hidden in [5usize, 8, 33, 128] {
            let shape = [2usize, 3, hidden];
            let len: usize = shape.iter().product();
            let input_data = values(len, 101);
            let gamma_data = values(hidden, 103);

            for skip_shape in [
                vec![hidden],
                vec![1, hidden],
                vec![3, hidden],
                vec![1, 3, hidden],
                vec![2, 1, hidden],
                vec![2, 3, hidden],
                vec![1],
                vec![3, 1],
                vec![2, 3, 1],
            ] {
                let skip_len: usize = skip_shape.iter().product();
                let skip_data = values(skip_len, 107);

                // Materialize the broadcast by hand, right-aligned NumPy rules.
                let offset = shape.len() - skip_shape.len();
                let mut expanded = vec![0.0f32; len];
                for (flat, slot) in expanded.iter_mut().enumerate() {
                    let mut remainder = flat;
                    let mut coords = [0usize; 3];
                    for axis in (0..shape.len()).rev() {
                        coords[axis] = remainder % shape[axis];
                        remainder /= shape[axis];
                    }
                    let mut source = 0usize;
                    let mut stride = 1usize;
                    for axis in (0..skip_shape.len()).rev() {
                        let coord = if skip_shape[axis] == 1 {
                            0
                        } else {
                            coords[offset + axis]
                        };
                        source += coord * stride;
                        stride *= skip_shape[axis];
                    }
                    *slot = skip_data[source];
                }

                let input = Owned::f32(&shape, &input_data);
                let gamma = Owned::f32(&[hidden], &gamma_data);
                let broadcast_skip = Owned::f32(&skip_shape, &skip_data);
                let expanded_skip = Owned::f32(&shape, &expanded);

                let mut broadcast_output = Owned::zeros_f32(&shape);
                SkipSimplifiedLayerNormKernel { epsilon: 1e-5 }
                    .execute(
                        &[input.view(), broadcast_skip.view(), gamma.view()],
                        &mut [broadcast_output.view_mut()],
                    )
                    .unwrap();

                let mut expanded_output = Owned::zeros_f32(&shape);
                SkipSimplifiedLayerNormKernel { epsilon: 1e-5 }
                    .execute(
                        &[input.view(), expanded_skip.view(), gamma.view()],
                        &mut [expanded_output.view_mut()],
                    )
                    .unwrap();

                assert_eq!(
                    bits(&broadcast_output.to_f32()),
                    bits(&expanded_output.to_f32()),
                    "hidden {hidden}, skip shape {skip_shape:?} does not match its expansion"
                );
            }
        }
    }

    /// f16/bf16 outputs take the narrowing path, which previously reassembled
    /// every element through an index unravel. Pin it against the f32 kernel.
    #[test]
    fn skip_simplified_layer_norm_narrowed_output_matches_narrowed_f32() {
        let shape = [2usize, 129];
        let len: usize = shape.iter().product();
        let hidden = shape[1];
        let input_data = values(len, 211);
        let skip_data = values(len, 223);
        let gamma_data = values(hidden, 227);

        let mut reference_output = Owned::zeros_f32(&shape);
        SkipSimplifiedLayerNormKernel { epsilon: 1e-5 }
            .execute(
                &[
                    Owned::f32(&shape, &input_data).view(),
                    Owned::f32(&shape, &skip_data).view(),
                    Owned::f32(&[hidden], &gamma_data).view(),
                ],
                &mut [reference_output.view_mut()],
            )
            .unwrap();
        let reference_output = reference_output.to_f32();

        let mut narrowed = Owned::zeros(DataType::Float16, &shape);
        SkipSimplifiedLayerNormKernel { epsilon: 1e-5 }
            .execute(
                &[
                    Owned::f32(&shape, &input_data).view(),
                    Owned::f32(&shape, &skip_data).view(),
                    Owned::f32(&[hidden], &gamma_data).view(),
                ],
                &mut [narrowed.view_mut()],
            )
            .unwrap();
        let expected: Vec<f32> = reference_output
            .iter()
            .map(|&value| half::f16::from_f32(value).to_f32())
            .collect();
        assert_eq!(narrowed.to_f16_as_f32(), expected);
    }

    /// NaN / +-Inf / denormal inputs must propagate identically whether or not
    /// the residual-sum output is bound.
    #[test]
    fn skip_simplified_layer_norm_propagates_non_finite_and_denormals() {
        let hidden = 8;
        let shape = [2usize, hidden];
        let input_data = [
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::MIN_POSITIVE / 4.0,
            -f32::MIN_POSITIVE / 4.0,
            0.0,
            -0.0,
            1.0,
            1e30,
            -1e30,
            1e-30,
            -1e-30,
            f32::MAX,
            f32::MIN,
            2.0,
            -2.0,
        ];
        let skip_data = [0.5f32; 16];
        let gamma_data = [1.0f32; 8];

        let mut short = Owned::zeros_f32(&shape);
        SkipSimplifiedLayerNormKernel { epsilon: 1e-5 }
            .execute(
                &[
                    Owned::f32(&shape, &input_data).view(),
                    Owned::f32(&shape, &skip_data).view(),
                    Owned::f32(&[hidden], &gamma_data).view(),
                ],
                &mut [short.view_mut()],
            )
            .unwrap();

        let mut long = Owned::zeros_f32(&shape);
        let mut mean = Owned::zeros_f32(&[2, 1]);
        let mut inv_std = Owned::zeros_f32(&[2, 1]);
        let mut sum = Owned::zeros_f32(&shape);
        SkipSimplifiedLayerNormKernel { epsilon: 1e-5 }
            .execute(
                &[
                    Owned::f32(&shape, &input_data).view(),
                    Owned::f32(&shape, &skip_data).view(),
                    Owned::f32(&[hidden], &gamma_data).view(),
                ],
                &mut [
                    long.view_mut(),
                    mean.view_mut(),
                    inv_std.view_mut(),
                    sum.view_mut(),
                ],
            )
            .unwrap();

        assert_eq!(bits(&short.to_f32()), bits(&long.to_f32()));
        // Row 0 contains NaN/Inf, so every normalized element there is non-finite.
        assert!(short.to_f32()[..hidden].iter().all(|v| !v.is_finite()));
        for (index, (&got, &x)) in sum.to_f32().iter().zip(&input_data).enumerate() {
            let want = x + 0.5;
            assert_eq!(got.to_bits(), want.to_bits(), "residual sum at {index}");
        }
    }

    /// In-place aliasing of `outputs[0]` or `outputs[3]` with `inputs[0]`/`inputs[1]`
    /// must decline the direct-write path and produce bit-identical results.
    #[test]
    fn skip_simplified_layer_norm_in_place_aliased_f32_matches_disjoint() {
        use onnx_runtime_ep_api::{DevicePtr, DevicePtrMut};
        use onnx_runtime_ir::DeviceId;

        let shape = [3usize, 37];
        let strides = [37i64, 1];
        let len: usize = shape.iter().product();
        let hidden = shape[1];
        let input_data = values(len, 307);
        let skip_data = values(len, 311);
        let gamma_data = values(hidden, 313);
        let bias_data = values(hidden, 317);

        let mut want_y = Owned::zeros_f32(&shape);
        let mut want_mean = Owned::zeros_f32(&[3, 1]);
        let mut want_inv_std = Owned::zeros_f32(&[3, 1]);
        let mut want_sum = Owned::zeros_f32(&shape);
        let input_owned = Owned::f32(&shape, &input_data);
        let skip_owned = Owned::f32(&shape, &skip_data);
        let gamma_owned = Owned::f32(&[hidden], &gamma_data);
        let bias_owned = Owned::f32(&[hidden], &bias_data);
        SkipSimplifiedLayerNormKernel { epsilon: 1e-5 }
            .execute(
                &[
                    input_owned.view(),
                    skip_owned.view(),
                    gamma_owned.view(),
                    bias_owned.view(),
                ],
                &mut [
                    want_y.view_mut(),
                    want_mean.view_mut(),
                    want_inv_std.view_mut(),
                    want_sum.view_mut(),
                ],
            )
            .unwrap();

        // Case 1: outputs[0] aliases inputs[0].
        let mut buf = input_data.clone();
        let in_view = TensorView::new(
            DevicePtr(buf.as_ptr().cast()),
            DataType::Float32,
            &shape,
            &strides,
            DeviceId::cpu(),
        );
        let out_view = TensorMut::new(
            DevicePtrMut(buf.as_mut_ptr().cast()),
            DataType::Float32,
            &shape,
            &strides,
            DeviceId::cpu(),
        );
        let mut mean = Owned::zeros_f32(&[3, 1]);
        let mut inv_std = Owned::zeros_f32(&[3, 1]);
        let mut sum = Owned::zeros_f32(&shape);
        SkipSimplifiedLayerNormKernel { epsilon: 1e-5 }
            .execute(
                &[
                    in_view,
                    skip_owned.view(),
                    gamma_owned.view(),
                    bias_owned.view(),
                ],
                &mut [
                    out_view,
                    mean.view_mut(),
                    inv_std.view_mut(),
                    sum.view_mut(),
                ],
            )
            .unwrap();
        assert_eq!(bits(&buf), bits(&want_y.to_f32()));
        assert_eq!(bits(&sum.to_f32()), bits(&want_sum.to_f32()));

        // Case 2: outputs[3] (sum) aliases inputs[1] (skip).
        let mut skip_buf = skip_data.clone();
        let skip_view = TensorView::new(
            DevicePtr(skip_buf.as_ptr().cast()),
            DataType::Float32,
            &shape,
            &strides,
            DeviceId::cpu(),
        );
        let sum_view = TensorMut::new(
            DevicePtrMut(skip_buf.as_mut_ptr().cast()),
            DataType::Float32,
            &shape,
            &strides,
            DeviceId::cpu(),
        );
        let mut y_out = Owned::zeros_f32(&shape);
        let mut mean2 = Owned::zeros_f32(&[3, 1]);
        let mut inv_std2 = Owned::zeros_f32(&[3, 1]);
        SkipSimplifiedLayerNormKernel { epsilon: 1e-5 }
            .execute(
                &[
                    input_owned.view(),
                    skip_view,
                    gamma_owned.view(),
                    bias_owned.view(),
                ],
                &mut [
                    y_out.view_mut(),
                    mean2.view_mut(),
                    inv_std2.view_mut(),
                    sum_view,
                ],
            )
            .unwrap();
        assert_eq!(bits(&y_out.to_f32()), bits(&want_y.to_f32()));
        assert_eq!(bits(&skip_buf), bits(&want_sum.to_f32()));

        // Case 3: uninitialized Float32 outputs (both with and without residual sum).
        let mut y_uninit: Vec<std::mem::MaybeUninit<f32>> =
            vec![std::mem::MaybeUninit::uninit(); len];
        let mut sum_uninit: Vec<std::mem::MaybeUninit<f32>> =
            vec![std::mem::MaybeUninit::uninit(); len];
        let y_uninit_view = TensorMut::new(
            DevicePtrMut(y_uninit.as_mut_ptr().cast()),
            DataType::Float32,
            &shape,
            &strides,
            DeviceId::cpu(),
        );
        let sum_uninit_view = TensorMut::new(
            DevicePtrMut(sum_uninit.as_mut_ptr().cast()),
            DataType::Float32,
            &shape,
            &strides,
            DeviceId::cpu(),
        );
        let mut mean3 = Owned::zeros_f32(&[3, 1]);
        let mut inv_std3 = Owned::zeros_f32(&[3, 1]);
        SkipSimplifiedLayerNormKernel { epsilon: 1e-5 }
            .execute(
                &[
                    input_owned.view(),
                    skip_owned.view(),
                    gamma_owned.view(),
                    bias_owned.view(),
                ],
                &mut [
                    y_uninit_view,
                    mean3.view_mut(),
                    inv_std3.view_mut(),
                    sum_uninit_view,
                ],
            )
            .unwrap();
        let got_y: Vec<f32> = y_uninit
            .iter()
            .map(|slot| unsafe { slot.assume_init() })
            .collect();
        let got_sum: Vec<f32> = sum_uninit
            .iter()
            .map(|slot| unsafe { slot.assume_init() })
            .collect();
        assert_eq!(bits(&got_y), bits(&want_y.to_f32()));
        assert_eq!(bits(&got_sum), bits(&want_sum.to_f32()));
    }

    /// Row-staged FP16/BF16 fast path must handle uninitialized output buffers
    /// soundly and match the general widened path bit-for-bit across odd and
    /// bulk hidden widths, with and without bias/residual-sum outputs.
    #[test]
    fn skip_simplified_layer_norm_half_row_staged_matches_general_and_uninit_outputs() {
        use onnx_runtime_ep_api::{DevicePtr, DevicePtrMut};
        use onnx_runtime_ir::DeviceId;
        use std::mem::MaybeUninit;

        for dtype in [DataType::Float16, DataType::BFloat16] {
            if dtype == DataType::Float16 && cfg!(all(target_arch = "aarch64", miri)) {
                continue;
            }
            for (hidden, with_bias, with_sum) in [
                (13usize, false, false),
                (13, true, true),
                (257, false, true),
                (257, true, false),
            ] {
                let shape = [3usize, hidden];
                let strides = [hidden as i64, 1];
                let len = shape[0] * hidden;
                let input_data = values(len, 401);
                let skip_data = values(len, 409);
                let gamma_data = values(hidden, 419);
                let bias_data = values(hidden, 421);
                let make = |sh: &[usize], vals: &[f32]| match dtype {
                    DataType::Float16 => Owned::f16(sh, vals),
                    DataType::BFloat16 => Owned::bf16(sh, vals),
                    _ => unreachable!(),
                };
                let input = make(&shape, &input_data);
                let skip = make(&shape, &skip_data);
                let gamma = make(&[hidden], &gamma_data);
                let bias = make(&[hidden], &bias_data);

                // Force the general path by adding a 1-row padding stride on `skip`.
                let skip_u16 = skip.to_u16_bits();
                let padded_stride = hidden + 3;
                let mut padded_skip = vec![0xbeef_u16; shape[0] * padded_stride];
                for r in 0..shape[0] {
                    padded_skip[r * padded_stride..r * padded_stride + hidden]
                        .copy_from_slice(&skip_u16[r * hidden..(r + 1) * hidden]);
                }
                let strided_skip_strides = [padded_stride as i64, 1];
                let strided_skip = TensorView::new(
                    DevicePtr(padded_skip.as_ptr().cast()),
                    dtype,
                    &shape,
                    &strided_skip_strides,
                    DeviceId::cpu(),
                );
                let mut ref_y = Owned::zeros(dtype, &shape);
                let mut ref_mean = Owned::zeros(dtype, &[3, 1]);
                let mut ref_inv_std = Owned::zeros(dtype, &[3, 1]);
                let mut ref_sum = Owned::zeros(dtype, &shape);
                let mut ref_inputs = vec![input.view(), strided_skip, gamma.view()];
                if with_bias {
                    ref_inputs.push(bias.view());
                }
                if with_sum {
                    SkipSimplifiedLayerNormKernel { epsilon: 1e-5 }
                        .execute(
                            &ref_inputs,
                            &mut [
                                ref_y.view_mut(),
                                ref_mean.view_mut(),
                                ref_inv_std.view_mut(),
                                ref_sum.view_mut(),
                            ],
                        )
                        .unwrap();
                } else {
                    SkipSimplifiedLayerNormKernel { epsilon: 1e-5 }
                        .execute(&ref_inputs, &mut [ref_y.view_mut()])
                        .unwrap();
                }

                // Run the row-staged fast path into genuinely uninitialized output storage.
                let mut y_uninit: Vec<MaybeUninit<u16>> = vec![MaybeUninit::uninit(); len];
                let mut sum_uninit: Vec<MaybeUninit<u16>> = vec![MaybeUninit::uninit(); len];
                let y_out = TensorMut::new(
                    DevicePtrMut(y_uninit.as_mut_ptr().cast()),
                    dtype,
                    &shape,
                    &strides,
                    DeviceId::cpu(),
                );
                let mut fast_inputs = vec![input.view(), skip.view(), gamma.view()];
                if with_bias {
                    fast_inputs.push(bias.view());
                }
                let mut fast_mean = Owned::zeros(dtype, &[3, 1]);
                let mut fast_inv_std = Owned::zeros(dtype, &[3, 1]);
                if with_sum {
                    let sum_out = TensorMut::new(
                        DevicePtrMut(sum_uninit.as_mut_ptr().cast()),
                        dtype,
                        &shape,
                        &strides,
                        DeviceId::cpu(),
                    );
                    SkipSimplifiedLayerNormKernel { epsilon: 1e-5 }
                        .execute(
                            &fast_inputs,
                            &mut [
                                y_out,
                                fast_mean.view_mut(),
                                fast_inv_std.view_mut(),
                                sum_out,
                            ],
                        )
                        .unwrap();
                    let got_sum: Vec<u16> = sum_uninit
                        .iter()
                        .map(|slot| unsafe { slot.assume_init() })
                        .collect();
                    assert_eq!(
                        got_sum,
                        ref_sum.to_u16_bits(),
                        "{dtype:?} hidden={hidden} bias={with_bias} sum mismatch"
                    );
                    assert_eq!(fast_mean.to_u16_bits(), ref_mean.to_u16_bits());
                    assert_eq!(fast_inv_std.to_u16_bits(), ref_inv_std.to_u16_bits());
                } else {
                    SkipSimplifiedLayerNormKernel { epsilon: 1e-5 }
                        .execute(&fast_inputs, &mut [y_out])
                        .unwrap();
                }
                let got_y: Vec<u16> = y_uninit
                    .iter()
                    .map(|slot| unsafe { slot.assume_init() })
                    .collect();
                assert_eq!(
                    got_y,
                    ref_y.to_u16_bits(),
                    "{dtype:?} hidden={hidden} bias={with_bias} sum={with_sum} y mismatch"
                );
            }
        }
    }
}
