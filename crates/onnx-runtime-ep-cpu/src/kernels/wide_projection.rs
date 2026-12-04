//! F64 projection arithmetic over the original views. No f32 weight cache or
//! operand materialization participates. Only a possible input/output overlap
//! requires scratch, supplied by the executor before any output is written.
use onnx_runtime_ep_api::{
    CapacityRange, EpError, OutputMetadata, Result, TensorMetadata, TensorMut, TensorView,
    WorkspaceLayout, WorkspaceRequirement, WorkspaceView,
};
use onnx_runtime_ir::DataType;
use smallvec::SmallVec;
use std::alloc::Layout;

pub(crate) fn required(inputs: &[TensorView<'_>], outputs: &[TensorMut<'_>]) -> bool {
    inputs
        .iter()
        .any(|v| !v.is_absent() && v.dtype == DataType::Float64)
        || outputs
            .iter()
            .any(|v| !v.is_absent() && v.dtype == DataType::Float64)
}

pub(crate) fn metadata_required(
    inputs: &[TensorMetadata<'_>],
    outputs: &[OutputMetadata<'_>],
) -> bool {
    inputs
        .iter()
        .any(|v| v.present && v.dtype == DataType::Float64)
        || outputs.iter().any(|v| {
            matches!(
                v,
                OutputMetadata::Unresolved {
                    dtype: DataType::Float64
                } | OutputMetadata::Tensor {
                    dtype: DataType::Float64,
                    ..
                }
            )
        })
}

// A bounding interval can conservatively report aliasing for a sparse strided
// view. It must never miss negative strides, byte offsets or interleaved views.
fn interval(
    pointer: usize,
    dtype: DataType,
    shape: &[usize],
    strides: &[i64],
) -> Result<(usize, usize)> {
    if shape.contains(&0) {
        return Ok((pointer, pointer));
    }
    let mut lo = 0i128;
    let mut hi = 0i128;
    for (&dim, &stride) in shape.iter().zip(strides) {
        let span = (dim.saturating_sub(1) as i128)
            .checked_mul(stride as i128)
            .ok_or_else(address_error)?;
        lo = lo.checked_add(span.min(0)).ok_or_else(address_error)?;
        hi = hi.checked_add(span.max(0)).ok_or_else(address_error)?;
    }
    let width = dtype.byte_size() as i128;
    let start = (pointer as i128)
        .checked_add(lo.checked_mul(width).ok_or_else(address_error)?)
        .ok_or_else(address_error)?;
    let end = (pointer as i128)
        .checked_add(hi.checked_mul(width).ok_or_else(address_error)?)
        .and_then(|n| n.checked_add(width))
        .ok_or_else(address_error)?;
    // Pointer offsets must also fit Rust's signed addressability contract.
    isize::try_from(lo.checked_mul(width).ok_or_else(address_error)?)
        .map_err(|_| address_error())?;
    isize::try_from(hi.checked_mul(width).ok_or_else(address_error)?)
        .map_err(|_| address_error())?;
    Ok((
        usize::try_from(start).map_err(|_| address_error())?,
        usize::try_from(end).map_err(|_| address_error())?,
    ))
}
fn address_error() -> EpError {
    EpError::KernelFailed("F64 projection view exceeds signed pointer addressability; reduce dimensions/strides and bind an in-bounds Host view".into())
}

fn scratch_layout(
    inputs: &[TensorView<'_>],
    output: &TensorMut<'_>,
    read_bias: bool,
) -> Result<WorkspaceLayout<1>> {
    output.validate()?;
    if output.is_absent() || output.numel() == 0 {
        return Ok(WorkspaceLayout::EMPTY);
    }
    let y = interval(
        (output.data.0 as usize)
            .checked_add(output.byte_offset)
            .ok_or_else(address_error)?,
        output.dtype,
        output.shape,
        output.strides,
    )?;
    let mut overlap = false;
    for (_, view) in inputs
        .iter()
        .enumerate()
        .filter(|(index, v)| !v.is_absent() && (*index != 2 || read_bias))
    {
        view.validate()?;
        let x = interval(
            (view.data.0 as usize)
                .checked_add(view.byte_offset)
                .ok_or_else(address_error)?,
            view.dtype,
            view.shape,
            view.strides,
        )?;
        overlap |= x.0 < y.1 && y.0 < x.1;
    }
    if !overlap {
        return Ok(WorkspaceLayout::EMPTY);
    }
    let layout = Layout::array::<f64>(output.numel()).map_err(|_| address_error())?;
    WorkspaceLayout::new([layout])
}

pub(crate) fn workspace(
    inputs: &[TensorView<'_>],
    outputs: &[TensorMut<'_>],
    read_bias: bool,
) -> Result<WorkspaceRequirement> {
    if !required(inputs, outputs) {
        return Ok(WorkspaceRequirement::NONE);
    }
    let output = outputs.first().ok_or_else(|| {
        EpError::KernelFailed(
            "F64 projection needs one output before planning execution workspace".into(),
        )
    })?;
    let plan = scratch_layout(inputs, output, read_bias)?;
    Ok(WorkspaceRequirement {
        capacity: CapacityRange::exact(plan.bytes() as u64),
        alignment: plan.alignment(),
        ..WorkspaceRequirement::NONE
    })
}

// Flat logical indices are decoded without allocating a coordinate vector.
fn offset(mut flat: usize, shape: &[usize], strides: &[i64]) -> isize {
    let mut offset = 0i128;
    for (&dim, &stride) in shape.iter().zip(strides).rev() {
        let coord = flat % dim;
        flat /= dim;
        offset += coord as i128 * stride as i128;
    }
    // interval() validated the complete reachable signed range before execution.
    offset as isize
}
fn broadcast_offset(
    mut flat: usize,
    output_shape: &[usize],
    shape: &[usize],
    strides: &[i64],
) -> isize {
    let mut result = 0i128;
    let shift = output_shape.len() - shape.len();
    for axis in (0..output_shape.len()).rev() {
        let coord = flat % output_shape[axis];
        flat /= output_shape[axis];
        if axis >= shift && shape[axis - shift] != 1 {
            result += coord as i128 * strides[axis - shift] as i128;
        }
    }
    result as isize
}
fn read(view: &TensorView<'_>, index: isize) -> f64 {
    // SAFETY: validated Host views and checked reachable offsets; the caller's
    // TensorView contract keeps every addressed element alive and in bounds.
    unsafe {
        match view.dtype {
            DataType::Float64 => view.data_ptr::<f64>().offset(index).read_unaligned(),
            DataType::Float32 => view.data_ptr::<f32>().offset(index).read_unaligned() as f64,
            DataType::Float16 => {
                half::f16::from_bits(view.data_ptr::<u16>().offset(index).read_unaligned()).to_f64()
            }
            DataType::BFloat16 => {
                half::bf16::from_bits(view.data_ptr::<u16>().offset(index).read_unaligned())
                    .to_f64()
            }
            _ => unreachable!("validated floating input"),
        }
    }
}
fn write(view: &mut TensorMut<'_>, index: isize, value: f64) {
    // SAFETY: same validated Host view contract, with exclusive output access.
    unsafe {
        match view.dtype {
            DataType::Float64 => view
                .data_ptr_mut::<f64>()
                .offset(index)
                .write_unaligned(value),
            DataType::Float32 => view
                .data_ptr_mut::<f32>()
                .offset(index)
                .write_unaligned(value as f32),
            DataType::Float16 => view
                .data_ptr_mut::<u16>()
                .offset(index)
                .write_unaligned(half::f16::from_f64(value).to_bits()),
            DataType::BFloat16 => view
                .data_ptr_mut::<u16>()
                .offset(index)
                .write_unaligned(half::bf16::from_f64(value).to_bits()),
            _ => unreachable!("validated floating output"),
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Epilogue {
    pub alpha: f64,
    pub beta: f64,
    pub relu: bool,
    pub transpose_a: bool,
    pub transpose_b: bool,
}
impl Epilogue {
    pub const MATMUL: Self = Self {
        alpha: 1.0,
        beta: 1.0,
        relu: false,
        transpose_a: false,
        transpose_b: false,
    };
}

/// Normalize operator transpose attributes as borrowed views of the original
/// validated inputs. No caller-supplied stride interpretation enters the loop.
pub(crate) fn execute(
    op: &str,
    inputs: &[TensorView<'_>],
    output: &mut TensorMut<'_>,
    epilogue: Epilogue,
    workspace: Option<WorkspaceView>,
) -> Result<()> {
    for view in inputs.iter().filter(|v| !v.is_absent()) {
        crate::dtype::validate_f32_widen_input(op, view)?;
    }
    // Derive views here from the validated original operands. Callers cannot
    // substitute unchecked shape/stride slices into the pointer-access loop.
    let mut a_shape: SmallVec<[usize; 6]> = inputs[0].shape.iter().copied().collect();
    let mut a_strides: SmallVec<[i64; 6]> = inputs[0].strides.iter().copied().collect();
    let mut b_shape: SmallVec<[usize; 6]> = inputs[1].shape.iter().copied().collect();
    let mut b_strides: SmallVec<[i64; 6]> = inputs[1].strides.iter().copied().collect();
    for (shape, strides, transpose) in [
        (&mut a_shape, &mut a_strides, epilogue.transpose_a),
        (&mut b_shape, &mut b_strides, epilogue.transpose_b),
    ] {
        if transpose && shape.len() > 1 {
            let rank = shape.len();
            shape.swap(rank - 2, rank - 1);
            strides.swap(rank - 2, rank - 1);
        }
    }
    output.validate()?;
    if !output.is_absent()
        && (!output.device.is_host_accessible()
            || !matches!(
                output.dtype,
                DataType::Float16 | DataType::BFloat16 | DataType::Float32 | DataType::Float64
            ))
    {
        return Err(EpError::KernelFailed(format!(
            "{op}: F64 projection output {:?} on {:?} requires a floating Host view; bind a supported dtype/device",
            output.dtype, output.device
        )));
    }
    let geometry = super::matmul_geometry_from_shapes(&a_shape, &b_shape)?;
    let mut expected: SmallVec<[usize; 6]> = geometry.batch_shape.iter().copied().collect();
    if a_shape.len() > 1 {
        expected.push(geometry.m);
    }
    if b_shape.len() > 1 {
        expected.push(geometry.n);
    }
    if output.shape != expected.as_slice() {
        return Err(EpError::KernelFailed(format!(
            "{op}: output shape {:?} must equal projection shape {expected:?}; bind the inferred output",
            output.shape
        )));
    }
    let bias = inputs.get(2).filter(|v| !v.is_absent());
    if let Some(bias) = bias {
        onnx_runtime_ir::gemm::validate_bias(bias.shape, &expected)
            .map_err(EpError::KernelFailed)?;
    }
    crate::trace::record_kernel_metrics(inputs, std::slice::from_ref(output), || {
        let mut flops = (geometry.result_len as u64)
            .saturating_mul(geometry.k as u64)
            .saturating_mul(2);
        if bias.is_some() && epilogue.beta != 0.0 {
            flops = flops.saturating_add((geometry.result_len as u64).saturating_mul(2));
        }
        flops
    });
    let plan = scratch_layout(inputs, output, epilogue.beta != 0.0)?;
    // All structural checks and scratch admission precede the first write.
    let [region] = plan.bind(workspace)?;
    if output.is_absent() || geometry.result_len == 0 {
        return Ok(());
    }
    let scratch = region.ptr().as_ptr::<f64>();
    let a_rank = a_shape.len();
    let b_rank = b_shape.len();
    let a_batch_rank = a_rank.saturating_sub(2);
    let b_batch_rank = b_rank.saturating_sub(2);
    for index in 0..geometry.result_len {
        let row = index / geometry.n % geometry.m;
        let col = index % geometry.n;
        let batch = index / geometry.c_mat;
        let a_batch = broadcast_offset(
            batch,
            &geometry.batch_shape,
            &a_shape[..a_batch_rank],
            &a_strides[..a_batch_rank],
        );
        let b_batch = broadcast_offset(
            batch,
            &geometry.batch_shape,
            &b_shape[..b_batch_rank],
            &b_strides[..b_batch_rank],
        );
        let a_row = if a_rank == 1 {
            0
        } else {
            row as i128 * a_strides[a_rank - 2] as i128
        };
        let b_col = if b_rank == 1 {
            0
        } else {
            col as i128 * b_strides[b_rank - 1] as i128
        };
        let mut sum = 0.0f64;
        for k in 0..geometry.k {
            let ai = a_batch as i128 + a_row + k as i128 * a_strides[a_rank - 1] as i128;
            let bi = b_batch as i128
                + b_col
                + k as i128 * b_strides[b_rank - usize::from(b_rank > 1) - 1] as i128;
            sum += read(&inputs[0], ai as isize) * read(&inputs[1], bi as isize);
        }
        let mut value = epilogue.alpha * sum;
        if let Some(bias) = bias
            && epilogue.beta != 0.0
        {
            value += epilogue.beta
                * read(
                    bias,
                    broadcast_offset(index, &expected, bias.shape, bias.strides),
                );
        }
        if epilogue.relu && value < 0.0 {
            value = 0.0;
        }
        if region.bytes() == 0 {
            write(output, offset(index, output.shape, output.strides), value);
        } else {
            // SAFETY: executor-owned, aligned f64 workspace is live, exclusive
            // and disjoint from every input/output for this synchronous call.
            unsafe {
                scratch.add(index).write(value);
            }
        }
    }
    if region.bytes() != 0 {
        for index in 0..geometry.result_len {
            // SAFETY: every scratch element above was initialized before reads.
            let value = unsafe { scratch.add(index).read() };
            write(output, offset(index, output.shape, output.strides), value);
        }
    }
    Ok(())
}

pub(crate) fn matmul(
    op: &str,
    inputs: &[TensorView<'_>],
    outputs: &mut [TensorMut<'_>],
    relu: bool,
    workspace: Option<WorkspaceView>,
) -> Result<()> {
    execute(
        op,
        inputs,
        &mut outputs[0],
        Epilogue {
            relu,
            ..Epilogue::MATMUL
        },
        workspace,
    )
}

/// Standalone Relu must preserve the same F64 domain as its fused projection
/// epilogue. Inputs remain borrowed; actual overlap uses the same admitted
/// executor workspace as projections, never an ungoverned payload Vec.
pub(crate) fn relu(
    inputs: &[TensorView<'_>],
    outputs: &mut [TensorMut<'_>],
    workspace: Option<WorkspaceView>,
) -> Result<()> {
    let input = &inputs[0];
    let output = &mut outputs[0];
    crate::dtype::validate_f32_widen_input("Relu", input)?;
    output.validate()?;
    if !output.device.is_host_accessible()
        || !matches!(
            output.dtype,
            DataType::Float16 | DataType::BFloat16 | DataType::Float32 | DataType::Float64
        )
    {
        return Err(EpError::KernelFailed(format!(
            "Relu: F64 output {:?} on {:?} requires a floating Host view; bind a supported dtype/device",
            output.dtype, output.device
        )));
    }
    if input.shape != output.shape {
        return Err(EpError::KernelFailed(format!(
            "Relu output shape {:?} must equal input {:?}; bind the inferred output",
            output.shape, input.shape
        )));
    }
    let plan = scratch_layout(inputs, output, true)?;
    let [region] = plan.bind(workspace)?;
    let count = input.numel();
    if output.is_absent() || count == 0 {
        return Ok(());
    }
    crate::trace::record_kernel_metrics(inputs, std::slice::from_ref(output), || count as u64);
    let scratch = region.ptr().as_ptr::<f64>();
    for index in 0..count {
        let value = read(input, offset(index, input.shape, input.strides));
        let value = if value < 0.0 { 0.0 } else { value };
        if region.bytes() == 0 {
            write(output, offset(index, output.shape, output.strides), value);
        } else {
            // SAFETY: admitted aligned exclusive Host scratch remains live
            // and disjoint from all tensor backing for this synchronous call.
            unsafe {
                scratch.add(index).write(value);
            }
        }
    }
    if region.bytes() != 0 {
        for index in 0..count {
            // SAFETY: the complete scratch prefix was initialized above.
            let value = unsafe { scratch.add(index).read() };
            write(output, offset(index, output.shape, output.strides), value);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::{matmul::MatMulKernel, testutil::Owned};
    use onnx_runtime_ep_api::{
        DevicePtrMut, Kernel, WorkspaceExecutionPreparation, WorkspacePreparation,
    };

    #[test]
    fn f64_projection_preserves_mantissa_vector_and_broadcast_strided_axes() {
        let a = Owned::f64(&[2, 1, 2], &[1.0 + 2.0f64.powi(-40), 2.0, 3.0, 4.0]);
        let b = Owned::f64(&[2], &[1.0, 1.0]);
        let mut out = Owned::zeros(DataType::Float64, &[2, 1]);
        MatMulKernel::new(
            Default::default(),
            None,
            crate::backend::CpuBackend::from_env().unwrap(),
        )
        .execute(&[a.view(), b.view()], &mut [out.view_mut()])
        .unwrap();
        assert_eq!(out.to_f64(), [3.0 + 2.0f64.powi(-40), 7.0]);
        let b = Owned::f64(&[1, 2, 2], &[1.0, 10.0, 2.0, 20.0]);
        let mut bv = b.view();
        bv.byte_offset = 2 * 8;
        bv.strides = &[4, -2, 1];
        let mut out = Owned::zeros(DataType::Float64, &[2, 1, 2]);
        MatMulKernel::new(
            Default::default(),
            None,
            crate::backend::CpuBackend::from_env().unwrap(),
        )
        .execute(&[a.view(), bv], &mut [out.view_mut()])
        .unwrap();
        assert_eq!(
            out.to_f64(),
            [
                4.0 + 2.0f64.powi(-39),
                40.0 + 10.0 * 2.0f64.powi(-39),
                10.0,
                100.0
            ]
        );
    }

    #[test]
    fn f64_projection_alias_workspace_is_deferred_exact_and_failure_atomic() {
        let kernel = MatMulKernel::new(
            Default::default(),
            None,
            crate::backend::CpuBackend::from_env().unwrap(),
        );
        let mut storage = Owned::f64(&[1, 2], &[1.0, 2.0]);
        let b = Owned::f64(&[2, 2], &[1.0, 2.0, 3.0, 4.0]);
        let mut alias = storage.view_mut();
        // SAFETY: no borrowed Rust slices are exposed; this mirrors the raw EP
        // ABI's legal overlap. The kernel must finish all reads before writes.
        let av = TensorView::new(
            onnx_runtime_ep_api::DevicePtr(alias.data.0.cast_const()),
            alias.dtype,
            alias.shape,
            alias.strides,
            alias.device,
        );
        let inputs = [av, b.view()];
        let metadata = [
            TensorMetadata::new(DataType::Float64, &[1, 2], true),
            TensorMetadata::new(DataType::Float64, &[2, 2], true),
        ];
        assert!(matches!(
            kernel.workspace_requirement(&metadata, &[]).unwrap(),
            WorkspacePreparation::Deferred
        ));
        let required = match kernel
            .workspace_requirement_for_execution(
                &inputs,
                std::slice::from_ref(&alias),
                &metadata,
                &[],
                None,
            )
            .unwrap()
        {
            WorkspaceExecutionPreparation::Ready(value) => value,
            _ => panic!("actual alias must have an exact ready requirement"),
        };
        let mut scratch = [0f64; 2];
        let bad = WorkspaceView::new(DevicePtrMut(scratch.as_mut_ptr().cast()), 8);
        let error = kernel
            .execute_in_context(
                &inputs,
                std::slice::from_mut(&mut alias),
                onnx_runtime_ep_api::resources::KernelExecutionContext::new(Some(bad), None),
            )
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("16 bytes") && error.contains("prepare"),
            "{error}"
        );
        assert_eq!(read(&inputs[0], 0), 1.0);
        assert_eq!(read(&inputs[0], 1), 2.0);
        assert_eq!(required.capacity, CapacityRange::exact(16));
        let good = WorkspaceView::new(DevicePtrMut(scratch.as_mut_ptr().cast()), 16);
        kernel
            .execute_in_context(
                &inputs,
                std::slice::from_mut(&mut alias),
                onnx_runtime_ep_api::resources::KernelExecutionContext::new(Some(good), None),
            )
            .unwrap();
        assert_eq!(storage.to_f64(), [7.0, 10.0]);
    }

    #[test]
    fn f64_projection_zero_contraction_empty_outputs_and_bias_nan() {
        let a = Owned::f64(&[2, 0], &[]);
        let b = Owned::f64(&[0, 3], &[]);
        let mut output = Owned::zeros(DataType::Float64, &[2, 3]);
        MatMulKernel::new(
            Default::default(),
            None,
            crate::backend::CpuBackend::from_env().unwrap(),
        )
        .execute(&[a.view(), b.view()], &mut [output.view_mut()])
        .unwrap();
        assert_eq!(output.to_f64(), [0.0; 6]);
        let a = Owned::f64(&[0, 2], &[]);
        let b = Owned::f64(&[2, 3], &[1.0; 6]);
        let mut output = Owned::zeros(DataType::Float64, &[0, 3]);
        MatMulKernel::new(
            Default::default(),
            None,
            crate::backend::CpuBackend::from_env().unwrap(),
        )
        .execute(&[a.view(), b.view()], &mut [output.view_mut()])
        .unwrap();
        let a = Owned::f64(&[1, 1], &[1.0]);
        let b = Owned::f64(&[1, 1], &[1.0]);
        let bias = Owned::f64(&[], &[f64::NAN]);
        let mut output = Owned::zeros(DataType::Float64, &[1, 1]);
        matmul(
            "FusedGemm",
            &[a.view(), b.view(), bias.view()],
            &mut [output.view_mut()],
            true,
            None,
        )
        .unwrap();
        assert!(output.to_f64()[0].is_nan());
    }
    #[test]
    fn f64_projection_gemm_transpose_nd_bias_and_coefficients_use_original_storage() {
        use onnx_runtime_ep_api::ExecutionProvider;
        use onnx_runtime_ir::{Attribute, Node, NodeId};
        let provider = crate::CpuExecutionProvider::with_resources(Default::default()).unwrap();
        for nd in [false, true] {
            let a = if nd {
                Owned::f64(
                    &[2, 2, 2],
                    &[
                        1e-200, 2e-200, 3e-200, 4e-200, 2e-200, 4e-200, 6e-200, 8e-200,
                    ],
                )
            } else {
                Owned::f64(&[2, 2], &[1e-200, 2e-200, 3e-200, 4e-200])
            };
            let b = Owned::f64(&[2, 2], &[1e200, 2e200, 3e200, 4e200]);
            let bias = if nd {
                Owned::f64(&[2, 1, 2], &[1.0, 2.0, 3.0, 4.0])
            } else {
                Owned::f64(&[2], &[1.0, 2.0])
            };
            let mut node = Node::new(NodeId(0), "Gemm", vec![], vec![]);
            node.attributes.insert("transA".into(), Attribute::Int(1));
            node.attributes.insert("transB".into(), Attribute::Int(1));
            node.attributes
                .insert("alpha".into(), Attribute::Float(0.5));
            node.attributes
                .insert("beta".into(), Attribute::Float(-2.0));
            let mut kernel = provider
                .get_kernel(
                    &node,
                    &[a.shape.clone(), b.shape.clone(), bias.shape.clone()],
                    if nd { 29 } else { 17 },
                )
                .unwrap();
            kernel.set_constant_inputs(&[false, true, true]);
            let shape = if nd { vec![2, 2, 2] } else { vec![2, 2] };
            let mut output = Owned::zeros(DataType::Float64, &shape);
            kernel
                .execute(&[a.view(), b.view(), bias.view()], &mut [output.view_mut()])
                .unwrap();
            let expected = if nd {
                vec![1.5, 3.5, 3.0, 7.0, 1.0, 7.0, 4.0, 14.0]
            } else {
                vec![1.5, 3.5, 3.0, 7.0]
            };
            for (actual, expected) in output.to_f64().iter().zip(expected) {
                assert!(
                    (*actual - expected).abs() < 1e-12,
                    "{actual} != {expected}, nd={nd}"
                );
            }
        }
    }

    #[test]
    fn f64_projection_real_host_quota_refuses_alias_scratch_and_recovers() {
        use crate::kernels::testutil::RecordingGovernor;
        use onnx_runtime_ep_api::ExecutionProvider;
        use onnx_runtime_memory_api::{MemoryRole, Tier};
        use onnx_runtime_memory_governor::{
            HolderId, HostWorkspacePool, MemoryGovernor, ProcessMemoryManager,
        };
        use std::sync::Arc;
        let books = Arc::new(RecordingGovernor::new_host(16));
        let manager = ProcessMemoryManager::new().unwrap();
        let pool = HostWorkspacePool::governed(&manager, books.clone()).unwrap();
        let resources = crate::CpuMemoryResources::new(
            books.weight_memory(HolderId::new(13)),
            Default::default(),
        )
        .unwrap()
        .with_workspace_pool(pool.clone())
        .unwrap();
        let provider = crate::CpuExecutionProvider::initialized_with_resources(resources).unwrap();
        let kernel = MatMulKernel::new(
            Default::default(),
            None,
            crate::backend::CpuBackend::from_env().unwrap(),
        );
        let mut storage = Owned::f64(&[1, 2], &[1.0, 2.0]);
        let b = Owned::f64(&[2, 2], &[1.0, 2.0, 3.0, 4.0]);
        let mut alias = storage.view_mut();
        let av = TensorView::new(
            onnx_runtime_ep_api::DevicePtr(alias.data.0.cast_const()),
            alias.dtype,
            alias.shape,
            alias.strides,
            alias.device,
        );
        let inputs = [av, b.view()];
        let requirement = workspace(&inputs, std::slice::from_ref(&alias), true).unwrap();
        assert_eq!(requirement.capacity.minimum(), 16);
        let occupied = books
            .reserve(Tier::Host, 1, MemoryRole::KvCache, HolderId::new(99))
            .unwrap();
        assert!(
            provider
                .allocate_workspace(
                    requirement.capacity,
                    requirement.alignment,
                    requirement.role()
                )
                .is_err()
        );
        assert_eq!((read(&inputs[0], 0), read(&inputs[0], 1)), (1.0, 2.0));
        assert_eq!(books.used(Tier::Host), 1);
        drop(occupied);
        let mut allocation = provider
            .allocate_workspace(
                requirement.capacity,
                requirement.alignment,
                requirement.role(),
            )
            .unwrap();
        assert_eq!(books.used(Tier::Host), 16);
        assert_eq!(manager.process_used(Tier::Host), 16);
        let scratch = WorkspaceView::new(DevicePtrMut(allocation.as_mut_ptr()), allocation.len());
        kernel
            .execute_in_context(
                &inputs,
                std::slice::from_mut(&mut alias),
                onnx_runtime_ep_api::resources::KernelExecutionContext::new(Some(scratch), None),
            )
            .unwrap();
        provider.deallocate_workspace(allocation).unwrap();
        assert_eq!(storage.to_f64(), [7.0, 10.0]);
        pool.trim_idle(16).unwrap();
        assert_eq!(books.used(Tier::Host), 0);
        assert_eq!(manager.process_used(Tier::Host), 0);
    }
    #[test]
    fn f64_projection_beta_zero_does_not_stage_an_unread_aliasing_bias() {
        use crate::kernels::testutil::RecordingGovernor;
        use onnx_runtime_ep_api::ExecutionProvider;
        use onnx_runtime_ir::{Attribute, Node, NodeId};
        use onnx_runtime_memory_api::Tier;
        use onnx_runtime_memory_governor::{HolderId, MemoryGovernor};
        let books = RecordingGovernor::new_host(0);
        let resources = crate::CpuMemoryResources::new(
            books.weight_memory(HolderId::new(13)),
            Default::default(),
        )
        .unwrap();
        let provider = crate::CpuExecutionProvider::with_resources(resources).unwrap();
        let mut node = Node::new(NodeId(0), "Gemm", vec![], vec![]);
        node.attributes.insert("beta".into(), Attribute::Float(0.0));
        let kernel = provider
            .get_kernel(&node, &[vec![1, 1], vec![1, 2], vec![1, 2]], 17)
            .unwrap();
        let a = Owned::f64(&[1, 1], &[3.0]);
        let b = Owned::f64(&[1, 2], &[2.0, 4.0]);
        let mut storage = Owned::f64(&[1, 2], &[f64::NAN; 2]);
        let mut output = storage.view_mut();
        let c = TensorView::new(
            onnx_runtime_ep_api::DevicePtr(output.data.0.cast_const()),
            output.dtype,
            output.shape,
            output.strides,
            output.device,
        );
        let inputs = [a.view(), b.view(), c];
        let requirement = kernel
            .workspace_requirement_for_execution(
                &inputs,
                std::slice::from_ref(&output),
                &[],
                &[],
                None,
            )
            .unwrap()
            .require_ready()
            .unwrap();
        assert_eq!(
            requirement.capacity.minimum(),
            0,
            "unused bias must not force an alias buffer"
        );
        let before = (books.claims(), books.releases());
        kernel
            .execute(&inputs, std::slice::from_mut(&mut output))
            .unwrap();
        assert_eq!(storage.to_f64(), [6.0, 12.0]);
        assert_eq!((books.claims(), books.releases()), before);
        assert_eq!(books.used(Tier::Host), 0);
    }

    #[cfg(feature = "tracing")]
    #[test]
    fn f64_projection_records_actual_provider_metrics_on_all_four_entries() {
        use onnx_runtime_ep_api::ExecutionProvider;
        use onnx_runtime_ir::{Node, NodeId};
        use onnx_runtime_tracer::TraceContext;
        let provider = crate::CpuExecutionProvider::with_resources(Default::default()).unwrap();
        for op in ["MatMul", "Gemm", "FusedMatMulBias", "FusedGemm"] {
            let (context, collector) = TraceContext::in_memory();
            let mut node = Node::new(NodeId(0), op, vec![], vec![]);
            if matches!(op, "FusedMatMulBias" | "FusedGemm") {
                node.domain = "com.microsoft".into();
            }
            let kernel = provider
                .get_kernel(&node, &[vec![1, 2], vec![2, 1], vec![1]], 17)
                .unwrap();
            let a = Owned::f64(&[1, 2], &[1e-200, 2e-200]);
            let b = Owned::f64(&[2, 1], &[1e200, 3e200]);
            let bias = Owned::f64(&[1], &[0.5]);
            let mut output = Owned::zeros(DataType::Float64, &[1, 1]);
            let inputs = if op == "MatMul" {
                vec![a.view(), b.view()]
            } else {
                vec![a.view(), b.view(), bias.view()]
            };
            {
                let _span = context.span(op, "compute");
                kernel.execute(&inputs, &mut [output.view_mut()]).unwrap();
            }
            let events = collector.events();
            assert_eq!(events.len(), 1);
            let args = events[0].args.as_ref().unwrap();
            assert_eq!(args["device"], "cpu");
            assert_eq!(args["bytes"], if op == "MatMul" { 40 } else { 48 });
            assert_eq!(args["flops"], if op == "MatMul" { 4 } else { 6 });
        }
    }
    #[test]
    fn f64_projection_fused_and_unfused_relu_preserve_finite_extremes_and_nan() {
        use onnx_runtime_ep_api::ExecutionProvider;
        use onnx_runtime_ir::{Node, NodeId};
        let provider = crate::CpuExecutionProvider::with_resources(Default::default()).unwrap();
        let a = Owned::f64(&[1, 1], &[1.0]);
        let b = Owned::f64(&[1, 4], &[1e200, 1e-200, -1e200, f64::NAN]);
        let bias = Owned::f64(&[4], &[0.0; 4]);
        let node = Node::new(NodeId(0), "MatMul", vec![], vec![]);
        let multiply = provider
            .get_kernel(&node, &[vec![1, 1], vec![1, 4]], 17)
            .unwrap();
        let add = provider
            .get_kernel(
                &Node::new(NodeId(1), "Add", vec![], vec![]),
                &[vec![1, 4], vec![4]],
                17,
            )
            .unwrap();
        let relu = provider
            .get_kernel(
                &Node::new(NodeId(2), "Relu", vec![], vec![]),
                &[vec![1, 4]],
                17,
            )
            .unwrap();
        let mut raw = Owned::zeros(DataType::Float64, &[1, 4]);
        let mut biased = Owned::zeros(DataType::Float64, &[1, 4]);
        let mut unfused = Owned::zeros(DataType::Float64, &[1, 4]);
        multiply
            .execute(&[a.view(), b.view()], &mut [raw.view_mut()])
            .unwrap();
        add.execute(&[raw.view(), bias.view()], &mut [biased.view_mut()])
            .unwrap();
        relu.execute(&[biased.view()], &mut [unfused.view_mut()])
            .unwrap();
        let mut node = Node::new(NodeId(3), "FusedGemm", vec![], vec![]);
        node.domain = "com.microsoft".into();
        let fused = provider
            .get_kernel(&node, &[vec![1, 1], vec![1, 4], vec![4]], 17)
            .unwrap();
        let mut output = Owned::zeros(DataType::Float64, &[1, 4]);
        fused
            .execute(&[a.view(), b.view(), bias.view()], &mut [output.view_mut()])
            .unwrap();
        for values in [unfused.to_f64(), output.to_f64()] {
            assert_eq!(&values[..3], &[1e200, 1e-200, 0.0]);
            assert!(values[3].is_nan());
        }
        let mut storage = Owned::f64(&[2], &[1e200, -1e200]);
        let mut alias = storage.view_mut();
        let input = TensorView::new(
            onnx_runtime_ep_api::DevicePtr(alias.data.0.cast_const()),
            alias.dtype,
            alias.shape,
            alias.strides,
            alias.device,
        );
        assert!(
            relu.execute(&[input], std::slice::from_mut(&mut alias))
                .is_err()
        );
        assert_eq!((read(&input, 0), read(&input, 1)), (1e200, -1e200));
        let mut scratch = [0f64; 2];
        let view = WorkspaceView::new(DevicePtrMut(scratch.as_mut_ptr().cast()), 16);
        relu.execute_in_context(
            &[input],
            std::slice::from_mut(&mut alias),
            onnx_runtime_ep_api::resources::KernelExecutionContext::new(Some(view), None),
        )
        .unwrap();
        assert_eq!(storage.to_f64(), [1e200, 0.0]);
    }
}
